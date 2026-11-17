// Copyright 2026 The Thud-on-OpenSpiel authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// How many simulations would tree reuse add to the trainer's searches? (The user, 2026-11-16:
// the search is narrower since uct_c 0.75 — does reuse pay now?) az_reuse.cc's measurement
// (upstream's AlphaZero, 2026-09-26) on our copy, with a run's network and its own self-play
// searches: InitAZBot per side (the run's simulations, root noise and policy temperatures per
// side, uct_c, untried-move value, memory limit), each move chosen as PlayGame chooses it
// (sampled from the visit counts at the run's temperature for its first temperature_drop
// moves, the most visited after). For every search, what reuse would have given it to start
// with, as a share of its own simulations — the visits reuse adds to it:
//   shared  one tree for both sides: the visits under the previous move (the other side's) in
//           the previous search;
//   own     a tree a side: the visits under this side's previous move and then the opponent's
//           actual reply, in this side's previous search (two plies back).
// A subtree the search's memory limit collected counts 0 (it could not be reused). Self-play
// only: in games against the training opponent only `own` would apply (not measured). The
// cache does not give this: it spares the network a position seen before, but each re-visit
// still takes one of the search's simulations.
//
//   thud/build_programs.sh az_tree_reuse
//   OMP_NUM_THREADS=2 build-shared/az_tree_reuse run=RUN_DIR step=STEP [games=64 threads=64
//     batch=16 inference_threads=3 seed=1 precision=(the run's) layout=(the run's)
//     uct_c=(the run's)]
//
// `uct_c` another exploration weight for every search (the control: a lower one concentrates
// the visits, so reuse carries more). Prints one JSON line per search, then one summary line
// per side: the searches, and for both trees the mean and median added share, over all moves
// and after the sampled opening moves.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/utils/file.h"
#include "open_spiel/utils/json.h"
#include "thud/az/alpha_zero.h"
#include "thud/az/device_manager.h"
#include "thud/az/mcts.h"
#include "thud/az/vpevaluator.h"
#include "thud/az/vpnet.h"

namespace {

using open_spiel::Action;
using open_spiel::thud_az::MCTSBot;
using open_spiel::thud_az::SearchNode;
using open_spiel::thud_az::torch_az::AlphaZeroConfig;
using open_spiel::thud_az::torch_az::DeviceManager;
using open_spiel::thud_az::torch_az::VPNetEvaluator;
using open_spiel::thud_az::torch_az::VPNetModel;
namespace az = open_spiel::thud_az::torch_az;

const SearchNode* Child(const SearchNode* node, Action action) {
  if (node == nullptr) return nullptr;
  for (const SearchNode& child : node->children) {
    if (child.action == action) return &child;
  }
  return nullptr;
}

int Visits(const SearchNode* node) { return node == nullptr ? 0 : node->explore_count; }

struct Record {
  int side, move, budget, visits, shared, own;  // shared, own: -1 when not applicable.
  bool sampled;
};

double Median(std::vector<double> v) {
  if (v.empty()) return std::nan("");
  std::sort(v.begin(), v.end());
  return v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
}

double Mean(const std::vector<double>& v) {
  if (v.empty()) return std::nan("");
  double s = 0;
  for (double x : v) s += x;
  return s / v.size();
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const size_t eq = a.find('=');
    if (eq == std::string::npos) open_spiel::SpielFatalError("Expected key=value: " + a);
    args[a.substr(0, eq)] = a.substr(eq + 1);
  }
  std::vector<std::string> used;
  auto get = [&](const std::string& key, const std::string& fallback) {
    used.push_back(key);
    return args.count(key) ? args[key] : fallback;
  };
  const std::string run = get("run", "");
  const int step = std::stoi(get("step", "-1"));
  const int games = std::stoi(get("games", "64"));
  const int threads = std::stoi(get("threads", "64"));
  const int batch = std::stoi(get("batch", "16"));
  const int inference_threads = std::stoi(get("inference_threads", "3"));
  const int seed = std::stoi(get("seed", "1"));
  const std::string precision_arg = get("precision", "");
  const std::string layout_arg = get("layout", "");
  const std::string uct_c_arg = get("uct_c", "");
  for (const auto& [k, v] : args) {
    if (std::find(used.begin(), used.end(), k) == used.end()) {
      open_spiel::SpielFatalError("Unknown argument " + k);
    }
  }
  if (run.empty()) {
    std::cerr << "Usage: az_tree_reuse run=RUN_DIR step=STEP [...]" << std::endl;
    return 1;
  }

  AlphaZeroConfig config;
  {
    open_spiel::file::File file(run + "/config.json", "r");
    config.FromJson(open_spiel::json::FromString(file.ReadContents()).value().GetObject());
  }
  if (!uct_c_arg.empty()) config.uct_c = std::stod(uct_c_arg);
  const std::string precision =
      precision_arg.empty() ? config.inference_precision : precision_arg;
  const std::string layout = layout_arg.empty() ? config.inference_layout : layout_arg;
  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame(config.game);
  const std::vector<double> listed = az::PerPlayerValues(config.player_simulations);
  int budget[2];
  for (int p = 0; p < 2; ++p) {
    budget[p] = p < listed.size() ? static_cast<int>(listed[p]) : config.max_simulations;
  }
  std::cerr << absl::StrFormat(
                   "az_tree_reuse: %s step %d, simulations %d,%d, uct_c %g, untried %s %g, "
                   "root noise alpha %s epsilon %s (policy_alpha %g, policy_epsilon %g), "
                   "memory %d MB, temperature %g for %g moves, %s %s, %d games",
                   run, step, budget[0], budget[1], config.uct_c, config.untried_move_value,
                   config.untried_move_reduction, config.player_policy_alpha,
                   config.player_policy_epsilon, config.policy_alpha, config.policy_epsilon,
                   config.max_memory_mb, config.temperature, config.temperature_drop,
                   precision, layout, games)
            << std::endl;

  DeviceManager devices;
  {
    VPNetModel model(*game, run, config.graph_def, "/cpu:0");
    model.LoadCheckpoint(step);
    model.SetInferencePrecision(precision);
    model.SetInferenceLayout(layout);
    devices.AddDevice(std::move(model));
  }
  auto eval = std::make_shared<VPNetEvaluator>(&devices, batch, inference_threads,
                                               /*cache_size=*/1 << 18, /*shards=*/1);

  std::mutex mu;
  std::vector<Record> records;
  std::atomic<int> next{0};
  std::vector<std::thread> workers;
  for (int t = 0; t < threads; ++t) {
    workers.emplace_back([&, t]() {
      std::mt19937 rng(seed * 1000003 + t);
      std::unique_ptr<MCTSBot> bots[2];
      for (int p = 0; p < 2; ++p) {
        bots[p] = az::InitAZBot(config, *game, eval, /*evaluation=*/false, p,
                                az::SearchSeed(&rng));
      }
      for (int g; (g = next++) < games;) {
        std::unique_ptr<open_spiel::State> state = game->NewInitialState();
        std::unique_ptr<SearchNode> last[2];  // Each side's previous root,
        Action played[2] = {open_spiel::kInvalidAction, open_spiel::kInvalidAction};
        int previous_side = -1;  // and the side that searched last.
        for (int move = 0; !state->IsTerminal(); ++move) {
          const int p = state->CurrentPlayer();
          std::unique_ptr<SearchNode> root = bots[p]->MCTSearch(*state);
          Record r{p, move, budget[p], root->explore_count, -1, -1, move < config.temperature_drop};
          if (previous_side == 1 - p) {  // One tree for both: the other side's last move.
            r.shared = Visits(Child(last[1 - p].get(), played[1 - p]));
          }
          if (last[p] != nullptr) {  // A tree a side: my last move, then the actual reply.
            r.own = Visits(Child(Child(last[p].get(), played[p]), state->History().back()));
          }
          // The move, as PlayGame chooses it.
          Action action;
          if (move >= config.temperature_drop) {
            action = root->BestChild().action;
          } else {
            open_spiel::ActionsAndProbs policy;
            for (const SearchNode& c : root->children) {
              policy.emplace_back(c.action, std::pow(c.explore_count, 1.0 / config.temperature));
            }
            open_spiel::NormalizePolicy(&policy);
            action = open_spiel::SampleAction(policy, rng).first;
          }
          {
            std::lock_guard<std::mutex> lock(mu);
            records.push_back(r);
            std::cout << absl::StrFormat(
                             "{\"game\": %d, \"move\": %d, \"side\": \"%s\", \"sampled\": %s, "
                             "\"budget\": %d, \"visits\": %d, \"shared\": %d, \"own\": %d}",
                             g, move, p == 0 ? "dwarfs" : "trolls", r.sampled ? "true" : "false",
                             r.budget, r.visits, r.shared, r.own)
                      << "\n";
          }
          last[p] = std::move(root);
          played[p] = action;
          previous_side = p;
          state->ApplyAction(action);
        }
      }
    });
  }
  for (std::thread& w : workers) w.join();

  for (int p = 0; p < 2; ++p) {
    std::vector<double> shared_all, shared_late, own_all, own_late, visits;
    for (const Record& r : records) {
      if (r.side != p) continue;
      visits.push_back(r.visits);
      if (r.shared >= 0) {
        shared_all.push_back(static_cast<double>(r.shared) / r.budget);
        if (!r.sampled) shared_late.push_back(static_cast<double>(r.shared) / r.budget);
      }
      if (r.own >= 0) {
        own_all.push_back(static_cast<double>(r.own) / r.budget);
        if (!r.sampled) own_late.push_back(static_cast<double>(r.own) / r.budget);
      }
    }
    std::cout << absl::StrFormat(
                     "{\"summary\": true, \"side\": \"%s\", \"budget\": %d, \"uct_c\": %g, "
                     "\"searches\": %d, \"mean_visits\": %.2f, "
                     "\"shared\": {\"mean\": %.4f, \"median\": %.4f, \"after_opening_mean\": "
                     "%.4f, \"after_opening_median\": %.4f, \"n\": %d}, "
                     "\"own\": {\"mean\": %.4f, \"median\": %.4f, \"after_opening_mean\": "
                     "%.4f, \"after_opening_median\": %.4f, \"n\": %d}}",
                     p == 0 ? "dwarfs" : "trolls", budget[p], config.uct_c,
                     static_cast<int>(visits.size()), Mean(visits), Mean(shared_all),
                     Median(shared_all), Mean(shared_late), Median(shared_late),
                     static_cast<int>(shared_all.size()), Mean(own_all), Median(own_all),
                     Mean(own_late), Median(own_late), static_cast<int>(own_all.size()))
              << std::endl;
  }
  std::cerr << absl::StrFormat("cache hit rate %.3f", eval->CacheInfo().HitRate()) << std::endl;
  return 0;
}

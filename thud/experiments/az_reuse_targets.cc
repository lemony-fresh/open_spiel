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

// Tree reuse's targets, with and without the reset (thud/PLAN.md, tree reuse, test 6; the user,
// 2026-11-16: full reuse or the reset, measured before reuse goes on — does reuse keep the root
// noise's effect, as PUCT's balance at the root suggests?). Self-play games of a run's network
// with tree reuse on (one tree for both sides, as the trainer's --tree_reuse: InitAZBot per side,
// the run's settings, each move chosen as PlayGame chooses it), so that the trees carry whatever
// compounding Thud produces. At sampled positions where reuse hands the search a tree, the
// position is searched eight ways, each with the same seed:
//   fresh    a fresh root, the side's budget (today's trainer);
//   reuse    the inherited tree, the budget on top (--tree_reuse);
//   reset    the inherited tree with its top level reset (ResetRootVisits), the budget on top;
//   control  a fresh root, the budget plus the inherited visits (what reuse can at most match);
// each with root noise and without — the noise the same draw by move in every noisy variant
// (MCTSBot::SetRootNoise), so the variants differ in the tree alone. The game goes on from the
// noisy reuse search. After the games each sampled position is searched by the references, the
// same network without root noise at each budget in `refs` (`ref_uct_c` their exploration
// weight, the run's by default).
//
// One JSON line per sampled position: where it is (game, move, side, the opening's sampled
// moves or not, the legal moves, the budget), what reuse hands it (`inherited`: the tree's
// visits, its most and second most visited moves' visits), the noise (its largest value and
// that move), then per variant (`fresh`, `reuse`, `reset`, `control`) and noise (`noisy`,
// `clean`): the root's visits, the visits it was given, the garbage collections, the most
// visited move (the move played after the opening), the untried-move value at the end, and the
// root's children — every visited one, and the ten highest by the plain prior and by the prior
// the search used — each with `p0` the plain prior (the evaluator's, after the run's policy
// temperature), `p` the prior the search used (with the noise), `in` the visits it held at the
// start, `n` its visits, `q` its mean value for the side to move (null unvisited), `u` its
// exploration term at the end (uct_c p sqrt(N) / (1 + n)) and `s` its PUCT score (q, or the
// untried value, plus u). Then per reference the visited moves' visits and the most visited.
// Last one summary line per side: the positions and the inherited visits' distribution as a
// share of the budget (mean, median, 90th and 99th percentiles, the most, the share at or above
// half the budget and above all of it, and the share where the inherited lead of the most
// visited move over the second exceeds the budget — where no noise can change the move played).
// thud/experiments/reuse_targets.py reads it: the targets against the references, the noise's
// effect per variant, the rule.
//
//   thud/build_programs.sh az_reuse_targets
//   OMP_NUM_THREADS=2 build-shared/az_reuse_targets run=RUN_DIR step=STEP [games=64 threads=32
//     batch=16 inference_threads=3 seed=1 positions=300 rate=0.08 epsilon=(the run's)
//     refs=4000,8000 ref_threads=8 ref_uct_c=(the run's) ref_memory_mb=2000
//     precision=(the run's) layout=(the run's) uct_c=(the run's)]
//
// `epsilon=D,T` the root noise per side in the games and the noisy variants (a side at 0 has
// none: its noisy and clean variants alike); `positions` per side, each searched position
// sampled at `rate` until a side has them. Self-play only (in games against the training
// opponent each side keeps its own tree: not measured).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/abseil-cpp/absl/strings/str_join.h"
#include "open_spiel/abseil-cpp/absl/time/clock.h"
#include "open_spiel/abseil-cpp/absl/time/time.h"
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
using open_spiel::ActionsAndProbs;
using open_spiel::State;
using open_spiel::thud_az::MCTSBot;
using open_spiel::thud_az::SearchNode;
using open_spiel::thud_az::torch_az::AlphaZeroConfig;
using open_spiel::thud_az::torch_az::DeviceManager;
using open_spiel::thud_az::torch_az::VPNetEvaluator;
using open_spiel::thud_az::torch_az::VPNetModel;
namespace az = open_spiel::thud_az::torch_az;
namespace mcts = open_spiel::thud_az;

constexpr const char* kVariants[4] = {"fresh", "reuse", "reset", "control"};

std::string Num(double x) {
  if (std::isnan(x)) return "null";
  return absl::StrFormat("%.6g", x);
}

// A root's record: its children as the summary above lists them.
std::string RootRecord(const SearchNode& root, const MCTSBot& bot, double uct_c,
                       const std::map<Action, double>& plain,
                       const std::map<Action, int>& inherited) {
  std::set<Action> listed;
  for (const SearchNode& c : root.children) {
    if (c.explore_count > 0) listed.insert(c.action);
  }
  for (int by = 0; by < 2; ++by) {  // The ten highest by the plain prior, by the search's.
    std::vector<std::pair<double, Action>> order;
    for (const SearchNode& c : root.children) {
      auto it = plain.find(c.action);
      order.push_back({by == 0 ? (it == plain.end() ? 0.0 : it->second) : c.prior, c.action});
    }
    std::sort(order.rbegin(), order.rend());
    for (size_t i = 0; i < order.size() && i < 10; ++i) listed.insert(order[i].second);
  }
  const double untried = bot.UntriedValue(root);
  std::vector<std::string> children;
  for (const SearchNode& c : root.children) {
    if (!listed.count(c.action)) continue;
    auto p0 = plain.find(c.action);
    auto in = inherited.find(c.action);
    const double q = c.explore_count > 0 ? c.total_reward / c.explore_count : std::nan("");
    const double u = uct_c * c.prior * std::sqrt(root.explore_count) / (c.explore_count + 1);
    children.push_back(absl::StrFormat(
        "{\"a\": %d, \"p0\": %s, \"p\": %s, \"in\": %d, \"n\": %d, \"q\": %s, \"u\": %s, "
        "\"s\": %s}",
        c.action, Num(p0 == plain.end() ? std::nan("") : p0->second), Num(c.prior),
        in == inherited.end() ? 0 : in->second, c.explore_count, Num(q), Num(u),
        Num((c.explore_count > 0 ? q : untried) + u)));
  }
  return absl::StrFormat(
      "{\"visits\": %d, \"given\": %d, \"collections\": %d, \"top\": %d, \"untried\": %s, "
      "\"children\": [%s]}",
      root.explore_count, bot.last_search_reused_visits(), bot.last_search_collections(),
      root.children.empty() ? -1 : root.BestChild().action, Num(untried),
      absl::StrJoin(children, ", "));
}

std::map<Action, int> ChildVisits(const SearchNode* node) {
  std::map<Action, int> visits;
  if (node == nullptr) return visits;
  for (const SearchNode& c : node->children) {
    if (c.explore_count > 0) visits[c.action] = c.explore_count;
  }
  return visits;
}

struct Position {
  int game, move, side, legal, budget, inherited, inherited_top, inherited_second;
  bool opening;
  std::vector<Action> history;
  std::string head;     // The line's first fields.
  std::string variants;  // The eight searches.
  std::string refs;      // The references, filled in after the games.
};

double Quantile(std::vector<double> v, double q) {
  if (v.empty()) return std::nan("");
  std::sort(v.begin(), v.end());
  return v[std::min<size_t>(v.size() - 1, static_cast<size_t>(q * v.size()))];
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
  const int threads = std::stoi(get("threads", "32"));
  const int batch = std::stoi(get("batch", "16"));
  const int inference_threads = std::stoi(get("inference_threads", "3"));
  const int seed = std::stoi(get("seed", "1"));
  const int positions = std::stoi(get("positions", "300"));
  const double rate = std::stod(get("rate", "0.08"));
  const std::string epsilon_arg = get("epsilon", "");
  const std::string refs_arg = get("refs", "4000,8000");
  const int ref_threads = std::stoi(get("ref_threads", "8"));
  const std::string ref_uct_c_arg = get("ref_uct_c", "");
  const int ref_memory_mb = std::stoi(get("ref_memory_mb", "2000"));
  const std::string precision_arg = get("precision", "");
  const std::string layout_arg = get("layout", "");
  const std::string uct_c_arg = get("uct_c", "");
  for (const auto& [k, v] : args) {
    if (std::find(used.begin(), used.end(), k) == used.end()) {
      open_spiel::SpielFatalError("Unknown argument " + k);
    }
  }
  if (run.empty()) {
    std::cerr << "Usage: az_reuse_targets run=RUN_DIR step=STEP [...]" << std::endl;
    return 1;
  }

  AlphaZeroConfig config;
  {
    open_spiel::file::File file(run + "/config.json", "r");
    config.FromJson(open_spiel::json::FromString(file.ReadContents()).value().GetObject());
  }
  if (!uct_c_arg.empty()) config.uct_c = std::stod(uct_c_arg);
  if (!epsilon_arg.empty()) config.player_policy_epsilon = epsilon_arg;
  if (config.gumbel_search) open_spiel::SpielFatalError("az_reuse_targets: not with the Gumbel search");
  const double ref_uct_c = ref_uct_c_arg.empty() ? config.uct_c : std::stod(ref_uct_c_arg);
  std::vector<int> refs;
  for (double r : az::PerPlayerValues(refs_arg)) refs.push_back(static_cast<int>(r));
  SPIEL_CHECK_FALSE(refs.empty());
  const std::string precision =
      precision_arg.empty() ? config.inference_precision : precision_arg;
  const std::string layout = layout_arg.empty() ? config.inference_layout : layout_arg;
  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame(config.game);
  const std::vector<double> listed = az::PerPlayerValues(config.player_simulations);
  const std::vector<double> epsilons = az::PerPlayerValues(config.player_policy_epsilon);
  const std::vector<double> alphas = az::PerPlayerValues(config.player_policy_alpha);
  const std::vector<double> temperatures = az::PerPlayerValues(config.player_policy_temperature);
  int budget[2];
  double epsilon[2], alpha[2];
  for (int p = 0; p < 2; ++p) {
    budget[p] = p < listed.size() ? static_cast<int>(listed[p]) : config.max_simulations;
    epsilon[p] = p < epsilons.size() ? epsilons[p] : config.policy_epsilon;
    alpha[p] = p < alphas.size() ? alphas[p] : config.policy_alpha;
  }
  std::cerr << absl::StrFormat(
                   "az_reuse_targets: %s step %d, simulations %d,%d, uct_c %g, untried %s %g, "
                   "root noise epsilon %g,%g alpha %g,%g, memory %d MB, temperature %g for %g "
                   "moves, %s %s, %d games, %d positions a side at rate %g, references %s at "
                   "uct_c %g (%d MB)",
                   run, step, budget[0], budget[1], config.uct_c, config.untried_move_value,
                   config.untried_move_reduction, epsilon[0], epsilon[1], alpha[0], alpha[1],
                   config.max_memory_mb, config.temperature, config.temperature_drop, precision,
                   layout, games, positions, rate, refs_arg, ref_uct_c, ref_memory_mb)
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
  // A bot of the run's settings for player p, with `sims` simulations, root noise or none.
  auto make_bot = [&](int p, int sims, bool noisy, int bot_seed) {
    AlphaZeroConfig c = config;
    c.player_simulations = absl::StrCat(sims, ",", sims);
    if (!noisy) c.player_policy_epsilon = "0,0";
    return az::InitAZBot(c, *game, eval, /*evaluation=*/false, p, bot_seed);
  };
  auto make_reference = [&](int p, int sims) {
    AlphaZeroConfig c = config;
    c.player_simulations = absl::StrCat(sims, ",", sims);
    c.uct_c = ref_uct_c;
    c.max_memory_mb = ref_memory_mb;
    return az::InitAZBot(c, *game, eval, /*evaluation=*/true, p, seed);
  };

  std::mutex mu;
  std::vector<Position> sampled;
  int taken[2] = {0, 0};
  std::vector<double> share[2], lead_over[2];  // Every reused search's, sampled or not.
  std::atomic<int> next{0};
  const absl::Time start = absl::Now();
  std::vector<std::thread> workers;
  for (int t = 0; t < threads; ++t) {
    workers.emplace_back([&, t]() {
      std::mt19937 rng(seed * 1000003 + t);
      std::unique_ptr<MCTSBot> bots[2];
      for (int p = 0; p < 2; ++p) bots[p] = make_bot(p, budget[p], true, az::SearchSeed(&rng));
      for (int g; (g = next++) < games;) {
        std::unique_ptr<State> state = game->NewInitialState();
        std::unique_ptr<SearchNode> carried;
        for (int move = 0; !state->IsTerminal(); ++move) {
          const int p = state->CurrentPlayer();
          if (carried != nullptr && !mcts::ReusableFor(*carried, *state)) carried.reset();
          const int inherited = carried == nullptr ? 0 : carried->explore_count;
          int top = 0, second = 0;
          if (carried != nullptr) {
            for (const SearchNode& c : carried->children) {
              if (c.explore_count > top) {
                second = top;
                top = c.explore_count;
              } else if (c.explore_count > second) {
                second = c.explore_count;
              }
            }
          }
          bool take = false;
          if (inherited > 0) {
            std::lock_guard<std::mutex> lock(mu);
            share[p].push_back(static_cast<double>(inherited) / budget[p]);
            lead_over[p].push_back(top - second > budget[p] ? 1 : 0);
            if (taken[p] < positions && std::uniform_real_distribution<double>(0, 1)(rng) < rate) {
              take = true;
              ++taken[p];
            }
          }
          std::unique_ptr<SearchNode> root;
          if (!take) {
            root = bots[p]->MCTSearch(*state, std::move(carried));
          } else {
            Position pos{g, move, p, static_cast<int>(state->LegalActions().size()), budget[p],
                         inherited, top, second, move < config.temperature_drop,
                         state->History()};
            // The noise, one draw by move for every noisy variant.
            std::vector<std::pair<Action, double>> noise;
            Action noise_top = open_spiel::kInvalidAction;
            double noise_max = 0;
            const std::vector<Action> legal = state->LegalActions();
            if (epsilon[p] > 0 && alpha[p] > 0) {
              std::vector<double> draw = mcts::dirichlet_noise(legal.size(), alpha[p], &rng);
              for (size_t i = 0; i < legal.size(); ++i) {
                noise.push_back({legal[i], draw[i]});
                if (draw[i] > noise_max) {
                  noise_max = draw[i];
                  noise_top = legal[i];
                }
              }
            }
            ActionsAndProbs prior = eval->Prior(*state);
            if (p < temperatures.size() && temperatures[p] != 1) {
              mcts::ApplyPolicyTemperature(temperatures[p], &prior);
            }
            std::map<Action, double> plain(prior.begin(), prior.end());
            const int search_seed = az::SearchSeed(&rng);
            std::vector<std::string> parts[2];
            for (int n = 0; n < 2; ++n) {
              for (int v = 0; v < 4; ++v) {
                auto bot = make_bot(p, v == 3 ? budget[p] + inherited : budget[p], n == 0,
                                    search_seed);
                if (n == 0 && !noise.empty()) bot->SetRootNoise(noise);
                std::unique_ptr<SearchNode> tree;
                std::map<Action, int> given;
                if (v == 0 || v == 3) {
                  tree = bot->MCTSearch(*state);
                } else {
                  auto copy = std::make_unique<SearchNode>(*carried);
                  if (v == 2) mcts::ResetRootVisits(copy.get());
                  given = ChildVisits(copy.get());
                  tree = bot->MCTSearch(*state, std::move(copy));
                }
                parts[n].push_back(absl::StrFormat(
                    "\"%s\": %s", kVariants[v], RootRecord(*tree, *bot, config.uct_c, plain, given)));
                if (n == 0 && v == 1) root = std::move(tree);  // The game goes on from it.
              }
            }
            pos.head = absl::StrFormat(
                "\"game\": %d, \"move\": %d, \"side\": \"%s\", \"opening\": %s, \"legal\": %d, "
                "\"budget\": %d, \"inherited\": {\"visits\": %d, \"top\": %d, \"second\": %d}, "
                "\"noise\": {\"epsilon\": %g, \"alpha\": %g, \"top\": %d, \"max\": %s}",
                g, move, p == 0 ? "dwarfs" : "trolls", pos.opening ? "true" : "false", pos.legal,
                budget[p], inherited, top, second, noise.empty() ? 0.0 : epsilon[p],
                noise.empty() ? 0.0 : alpha[p], noise_top, Num(noise_max));
            pos.variants = absl::StrFormat("\"noisy\": {%s}, \"clean\": {%s}",
                                           absl::StrJoin(parts[0], ", "),
                                           absl::StrJoin(parts[1], ", "));
            std::lock_guard<std::mutex> lock(mu);
            sampled.push_back(std::move(pos));
            if (sampled.size() % 50 == 0) {
              std::cerr << absl::StrFormat("%d positions sampled (%.0f s)", sampled.size(),
                                           absl::ToDoubleSeconds(absl::Now() - start))
                        << std::endl;
            }
          }
          // The move, as PlayGame chooses it.
          Action action;
          if (move >= config.temperature_drop) {
            action = root->BestChild().action;
          } else {
            ActionsAndProbs policy;
            for (const SearchNode& c : root->children) {
              policy.emplace_back(c.action, std::pow(c.explore_count, 1.0 / config.temperature));
            }
            open_spiel::NormalizePolicy(&policy);
            action = open_spiel::SampleAction(policy, rng).first;
          }
          carried = mcts::DetachChild(root.get(), action);
          state->ApplyAction(action);
        }
      }
    });
  }
  for (std::thread& w : workers) w.join();
  std::cerr << absl::StrFormat("games done: %d positions sampled (%.0f s)", sampled.size(),
                               absl::ToDoubleSeconds(absl::Now() - start))
            << std::endl;

  // The references.
  std::atomic<size_t> next_position{0};
  workers.clear();
  for (int t = 0; t < ref_threads; ++t) {
    workers.emplace_back([&]() {
      for (size_t i; (i = next_position++) < sampled.size();) {
        Position& pos = sampled[i];
        std::unique_ptr<State> state = game->NewInitialState();
        for (Action a : pos.history) state->ApplyAction(a);
        std::vector<std::string> parts;
        for (int r : refs) {
          auto bot = make_reference(pos.side, r);
          std::unique_ptr<SearchNode> tree = bot->MCTSearch(*state);
          std::vector<std::string> visits;
          for (const SearchNode& c : tree->children) {
            if (c.explore_count > 0) visits.push_back(absl::StrFormat("[%d, %d]", c.action, c.explore_count));
          }
          parts.push_back(absl::StrFormat("\"%d\": {\"top\": %d, \"visits\": [%s]}", r,
                                          tree->BestChild().action, absl::StrJoin(visits, ", ")));
        }
        pos.refs = absl::StrJoin(parts, ", ");
        std::lock_guard<std::mutex> lock(mu);
        std::cout << "{" << pos.head << ", " << pos.variants << ", \"refs\": {" << pos.refs
                  << "}}" << std::endl;
      }
    });
  }
  for (std::thread& w : workers) w.join();

  for (int p = 0; p < 2; ++p) {
    const std::vector<double>& x = share[p];
    double mean = 0, half = 0, over = 0, lead = 0;
    for (double s : x) {
      mean += s;
      half += s >= 0.5;
      over += s > 1;
    }
    for (double l : lead_over[p]) lead += l;
    const double n = std::max<size_t>(1, x.size());
    std::cout << absl::StrFormat(
                     "{\"summary\": true, \"side\": \"%s\", \"budget\": %d, \"positions\": %d, "
                     "\"reused_searches\": %d, \"inherited_share\": {\"mean\": %s, \"median\": %s, "
                     "\"p90\": %s, \"p99\": %s, \"max\": %s, \"half_or_more\": %s, "
                     "\"over_budget\": %s, \"lead_over_budget\": %s}, \"seconds\": %.0f}",
                     p == 0 ? "dwarfs" : "trolls", budget[p], taken[p],
                     static_cast<int>(x.size()), Num(mean / n), Num(Quantile(x, 0.5)),
                     Num(Quantile(x, 0.9)), Num(Quantile(x, 0.99)),
                     Num(x.empty() ? std::nan("") : *std::max_element(x.begin(), x.end())),
                     Num(half / n), Num(over / n), Num(lead / n),
                     absl::ToDoubleSeconds(absl::Now() - start))
              << std::endl;
  }
  std::cerr << absl::StrFormat("cache hit rate %.3f", eval->CacheInfo().HitRate()) << std::endl;
  return 0;
}

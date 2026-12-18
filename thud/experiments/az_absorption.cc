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

// What a network has not yet absorbed from its own training targets (thud/PLAN.md
// #plan-capacity-probe, part 1; the user, 2026-12-18): is the network or the data the limit?
//
// The policy chases its own search. For a network's prior q at a position, t the target the
// trainer records there — its search's visits (the run's budget, root noise, prior temperatures
// and untried-move rule per side, from RUN_DIR/config.json) mixed with the teacher at the side's
// weight, its ties shared as the run shares them — and t̄ its expectation over the searches'
// randomness, the trainer's expected policy loss is CE(t̄, q) = H(t̄) + KL(t̄ || q): H(t̄), the
// floor, no network can remove; KL(t̄ || q), the gap, is all these targets still have to teach.
// From K searches a position (each its own seed): CE(t̄_K, q) is unbiased (linear in t), H(t̄_K)
// low by about c/K, so the floor F = 2 H(t̄_K) - H(t̄_{K/2}) (the two halves' mean entropy;
// Richardson's extrapolation) and the gap G = CE(t̄_K, q) - F. Beside each network, the uniform
// policy's gap against the same targets (the positive control). The value: v the network's for
// the player to move, Q̄ the searches' mean root value (their children's values weighted by
// visits, for the player to move), (v - Q̄)^2 against the searches' own spread, var(Q) / K.
//
// Positions: the run's self-play games in its actors' logs (games against an opponent left out),
// those logged after `after` ("YYYY-MM-DD HH:MM:SS", the logs' clock) or else the last `last` of
// each actor; an even sample of `max` positions a side. Networks: `nets=DIR:STEP,...` (each
// DIR with its vpnet.pb; by default the run's own at `step`), each searching with its own prior
// and value, at the run's budget per side or, with `sims=D,T`, at those.
//
// `targets_out=FILE` writes, per position, its game's moves to it (action ids), its side and
// the first network's t̄_K and Q̄ (one JSON line each). `reference=FILE` reads such a file
// instead of searching: each network's prior and value measured against its t̄ and Q̄ (CE,
// KL and the top move's agreement; CE is unbiased, so differences between networks are too) —
// part 2's yardstick, no searches.
//
//   thud/build_programs.sh az_absorption
//   OMP_NUM_THREADS=4 build-shared/az_absorption run=RUN_DIR [step=STEP | nets=DIR:STEP,...]
//     [after="2026-12-17 20:03:00" last=2 max=300 k=8 sims=D,T threads=40 batch=16
//      inference_threads=2 seed=1 precision=(the run's) layout=(the run's)
//      targets_out=FILE | reference=FILE]
//
// Prints one JSON line per network and position, then per network and side a summary line
// ("summary": true) with means and 95% intervals; `self_test=1` runs the self test alone. The
// self test runs first every time and stops the program if the estimates are wrong: synthetic
// targets drawn as visit counts around a known t̄ — the gap found within 0.003 nats of the truth
// for q = t̄ (truth 0) and for q a mixture with the uniform policy, while the uncorrected
// KL(t̄_K || q) is at least 0.01 too high (so the correction matters).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/match.h"
#include "open_spiel/abseil-cpp/absl/strings/numbers.h"
#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/abseil-cpp/absl/strings/str_join.h"
#include "open_spiel/abseil-cpp/absl/strings/str_split.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/utils/file.h"
#include "open_spiel/utils/json.h"
#include "thud/az/alpha_zero.h"
#include "thud/az/alphabeta_player.h"
#include "thud/az/device_manager.h"
#include "thud/az/mcts.h"
#include "thud/az/vpevaluator.h"
#include "thud/az/vpnet.h"

namespace {

using open_spiel::Action;
using open_spiel::State;
using open_spiel::thud_az::AlphaBetaPlayer;
using open_spiel::thud_az::MCTSBot;
using open_spiel::thud_az::SearchNode;
using open_spiel::thud_az::torch_az::AlphaZeroConfig;
using open_spiel::thud_az::torch_az::DeviceManager;
using open_spiel::thud_az::torch_az::VPNetEvaluator;
using open_spiel::thud_az::torch_az::VPNetModel;
namespace az = open_spiel::thud_az::torch_az;
using Policy = std::map<Action, double>;

// KataGo's forced playouts, as the trainer's (alpha_zero.cc's kForcedPlayoutsK).
constexpr double kForcedPlayoutsK = 2;

double Entropy(const Policy& p) {
  double h = 0;
  for (const auto& [a, x] : p) {
    if (x > 0) h -= x * std::log(x);
  }
  return h;
}

// CE(p, q) = -sum p log q; q must cover p's support (the prior covers every legal move).
double CrossEntropy(const Policy& p, const Policy& q) {
  double ce = 0;
  for (const auto& [a, x] : p) {
    if (x <= 0) continue;
    auto it = q.find(a);
    SPIEL_CHECK_TRUE(it != q.end() && it->second > 0);
    ce -= x * std::log(it->second);
  }
  return ce;
}

Policy Mean(const std::vector<Policy>& ps, size_t begin, size_t end) {
  Policy m;
  for (size_t k = begin; k < end; ++k) {
    for (const auto& [a, x] : ps[k]) m[a] += x / (end - begin);
  }
  return m;
}

Action Top(const Policy& p) {
  Action best = p.begin()->first;
  for (const auto& [a, x] : p) {
    if (x > p.at(best)) best = a;
  }
  return best;
}

// The estimates from K targets (K even) against a prior q.
struct Gap {
  double ce = 0;      // CE(t̄_K, q): the expected policy loss (unbiased).
  double floor = 0;   // F = 2 H(t̄_K) - H(t̄_{K/2}).
  double gap = 0;     // G = CE - F.
  double plain = 0;   // KL(t̄_K || q), uncorrected.
};

Gap Estimate(const std::vector<Policy>& targets, const Policy& q) {
  const size_t k = targets.size();
  SPIEL_CHECK_TRUE(k >= 2 && k % 2 == 0);
  const Policy all = Mean(targets, 0, k);
  const double h = Entropy(all);
  const double h_half = (Entropy(Mean(targets, 0, k / 2)) + Entropy(Mean(targets, k / 2, k))) / 2;
  Gap g;
  g.ce = CrossEntropy(all, q);
  g.floor = 2 * h - h_half;
  g.gap = g.ce - g.floor;
  g.plain = g.ce - h;
  return g;
}

struct Stats {
  double mean, low, high;
};

Stats MeanInterval(const std::vector<double>& v) {
  const int n = v.size();
  double m = 0;
  for (double x : v) m += x;
  m /= std::max(n, 1);
  double var = 0;
  for (double x : v) var += (x - m) * (x - m);
  const double half = n > 1 ? 1.96 * std::sqrt(var / (n - 1) / n) : 0;
  return {m, m - half, m + half};
}

std::string Json(const Stats& s) {
  return absl::StrFormat("[%.6g, %.6g, %.6g]", s.mean, s.low, s.high);
}

std::string PolicyJson(const Policy& p) {
  std::vector<std::string> parts;
  for (const auto& [a, x] : p) {
    if (x > 0) parts.push_back(absl::StrFormat("[%d, %.8g]", a, x));
  }
  return "[" + absl::StrJoin(parts, ", ") + "]";
}

// Synthetic positions: a t̄ over 30 moves, targets drawn as 100 visits from it, K = 8. The
// gap must be found within 0.003 nats of the truth, averaged over 4,000 positions, for q = t̄
// (truth 0) and for q = 0.7 t̄ + 0.3 uniform; the uncorrected KL at least 0.01 too high.
void SelfTest() {
  std::mt19937 rng(7);
  const int moves = 30, visits = 100, k = 8, positions = 4000;
  double gap_same = 0, plain_same = 0, gap_mixed = 0, truth_mixed = 0;
  for (int n = 0; n < positions; ++n) {
    std::gamma_distribution<double> gamma(0.7, 1.0);
    std::vector<double> w(moves);
    double total = 0;
    for (double& x : w) total += (x = gamma(rng) + 1e-3);
    Policy truth, mixed;
    for (int a = 0; a < moves; ++a) {
      truth[a] = w[a] / total;
      mixed[a] = 0.7 * truth[a] + 0.3 / moves;
    }
    std::discrete_distribution<int> draw(w.begin(), w.end());
    std::vector<Policy> targets(k);
    for (Policy& t : targets) {
      for (int v = 0; v < visits; ++v) t[draw(rng)] += 1.0 / visits;
    }
    const Gap same = Estimate(targets, truth), other = Estimate(targets, mixed);
    gap_same += same.gap / positions;
    plain_same += same.plain / positions;
    gap_mixed += other.gap / positions;
    truth_mixed += (CrossEntropy(truth, mixed) - Entropy(truth)) / positions;
  }
  std::cerr << absl::StrFormat(
      "self test: q = t̄: the gap %.5f (truth 0), uncorrected %.5f; q mixed with uniform: the "
      "gap %.5f (truth %.5f)\n",
      gap_same, plain_same, gap_mixed, truth_mixed);
  if (std::abs(gap_same) > 0.003 || std::abs(gap_mixed - truth_mixed) > 0.003 ||
      plain_same < 0.01) {
    open_spiel::SpielFatalError("az_absorption's self test failed");
  }
}

Action Find(const State& state, const std::string& move) {
  for (Action a : state.LegalActions()) {
    if (state.ActionToString(a) == move) return a;
  }
  open_spiel::SpielFatalError("No legal action " + move);
}

struct Position {
  int index = 0;              // Its number: in reference=FILE, the searching run's.
  std::vector<Action> moves;  // From the initial state.
  std::unique_ptr<State> state;
  Policy reference;           // reference=FILE: t̄ there.
  double reference_value = 0;  // Q̄ there.
};

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const size_t eq = arg.find('=');
    if (eq == std::string::npos) open_spiel::SpielFatalError("Expected key=value: " + arg);
    args[arg.substr(0, eq)] = arg.substr(eq + 1);
  }
  std::vector<std::string> used;
  auto get = [&](const std::string& key, const std::string& fallback) {
    used.push_back(key);
    return args.count(key) ? args[key] : fallback;
  };
  const bool self_test_only = get("self_test", "0") == "1";
  const std::string run = get("run", "");
  const std::string step_arg = get("step", "");
  const std::string nets_arg = get("nets", "");
  const std::string after = get("after", "");
  const int last = std::stoi(get("last", "2")), max_positions = std::stoi(get("max", "300"));
  const int k = std::stoi(get("k", "8"));
  const std::string sims_arg = get("sims", "");
  const int threads = std::stoi(get("threads", "40")), batch = std::stoi(get("batch", "16"));
  const int inference_threads = std::stoi(get("inference_threads", "2"));
  const int seed = std::stoi(get("seed", "1"));
  const std::string precision_arg = get("precision", "");
  const std::string layout_arg = get("layout", "");
  const std::string targets_out = get("targets_out", "");
  const std::string reference_file = get("reference", "");
  for (const auto& [key, value] : args) {
    if (std::find(used.begin(), used.end(), key) == used.end()) {
      open_spiel::SpielFatalError("Unknown argument " + key);
    }
  }
  SelfTest();
  if (self_test_only) return 0;
  if (run.empty() || (step_arg.empty() == nets_arg.empty())) {
    std::cerr << "Usage: az_absorption run=RUN_DIR (step=STEP | nets=DIR:STEP,...) [...]"
              << std::endl;
    return 1;
  }
  if (k < 2 || k % 2 != 0) open_spiel::SpielFatalError("k must be even and at least 2");
  if (!targets_out.empty() && !reference_file.empty()) {
    open_spiel::SpielFatalError("targets_out and reference exclude each other");
  }

  AlphaZeroConfig config;
  {
    open_spiel::file::File file(run + "/config.json", "r");
    config.FromJson(open_spiel::json::FromString(file.ReadContents()).value().GetObject());
  }
  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame(config.game);
  const std::vector<double> weights = az::KickstartWeights(config);
  AlphaBetaPlayer teacher(*game, az::KickstartDepths(config));
  az::ConfigureTeacher(config, &teacher);
  const bool ties_by_search = config.kickstart_ties == "search";
  const std::string precision = precision_arg.empty() ? config.inference_precision : precision_arg;
  const std::string layout = layout_arg.empty() ? config.inference_layout : layout_arg;
  const std::vector<double> simulations =
      az::PerPlayerValues(sims_arg.empty() ? config.player_simulations : sims_arg);
  const std::vector<double> alphas = az::PerPlayerValues(config.player_policy_alpha);
  const std::vector<double> epsilons = az::PerPlayerValues(config.player_policy_epsilon);
  const std::vector<double> temperatures = az::PerPlayerValues(config.player_policy_temperature);

  // The networks.
  std::vector<std::pair<std::string, int>> nets;
  if (!step_arg.empty()) {
    nets.emplace_back(run, std::stoi(step_arg));
  } else {
    for (absl::string_view spec : absl::StrSplit(nets_arg, ',', absl::SkipEmpty())) {
      const size_t colon = spec.rfind(':');
      int s;
      if (colon == absl::string_view::npos || !absl::SimpleAtoi(spec.substr(colon + 1), &s)) {
        open_spiel::SpielFatalError("nets=DIR:STEP,...");
      }
      nets.emplace_back(std::string(spec.substr(0, colon)), s);
    }
  }

  // The positions: from reference=FILE, or the run's games (after `after`, else each actor's
  // last `last`), an even sample of `max` a side.
  std::vector<Position> positions;
  if (!reference_file.empty()) {
    std::ifstream in(reference_file);
    if (!in) open_spiel::SpielFatalError("reference: cannot read " + reference_file);
    for (std::string line; std::getline(in, line);) {
      if (line.empty()) continue;
      const auto o = open_spiel::json::FromString(line).value().GetObject();
      // A number written with %g reads back as an integer when it is whole (a target of 1 on
      // a single move; found 2026-12-18), so the probabilities and values accept both.
      const auto number = [](const open_spiel::json::Value& v) {
        SPIEL_CHECK_TRUE(v.IsNumber());
        return v.IsInt() ? static_cast<double>(v.GetInt()) : v.GetDouble();
      };
      Position p;
      p.index = o.at("i").GetInt();
      p.state = game->NewInitialState();
      for (const auto& m : o.at("moves").GetArray()) {
        p.moves.push_back(m.GetInt());
        p.state->ApplyAction(m.GetInt());
      }
      for (const auto& pair : o.at("target").GetArray()) {
        const auto& ap = pair.GetArray();
        p.reference[ap[0].GetInt()] = number(ap[1]);
      }
      p.reference_value = number(o.at("q_value"));
      SPIEL_CHECK_EQ(p.state->CurrentPlayer(), o.at("side").GetInt());
      positions.push_back(std::move(p));
    }
  } else {
    std::vector<Position> by_side[2];
    std::vector<std::string> paths;
    for (const auto& entry : std::filesystem::directory_iterator(run)) {
      const std::string name = entry.path().filename().string();
      if (absl::StartsWith(name, "log-actor-")) paths.push_back(entry.path().string());
    }
    std::sort(paths.begin(), paths.end());
    int games = 0;
    for (const std::string& path : paths) {
      std::vector<std::string> lines;
      std::ifstream in(path);
      for (std::string line; std::getline(in, line);) {
        if (!absl::StrContains(line, "Actions: ") || absl::StrContains(line, "Opponent:")) {
          continue;
        }
        // "[YYYY-MM-DD HH:MM:SS.mmm] Game N: ...": the clock compares as text.
        if (!after.empty() && (line.size() < 20 || line.substr(1, 19) <= after)) continue;
        lines.push_back(line);
      }
      const int first = after.empty() ? std::max<int>(0, lines.size() - last) : 0;
      for (int i = first; i < lines.size(); ++i) {
        ++games;
        std::unique_ptr<State> state = game->NewInitialState();
        std::vector<Action> moves;
        const std::string actions = lines[i].substr(lines[i].find("Actions: ") + 9);
        for (absl::string_view move : absl::StrSplit(actions, ' ', absl::SkipEmpty())) {
          if (state->IsTerminal()) break;
          Position p;
          p.moves = moves;
          p.state = state->Clone();
          by_side[state->CurrentPlayer()].push_back(std::move(p));
          const Action a = Find(*state, std::string(move));
          moves.push_back(a);
          state->ApplyAction(a);
        }
      }
    }
    for (auto& all : by_side) {
      for (size_t i = 0; i < all.size(); ++i) {
        if (all.size() > max_positions &&
            i * max_positions / all.size() == (i + 1) * max_positions / all.size()) {
          continue;  // An even sample.
        }
        all[i].index = positions.size();
        positions.push_back(std::move(all[i]));
      }
    }
    std::cerr << absl::StrFormat("%d games%s, %d positions\n", games,
                                 after.empty() ? "" : " after " + after, positions.size());
  }
  if (positions.empty()) open_spiel::SpielFatalError("No positions");
  std::cerr << absl::StrFormat(
      "az_absorption: %s, %d network(s), %s; K = %d, simulations %s, the teacher's weights %g, "
      "%g, ties %s; precision %s, layout %s, uct_c %g\n",
      run, nets.size(), reference_file.empty() ? "searching" : "against " + reference_file, k,
      sims_arg.empty() ? config.player_simulations : sims_arg, weights[0], weights[1],
      config.kickstart_ties, precision, layout, config.uct_c);

  // The teacher's raw policy, once a position (it does not depend on the network).
  std::vector<open_spiel::ActionsAndProbs> raw_teacher(positions.size());
  if (reference_file.empty() && (weights[0] > 0 || weights[1] > 0)) {
    std::atomic<int> next{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
      workers.emplace_back([&]() {
        for (int i = next++; i < positions.size(); i = next++) {
          const int p = positions[i].state->CurrentPlayer();
          if (weights[p] > 0) {
            raw_teacher[i] = az::TeacherPolicy(*positions[i].state, teacher,
                                               config.kickstart_temperature);
          }
        }
      });
    }
    for (auto& w : workers) w.join();
  }

  std::ofstream targets_file;
  if (!targets_out.empty()) {
    targets_file.open(targets_out);
    if (!targets_file) open_spiel::SpielFatalError("targets_out: cannot write " + targets_out);
  }

  for (size_t n = 0; n < nets.size(); ++n) {
    const auto& [dir, step] = nets[n];
    const std::string name = absl::StrCat(dir, ":", step);
    DeviceManager devices;
    {
      VPNetModel model(*game, dir, "vpnet.pb", "/cpu:0");
      model.LoadCheckpoint(step);
      model.SetInferencePrecision(precision);
      model.SetInferenceLayout(layout);
      devices.AddDevice(std::move(model));
    }
    auto eval = std::make_shared<VPNetEvaluator>(&devices, batch, inference_threads,
                                                 /*cache_size=*/1 << 18, /*shards=*/1);
    eval->SetCounterReading(config.counter_reading());  // As the trainer reads it.
    auto make_bot = [&](int player, int bot_seed) {
      const int budget = player < simulations.size() ? static_cast<int>(simulations[player])
                                                     : config.max_simulations;
      const bool listed = player < epsilons.size();
      const double epsilon = listed ? epsilons[player] : config.policy_epsilon;
      const double alpha = listed && epsilon == 0 ? 0
                           : player < alphas.size() ? alphas[player]
                                                    : config.policy_alpha;
      auto bot = std::make_unique<MCTSBot>(
          *game, eval, config.uct_c, budget, /*max_memory_mb=*/200, /*solve=*/false, bot_seed,
          /*verbose=*/false, open_spiel::thud_az::ChildSelectionPolicy::PUCT, alpha, epsilon,
          /*dont_return_chance_node=*/true, /*max_wall_clock_time=*/-1,
          open_spiel::thud_az::UntriedMoveValueFromString(config.untried_move_value),
          config.untried_move_reduction, config.policy_target_pruning ? kForcedPlayoutsK : 0);
      bot->SetPolicyTemperatures(temperatures);
      return bot;
    };

    // Per position: its side, then (searching) G, F, CE, the uncorrected KL, the uniform
    // policy's G, the top move's agreement, (v - Q̄)^2, var(Q)/K; (reference) CE, KL against
    // the reference, the top move's agreement, (v - Q̄_ref)^2.
    std::vector<int> side(positions.size());
    std::vector<std::vector<double>> values(positions.size());
    std::mutex mu;
    std::atomic<int> next{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
      workers.emplace_back([&, t]() {
        std::unique_ptr<MCTSBot> bots[2];
        if (reference_file.empty()) {
          for (int p = 0; p < 2; ++p) bots[p] = make_bot(p, seed * 100000 + 64 * t + p);
        }
        for (int i = next++; i < positions.size(); i = next++) {
          const State& state = *positions[i].state;
          const int p = state.CurrentPlayer();
          side[i] = p;
          const open_spiel::ActionsAndProbs prior_list = eval->Prior(state);
          const Policy prior(prior_list.begin(), prior_list.end());
          const double v = eval->Evaluate(state)[p];
          const std::vector<Action> legal = state.LegalActions();
          Policy uniform;
          for (Action a : legal) uniform[a] = 1.0 / legal.size();
          std::string line;
          if (!reference_file.empty()) {
            const Policy& ref = positions[i].reference;
            const double ce = CrossEntropy(ref, prior);
            const double kl = ce - Entropy(ref);
            const double top = Top(prior) == Top(ref) ? 1 : 0;
            const double value_error = std::pow(v - positions[i].reference_value, 2);
            values[i] = {ce, kl, top, value_error};
            line = absl::StrFormat(
                "{\"net\": \"%s\", \"i\": %d, \"side\": %d, \"ce\": %.6f, \"kl\": %.6f, "
                "\"top\": %g, \"value_error\": %.6f}",
                name, positions[i].index, p, ce, kl, top, value_error);
          } else {
            std::vector<Policy> targets(k);
            std::vector<double> q_values(k);
            for (int j = 0; j < k; ++j) {
              std::unique_ptr<SearchNode> root = bots[p]->MCTSearch(state);
              Policy visits;
              double total = 0, reward = 0;
              for (const SearchNode& c : root->children) {
                total += c.explore_count;
                reward += c.total_reward;
              }
              for (const SearchNode& c : root->children) {
                if (c.explore_count > 0) visits[c.action] = c.explore_count / total;
              }
              q_values[j] = reward / total;  // The children's total_reward is the mover's.
              if (weights[p] > 0) {
                Policy teacher_policy;
                for (const auto& [a, x] :
                     az::TeacherTies(raw_teacher[i], state, teacher, ties_by_search,
                                     open_spiel::ActionsAndProbs(visits.begin(), visits.end()))) {
                  teacher_policy[a] = x;
                }
                Policy target;
                for (Action a : legal) {
                  auto it = visits.find(a);
                  const double x = (1 - weights[p]) * (it == visits.end() ? 0 : it->second) +
                                   weights[p] * teacher_policy[a];
                  if (x > 0) target[a] = x;
                }
                targets[j] = std::move(target);
              } else {
                targets[j] = std::move(visits);
              }
            }
            const Gap g = Estimate(targets, prior), u = Estimate(targets, uniform);
            const Policy mean = Mean(targets, 0, k);
            double q_mean = 0, q_var = 0;
            for (double q : q_values) q_mean += q / k;
            for (double q : q_values) q_var += (q - q_mean) * (q - q_mean) / (k - 1);
            const double top = Top(prior) == Top(mean) ? 1 : 0;
            const double value_error = std::pow(v - q_mean, 2);
            values[i] = {g.gap, g.floor, g.ce, g.plain, u.gap, top, value_error, q_var / k};
            line = absl::StrFormat(
                "{\"net\": \"%s\", \"i\": %d, \"side\": %d, \"gap\": %.6f, \"floor\": %.6f, "
                "\"ce\": %.6f, \"plain_kl\": %.6f, \"uniform_gap\": %.6f, \"top\": %g, "
                "\"value\": %.5f, \"q_mean\": %.5f, \"value_error\": %.6f, \"q_spread\": %.6f}",
                name, positions[i].index, p, g.gap, g.floor, g.ce, g.plain, u.gap, top, v, q_mean,
                value_error, q_var / k);
            if (n == 0 && targets_file.is_open()) {
              std::lock_guard<std::mutex> lock(mu);
              targets_file << absl::StrFormat(
                  "{\"i\": %d, \"side\": %d, \"moves\": [%s], \"target\": %s, \"q_value\": %.6f}\n",
                  positions[i].index, p, absl::StrJoin(positions[i].moves, ", "), PolicyJson(mean),
                  q_mean);
            }
          }
          std::lock_guard<std::mutex> lock(mu);
          std::cout << line << std::endl;
        }
      });
    }
    for (auto& w : workers) w.join();

    // The summaries, per side.
    const std::vector<std::string> keys =
        reference_file.empty()
            ? std::vector<std::string>{"gap", "floor", "ce", "plain_kl", "uniform_gap", "top",
                                       "value_error", "q_spread"}
            : std::vector<std::string>{"ce", "kl", "top", "value_error"};
    for (int p = 0; p < 2; ++p) {
      std::vector<std::string> parts;
      int count = 0;
      for (size_t c = 0; c < keys.size(); ++c) {
        std::vector<double> v;
        for (size_t i = 0; i < positions.size(); ++i) {
          if (side[i] == p) v.push_back(values[i][c]);
        }
        count = v.size();
        parts.push_back(absl::StrFormat("\"%s\": %s", keys[c], Json(MeanInterval(v))));
      }
      std::cout << absl::StrFormat(
                       "{\"summary\": true, \"net\": \"%s\", \"side\": \"%s\", \"positions\": "
                       "%d, \"k\": %d, \"mode\": \"%s\", %s}",
                       name, p == 0 ? "dwarfs" : "trolls", count, k,
                       reference_file.empty() ? "search" : "reference", absl::StrJoin(parts, ", "))
                << std::endl;
    }
  }
  return 0;
}

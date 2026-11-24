// Copyright 2026 The Thud-on-OpenSpiel authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Tests late sampling in our copy of the trainer (2026-11-23; thud/PLAN.md
// #plan-late-sampling): PlayGame's move from temperature_drop to late_temperature_drop drawn
// from the root's visits at late_temperature, the recorded target unchanged.
//   1. Off (late_temperature 0, the default): the games exactly as before — the same moves
//      as a call without the new arguments — and from temperature_drop on every move a
//      most-visited one.
//   2. On (0.5, from ply 10 to 40): the first 10 moves as with it off (no extra random
//      number before ply 10), from ply 40 on every move a most-visited one, and in between
//      some moves that are not (the positive control: sampling happened) — fewer than at
//      temperature 1 over the same window (the temperature applied).
//   3. The targets stay the visits: each recorded policy is n / N for integer visits n and a
//      total N no larger than the budget's twice; the control — the same policies squared
//      and normalised, as a target at the late temperature would be — fails that test.
// Searches with a fixed skewed prior and value 0 (no network), so the visits spread over a
// few moves.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "open_spiel/spiel.h"
#include "open_spiel/utils/logger.h"
#include "thud/az/alpha_zero.h"
#include "thud/az/mcts.h"

namespace {

using open_spiel::Action;
using open_spiel::State;
using open_spiel::thud_az::MCTSBot;
using open_spiel::thud_az::torch_az::PlayGame;
using open_spiel::thud_az::torch_az::Trajectory;

constexpr int kSimulations = 32;
constexpr int kDrop = 10, kLateDrop = 40;

int failures = 0;
void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
  failures += !ok;
}

// A fixed prior skewed by the action's number, value 0.
class StandIn : public open_spiel::thud_az::Evaluator {
 public:
  std::vector<double> Evaluate(const State& state) override { return {0, 0}; }
  open_spiel::ActionsAndProbs Prior(const State& state) override {
    const std::vector<Action> legal = state.LegalActions();
    open_spiel::ActionsAndProbs prior;
    double total = 0;
    for (Action a : legal) {
      const double w = 1.0 / (1 + (a * 7919) % 50);
      prior.push_back({a, w});
      total += w;
    }
    for (auto& [a, p] : prior) p /= total;
    return prior;
  }
};

// One game; `late` < 0: the call without the new arguments.
Trajectory Play(const open_spiel::Game& game, int seed, double late) {
  auto evaluator = std::make_shared<StandIn>();
  std::vector<std::unique_ptr<MCTSBot>> bots;
  for (int p = 0; p < 2; ++p) {
    bots.push_back(std::make_unique<MCTSBot>(
        game, evaluator, 2, kSimulations, 10, false, seed + p, false,
        open_spiel::thud_az::ChildSelectionPolicy::PUCT));
  }
  std::mt19937 rng(seed);
  open_spiel::NoopLogger logger;
  if (late < 0) {
    return PlayGame(&logger, 1, game, &bots, &rng, /*temperature=*/1, kDrop,
                    /*cutoff_value=*/2);
  }
  return PlayGame(&logger, 1, game, &bots, &rng, /*temperature=*/1, kDrop,
                  /*cutoff_value=*/2, false, nullptr, 0, 2, nullptr, open_spiel::kInvalidPlayer,
                  nullptr, 0, 1, {}, nullptr, 1, false, false, nullptr, false, nullptr, late,
                  kLateDrop);
}

// Whether the move played had the most visits (the recorded target: the visits). Not for a
// battle's last move: there every child ends it, and BestChild prefers the proven outcome
// (SearchNode::BestChild) — at the turn limit of these games, seen at ply 59 of 60.
bool MostVisited(const Trajectory::State& s) {
  double best = 0, played = -1;
  for (const auto& [a, p] : s.policy) {
    best = std::max(best, p);
    if (a == s.action) played = p;
  }
  return played >= best - 1e-12;
}

// Whether `policy` is n / N for integer n and some N up to 2 x the budget.
bool VisitShares(const open_spiel::ActionsAndProbs& policy) {
  for (int total = 1; total <= 2 * kSimulations; ++total) {
    bool all = true;
    for (const auto& [a, p] : policy) {
      const double n = p * total;
      all &= std::abs(n - std::round(n)) < 1e-6;
    }
    if (all) return true;
  }
  return false;
}

std::vector<Action> Moves(const Trajectory& t) {
  std::vector<Action> moves;
  for (const auto& s : t.states) moves.push_back(s.action);
  return moves;
}

}  // namespace

int main() {
  std::shared_ptr<const open_spiel::Game> game =
      open_spiel::LoadGame("thud(max_turns=60)");
  int late_window = 0, late_other = 0, hot_other = 0, after_other = 0, before_same = 0;
  int off_after_other = 0, targets = 0, targets_ok = 0, control_ok = 0;
  bool off_same = true;
  for (int seed = 1; seed <= 6; ++seed) {
    const Trajectory before = Play(*game, seed, -1);
    const Trajectory off = Play(*game, seed, 0);
    const Trajectory on = Play(*game, seed, 0.5);
    const Trajectory hot = Play(*game, seed, 1.0);
    off_same &= Moves(before) == Moves(off);
    for (int i = kDrop; i + 1 < off.states.size(); ++i) {
      off_after_other += !MostVisited(off.states[i]);
    }
    const std::vector<Action> a = Moves(off), b = Moves(on);
    before_same += std::equal(a.begin(), a.begin() + kDrop, b.begin());
    for (int i = kDrop; i < on.states.size(); ++i) {
      const auto& s = on.states[i];
      if (i < kLateDrop) {
        ++late_window;
        late_other += !MostVisited(s);
        ++targets;
        targets_ok += VisitShares(s.policy);
        open_spiel::ActionsAndProbs squared = s.policy;
        double total = 0;
        for (auto& [x, p] : squared) total += p * p;
        for (auto& [x, p] : squared) p = p * p / total;
        control_ok += VisitShares(squared);
      } else if (i + 1 < on.states.size()) {  // Not the battle's last move (MostVisited).
        after_other += !MostVisited(s);
      }
    }
    for (int i = kDrop; i < std::min<int>(kLateDrop, hot.states.size()); ++i) {
      hot_other += !MostVisited(hot.states[i]);
    }
  }
  std::cout << "late window: " << late_window << " moves, not most-visited at 0.5: "
            << late_other << ", at 1: " << hot_other << std::endl;
  Check(off_same, "off: the same moves as the call without the new arguments (6 games)");
  Check(off_after_other == 0, "off: every move from temperature_drop on most-visited");
  Check(before_same == 6, "on: the first 10 moves as with it off (6 games)");
  Check(after_other == 0, "on: every move from late_temperature_drop on most-visited");
  Check(late_other > 0, "on: some moves in the window not most-visited (positive control)");
  Check(late_other < hot_other, "on: fewer at 0.5 than at 1 (the temperature applied)");
  Check(targets > 0 && targets_ok == targets, "on: every target in the window the visits");
  Check(control_ok < targets, "control: the visits squared fail the visits test");
  std::cout << (failures ? "FAILED" : "all passed") << std::endl;
  return failures ? 1 : 0;
}

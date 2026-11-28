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

// Tests MaterialSearch's bound one ply above the frontier (2026-11-27; thud/PLAN.md
// #plan-alphabeta-speed, step (iii); material_search.h, SetFrontierBound): a node two plies
// above the leaves worth at most alpha by its material, its best capture and the threat term's
// slack fails low without making its moves, where the guard says the frontier side keeps a
// quiet move. The search without the bound (SetFrontierBound(false)) is the search as it was —
// itself tested against references in teacher_identity_test and threat_search_test. On positions
// of random games, uniform and capture-greedy, in the training's game (no-capture limit 100) and
// the default, with copies 1-3 turns short of the no-capture limit and 1-2 short of the turn
// limit, and a dwarf boxed in on a corner (the frontier side without a quiet move):
//
//   1. at depths 3 and 4 (4 on every 5th position and the boxed ones), for the threat term off,
//      kScan 0.25,0.25, kCaptures 0.25,0 (the run's) and kCaptures 0.5,0.5, without a table and
//      with one of 2^16 entries shared by all positions, and at depth 5 (every 12th position) for
//      off and the run's: every root move's score with the bound equal to the score without it
//      (margin 0, the teacher's policy);
//   2. at margin 1 (the opponent's choice; the root window's promise): the best score the same,
//      every move less than a point below it exact and the same in both (with a threat term the
//      scores are fractional), every other move at most best - 1 in both;
//   3. the controls, required: where the bound can act it ended nodes — at depth 4 at margin 1 and
//      at depth 5 at both margins — with fewer nodes in all than without it; at depth 3 it cannot
//      (the nodes two plies above the leaves are the root's children, whose alpha is always -inf,
//      and at margin 0 every root move's subtree keeps alpha -inf there below depth 5), so there
//      the nodes are the same, which shows nothing else changed; and with a threat term the guard
//      declined the bound somewhere (a frontier side with too few pieces free to move, as late in
//      the capture-greedy games) — else the guard is never put to the question. The boxed dwarf's
//      positions (its frontier side has captures only) are searched too, their refusals reported.
//
//   frontier_bound_test [quick]   (quick: depth 4 on every 15th position and no depth 5, for the
//   sanitized build)

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/games/thud/thud.h"
#include "open_spiel/spiel.h"
#include "thud/az/material_search.h"

namespace {

using open_spiel::Action;
using open_spiel::Game;
using open_spiel::State;
using open_spiel::thud_az::Evaluation;
using open_spiel::thud_az::MaterialSearch;
using open_spiel::thud_az::Threat;
namespace thud = open_spiel::thud;

int failures = 0;

void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
  if (!ok) ++failures;
}

const thud::ThudState& AsThud(const State& state) {
  return open_spiel::down_cast<const thud::ThudState&>(state);
}

// Positions of random games, every `every`th, uniform or capture-greedy (threat_search_test's).
std::vector<std::unique_ptr<State>> RandomPositions(const Game& game, int games, int every,
                                                    bool greedy, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<std::unique_ptr<State>> positions;
  for (int g = 0; g < games; ++g) {
    std::unique_ptr<State> state = game.NewInitialState();
    for (int ply = 0; !state->IsTerminal() && ply < 400; ++ply) {
      if (ply % every == every - 1) positions.push_back(state->Clone());
      std::vector<Action> legal = state->LegalActions(), captures;
      for (Action a : legal) {
        if (greedy && AsThud(*state).Captures(a) > 0) captures.push_back(a);
      }
      const std::vector<Action>& pool = captures.empty() ? legal : captures;
      state->ApplyAction(pool[rng() % pool.size()]);
    }
  }
  return positions;
}

// `state` with its counters set `short_of_capture` turns short of the no-capture limit and
// `short_of_turns` short of the turn limit (0: unchanged) (threat_search_test's).
std::unique_ptr<State> NearLimits(const State& state, int short_of_capture, int short_of_turns) {
  const auto& s = AsThud(state);
  const auto& game = open_spiel::down_cast<const thud::ThudGame&>(*s.GetGame());
  std::string text = s.ToString();
  while (!text.empty() && text.back() == '\n') text.pop_back();
  text = text.substr(0, text.rfind('\n'));  // The board alone.
  int turns = short_of_turns > 0 ? game.max_turns() - short_of_turns : s.TurnsPlayed();
  int quiet = s.TurnsWithoutCapture();
  if (short_of_capture > 0) {
    quiet = game.max_turns_without_capture() - short_of_capture;
    turns = std::max(turns, quiet);
  }
  return s.GetGame()->NewInitialState(absl::StrCat(
      text, "\nto_move=", s.CurrentPlayer() == thud::kDwarfPlayer ? "dwarfs" : "trolls",
      " turns=", turns, " turns_without_capture=", std::min(quiet, turns)));
}

// A dwarf boxed in on the cut corner by four trolls, a fifth troll free, the trolls to move
// (threat_search_test's): after the free troll's moves the dwarfs reach the frontier with
// captures only — the case the bound's guard is for.
std::unique_ptr<State> Boxed(const Game& game) {
  std::string board;
  for (int r = 0; r < thud::kBoardSize; ++r) {
    for (int c = 0; c < thud::kBoardSize; ++c) {
      const bool troll =
          (r == 0 && c == 6) || (r == 1 && c >= 4 && c <= 6) || (r == 10 && c == 10);
      board += !thud::IsOnBoard(r, c) ? '-'
               : r == 7 && c == 7     ? 'O'
               : r == 0 && c == 5     ? 'd'
               : troll                ? 'T'
                                      : '.';
    }
    board += '\n';
  }
  return game.NewInitialState(board + "to_move=trolls");
}

struct Setting {
  std::string name;
  Threat threat;
  std::array<double, 2> weights;
};

}  // namespace

int main(int argc, char** argv) {
  const bool quick = argc > 1 && std::string(argv[1]) == "quick";
  std::shared_ptr<const Game> training =
      open_spiel::LoadGame("thud(max_turns_without_capture=100)");
  std::shared_ptr<const Game> standard = open_spiel::LoadGame("thud");
  std::vector<std::unique_ptr<State>> positions;
  for (auto& p : RandomPositions(*training, 4, 37, false, 1)) positions.push_back(std::move(p));
  for (auto& p : RandomPositions(*training, 6, 23, true, 2)) positions.push_back(std::move(p));
  for (auto& p : RandomPositions(*standard, 3, 41, true, 3)) positions.push_back(std::move(p));
  const size_t far = positions.size();
  for (size_t i = 0; i < far; i += 4) {
    for (int c = 1; c <= 3; ++c) positions.push_back(NearLimits(*positions[i], c, 0));
    for (int t = 1; t <= 2; ++t) positions.push_back(NearLimits(*positions[i], 0, t));
  }
  const size_t boxed_from = positions.size();
  positions.push_back(Boxed(*training));
  for (int c = 1; c <= 3; ++c) positions.push_back(NearLimits(*positions[boxed_from], c, 0));
  std::cout << positions.size() << " positions (" << positions.size() - boxed_from
            << " of them the boxed dwarf's)" << std::endl;

  const std::vector<Setting> settings = {{"off", Threat::kOff, {0, 0}},
                                         {"scan 0.25,0.25", Threat::kScan, {0.25, 0.25}},
                                         {"captures 0.25,0", Threat::kCaptures, {0.25, 0}},
                                         {"captures 0.5,0.5", Threat::kCaptures, {0.5, 0.5}}};
  int64_t guarded_on_boxed = 0, guarded = 0;
  for (const Setting& setting : settings) {
    for (int table_bits : {0, 16}) {
      for (int depth : {3, 4, 5}) {
        const bool deep = depth == 5;
        if (deep && (quick || setting.name == "scan 0.25,0.25" ||
                     setting.name == "captures 0.5,0.5")) {
          continue;  // Depth 5 for off and the run's setting alone: its cost.
        }
        MaterialSearch with(Evaluation::kMaterial, true, true, table_bits);
        MaterialSearch without(Evaluation::kMaterial, true, true, table_bits);
        if (setting.threat != Threat::kOff) {
          with.SetThreat(setting.threat, setting.weights);
          without.SetThreat(setting.threat, setting.weights);
        }
        with.SetMeasure(true);
        without.SetFrontierBound(false);
        int differ = 0, differ_margin = 0, searched = 0;
        int64_t fired[2] = {0, 0}, nodes_with = 0, nodes_without = 0;
        for (size_t i = 0; i < positions.size(); ++i) {
          const bool boxed = i >= boxed_from;
          if (depth == 4 && i % (quick ? 15 : 5) != 0 && !boxed) continue;
          if (deep && (boxed || i % 12 != 0)) continue;
          const State& s = *positions[i];
          if (s.IsTerminal()) continue;
          ++searched;
          for (int margin : {0, 1}) {
            with.ResetNodes();
            without.ResetNodes();
            const std::vector<double> a = with.Scores(s, depth, margin);
            const std::vector<double> b = without.Scores(s, depth, margin);
            fired[margin] += with.measures().bound_fired;
            guarded += with.measures().bound_guarded;
            if (boxed) guarded_on_boxed += with.measures().bound_guarded;
            nodes_with += with.nodes();
            nodes_without += without.nodes();
            if (margin == 0) {
              differ += a != b;
              continue;
            }
            // Margin 1: the best score the same; a move less than a point below it exact in both,
            // so the same; every other move a bound at most best - 1 in both.
            const double best_a = *std::max_element(a.begin(), a.end());
            const double best_b = *std::max_element(b.begin(), b.end());
            bool same = best_a == best_b;
            for (size_t k = 0; k < a.size(); ++k) {
              const bool near = a[k] > best_a - 1 || b[k] > best_b - 1;
              same = same && (near ? a[k] == b[k] : a[k] <= best_a - 1 && b[k] <= best_b - 1);
            }
            differ_margin += !same;
          }
        }
        const std::string what = absl::StrFormat("%s, depth %d, table %s (%d positions)",
                                                 setting.name, depth,
                                                 table_bits ? "2^16" : "none", searched);
        Check(differ == 0, absl::StrCat("1. ", what, ": every root move's score with the bound "
                                        "as without it (", differ, " positions differ)"));
        Check(differ_margin == 0,
              absl::StrCat("2. ", what, ", margin 1: the best moves and score the same (",
                           differ_margin, " differ)"));
        const std::string counts =
            absl::StrFormat("the bound ended %d nodes at margin 0, %d at margin 1; nodes %d with "
                            "it, %d without (%.3f)",
                            fired[0], fired[1], nodes_with, nodes_without,
                            static_cast<double>(nodes_with) / nodes_without);
        if (depth == 3) {
          Check(fired[0] == 0 && fired[1] == 0 && nodes_with == nodes_without,
                absl::StrCat("3. ", what, ": where the bound cannot act, nothing changes: ", counts));
        } else {
          Check(fired[1] > 0 && (!deep || fired[0] > 0) && nodes_with < nodes_without,
                absl::StrCat("3. control, ", what, ": ", counts));
        }
      }
    }
  }
  Check(guarded > 0,
        absl::StrCat("3. control: with a threat term the guard declined the bound ", guarded,
                     " times (", guarded_on_boxed, " on the boxed dwarf's positions)"));
  std::cout << (failures == 0 ? "ALL PASSED" : absl::StrCat(failures, " FAILED")) << std::endl;
  return failures == 0 ? 0 : 1;
}

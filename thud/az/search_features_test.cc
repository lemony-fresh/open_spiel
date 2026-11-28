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

// Tests MaterialSearch's other exact speed-ups (2026-11-27; thud/PLAN.md #plan-alphabeta-speed;
// material_search.h, SetFeatures): each switch changes only which moves are tried in what order or
// what is pruned, never a score. Against the search without them (itself tested against
// references in teacher_identity_test, threat_search_test and frontier_bound_test), on the bound's
// test's positions (random games, uniform and capture-greedy, both no-capture limits, copies near
// both limits, a boxed-in dwarf), the threat term off and kCaptures 0.25,0 (the run's), with a
// table of 2^16 entries shared by all positions and (but enhanced transposition cutoffs, which
// need one) without:
//
//   1. at depths 3, 4 (every 5th position) and 5 (every 15th), for `staged` alone, `staged` with
//      each of `pvs`, `history`, `countermoves`, `exchange_order`, `iterative`, `etc_depth` 4
//      (3 quick), `lazy_threat` (also with kScan 0.25,0.25, its other frontier rule), all of them
//      together, and the automatic rules (the default): every root move's score equal to the
//      search's with none of them (margin 0, the teacher's policy);
//   2. at margin 1 the root window's promise in both (the best score the same, a move less than a
//      point below it exact and the same, the others at most best - 1);
//   3. the controls, required: `staged` alone visits exactly the same nodes (it keeps Order's
//      order); every other switch changes the nodes somewhere (else 1 and 2 prove nothing about
//      it); enhanced transposition cutoffs end nodes; `lazy_threat` spares the threat scan
//      somewhere with a threat term, and without one (nothing to spare) visits the same nodes.
//
//   search_features_test [quick]   (quick: depth 3, and 4 on every 15th position; enhanced
//   transposition cutoffs from depth 3 — from 4 they never act below a depth-4 root)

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

struct Variant {
  std::string name;
  MaterialSearch::Features features;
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
  positions.push_back(Boxed(*training));
  std::cout << positions.size() << " positions" << std::endl;

  const int etc_depth = quick ? 3 : 4;
  auto with = [](auto set) {
    MaterialSearch::Features f = MaterialSearch::None();
    f.staged = true;
    set(f);
    return f;
  };
  const std::vector<Variant> variants = {
      {"staged", with([](auto&) {})},
      {"staged+pvs", with([](auto& f) { f.pvs = true; })},
      {"staged+history", with([](auto& f) { f.history = true; })},
      {"staged+countermoves", with([](auto& f) { f.countermoves = true; })},
      {"staged+exchange", with([](auto& f) { f.exchange_order = true; })},
      {"staged+iterative", with([](auto& f) { f.iterative = true; })},
      {"staged+etc", with([&](auto& f) { f.etc_depth = etc_depth; })},
      {"staged+lazy", with([](auto& f) { f.lazy_threat = true; })},
      {"all", with([&](auto& f) {
         f.pvs = f.history = f.countermoves = f.exchange_order = f.iterative = true;
         f.lazy_threat = true;
         f.etc_depth = etc_depth;
       })},
      {"automatic", MaterialSearch::Features{}}};  // The default: the rules by depth and margin.
  const std::vector<Setting> settings = {{"off", Threat::kOff, {0, 0}},
                                         {"captures 0.25,0", Threat::kCaptures, {0.25, 0}},
                                         {"scan 0.25,0.25", Threat::kScan, {0.25, 0.25}}};
  for (const Setting& setting : settings) {
    for (int table_bits : {16, 0}) {
      for (const Variant& variant : variants) {
        if (table_bits == 0 && variant.features.etc_depth > 0) continue;  // ETC needs a table.
        // kScan for the lazy threat scan alone (its rule for kScan's captures).
        const bool lazy_alone = variant.name == "staged+lazy";
        if (setting.threat == Threat::kScan && !lazy_alone) continue;
        int differ = 0, differ_margin = 0, searched = 0;
        int64_t nodes_with = 0, nodes_without = 0, etc = 0, skipped = 0;
        bool nodes_differ = false;
        for (int depth : {3, 4, 5}) {
          if (quick && depth == 5) continue;
          MaterialSearch a(Evaluation::kMaterial, true, true, table_bits);
          MaterialSearch b(Evaluation::kMaterial, true, true, table_bits);
          if (setting.threat != Threat::kOff) {
            a.SetThreat(setting.threat, setting.weights);
            b.SetThreat(setting.threat, setting.weights);
          }
          a.SetFeatures(variant.features);
          b.SetFeatures(MaterialSearch::None());
          a.SetMeasure(true);
          for (size_t i = 0; i < positions.size(); ++i) {
            if (depth == 4 && i % (quick ? 15 : 5) != 0) continue;
            if (depth == 5 && i % 15 != 0) continue;
            const State& s = *positions[i];
            if (s.IsTerminal()) continue;
            ++searched;
            for (int margin : {0, 1}) {
              a.ResetNodes();
              b.ResetNodes();
              const std::vector<double> x = a.Scores(s, depth, margin);
              const std::vector<double> y = b.Scores(s, depth, margin);
              nodes_with += a.nodes();
              nodes_without += b.nodes();
              nodes_differ = nodes_differ || a.nodes() != b.nodes();
              etc += a.measures().etc_cutoffs;
              skipped += a.measures().frontier_skipped;
              if (margin == 0) {
                differ += x != y;
                continue;
              }
              const double best_x = *std::max_element(x.begin(), x.end());
              const double best_y = *std::max_element(y.begin(), y.end());
              bool same = best_x == best_y;
              for (size_t k = 0; k < x.size(); ++k) {
                const bool near = x[k] > best_x - 1 || y[k] > best_y - 1;
                same = same && (near ? x[k] == y[k] : x[k] <= best_x - 1 && y[k] <= best_y - 1);
              }
              differ_margin += !same;
            }
          }
        }
        const std::string what = absl::StrFormat("%s, %s, table %s (%d searches a margin)",
                                                 variant.name, setting.name,
                                                 table_bits ? "2^16" : "none", searched);
        Check(differ == 0, absl::StrCat("1. ", what, ": every root move's score as without the "
                                        "switches (", differ, " differ)"));
        Check(differ_margin == 0, absl::StrCat("2. ", what, ", margin 1: the root window's "
                                               "promise in both (", differ_margin, " differ)"));
        const std::string counts = absl::StrFormat(
            "nodes %d with, %d without (%.3f)", nodes_with, nodes_without,
            static_cast<double>(nodes_with) / nodes_without);
        if (variant.name == "staged") {
          Check(!nodes_differ, absl::StrCat("3. ", what, ": the same nodes, Order's order kept (",
                                            counts, ")"));
        } else if (lazy_alone && setting.threat == Threat::kOff) {
          Check(!nodes_differ && skipped == 0,
                absl::StrCat("3. control, ", what, ": no threat scan to spare, the same nodes (",
                             counts, ", ", skipped, " spared)"));
        } else if (lazy_alone) {
          Check(skipped > 0, absl::StrCat("3. control, ", what, ": the threat scan spared at ",
                                          skipped, " frontier nodes (", counts, ")"));
        } else {
          Check(nodes_differ, absl::StrCat("3. control, ", what, ": the nodes change (", counts,
                                           ")"));
        }
        if (variant.features.etc_depth > 0) {
          Check(etc > 0, absl::StrCat("3. control, ", what, ": enhanced transposition cutoffs "
                                      "ended ", etc, " nodes"));
        }
      }
    }
  }
  std::cout << (failures == 0 ? "ALL PASSED" : absl::StrCat(failures, " FAILED")) << std::endl;
  return failures == 0 ? 0 : 1;
}

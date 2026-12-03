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

// Does a network already compute the input features from the rules? (thud/PLAN.md,
// input features from the rules: the probe; the user asked, 2026-10-09, for
// experiments that tell whether we need the extra input planes.)
//
// Linear probes (Alain and Bengio, "Understanding intermediate layers using linear
// classifier probes", arXiv 1610.01644; McGrath et al., "Acquisition of chess
// knowledge in AlphaZero", PNAS 2022, who probed AlphaZero's layers for concepts
// against an untrained network's): for each feature plane of thud/az/thud_features.h,
// a logistic regression shared by all squares reads the plane's fact at a square
// from the network's activations there, trained on the positions of two thirds of
// the games and scored by its AUC on the rest (0.5 chance, 1 perfect). Two places:
//
//   torso   the trunk's output at the square (nn_width numbers; each sees a
//           receptive field far wider than the facts need) — what the network
//           computes;
//   policy  the policy head's 2 rectified planes in the 5 x 5 squares around it (50
//           numbers) — what of it reaches the linear policy layer nearby (that layer
//           reads every square, so this is a lower bound; thud/az/model.cc); for the
//           convolutional head (resnet_conv_policy, 2026-11-26: R8's) its hidden layer,
//           the rectified first convolution, at the square (nn_width numbers: a 5 x 5
//           window of them would take ~6 GB at 4,000 positions), what its last convolution
//           reads.
//
// Each fact is probed only on the squares it can concern (takeable dwarfs on dwarfs,
// danger on empty squares, hurls on dwarfs, troll captures on trolls). Controls: a
// fact the input holds outright (a dwarf on the square, on all squares: ~1 in an
// untrained network's torso — the probe can learn) and the danger plane with its
// training labels shuffled, 5 times (their mean ~0.5 — no leak; one alone strays,
// a random direction in a space where the fact is encoded); and, per McGrath et al., the same probes on an
// untrained network of the same shape (`random` as the step), what probes find in
// random features. The activations are checked to be the ones that make the
// network's outputs: the value and policy from the same pass equal Inference's.
//
// The exchange fact (2026-11-26; thud/PLAN.md #plan-new-planes, step (b)): at each landing
// square of a troll capture on offer — the trolls' legal captures if they were to move now
// (the game's own moves, the side to move set through the position's text) — whether the
// attack is costly: every capture landing there leaves the troll to a hurl at once (after
// it a dwarf capture lands on that square), as thud/experiments/dwarf_loss_facts.py's step
// (a) counts it; safe if some capture landing there does not. No input plane holds it (the
// hurl map is 1 on every such square). Probed on the landing squares in the torso and the
// policy places and, as the baseline, in the input itself (place `input`: the observation and
// the 50 rule planes in the 5 x 5 squares around): the trunk computes the fact if its AUC is
// high against both the untrained network's and the input's. Its control: the same labels
// shuffled, 5 times. `self_test=1` checks the map on positions made by hand and exits.
//
// Step (b)'s rest (2026-11-27; thud/PLAN.md #plan-new-planes, defined there before it was built),
// with the game's own moves too: `troll_trapped` — at each troll a hurl could take now (the
// dwarfs' legal captures if they were to move), whether every legal move of that troll (steps,
// shoves, captures) leaves it to a hurl at once, or it has none; `long_safe_D` per direction D —
// at each dwarf with a legal quiet move of 5 or more squares in D, whether the longest lands
// where no troll capture takes that dwarf at once; probed at the dwarf's square, where the
// policy head scores the move, a fact a direction. Each against the input in the 5 x 5 squares
// around and with its labels shuffled (`control_trap_shuffled`; `control_long_shuffled` on the
// direction with the most dwarfs); `self_test=1` checks both maps on positions made by hand.
//
// Two more facts (2026-11-29; thud/PLAN.md #plan-new-planes, defined there before they were built),
// at the dwarfs: threats a move ahead — at each dwarf no troll capture takes now,
// `dwarf_threat_next`: whether some quiet troll move (a step capturing nothing) leaves a troll
// capture on offer that takes it; `dwarf_threat_next_shove`: whether such a capture can be a shove;
// `dwarf_fork_next`: whether such a move newly threatens two or more dwarfs that no one capture takes
// together — and group sizes, `dwarf_group_geK` for K = 3, 6, 12: whether the dwarf's group (dwarfs
// joined through their 8 neighbours) has at least K dwarfs. Each against the input in the 5 x 5
// squares around; controls `control_threat_shuffled` and `control_group_shuffled` (`_ge6`'s labels);
// `self_test=1` checks the maps on positions made by hand.
//
//   thud/az/build.sh thud/experiments/az_feature_probe.cc
//   OMP_NUM_THREADS=4 build-shared/az_feature_probe logs=RUN_DIR \
//     nets=NAME=DIR:STEP,NAME=DIR:random,... [last=3 max=4000 iters=400 seed=1]
//   build-shared/az_feature_probe self_test=1
//   build-shared/az_feature_probe planes_test=1 [games=200 seed=1 | logs=RUN_DIR last=3]
//
// The tactical planes' test (2026-12-02; thud/PLAN.md #plan-new-planes): `planes_test=1` computes
// the 12 tactical planes (thud/az/thud_features.h, from the observation alone) on every position
// of random games and compares each square of each with this program's maps, from the game's own
// moves — kCaptureSafeLands and kCaptureCostlyLands with the exchange map's 0 and 1,
// LongUnsafePlane(d) with the long-move map's 0, kThreatNext and kForkNext with the threat maps'
// 1 — exactly; in a game whose turn limits are out of reach (the planes ignore them, the maps
// not). Its controls: every plane has ones on many positions (the test cannot pass on empty
// planes), and each position's planes against the maps of the position a ply later disagree
// (it can fail). It also times AppendFeaturePlanes with and without the tactical planes, and
// each of their parts. With logs= the positions are a run's own (its logged actors' last `last`
// self-play games), whose speed is the one that counts.
//
// Prints one JSON line per network, place and fact.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/match.h"
#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/abseil-cpp/absl/strings/str_join.h"
#include "open_spiel/abseil-cpp/absl/strings/str_replace.h"
#include "open_spiel/abseil-cpp/absl/strings/str_split.h"
#include "open_spiel/games/thud/thud.h"
#include "open_spiel/spiel.h"
#include "thud/az/thud_features.h"
#include "thud/az/vpnet.h"

namespace {

using open_spiel::Action;
using open_spiel::State;
using open_spiel::thud_az::torch_az::VPNetModel;
namespace thud = open_spiel::thud;
namespace az = open_spiel::thud_az;
constexpr int kN = thud::kBoardSize;

Action Find(const State& state, const std::string& move) {
  for (Action a : state.LegalActions()) {
    if (state.ActionToString(a) == move) return a;
  }
  open_spiel::SpielFatalError("No legal action " + move);
}

// The area under the ROC curve of `scores` for `labels` (ties share their ranks).
double Auc(const std::vector<float>& scores, const std::vector<bool>& labels) {
  std::vector<int> order(scores.size());
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] < scores[b]; });
  double rank_sum = 0;
  int64_t positives = 0;
  for (int i = 0; i < order.size();) {
    int j = i;
    while (j < order.size() && scores[order[j]] == scores[order[i]]) ++j;
    const double rank = (i + 1 + j) / 2.0;  // The mean of ranks i+1 .. j.
    for (int k = i; k < j; ++k) {
      if (labels[order[k]]) {
        rank_sum += rank;
        ++positives;
      }
    }
    i = j;
  }
  const int64_t negatives = scores.size() - positives;
  if (positives == 0 || negatives == 0) return NAN;
  return (rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives);
}

// A number for the JSON lines: null where there is none (an AUC on one class alone, as for a
// fact without a positive among its test squares).
std::string Json4(double v) { return std::isnan(v) ? "null" : absl::StrFormat("%.4f", v); }

// The landing square, row * kN + col, of a move's text "(r,c)-(r,c)[x]".
int Landing(const std::string& move) {
  const size_t dash = move.find(")-(");
  SPIEL_CHECK_NE(dash, std::string::npos);
  const std::string to = move.substr(dash + 3);
  const size_t comma = to.find(',');
  return std::stoi(to.substr(0, comma)) * kN + std::stoi(to.substr(comma + 1));
}

// The exchange map of `state` (see the header): per square, row * kN + col, -1 if no troll
// capture on offer lands there, 1 if every one that does is costly, 0 if one is safe.
std::vector<int> ExchangeMap(const open_spiel::Game& game, const State& state) {
  std::vector<int> map(kN * kN, -1);
  if (state.IsTerminal()) return map;
  std::unique_ptr<State> trolls = state.Clone();
  if (state.CurrentPlayer() != thud::kTrollPlayer) {
    trolls = static_cast<const thud::ThudGame&>(game).NewInitialState(
        absl::StrReplaceAll(state.ToString(), {{"to_move=dwarfs", "to_move=trolls"}}));
    SPIEL_CHECK_EQ(trolls->CurrentPlayer(), thud::kTrollPlayer);
  }
  const auto& t = static_cast<const thud::ThudState&>(*trolls);
  for (Action a : trolls->LegalActions()) {
    if (t.Captures(a) == 0) continue;
    const int landing = Landing(trolls->ActionToString(thud::kTrollPlayer, a));
    std::unique_ptr<State> after = trolls->Child(a);
    bool costly = false;
    if (!after->IsTerminal()) {
      const auto& d = static_cast<const thud::ThudState&>(*after);
      for (Action h : after->LegalActions()) {
        if (d.Captures(h) > 0 &&
            Landing(after->ActionToString(thud::kDwarfPlayer, h)) == landing) {
          costly = true;
          break;
        }
      }
    }
    // Costly only if every capture landing here is: one safe capture makes the square safe.
    map[landing] = map[landing] == -1 ? costly : (map[landing] && costly);
  }
  return map;
}

// The source square, row * kN + col, of a move's text "(r,c)-(r,c)[x]".
int From(const std::string& move) {
  SPIEL_CHECK_EQ(move.front(), '(');
  const size_t comma = move.find(',');
  return std::stoi(move.substr(1, comma - 1)) * kN + std::stoi(move.substr(comma + 1));
}

// `state` with `player` to move: the side set through the position's text, as ExchangeMap does.
std::unique_ptr<State> WithToMove(const open_spiel::Game& game, const State& state,
                                  open_spiel::Player player) {
  if (state.CurrentPlayer() == player) return state.Clone();
  const bool trolls = player == thud::kTrollPlayer;
  std::unique_ptr<State> s = static_cast<const thud::ThudGame&>(game).NewInitialState(
      absl::StrReplaceAll(state.ToString(), {{trolls ? "to_move=dwarfs" : "to_move=trolls",
                                              trolls ? "to_move=trolls" : "to_move=dwarfs"}}));
  SPIEL_CHECK_EQ(s->CurrentPlayer(), player);
  return s;
}

// Whether a dwarf stands on `square` (row * kN + col), read from the position's text.
bool DwarfAt(const State& state, int square) {
  const std::vector<std::string> rows = absl::StrSplit(state.ToString(), '\n');
  return rows[square / kN][square % kN] == 'd';
}

// Whether the dwarfs, to move in `state`, have a capture landing on `square`.
bool HurlOnto(const State& state, int square) {
  if (state.IsTerminal()) return false;
  const auto& d = static_cast<const thud::ThudState&>(state);
  for (Action h : state.LegalActions()) {
    if (d.Captures(h) > 0 && Landing(state.ActionToString(thud::kDwarfPlayer, h)) == square) {
      return true;
    }
  }
  return false;
}

// The trap map of `state` (see the header): per square, -1 unless a troll a hurl could take now
// stands there; 1 if every legal move of that troll leaves it to a hurl at once (or it has
// none), 0 if one does not.
std::vector<int> TrapMap(const open_spiel::Game& game, const State& state) {
  std::vector<int> map(kN * kN, -1);
  if (state.IsTerminal()) return map;
  std::unique_ptr<State> dwarfs = WithToMove(game, state, thud::kDwarfPlayer);
  const auto& d = static_cast<const thud::ThudState&>(*dwarfs);
  for (Action h : dwarfs->LegalActions()) {
    if (d.Captures(h) > 0) map[Landing(dwarfs->ActionToString(thud::kDwarfPlayer, h))] = 1;
  }
  std::unique_ptr<State> trolls = WithToMove(game, state, thud::kTrollPlayer);
  for (Action a : trolls->LegalActions()) {
    const std::string text = trolls->ActionToString(thud::kTrollPlayer, a);
    const int from = From(text);
    if (map[from] != 1) continue;  // Not threatened, or an escape found already.
    std::unique_ptr<State> after = trolls->Child(a);
    if (!HurlOnto(*after, Landing(text))) map[from] = 0;
  }
  return map;
}

// A long move: a dwarf's quiet move of this many squares or more (step (a)'s, 2026-11-24).
constexpr int kLongMove = 5;

// The long-move maps of `state` (see the header): per direction, per square, -1 unless a dwarf
// with a legal quiet move of kLongMove or more squares in that direction stands there; 1 if the
// longest lands where no troll capture takes that dwarf at once, 0 if one does.
std::vector<std::vector<int>> LongSafeMaps(const open_spiel::Game& game, const State& state) {
  std::vector<std::vector<int>> maps(thud::kNumDirections, std::vector<int>(kN * kN, -1));
  if (state.IsTerminal()) return maps;
  std::unique_ptr<State> dwarfs = WithToMove(game, state, thud::kDwarfPlayer);
  const auto& d = static_cast<const thud::ThudState&>(*dwarfs);
  // Per direction and square, the longest long quiet move: its distance and action.
  std::vector<std::vector<std::pair<int, Action>>> longest(
      thud::kNumDirections,
      std::vector<std::pair<int, Action>>(kN * kN, {0, open_spiel::kInvalidAction}));
  for (Action h : dwarfs->LegalActions()) {
    if (d.Captures(h) > 0) continue;
    const std::string text = dwarfs->ActionToString(thud::kDwarfPlayer, h);
    const int from = From(text), to = Landing(text);
    const int dr = to / kN - from / kN, dc = to % kN - from % kN;
    const int distance = std::max(std::abs(dr), std::abs(dc));
    if (distance < kLongMove) continue;
    int dir = -1;
    for (int k = 0; k < thud::kNumDirections; ++k) {
      if (thud::kRowStep[k] * distance == dr && thud::kColStep[k] * distance == dc) dir = k;
    }
    SPIEL_CHECK_GE(dir, 0);
    if (distance > longest[dir][from].first) longest[dir][from] = {distance, h};
  }
  for (int dir = 0; dir < thud::kNumDirections; ++dir) {
    for (int from = 0; from < kN * kN; ++from) {
      const Action h = longest[dir][from].second;
      if (h == open_spiel::kInvalidAction) continue;
      const int to = Landing(dwarfs->ActionToString(thud::kDwarfPlayer, h));
      std::unique_ptr<State> after = dwarfs->Child(h);
      bool taken = false;
      if (!after->IsTerminal()) {
        const auto& t = static_cast<const thud::ThudState&>(*after);
        for (Action a : after->LegalActions()) {
          if (t.Captures(a) > 0 && !DwarfAt(*after->Child(a), to)) {
            taken = true;
            break;
          }
        }
      }
      maps[dir][from] = taken ? 0 : 1;
    }
  }
  return maps;
}

// The squares, row * kN + col, a dwarf stands on in `state`, read from the position's text.
std::vector<bool> DwarfSquares(const State& state) {
  const std::vector<std::string> rows = absl::StrSplit(state.ToString(), '\n');
  std::vector<bool> dwarfs(kN * kN, false);
  for (int square = 0; square < kN * kN; ++square) {
    dwarfs[square] = rows[square / kN][square % kN] == 'd';
  }
  return dwarfs;
}

// `state` with the trolls to move, as WithToMove makes it, or null if that position has ended (the
// trolls without a move): the threat maps' positions after a troll move, where it can.
std::unique_ptr<State> TrollsToMoveOrNull(const open_spiel::Game& game, const State& state) {
  if (state.IsTerminal()) return nullptr;
  if (state.CurrentPlayer() == thud::kTrollPlayer) return state.Clone();
  std::unique_ptr<State> s = static_cast<const thud::ThudGame&>(game).NewInitialState(
      absl::StrReplaceAll(state.ToString(), {{"to_move=dwarfs", "to_move=trolls"}}));
  if (s->IsTerminal()) return nullptr;
  SPIEL_CHECK_EQ(s->CurrentPlayer(), thud::kTrollPlayer);
  return s;
}

// A troll capture on offer: the squares of the dwarfs it takes, and whether it is a shove (2 or
// more squares; a step capture moves 1).
struct TrollCapture {
  std::vector<int> taken;
  bool shove = false;
};

// The troll captures on offer in `trolls`, the trolls to move.
std::vector<TrollCapture> TrollCaptures(const State& trolls) {
  std::vector<TrollCapture> captures;
  const auto& t = static_cast<const thud::ThudState&>(trolls);
  const std::vector<bool> before = DwarfSquares(trolls);
  for (Action a : trolls.LegalActions()) {
    if (t.Captures(a) == 0) continue;
    const std::string text = trolls.ActionToString(thud::kTrollPlayer, a);
    const int from = From(text), to = Landing(text);
    TrollCapture c;
    c.shove = std::max(std::abs(to / kN - from / kN), std::abs(to % kN - from % kN)) >= 2;
    const std::vector<bool> after = DwarfSquares(*trolls.Child(a));
    for (int square = 0; square < kN * kN; ++square) {
      if (before[square] && !after[square]) c.taken.push_back(square);
    }
    SPIEL_CHECK_EQ(c.taken.size(), t.Captures(a));
    captures.push_back(std::move(c));
  }
  return captures;
}

// The threat maps of `state` (see the header): per square, -1 unless a dwarf no troll capture takes
// now stands there; then `next` 1 if some quiet troll move leaves a capture on offer that takes it,
// `shove` 1 if that capture can be a shove, `fork` 1 if such a move newly threatens two or more
// dwarfs that no one capture takes together, else 0.
struct ThreatMaps {
  std::vector<int> next, shove, fork;
};
ThreatMaps ThreatNextMaps(const open_spiel::Game& game, const State& state) {
  ThreatMaps m{std::vector<int>(kN * kN, -1), std::vector<int>(kN * kN, -1),
               std::vector<int>(kN * kN, -1)};
  std::unique_ptr<State> trolls = TrollsToMoveOrNull(game, state);
  if (trolls == nullptr) return m;
  const std::vector<bool> dwarfs = DwarfSquares(*trolls);
  std::vector<bool> takeable(kN * kN, false);
  for (const TrollCapture& c : TrollCaptures(*trolls)) {
    for (int square : c.taken) takeable[square] = true;
  }
  for (int square = 0; square < kN * kN; ++square) {
    if (dwarfs[square] && !takeable[square]) m.next[square] = m.shove[square] = m.fork[square] = 0;
  }
  const auto& t = static_cast<const thud::ThudState&>(*trolls);
  for (Action quiet : trolls->LegalActions()) {
    if (t.Captures(quiet) > 0) continue;  // Quiet: a step capturing nothing (a shove captures).
    std::unique_ptr<State> again = TrollsToMoveOrNull(game, *trolls->Child(quiet));
    if (again == nullptr) continue;
    const std::vector<TrollCapture> captures = TrollCaptures(*again);
    std::vector<int> fresh;  // The dwarfs this move newly threatens.
    std::vector<bool> is_fresh(kN * kN, false);
    for (const TrollCapture& c : captures) {
      for (int square : c.taken) {
        if (m.next[square] < 0) continue;  // Takeable now.
        if (c.shove) m.shove[square] = 1;
        if (!is_fresh[square]) fresh.push_back(square);
        is_fresh[square] = true;
      }
    }
    for (int square : fresh) m.next[square] = 1;
    if (fresh.size() < 2) continue;
    bool one = false;  // One capture takes every dwarf this move newly threatens.
    for (const TrollCapture& c : captures) {
      int covered = 0;
      for (int square : c.taken) covered += is_fresh[square];
      if (covered == fresh.size()) one = true;
    }
    if (!one) {
      for (int square : fresh) m.fork[square] = 1;
    }
  }
  return m;
}

// The group map of `state` (see the header): per square, -1 unless a dwarf stands there, else the
// size of its group, the dwarfs joined to it through their 8 neighbours.
std::vector<int> GroupMap(const State& state) {
  const std::vector<bool> dwarfs = DwarfSquares(state);
  std::vector<int> map(kN * kN, -1);
  for (int start = 0; start < kN * kN; ++start) {
    if (!dwarfs[start] || map[start] != -1) continue;
    std::vector<int> group = {start};
    map[start] = 0;
    for (size_t i = 0; i < group.size(); ++i) {
      const int r = group[i] / kN, c = group[i] % kN;
      for (int dr = -1; dr <= 1; ++dr) {
        for (int dc = -1; dc <= 1; ++dc) {
          const int rr = r + dr, cc = c + dc, square = rr * kN + cc;
          if ((dr != 0 || dc != 0) && rr >= 0 && rr < kN && cc >= 0 && cc < kN &&
              dwarfs[square] && map[square] == -1) {
            map[square] = 0;
            group.push_back(square);
          }
        }
      }
    }
    for (int square : group) map[square] = group.size();
  }
  return map;
}

// A position from pieces on an empty board, the trolls to move.
std::string Board(const std::vector<std::pair<int, int>>& dwarfs,
                  const std::vector<std::pair<int, int>>& trolls) {
  std::vector<std::string> rows(kN, std::string(kN, '-'));
  for (int r = 0; r < kN; ++r) {
    for (int c = 0; c < kN; ++c) {
      if (thud::IsOnBoard(r, c)) rows[r][c] = '.';
    }
  }
  rows[thud::kThudstoneRow][thud::kThudstoneCol] = 'O';
  for (auto [r, c] : dwarfs) {
    SPIEL_CHECK_TRUE(thud::IsOnBoard(r, c) && rows[r][c] == '.');
    rows[r][c] = 'd';
  }
  for (auto [r, c] : trolls) {
    SPIEL_CHECK_TRUE(thud::IsOnBoard(r, c) && rows[r][c] == '.');
    rows[r][c] = 'T';
  }
  return absl::StrCat(absl::StrJoin(rows, "\n"), "\nto_move=trolls turns=0 turns_without_capture=0\n");
}

// The map's self-test on positions made by hand: a troll at (7,3), a dwarf at (7,1) and a
// line of two at (9,2)-(10,2). Its captures land on (6,2) (taking (7,1)), (7,2) (taking
// (7,1); the line then hurls two squares north onto it: costly), (8,2) (taking (7,1) and
// (9,2): the lone (10,2) cannot reach) and (8,3) (taking (9,2)). The control: without (10,2)
// the line is one dwarf, so (7,2) is safe too; and with the dwarfs to move the map is the
// same (the side to move set through the text).
int SelfTest(const open_spiel::Game& game) {
  const auto& g = static_cast<const thud::ThudGame&>(game);
  int failures = 0;
  auto check = [&](bool ok, const std::string& what) {
    std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
    failures += !ok;
  };
  auto expect = [](std::vector<std::pair<int, int>> safe, std::vector<std::pair<int, int>> costly) {
    std::vector<int> map(kN * kN, -1);
    for (auto [r, c] : safe) map[r * kN + c] = 0;
    for (auto [r, c] : costly) map[r * kN + c] = 1;
    return map;
  };
  const std::vector<std::pair<int, int>> dwarfs = {{7, 1}, {9, 2}, {10, 2}};
  std::unique_ptr<State> s = g.NewInitialState(Board(dwarfs, {{7, 3}}));
  check(ExchangeMap(game, *s) == expect({{6, 2}, {8, 2}, {8, 3}}, {{7, 2}}),
        "the exchange map: (7,2) costly, (6,2), (8,2) and (8,3) safe, nothing else");
  std::unique_ptr<State> lone = g.NewInitialState(Board({{7, 1}, {9, 2}}, {{7, 3}}));
  check(ExchangeMap(game, *lone) == expect({{6, 2}, {7, 2}, {8, 2}, {8, 3}}, {}),
        "control: with the line one dwarf long, (7,2) safe too");
  std::unique_ptr<State> dwarfs_to_move = g.NewInitialState(absl::StrReplaceAll(
      Board(dwarfs, {{7, 3}}), {{"to_move=trolls", "to_move=dwarfs"}}));
  check(dwarfs_to_move->CurrentPlayer() == thud::kDwarfPlayer &&
            ExchangeMap(game, *dwarfs_to_move) == ExchangeMap(game, *s),
        "the dwarfs to move: the same map (the trolls' captures on offer)");

  // The trap map: a troll at (4,7) with a dwarf on each of its 8 neighbours — each can hurl one
  // square onto it, and the troll has no move (no empty square next to it): trapped. A second
  // troll at (11,4), far from every dwarf: not threatened, -1. The control: without the dwarf
  // at (3,7) the troll steps north, its capturing step takes the dwarfs next to (3,7) — (3,6),
  // (3,8), (4,6), (4,8) — and the three left in row 5 cannot reach (3,7) (no line of two behind
  // (5,7)): it escapes, 0. With the dwarfs to move, the same maps.
  const std::vector<std::pair<int, int>> ring = {{3, 6}, {3, 7}, {3, 8}, {4, 6},
                                                 {4, 8}, {5, 6}, {5, 7}, {5, 8}};
  std::vector<int> trapped(kN * kN, -1);
  trapped[4 * kN + 7] = 1;
  std::unique_ptr<State> trap = g.NewInitialState(Board(ring, {{4, 7}, {11, 4}}));
  check(TrapMap(game, *trap) == trapped,
        "the trap map: the ringed troll trapped, the far troll -1, nothing else");
  std::vector<std::pair<int, int>> open_ring = ring;
  open_ring.erase(open_ring.begin() + 1);  // (3,7)
  std::vector<int> escapes(kN * kN, -1);
  escapes[4 * kN + 7] = 0;
  std::unique_ptr<State> escape = g.NewInitialState(Board(open_ring, {{4, 7}, {11, 4}}));
  check(TrapMap(game, *escape) == escapes,
        "control: with (3,7) empty the troll escapes north (0)");
  std::unique_ptr<State> trap_dwarfs = g.NewInitialState(absl::StrReplaceAll(
      Board(ring, {{4, 7}, {11, 4}}), {{"to_move=trolls", "to_move=dwarfs"}}));
  check(TrapMap(game, *trap_dwarfs) == trapped, "the dwarfs to move: the same trap map");

  // The long-move maps: a dwarf at (5,1); east its longest move is 13 squares to (5,14). With a
  // troll at (12,4), far off, that landing is safe (1); with a troll at (6,12) instead, its step
  // to (6,13) takes a dwarf on (5,14): unsafe (0). Its long move south (5 squares, to (10,1)) is
  // safe on both boards (the control: only the east entry changes). With a second dwarf at
  // (5,10) the east move stops at (5,9), out of that troll's reach: safe again — the longest
  // move is the one judged. A square without a dwarf: -1.
  const int e = 2, south = 4, at = 5 * kN + 1;
  std::unique_ptr<State> far = g.NewInitialState(Board({{5, 1}}, {{12, 4}}));
  std::unique_ptr<State> near = g.NewInitialState(Board({{5, 1}}, {{6, 12}}));
  std::unique_ptr<State> blocked = g.NewInitialState(Board({{5, 1}, {5, 10}}, {{6, 12}}));
  const auto far_maps = LongSafeMaps(game, *far), near_maps = LongSafeMaps(game, *near);
  const auto blocked_maps = LongSafeMaps(game, *blocked);
  check(far_maps[e][at] == 1 && near_maps[e][at] == 0,
        "the long-move map, east: safe with the troll far off, unsafe with it at (6,12)");
  check(far_maps[south][at] == 1 && near_maps[south][at] == 1,
        "control: the long move south safe on both boards");
  check(blocked_maps[e][at] == 1, "with a dwarf at (5,10) the east move stops at (5,9): safe");
  check(far_maps[e][6 * kN + 1] == -1 && far_maps[e][5 * kN + 2] == -1,
        "no dwarf on the square: -1");
  std::unique_ptr<State> near_dwarfs = g.NewInitialState(absl::StrReplaceAll(
      Board({{5, 1}}, {{6, 12}}), {{"to_move=trolls", "to_move=dwarfs"}}));
  check(LongSafeMaps(game, *near_dwarfs) == near_maps, "the dwarfs to move: the same maps");

  // The threat maps (2026-11-29). A step threat: a troll at (7,3), a dwarf at (7,6) out of its
  // reach now (its steps land in columns 2-4, the dwarf's neighbours in 5-7); after a quiet step to
  // (7,4) its step to (7,5) takes it — next 1, by a step alone (shove 0), one dwarf (fork 0). A dwarf
  // at (12,7) out of reach after any one step: 0, 0, 0.
  auto threat_square = [&](const ThreatMaps& m, int r, int c) {
    return std::vector<int>{m.next[r * kN + c], m.shove[r * kN + c], m.fork[r * kN + c]};
  };
  const ThreatMaps step = ThreatNextMaps(game, *g.NewInitialState(Board({{7, 6}, {12, 7}}, {{7, 3}})));
  check(threat_square(step, 7, 6) == std::vector<int>{1, 0, 0} &&
            threat_square(step, 12, 7) == std::vector<int>{0, 0, 0},
        "the threat maps: a step threat at (7,6), none at (12,7)");
  // A dwarf taken now is not probed (-1): a troll at (7,4) takes (7,6) by its step to (7,5).
  const ThreatMaps now = ThreatNextMaps(game, *g.NewInitialState(Board({{7, 6}}, {{7, 4}})));
  check(threat_square(now, 7, 6) == std::vector<int>{-1, -1, -1} && now.next[7 * kN + 4] == -1,
        "a dwarf a capture takes now: -1 (and -1 where no dwarf stands)");
  // A shove threat: trolls at (9,5) and (9,4) shove the front troll 2 squares at most, to (9,7), not
  // next to the dwarf at (9,9); a third troll at (10,2) stepping to (9,3) makes a line of three, which
  // shoves it 3 squares to (9,8), next to (9,9): next 1, shove 1. The control: without the third
  // troll no one move threatens (9,9) (0, 0, 0). With the dwarfs to move, the same maps.
  const std::string shove_board = Board({{9, 9}}, {{9, 5}, {9, 4}, {10, 2}});
  const ThreatMaps shove = ThreatNextMaps(game, *g.NewInitialState(shove_board));
  check(threat_square(shove, 9, 9) == std::vector<int>{1, 1, 0},
        "a shove threat at (9,9) from the step that makes a line of three");
  const ThreatMaps two = ThreatNextMaps(game, *g.NewInitialState(Board({{9, 9}}, {{9, 5}, {9, 4}})));
  check(threat_square(two, 9, 9) == std::vector<int>{0, 0, 0},
        "control: without the third troll no threat at (9,9)");
  const ThreatMaps shove_dwarfs = ThreatNextMaps(game, *g.NewInitialState(absl::StrReplaceAll(
      shove_board, {{"to_move=trolls", "to_move=dwarfs"}})));
  check(shove_dwarfs.next == shove.next && shove_dwarfs.shove == shove.shove &&
            shove_dwarfs.fork == shove.fork,
        "the dwarfs to move: the same threat maps");
  // A fork: a troll at (5,7), dwarfs at (2,5) and (2,9), both 3 rows off; its step north to (4,7)
  // threatens both, by its step to (3,6) and by its step to (3,8), and no one landing is next to
  // both: next 1 and fork 1 at each. The control: with the dwarf at (2,4) instead, the step north
  // reaches only (2,9) and the step to (4,6) only (2,4) — each threatened, neither forked.
  const ThreatMaps fork = ThreatNextMaps(game, *g.NewInitialState(Board({{2, 5}, {2, 9}}, {{5, 7}})));
  check(threat_square(fork, 2, 5) == std::vector<int>{1, 0, 1} &&
            threat_square(fork, 2, 9) == std::vector<int>{1, 0, 1},
        "a fork: the step north threatens (2,5) and (2,9)");
  const ThreatMaps apart = ThreatNextMaps(game, *g.NewInitialState(Board({{2, 4}, {2, 9}}, {{5, 7}})));
  check(threat_square(apart, 2, 4) == std::vector<int>{1, 0, 0} &&
            threat_square(apart, 2, 9) == std::vector<int>{1, 0, 0},
        "control: with the dwarf at (2,4) each threatened by a different step, no fork");
  // One capture taking both is no fork: dwarfs at (2,6) and (2,8) — the step north threatens both,
  // and its step to (3,7) takes both at once.
  const ThreatMaps both = ThreatNextMaps(game, *g.NewInitialState(Board({{2, 6}, {2, 8}}, {{5, 7}})));
  check(threat_square(both, 2, 6) == std::vector<int>{1, 0, 0} &&
            threat_square(both, 2, 8) == std::vector<int>{1, 0, 0},
        "two dwarfs one capture takes together: threatened, no fork");

  // The group map: a line of three at (10,3)-(10,5), a lone dwarf at (2,6), and a group of six
  // joined through diagonals, (5,10), (5,11), (6,11), (7,12), (8,12), (8,13). The control: a dwarf
  // at (9,6) joins the line diagonally (four), and the lone dwarf stays one.
  const std::vector<std::pair<int, int>> line = {{10, 3}, {10, 4}, {10, 5}};
  const std::vector<std::pair<int, int>> six = {{5, 10}, {5, 11}, {6, 11}, {7, 12}, {8, 12}, {8, 13}};
  std::vector<std::pair<int, int>> pieces = line;
  pieces.insert(pieces.end(), six.begin(), six.end());
  pieces.push_back({2, 6});
  std::vector<int> sizes(kN * kN, -1);
  for (auto [r, c] : line) sizes[r * kN + c] = 3;
  for (auto [r, c] : six) sizes[r * kN + c] = 6;
  sizes[2 * kN + 6] = 1;
  check(GroupMap(*g.NewInitialState(Board(pieces, {{12, 7}}))) == sizes,
        "the group map: three, six and one, nothing else");
  pieces.push_back({9, 6});
  for (auto [r, c] : line) sizes[r * kN + c] = 4;
  sizes[9 * kN + 6] = 4;
  check(GroupMap(*g.NewInitialState(Board(pieces, {{12, 7}}))) == sizes,
        "control: a dwarf at (9,6) joins the line diagonally (four)");
  std::cout << (failures == 0 ? "ALL PASSED" : std::to_string(failures) + " FAILED") << std::endl;
  return failures == 0 ? 0 : 1;
}

struct ProbeResult {
  int64_t train = 0, test = 0, test_positives = 0;
  double auc = NAN;
};

// A logistic regression from `x` (samples x features) to `y`, trained on the rows
// with !test, scored on the rest. `shuffle`: the training labels permuted first.
ProbeResult Probe(torch::Tensor x, torch::Tensor y, torch::Tensor test, int iters,
                  bool shuffle, uint64_t seed) {
  ProbeResult r;
  torch::Tensor xtr = x.index({~test}), xte = x.index({test});
  torch::Tensor ytr = y.index({~test}).to(torch::kFloat), yte = y.index({test});
  r.train = xtr.size(0);
  r.test = xte.size(0);
  r.test_positives = yte.sum().item<int64_t>();
  if (r.train == 0 || r.test == 0) return r;
  if (shuffle) {
    torch::manual_seed(seed);
    ytr = ytr.index({torch::randperm(ytr.size(0))});
  }
  const torch::Tensor mean = xtr.mean(0), sd = xtr.std(0).clamp_min(1e-6);
  xtr = (xtr - mean) / sd;
  xte = (xte - mean) / sd;
  torch::Tensor w = torch::zeros({x.size(1)}, torch::requires_grad());
  torch::Tensor b = torch::zeros({1}, torch::requires_grad());
  torch::optim::Adam optimizer({w, b}, torch::optim::AdamOptions(0.05));
  for (int i = 0; i < iters; ++i) {
    optimizer.zero_grad();
    torch::Tensor loss =
        torch::binary_cross_entropy_with_logits(torch::mv(xtr, w) + b, ytr) +
        1e-4 * w.pow(2).sum();
    loss.backward();
    optimizer.step();
  }
  torch::NoGradGuard no_grad;
  torch::Tensor scores = (torch::mv(xte, w) + b).contiguous();
  std::vector<float> s(scores.data_ptr<float>(), scores.data_ptr<float>() + scores.numel());
  torch::Tensor labels = yte.to(torch::kBool).contiguous();
  std::vector<bool> l(labels.numel());
  for (int64_t i = 0; i < labels.numel(); ++i) l[i] = labels.data_ptr<bool>()[i];
  r.auc = Auc(s, l);
  return r;
}

// Per square, the channels of `planes` (positions x C x kN x kN) in the window x
// window squares around it (zero beyond the board): positions*kN*kN x C*window^2.
torch::Tensor PerSquare(torch::Tensor planes, int window) {
  const int64_t n = planes.size(0);
  if (window > 1) {
    const int pad = window / 2;
    torch::Tensor padded = torch::constant_pad_nd(planes, {pad, pad, pad, pad}, 0);
    std::vector<torch::Tensor> shifted;
    for (int dr = 0; dr < window; ++dr) {
      for (int dc = 0; dc < window; ++dc) {
        shifted.push_back(padded.slice(2, dr, dr + kN).slice(3, dc, dc + kN));
      }
    }
    planes = torch::cat(shifted, 1);
  }
  return planes.permute({0, 2, 3, 1}).reshape({n * kN * kN, planes.size(1)});
}

}  // namespace

// The tactical planes against the maps (see the header): returns the failures.
int PlanesTest(int games, uint64_t seed, const std::string& logs, int last) {
  static_assert(kLongMove == az::kLongMove, "the planes' long move is the probe's");
  std::shared_ptr<const open_spiel::Game> game =
      open_spiel::LoadGame("thud(max_turns=1000000,max_turns_without_capture=1000000)");
  std::mt19937 rng(seed);
  constexpr int kPlanes = az::kNumTacticalPlanes;
  auto plane_name = [](int p) -> std::string {
    if (p == az::kCaptureSafeLands) return "capture_safe_lands";
    if (p == az::kCaptureCostlyLands) return "capture_costly_lands";
    if (p == az::kThreatNext) return "threat_next";
    if (p == az::kForkNext) return "fork_next";
    return absl::StrCat("long_unsafe_", p - az::LongUnsafePlane(0));
  };
  // Each plane's expected value at a square from the maps.
  auto expected = [](const std::vector<int>& exchange, const std::vector<std::vector<int>>& longs,
                     const ThreatMaps& threats, int plane, int square) {
    if (plane == az::kCaptureSafeLands) return exchange[square] == 0;
    if (plane == az::kCaptureCostlyLands) return exchange[square] == 1;
    if (plane == az::kThreatNext) return threats.next[square] == 1;
    if (plane == az::kForkNext) return threats.fork[square] == 1;
    return longs[plane - az::LongUnsafePlane(0)][square] == 0;
  };
  std::vector<int64_t> ones(kPlanes, 0), positions_with(kPlanes, 0), mismatches(kPlanes, 0);
  int64_t positions = 0, control_positions = 0, control_disagree = 0;
  double with_seconds = 0, without_seconds = 0;
  std::array<double, 4> part_seconds{};
  std::vector<float> observation;
  struct Maps {
    std::vector<int> exchange;
    std::vector<std::vector<int>> longs;
    ThreatMaps threats;
  };
  // The games: random ones, or with logs= the last `last` self-play games of each logged actor.
  std::vector<std::vector<std::string>> logged;
  if (!logs.empty()) {
    std::vector<std::string> paths;
    for (const auto& entry : std::filesystem::directory_iterator(logs)) {
      const std::string name = entry.path().filename().string();
      if (absl::StartsWith(name, "log-actor-")) paths.push_back(entry.path().string());
    }
    std::sort(paths.begin(), paths.end());
    for (const std::string& path : paths) {
      std::vector<std::string> lines;
      std::ifstream in(path);
      for (std::string line; std::getline(in, line);) {
        if (absl::StrContains(line, "Actions: ") && !absl::StrContains(line, "Opponent:")) {
          lines.push_back(line.substr(line.find("Actions: ") + 9));
        }
      }
      for (int i = std::max<int>(0, lines.size() - last); i < lines.size(); ++i) {
        logged.push_back(absl::StrSplit(lines[i], ' ', absl::SkipEmpty()));
      }
    }
    games = logged.size();
  }
  for (int g = 0; g < games; ++g) {
    std::unique_ptr<State> state = game->NewInitialState();
    std::vector<float> previous_planes;
    const int plies = logs.empty() ? 300 : logged[g].size();
    for (int ply = 0; ply < plies && !state->IsTerminal(); ++ply) {
      observation = state->ObservationTensor();
      std::vector<float> planes, plain;
      const auto t0 = std::chrono::steady_clock::now();
      az::AppendFeaturePlanes(observation, &planes, /*tactics=*/true);
      const auto t1 = std::chrono::steady_clock::now();
      az::AppendFeaturePlanes(observation, &plain);
      const auto t2 = std::chrono::steady_clock::now();
      with_seconds += std::chrono::duration<double>(t1 - t0).count();
      without_seconds += std::chrono::duration<double>(t2 - t1).count();
      {  // Each part's time, into a scratch buffer.
        namespace fi = az::features_internal;
        const fi::Board board(observation);
        std::vector<float> scratch(az::kNumFeaturePlanesWithTactics * kN * kN);
        auto at = [&](int plane, int r, int c) -> float& {
          return scratch[(plane * kN + r) * kN + c];
        };
        fi::OnOffer on_offer;
        const auto p0 = std::chrono::steady_clock::now();
        fi::FindOnOffer(board, &on_offer);
        const auto p1 = std::chrono::steady_clock::now();
        fi::ExchangePlanes(board, on_offer, at);
        const auto p2 = std::chrono::steady_clock::now();
        fi::LongMovePlanes(board, at);
        const auto p3 = std::chrono::steady_clock::now();
        fi::ThreatPlanes(board, on_offer, at);
        const auto p4 = std::chrono::steady_clock::now();
        part_seconds[0] += std::chrono::duration<double>(p1 - p0).count();
        part_seconds[1] += std::chrono::duration<double>(p2 - p1).count();
        part_seconds[2] += std::chrono::duration<double>(p3 - p2).count();
        part_seconds[3] += std::chrono::duration<double>(p4 - p3).count();
      }
      SPIEL_CHECK_EQ(planes.size(), az::kNumFeaturePlanesWithTactics * kN * kN);
      SPIEL_CHECK_TRUE(std::equal(plain.begin(), plain.end(), planes.begin()));
      const Maps maps{ExchangeMap(*game, *state), LongSafeMaps(*game, *state),
                      ThreatNextMaps(*game, *state)};
      ++positions;
      for (int p = 0; p < kPlanes; ++p) {
        const int plane = az::kNumFeaturePlanes + p;
        bool any = false;
        for (int square = 0; square < kN * kN; ++square) {
          const float v = planes[plane * kN * kN + square];
          SPIEL_CHECK_TRUE(v == 0.0f || v == 1.0f);
          ones[p] += v == 1.0f;
          any |= v == 1.0f;
          if ((v == 1.0f) != expected(maps.exchange, maps.longs, maps.threats, plane, square)) {
            if (mismatches[p] < 3) {
              std::cout << absl::StrFormat("MISMATCH %s at (%d,%d): plane %g\n%s\n",
                                           plane_name(plane), square / kN, square % kN, v,
                                           state->ToString());
            }
            ++mismatches[p];
          }
        }
        positions_with[p] += any;
      }
      // The control: the previous position's planes against these maps.
      if (!previous_planes.empty()) {
        bool disagree = false;
        for (int p = 0; p < kPlanes && !disagree; ++p) {
          const int plane = az::kNumFeaturePlanes + p;
          for (int square = 0; square < kN * kN && !disagree; ++square) {
            disagree = (previous_planes[plane * kN * kN + square] == 1.0f) !=
                       expected(maps.exchange, maps.longs, maps.threats, plane, square);
          }
        }
        ++control_positions;
        control_disagree += disagree;
      }
      previous_planes = planes;
      if (logs.empty()) {
        const std::vector<Action> legal = state->LegalActions();
        state->ApplyAction(legal[rng() % legal.size()]);
      } else {
        state->ApplyAction(Find(*state, logged[g][ply]));
      }
    }
  }
  int failures = 0;
  for (int p = 0; p < kPlanes; ++p) {
    const int plane = az::kNumFeaturePlanes + p;
    // At least 50 positions with a one in this plane, so that the comparison means something.
    const bool ok = mismatches[p] == 0 && positions_with[p] >= 50;
    failures += !ok;
    std::cout << absl::StrFormat(
        "%s %s: %d squares set over %d positions (%d with any), %d mismatches\n",
        ok ? "PASS" : "FAIL", plane_name(plane), ones[p], positions, positions_with[p],
        mismatches[p]);
  }
  const bool control_ok = control_disagree > control_positions / 2;
  failures += !control_ok;
  std::cout << absl::StrFormat(
      "%s control: a position's planes against the maps of the position a ply later disagree on "
      "%d of %d positions (must be more than half)\n",
      control_ok ? "PASS" : "FAIL", control_disagree, control_positions);
  std::cout << absl::StrFormat(
      "time: the 50 planes %.2f us a position, with the tactical planes %.2f us (%d positions)\n",
      1e6 * without_seconds / positions, 1e6 * with_seconds / positions, positions);
  std::cout << absl::StrFormat(
      "time by part: the captures on offer %.2f us, the exchange %.2f, the long moves %.2f, the "
      "threats %.2f\n", 1e6 * part_seconds[0] / positions, 1e6 * part_seconds[1] / positions,
      1e6 * part_seconds[2] / positions, 1e6 * part_seconds[3] / positions);
  std::cout << (failures ? "FAILED" : "all passed") << std::endl;
  return failures ? 1 : 0;
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    const size_t eq = arg.find('=');
    if (eq == std::string::npos) open_spiel::SpielFatalError("Expected key=value: " + arg);
    args[arg.substr(0, eq)] = arg.substr(eq + 1);
  }
  auto get = [&](const std::string& k, const std::string& d) {
    return args.count(k) ? args[k] : d;
  };
  const std::string logs = get("logs", ""), nets = get("nets", "");
  const int last = std::stoi(get("last", "3")), max_positions = std::stoi(get("max", "4000"));
  const int iters = std::stoi(get("iters", "400"));
  const uint64_t seed = std::stoull(get("seed", "1"));
  if (get("self_test", "0") == "1") return SelfTest(*open_spiel::LoadGame("thud"));
  if (get("planes_test", "0") == "1") {
    return PlanesTest(std::stoi(get("games", "200")), seed, logs, last);
  }
  if (logs.empty() || nets.empty()) {
    std::cerr << "Usage: az_feature_probe logs=RUN_DIR nets=NAME=DIR:STEP,... [...]"
              << std::endl;
    return 1;
  }
  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame("thud");

  // Positions from each logged actor's last self-play games, with their game.
  std::vector<std::unique_ptr<State>> all;
  std::vector<int> all_games;
  std::vector<std::string> paths;
  for (const auto& entry : std::filesystem::directory_iterator(logs)) {
    const std::string name = entry.path().filename().string();
    if (absl::StartsWith(name, "log-actor-")) paths.push_back(entry.path().string());
  }
  std::sort(paths.begin(), paths.end());
  int games = 0;
  for (const std::string& path : paths) {
    std::vector<std::string> lines;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
      if (absl::StrContains(line, "Actions: ") && !absl::StrContains(line, "Opponent:")) {
        lines.push_back(line);
      }
    }
    for (int i = std::max<int>(0, lines.size() - last); i < lines.size(); ++i, ++games) {
      const std::string actions = lines[i].substr(lines[i].find("Actions: ") + 9);
      std::unique_ptr<State> state = game->NewInitialState();
      for (absl::string_view move : absl::StrSplit(actions, ' ', absl::SkipEmpty())) {
        if (state->IsTerminal()) break;
        all.push_back(state->Clone());
        all_games.push_back(games);
        state->ApplyAction(Find(*state, std::string(move)));
      }
    }
  }
  // An even sample.
  std::vector<int> chosen;
  for (int i = 0; i < all.size(); ++i) {
    if (all.size() > max_positions &&
        i * static_cast<int64_t>(max_positions) / all.size() ==
            (i + 1) * static_cast<int64_t>(max_positions) / all.size()) {
      continue;
    }
    chosen.push_back(i);
  }
  const int64_t n = chosen.size();
  std::cerr << absl::StrFormat("%d self-play games, %d positions, %d probed\n", games,
                               all.size(), n);

  // Inputs, feature planes, squares and the test split (every third game).
  std::vector<VPNetModel::InferenceInputs> inputs;
  std::vector<float> features;
  std::vector<uint8_t> is_test;
  for (int i : chosen) {
    const State& s = *all[i];
    inputs.push_back({s.LegalActions(), s.ObservationTensor()});
    az::AppendFeaturePlanes(inputs.back().observations, &features);
    is_test.push_back(all_games[i] % 3 == 0);
  }
  std::vector<float> observations;
  for (const auto& in : inputs) {
    observations.insert(observations.end(), in.observations.begin(), in.observations.end());
  }
  const torch::Tensor obs =
      torch::from_blob(observations.data(), {n, thud::kNumObservationPlanes, kN, kN})
          .clone();
  const torch::Tensor feat =
      torch::from_blob(features.data(), {n, az::kNumFeaturePlanes, kN, kN}).clone();
  const torch::Tensor dwarf = obs.select(1, thud::kDwarfPlane) > 0.5;
  const torch::Tensor troll = obs.select(1, thud::kTrollPlane) > 0.5;
  const torch::Tensor empty = obs.select(1, thud::kEmptyPlane) > 0.5;
  const torch::Tensor test =
      torch::from_blob(is_test.data(), {n, 1, 1}, torch::kUInt8).clone().to(torch::kBool)
          .expand({n, kN, kN}).reshape({n * kN * kN});

  // The facts: name, label plane, the squares it concerns, labels shuffled.
  struct Fact {
    std::string name;
    torch::Tensor label, squares;
    bool shuffle;
  };
  const char* kDirections[] = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"};
  // The facts, from the 50 planes (2026-10-11; first run on the 20 planes of 2026-10-08,
  // which stated the same facts): takeable and danger are each map on the pieces and on
  // the empty squares; a capturing hurl (troll move) in direction d is any of that
  // direction's move planes on a dwarf (troll).
  const torch::Tensor lands_near = feat.select(1, az::kTrollLandsNear) > 0;
  const torch::Tensor hurl_lands = feat.select(1, az::kHurlLands) > 0;
  std::vector<Fact> facts = {
      {"control_dwarf_here", dwarf, dwarf | troll | empty, false},
      {"control_dwarf_danger_shuffled", lands_near, empty, true},
      {"dwarf_takeable", lands_near, dwarf, false},
      {"troll_takeable", hurl_lands, troll, false},
      {"dwarf_danger", lands_near, empty, false},
      {"troll_danger", hurl_lands, empty, false},
  };
  std::vector<torch::Tensor> captures_toward;  // Per direction: any move plane nonzero.
  for (int d = 0; d < thud::kNumDirections; ++d) {
    torch::Tensor any = torch::zeros_like(dwarf);
    for (int k = 1; k <= az::MaxCaptureDistance(d); ++k) {
      any = any | (feat.select(1, az::MovePlane(d, k)) > 0);
    }
    captures_toward.push_back(any);
  }
  for (int d = 0; d < thud::kNumDirections; ++d) {
    facts.push_back({absl::StrCat("hurl_", kDirections[d]), captures_toward[d], dwarf, false});
  }
  for (int d = 0; d < thud::kNumDirections; ++d) {
    facts.push_back({absl::StrCat("troll_capture_", kDirections[d]), captures_toward[d], troll,
                     false});
  }
  // The exchange fact (2026-11-26; the header): on the landing squares of the troll captures
  // on offer, whether the attack is costly; its control the labels shuffled.
  std::vector<int> exchange;
  exchange.reserve(n * kN * kN);
  for (int i : chosen) {
    const std::vector<int> m = ExchangeMap(*game, *all[i]);
    exchange.insert(exchange.end(), m.begin(), m.end());
  }
  const torch::Tensor exchange_map =
      torch::from_blob(exchange.data(), {n, kN, kN}, torch::kInt).clone();
  const torch::Tensor landing = exchange_map >= 0, costly = exchange_map == 1;
  facts.push_back({"exchange_costly", costly, landing, false});
  facts.push_back({"control_exchange_shuffled", costly, landing, true});
  const int64_t landings = landing.sum().item<int64_t>();
  std::cerr << absl::StrFormat("the exchange fact: %d landing squares, %.3f of them costly\n",
                               landings, landings ? costly.sum().item<double>() / landings : 0.0);
  // A fact's baseline: the input itself in the 5 x 5 squares around each of its squares, the
  // control's labels shuffled 5 times (as each network's probes are).
  const torch::Tensor padded = torch::constant_pad_nd(torch::cat({obs, feat}, 1), {2, 2, 2, 2}, 0);
  const torch::Tensor windows =
      padded.unfold(2, 5, 1).unfold(3, 5, 1).permute({0, 2, 3, 1, 4, 5});  // n x kN x kN x C x 5 x 5
  auto input_baseline = [&](const std::string& fact, const torch::Tensor& label,
                            const torch::Tensor& squares, bool shuffle) {
    const int64_t count = squares.sum().item<int64_t>();
    if (count == 0) return;  // No square the fact concerns (a short game's log).
    const torch::Tensor where = squares.nonzero();  // count x 3: position, row, column
    const torch::Tensor x =
        windows.index({where.select(1, 0), where.select(1, 1), where.select(1, 2)})
            .reshape({count, -1});
    const torch::Tensor y = label.index({squares});
    const torch::Tensor t = test.reshape({n, kN, kN}).index({squares});
    std::vector<double> aucs;
    ProbeResult r;
    for (int k = 0; k < (shuffle ? 5 : 1); ++k) {
      r = Probe(x, y, t, iters, shuffle, seed + k);
      aucs.push_back(r.auc);
    }
    const double mean = std::accumulate(aucs.begin(), aucs.end(), 0.0) / aucs.size();
    std::cout << absl::StrFormat(
                     "{\"net\": \"input\", \"place\": \"input\", \"fact\": \"%s\", "
                     "\"train\": %d, \"test\": %d, \"test_positives\": %d, "
                     "\"auc\": %s, \"auc_min\": %s, \"auc_max\": %s}",
                     fact, r.train, r.test, r.test_positives, Json4(mean),
                     Json4(*std::min_element(aucs.begin(), aucs.end())),
                     Json4(*std::max_element(aucs.begin(), aucs.end())))
              << std::endl;
  };
  input_baseline("exchange_costly", costly, landing, false);
  input_baseline("control_exchange_shuffled", costly, landing, true);

  // Step (b)'s rest (2026-11-27; the header): the trap fact at the threatened trolls, the
  // long-move facts at the dwarfs with a long move, a fact a direction.
  std::vector<int> traps, longs[thud::kNumDirections];
  traps.reserve(n * kN * kN);
  for (int i : chosen) {
    const std::vector<int> t = TrapMap(*game, *all[i]);
    traps.insert(traps.end(), t.begin(), t.end());
    const std::vector<std::vector<int>> l = LongSafeMaps(*game, *all[i]);
    for (int d = 0; d < thud::kNumDirections; ++d) longs[d].insert(longs[d].end(), l[d].begin(), l[d].end());
  }
  const torch::Tensor trap_map = torch::from_blob(traps.data(), {n, kN, kN}, torch::kInt).clone();
  const torch::Tensor threatened = trap_map >= 0, trapped = trap_map == 1;
  const int64_t threats = threatened.sum().item<int64_t>();
  if (threats > 0) {
    facts.push_back({"troll_trapped", trapped, threatened, false});
    facts.push_back({"control_trap_shuffled", trapped, threatened, true});
  }
  std::cerr << absl::StrFormat("the trap fact: %d threatened trolls, %.3f of them trapped\n", threats,
                               threats ? trapped.sum().item<double>() / threats : 0.0);
  input_baseline("troll_trapped", trapped, threatened, false);
  input_baseline("control_trap_shuffled", trapped, threatened, true);
  int most = 0;
  int64_t most_count = -1;
  std::vector<torch::Tensor> long_safe, long_squares;
  for (int d = 0; d < thud::kNumDirections; ++d) {
    const torch::Tensor m = torch::from_blob(longs[d].data(), {n, kN, kN}, torch::kInt).clone();
    long_squares.push_back(m >= 0);
    long_safe.push_back(m == 1);
    const int64_t count = long_squares[d].sum().item<int64_t>();
    std::cerr << absl::StrFormat("the long-move fact %s: %d dwarfs, %.3f of their longest moves safe\n",
                                 kDirections[d], count,
                                 count ? long_safe[d].sum().item<double>() / count : 0.0);
    if (count > most_count) most = d, most_count = count;
    if (count == 0) continue;
    facts.push_back({absl::StrCat("long_safe_", kDirections[d]), long_safe[d], long_squares[d], false});
    input_baseline(absl::StrCat("long_safe_", kDirections[d]), long_safe[d], long_squares[d], false);
  }
  if (most_count > 0) facts.push_back({"control_long_shuffled", long_safe[most], long_squares[most], true});
  input_baseline("control_long_shuffled", long_safe[most], long_squares[most], true);
  std::cerr << "the long-move fact's control on direction " << kDirections[most] << std::endl;

  // The 2026-11-29 facts (the header): threats a move ahead at the dwarfs no capture takes now,
  // and the dwarfs' group sizes.
  std::vector<int> nexts, shoves, forks, groups;
  for (std::vector<int>* v : {&nexts, &shoves, &forks, &groups}) v->reserve(n * kN * kN);
  for (int i : chosen) {
    const ThreatMaps t = ThreatNextMaps(*game, *all[i]);
    nexts.insert(nexts.end(), t.next.begin(), t.next.end());
    shoves.insert(shoves.end(), t.shove.begin(), t.shove.end());
    forks.insert(forks.end(), t.fork.begin(), t.fork.end());
    const std::vector<int> g = GroupMap(*all[i]);
    groups.insert(groups.end(), g.begin(), g.end());
  }
  auto as_map = [&](std::vector<int>& v) {
    return torch::from_blob(v.data(), {n, kN, kN}, torch::kInt).clone();
  };
  const torch::Tensor next_map = as_map(nexts), group_map = as_map(groups);
  const torch::Tensor quiet_dwarfs = next_map >= 0, grouped = group_map >= 1;
  const int64_t quiet_count = quiet_dwarfs.sum().item<int64_t>();
  std::vector<Fact> later = {
      {"dwarf_threat_next", next_map == 1, quiet_dwarfs, false},
      {"dwarf_threat_next_shove", as_map(shoves) == 1, quiet_dwarfs, false},
      {"dwarf_fork_next", as_map(forks) == 1, quiet_dwarfs, false},
      {"control_threat_shuffled", next_map == 1, quiet_dwarfs, true},
      {"dwarf_group_ge3", group_map >= 3, grouped, false},
      {"dwarf_group_ge6", group_map >= 6, grouped, false},
      {"dwarf_group_ge12", group_map >= 12, grouped, false},
      {"control_group_shuffled", group_map >= 6, grouped, true},
  };
  for (const Fact& f : later) {
    const int64_t count = f.squares.sum().item<int64_t>();
    std::cerr << absl::StrFormat("the fact %s: %d squares, %.3f of them positive\n", f.name, count,
                                 count ? (f.label & f.squares).sum().item<double>() / count : 0.0);
    if (count == 0) continue;
    facts.push_back(f);
    input_baseline(f.name, f.label, f.squares, f.shuffle);
  }
  std::cerr << absl::StrFormat("the threat facts: %d dwarfs no capture takes now\n", quiet_count);

  for (absl::string_view spec : absl::StrSplit(nets, ',', absl::SkipEmpty())) {
    const size_t eq = spec.find('='), colon = spec.rfind(':');
    const std::string name(spec.substr(0, eq));
    const std::string dir(spec.substr(eq + 1, colon - eq - 1));
    const std::string step(spec.substr(colon + 1));
    VPNetModel model(*game, dir, "vpnet.pb", "/cpu:0");
    if (step != "random") model.LoadCheckpoint(std::stoi(step));

    std::vector<torch::Tensor> torso, policy;
    double worst = 0;  // The largest difference from Inference's outputs.
    for (int64_t start = 0; start < n; start += 256) {
      std::vector<VPNetModel::InferenceInputs> batch(
          inputs.begin() + start, inputs.begin() + std::min<int64_t>(n, start + 256));
      std::vector<torch::Tensor> a = model.Activations(batch);
      torso.push_back(a[0]);
      policy.push_back(a[1]);
      if (start == 0) {
        std::vector<VPNetModel::InferenceOutputs> out = model.Inference(batch);
        for (int b = 0; b < batch.size(); ++b) {
          worst = std::max(worst, std::abs(out[b].value - a[2][b][0].item<double>()));
          for (const auto& [action, p] : out[b].policy) {
            worst = std::max(worst, std::abs(p - a[3][b][action].item<double>()));
          }
        }
      }
    }
    std::cerr << absl::StrFormat("%s: activations' outputs differ from Inference's by %g "
                                 "at most (first batch)\n",
                                 name, worst);
    if (worst > 1e-5) open_spiel::SpielFatalError("Activations do not match Inference");

    const torch::Tensor torso_x = PerSquare(torch::cat(torso, 0), 1);
    const torch::Tensor policy_all = torch::cat(policy, 0);
    // The linear head's 2 planes in a 5 x 5 window; the convolutional head's hidden layer at
    // the square (2026-11-26).
    const torch::Tensor policy_x = PerSquare(policy_all, policy_all.size(1) > 2 ? 1 : 5);
    for (const Fact& f : facts) {
      const torch::Tensor squares = f.squares.reshape({n * kN * kN});
      const torch::Tensor y = f.label.reshape({n * kN * kN}).index({squares});
      const torch::Tensor t = test.index({squares});
      for (const auto& [place, x] : {std::pair{"torso", torso_x}, {"policy", policy_x}}) {
        // A shuffled control: 5 shuffles, their mean (and range) reported.
        std::vector<double> aucs;
        ProbeResult r;
        for (int k = 0; k < (f.shuffle ? 5 : 1); ++k) {
          r = Probe(x.index({squares}), y, t, iters, f.shuffle, seed + k);
          aucs.push_back(r.auc);
        }
        const double mean = std::accumulate(aucs.begin(), aucs.end(), 0.0) / aucs.size();
        std::cout << absl::StrFormat(
                         "{\"net\": \"%s\", \"place\": \"%s\", \"fact\": \"%s\", "
                         "\"train\": %d, \"test\": %d, \"test_positives\": %d, "
                         "\"auc\": %s, \"auc_min\": %s, \"auc_max\": %s}",
                         name, place, f.name, r.train, r.test, r.test_positives, Json4(mean),
                         Json4(*std::min_element(aucs.begin(), aucs.end())),
                         Json4(*std::max_element(aucs.begin(), aucs.end())))
                  << std::endl;
      }
    }
  }
  return 0;
}

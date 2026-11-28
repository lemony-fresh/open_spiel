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

#ifndef THUD_AZ_MATERIAL_SEARCH_H_
#define THUD_AZ_MATERIAL_SEARCH_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "open_spiel/games/thud/thud.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace thud_az {

// The evaluation a MaterialSearch scores its leaves with. Only kMaterial today: the
// battle's own score, the dwarfs left less 4 per troll left, from the side to move's view —
// which is also what a finished battle returns (thud.cc, Returns). A positional
// evaluation, if one is added, gets its own entry, and the search then runs without the
// frontier rule below, which is exact only for kMaterial.
enum class Evaluation { kMaterial };

// The threat term at the frontier (2026-11-04; thud/PLAN.md, *The teacher's finer
// evaluation*). The frontier rule stands in for the last ply with a scan of the best capture;
// what the opponent could take after it stays unseen. With a threat term the frontier also
// scans T, the most points the opponent could capture against the side to move there if it
// were the opponent's move (ThudState::BestCaptureFor), and a node there is worth the better
// of its best quiet move, estimated as its material less w x T (w the side's weight; no
// threat if the move ends the battle), and its captures:
//   kScan      the best capture's gain, less w x T (none if the move ends the battle);
//   kCaptures  each capture applied and the opponent's best capture after it scanned and
//              counted in full: depth 6's exact value for those lines (as chess's quiescence
//              search looks at captures alone at the horizon).
// kOff: the material frontier rule, today's search, bit for bit.
enum class Threat { kOff, kScan, kCaptures };

// Alpha-beta search of Thud to a fixed depth for exact values (2026-10-23; thud/PLAN.md,
// the GPU checklist, item 3: kickstarting's teacher, AlphaBetaPlayer::Scores), on the
// game's own state, made and unmade in place (ThudState::UndoAction). Its values are the
// minimax values OpenSpiel's alpha-beta finds (algorithms/minimax.h) — only the order the
// moves are tried in, and so how much is pruned, differs (teacher_identity_test).
//
// The frontier rule, for kMaterial only: one ply above the leaves only captures change the
// score — a quiet move keeps the material, and a battle that ends keeps it too — so a node
// there is worth its material plus its best capture's gain: its material is a lower bound
// (a cut-off as soon as it reaches beta, with no move generated), and otherwise the best
// capture is found without generating moves (ThudState::BestCapture), none applied. The
// rule depends on the evaluation, so it is tied to it: Evaluate() is the only place the
// leaves are scored, and the rule runs only for Evaluation::kMaterial. In builds with
// assertions on (the tests', without NDEBUG), every 16th frontier node is also searched in
// full — every move applied, each child scored by Evaluate(), or by the game's own return if
// the battle ends — and must agree (exactly, or as the bound it returned): an evaluation
// that stops being material alone, or a capture BestCapture misses, fails every test that
// searches.
//
// Above the frontier, moves are tried captures first (the largest gain first) if
// `captures_first`, then the killer moves of that depth (the last two quiet moves that cut
// off there) if `killers`, then in the game's order — after the transposition table's move.
// Tried and dropped (2026-10-27): principal-variation search — every move after a node's
// first searched with a null window first — changed the nodes by +2.6% (dwarfs) and -6.6%
// (trolls) at depth 5 and +14% for the dwarfs at depth 4 (60 positions a side of run R6).
//
// The root window (2026-10-27; Scores' `margin`): with a margin m > 0, each root move after
// the first is searched only far enough to show it is m or more points below the best so
// far. Every move within m - 1 points of the best gets its exact score; the others get an
// upper bound at most best - m (fail-soft: at least their true score). At m = 1 only the
// best moves are exact and nothing else ranks with them: the teacher's choice as a player
// (AlphaBetaPlayer::ChooseByScores) is that of exact scores, from 0.61 of the nodes at
// depth 5 for the trolls, 0.57 for the dwarfs (60 positions a side of run R6). For
// kickstarting's policy, a softmax over the scores at T = 0.25 that gives a bounded move at
// most e^(-4m) of a best move's weight, m = 3 (kTeacherRootMargin) would change the policy
// by at most 0.16% of its mass (the worst of 60 dwarf positions of run R7 at depth 5; 0.004%
// on average) but saves little: 1.4% of the dwarfs' nodes at depth 5, 12% of the trolls'
// at depth 4 — so the trainer's --kickstart_root_margin stays 0. At depth 6 the gain is no
// larger (24 positions a side: the dwarfs' nodes 0.984 at m = 3, 0.855 at m = 1; the
// trolls' 0.77 and 0.45).
class MaterialSearch {
 public:
  // The teacher's table (AlphaBetaPlayer::Scores, one a thread): 4 MB.
  static constexpr int kTeacherTableBits = 18;
  // The smallest root window kickstarting's policy could take (above; az_teacher_stats' gap
  // line, 2026-10-27: at 2 the bound reached 10% of the policy in one of 60 dwarf positions,
  // at 3 0.16%).
  static constexpr int kTeacherRootMargin = 3;

  explicit MaterialSearch(Evaluation evaluation = Evaluation::kMaterial,
                          bool captures_first = true, bool killers = true, int table_bits = 0)
      : evaluation_(evaluation), captures_first_(captures_first), killers_on_(killers) {
    SPIEL_CHECK_GE(table_bits, 0);
    SPIEL_CHECK_LE(table_bits, 28);
    if (table_bits > 0) {
      table_.resize(size_t{1} << table_bits);
      table_mask_ = table_.size() - 1;
    }
  }

  // The threat term (Threat, above) with the weight w for each side at the frontier, in
  // points per point threatened ({dwarfs, trolls}); kOff, the default, with no weights.
  // Values inside the search are then in hundredths of a point; with kOff in points, as
  // before. Clears the table, whose values depend on it.
  void SetThreat(Threat threat, std::array<double, 2> weights = {0, 0}) {
    SPIEL_CHECK_TRUE(threat != Threat::kOff || (weights[0] == 0 && weights[1] == 0));
    for (double w : weights) SPIEL_CHECK_TRUE(w >= 0 && w <= 1);
    threat_ = threat;
    threat_weights_ = weights;
    unit_ = threat == Threat::kOff ? 1 : kThreatUnit;
    // The frontier's penalty by the opponent's best capture (2026-11-27, a speed-up: no llround
    // a node): ThreatFrontier's lround(w x T) with T = count x the side's piece value, the same
    // expression, so the same values.
    for (Player me : {thud::kDwarfPlayer, thud::kTrollPlayer}) {
      const int mine = (me == thud::kDwarfPlayer ? thud::kDwarfValue : thud::kTrollValue) * unit_;
      for (int count = 0; count < kPenaltyCounts; ++count) {
        const int threat = count * mine;
        penalty_[me][count] = static_cast<int>(std::lround(threat_weights_[me] * threat));
      }
    }
    // The bound's slack for `me` two plies above the leaves: the most the frontier side's penalty
    // can add to `me`'s value — its weight times the most of its pieces one move of `me` takes
    // (7 dwarfs: of a landing square's 8 neighbours one is on the troll's path; 1 troll).
    for (Player me : {thud::kDwarfPlayer, thud::kTrollPlayer}) {
      const Player them = 1 - me;
      bound_slack_[me] = penalty_[them][them == thud::kDwarfPlayer ? 7 : 1];
    }
    std::fill(table_.begin(), table_.end(), Entry{});
  }
  Threat threat() const { return threat_; }

  // Every legal action's value, in points for the side to move at `state`, searched
  // `depth` plies (the move itself the first): the material after the move at depth 1, after
  // the best reply at depth 2, ... In LegalActions() order. With `margin` > 0 (the root
  // window, above) the moves m or more points below the best get an upper bound instead,
  // at most best - m; 0: every score exact.
  std::vector<double> Scores(const State& state, int depth, int margin = 0) {
    SPIEL_CHECK_GE(depth, 1);
    SPIEL_CHECK_LT(depth, kMaxDepth);
    SPIEL_CHECK_GE(margin, 0);
    active_ = features_.automatic ? Automatic(depth, margin) : features_;
    ResetOrdering();
    // Features::iterative: the shallower searches first, their scores dropped (they leave the
    // table's moves and the killers behind).
    if (active_.iterative) {
      for (int d = 2; d < depth; ++d) RootScores(state, d, margin);
    }
    return RootScores(state, depth, margin);
  }

 private:
  // The killers, and with the features on their history counts and countermoves, cleared.
  void ResetOrdering() {
    for (auto& k : killer_moves_) k = {kInvalidAction, kInvalidAction};
    if (active_.history) {
      for (auto& h : history_) h.assign(thud::kNumDistinctActions, 0);
    }
    if (active_.countermoves) countermove_.assign(thud::kNumDistinctActions, kInvalidAction);
  }

  // Scores' search at one depth.
  std::vector<double> RootScores(const State& state, int depth, int margin) {
    std::unique_ptr<State> copy = state.Clone();
    auto& s = down_cast<thud::ThudState&>(*copy);
    const Player me = s.CurrentPlayer();
    const auto& game = down_cast<const thud::ThudGame&>(*s.GetGame());
    max_turns_ = game.max_turns();
    max_turns_without_capture_ = game.max_turns_without_capture();
    const std::vector<Action> legal = s.LegalActions();
    std::vector<double> scores(legal.size());
    // With a margin, the likely best moves first (the table's move for this position if it
    // has one, then captures), so that the window rises early; the scores stay in legal order.
    std::vector<Action> moves = legal;
    if (margin > 0) {
      Action table_move = kInvalidAction;
      if (!table_.empty()) {
        const uint64_t key = Key(s, depth);
        const Entry& entry = table_[key & table_mask_];
        if (entry.depth > 0 && entry.key == key) table_move = entry.move;
      }
      Order(s, depth, me, table_move, &moves);
    }
    if (root_index_.empty()) root_index_.resize(thud::kNumDistinctActions);
    for (size_t i = 0; i < legal.size(); ++i) root_index_[legal[i]] = i;
    int best = -kInfinity;
    for (Action action : moves) {
      s.ApplyAction(action);
      int value;
      if (s.IsTerminal() || depth == 1) {
        value = Evaluate(s, me);
      } else {
        const int alpha = margin > 0 && best > -kInfinity ? best - margin * unit_ : -kInfinity;
        value = -Search(&s, depth - 1, -kInfinity, -alpha, 1 - me);
      }
      s.UndoAction(me, action);
      scores[root_index_[action]] = static_cast<double>(value) / unit_;
      best = std::max(best, value);
    }
    return scores;
  }

 public:
  // The value of `state` for the side to move, searched `depth` plies (>= 1) with the window
  // (alpha, beta), fail-soft: a value at most alpha says the true one is at most it, one at
  // least beta that it is at least it, one in between is exact. For tests of the table's
  // bounds (teacher_identity_test, 6e).
  int Value(const State& state, int depth, int alpha, int beta) {
    SPIEL_CHECK_GE(depth, 1);
    SPIEL_CHECK_LT(depth, kMaxDepth);
    SPIEL_CHECK_LT(alpha, beta);
    SPIEL_CHECK_TRUE(threat_ == Threat::kOff);  // Values in points: the material search alone.
    std::unique_ptr<State> copy = state.Clone();
    auto& s = down_cast<thud::ThudState&>(*copy);
    const auto& game = down_cast<const thud::ThudGame&>(*s.GetGame());
    max_turns_ = game.max_turns();
    max_turns_without_capture_ = game.max_turns_without_capture();
    active_ = features_.automatic ? Automatic(depth, 0) : features_;
    ResetOrdering();
    return Search(&s, depth, alpha, beta, s.CurrentPlayer());
  }

  // Nodes visited, and nodes the table's value ended, since the last ResetNodes(), for
  // measurements and tests.
  int64_t nodes() const { return nodes_; }
  int64_t table_cutoffs() const { return table_cutoffs_; }
  void ResetNodes() {
    nodes_ = table_cutoffs_ = 0;
    measures_ = {};
  }

  // The move order's and the bound's measurement (2026-11-27; thud/PLAN.md
  // #plan-alphabeta-speed, step 1), off by default: the scores and the nodes are the same either
  // way (the bound below is only counted, never used). `interior`: the nodes whose moves were
  // generated; `cutoffs` the ones a move cut off, `first_cutoffs` by the first move tried. At the
  // nodes two plies above the leaves (`depth2`, their moves `depth2_moves`): `depth2_fail_low`
  // the ones that failed low, `depth2_bound` the ones whose bound — their material, their best
  // capture, and with a threat term the most the frontier's penalty could add — was at or below
  // alpha (each of those failed low: a node could end there without its moves, but the bound is
  // not yet shown exact where the frontier side has no quiet move).
  struct Measures {
    int64_t interior = 0, cutoffs = 0, first_cutoffs = 0;
    int64_t depth2 = 0, depth2_moves = 0, depth2_fail_low = 0, depth2_bound = 0;
    int64_t depth2_bound_broken = 0;  // The bound at or below alpha, the node not failing low.
    int64_t bound_fired = 0;          // With the bound on: the nodes it ended, their moves unmade.
    int64_t bound_guarded = 0;        // The bound at most alpha, but the guard declining it.
    int64_t etc_cutoffs = 0;          // Features::etc_depth: the nodes a child's entry ended.
    // ThreatFrontier's calls (`frontier`) and, of those with the threat scan's weight and a quiet
    // move, the ones where the window decides without the scan: the material at or below alpha
    // (`frontier_low`: the quiet value at most alpha) or, less the most the penalty can take, at or
    // above beta (`frontier_high`).
    int64_t frontier = 0, frontier_low = 0, frontier_high = 0;
    int64_t frontier_skipped = 0;  // Features::lazy_threat: the calls whose scan it spared.
    // kCaptures' captures at the frontier: those evaluated, the opponent's scan after one spared,
    // and the calls whose captures were not listed (lazy_threat).
    int64_t frontier_captures = 0, frontier_captures_spared = 0, frontier_loops_spared = 0;
  };
  void SetMeasure(bool on) { measure_ = on; }
  // The bound one ply above the frontier (2026-11-27; thud/PLAN.md #plan-alphabeta-speed, step
  // (iii); above, Measures): on by default — exact, the scores the same, fewer nodes; off gives
  // the search as before, bit for bit (its tests compare the two).
  void SetFrontierBound(bool on) { bound_on_ = on; }

  // The search's other exact speed-ups (2026-11-27; thud/PLAN.md #plan-alphabeta-speed), each
  // off by default until measured; every one changes only which moves are tried in what order
  // or what is pruned, never a score (search_features_test). `staged`: Order's order, each stage
  // listed only when needed (the same order, so the same nodes); `history`, `countermoves`,
  // `exchange_order` change the order and need `staged`; `pvs` principal-variation search below
  // the root; `etc_depth` > 0 enhanced transposition cutoffs at that depth and above;
  // `iterative` the root searched at depths 2, 3, ... first (the table and killers filled);
  // `lazy_threat` the threat term's scan at the frontier only where the window needs it
  // (ThreatFrontier).
  // `automatic` (the default): each Scores() picks them by its depth and margin (Automatic, the
  // rules measured on R8's positions, 2026-11-27); else the switches as set.
  struct Features {
    bool automatic = true;
    bool staged = false, pvs = false, history = false, countermoves = false;
    bool exchange_order = false, iterative = false, lazy_threat = false;
    int etc_depth = 0;
  };
  // The rules (thud/PLAN.md #plan-alphabeta-speed, the switches measured alone and combined on 16
  // frozen positions a setting): staged and countermoves always (the same nodes; ~1.05-1.16x);
  // principal-variation search for exact scores from depth 5 (the bound then acts at margin 0:
  // 0.13 of the nodes at depth 5) and for a margin from depth 6 (~1.2x; at depth 4 0.92x);
  // iterative deepening for exact scores from depth 5 alone (with PVS and countermoves 1.97x at
  // depth 5; at depth 4 and with a margin slower). The history heuristic (sorting eats its
  // savings), the exchange order (its check costs more than it saves) and enhanced transposition
  // cutoffs (~neutral) off. The lazy threat scan always (the re-profile: the scan skipped at 89-97%
  // of the frontier nodes where the dwarfs are the frontier side with a weight).
  static Features Automatic(int depth, int margin) {
    Features f;
    f.automatic = false;
    f.staged = f.countermoves = f.lazy_threat = true;
    f.pvs = (margin == 0 && depth >= 5) || depth >= 6;
    f.iterative = margin == 0 && depth >= 5;
    return f;
  }
  // No switch on (the search as before them; for tests and measurements).
  static Features None() {
    Features f;
    f.automatic = false;
    return f;
  }
  void SetFeatures(const Features& features) {
    SPIEL_CHECK_TRUE(features.automatic || features.staged ||
                     !(features.history || features.countermoves || features.exchange_order));
    features_ = features;
  }
  const Features& features() const { return features_; }
  const Measures& measures() const { return measures_; }

 private:
  static constexpr int kInfinity = 1 << 20;
  // The search's unit with a threat term: a hundredth of a point.
  static constexpr int kThreatUnit = 100;
  static constexpr int kMaxDepth = 16;

  // A table entry. `depth` 0: empty. Values are points (|value| <= 32 + 4 x 8; with a threat
  // term hundredths, |value| <= 6,400 + the threat's 700), actions below 19,800: 16 bits each.
  enum Bound : uint8_t { kExact, kLower, kUpper };
  struct Entry {
    uint64_t key = 0;
    int16_t value = 0;
    int16_t move = -1;
    int8_t depth = 0;
    Bound bound = kExact;
  };
  static_assert(sizeof(Entry) == 16, "an entry is 16 bytes");

  // The node's key: the board's hash, and near a battle limit the counters and the limits.
  uint64_t Key(const thud::ThudState& s, int depth) const {
    const uint64_t hash = s.BoardHash();
    if (s.TurnsPlayed() + depth < max_turns_ &&
        s.TurnsWithoutCapture() + depth < max_turns_without_capture_) {
      return hash;
    }
    uint64_t near = Mix(s.TurnsPlayed());
    near = Mix(near ^ s.TurnsWithoutCapture());
    near = Mix(near ^ max_turns_);
    near = Mix(near ^ max_turns_without_capture_);
    return hash ^ near;
  }
  // splitmix64's finaliser: every bit of `x` moves about half the bits of the result.
  static uint64_t Mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  // The leaves' score in points from `me`'s view: the only place an evaluation is chosen.
  int Evaluate(const thud::ThudState& s, Player me) const {
    switch (evaluation_) {
      case Evaluation::kMaterial: {
        const int margin =
            s.NumDwarfs() * thud::kDwarfValue - s.NumTrolls() * thud::kTrollValue;
        return (me == thud::kDwarfPlayer ? margin : -margin) * unit_;
      }
    }
    SpielFatalError("MaterialSearch: unknown evaluation");
  }

  // Negamax with alpha-beta, fail-soft: the value for `me`, the side to move at `s`.
  int Search(thud::ThudState* s, int depth, int alpha, int beta, Player me) {
    ++nodes_;
    if (s->IsTerminal() || depth == 0) return Evaluate(*s, me);
    if (depth == 1 && threat_ != Threat::kOff) return ThreatFrontier(s, alpha, beta, me);
    if (depth == 1 && evaluation_ == Evaluation::kMaterial) {  // The frontier rule.
      const int material = Evaluate(*s, me);
      const int worth = me == thud::kDwarfPlayer ? thud::kTrollValue : thud::kDwarfValue;
      const int value = material >= beta ? material : material + s->BestCapture() * worth;
#ifndef NDEBUG
      if ((++frontier_checks_ & 15) == 0) {
        const int full = FullFrontier(s, me);
        if (material >= beta) {
          SPIEL_CHECK_GE(full, material);  // A lower bound.
        } else {
          SPIEL_CHECK_EQ(full, value);
        }
      }
#endif
      return value;
    }
    Entry* entry = nullptr;
    uint64_t key = 0;
    Action table_move = kInvalidAction;
    if (!table_.empty()) {
      key = Key(*s, depth);
      entry = &table_[key & table_mask_];
      if (entry->depth > 0 && entry->key == key) {
        table_move = entry->move;
        if (entry->depth == depth &&
            (entry->bound == kExact || (entry->bound == kLower && entry->value >= beta) ||
             (entry->bound == kUpper && entry->value <= alpha))) {
          ++table_cutoffs_;
          return entry->value;
        }
      }
    }
    const int alpha_before = alpha;
    // The bound one ply above the frontier (SetFrontierBound): with the material evaluation a node
    // two plies above the leaves is worth at most its material, its best capture and the slack —
    // the frontier side's reply only takes material (with a threat term its penalty can add the
    // slack), as long as it has a quiet move, which the guard makes sure of. At or below alpha the
    // node fails low there, fail-soft with the bound, its moves never made.
    bool bound_fails_low = false;
    if (depth == 2 && (bound_on_ || measure_) && evaluation_ == Evaluation::kMaterial) {
      int bound = 0;
      if (BoundAtMostAlpha(*s, me, alpha, &bound)) {
        if (!FrontierKeepsQuietMove(*s, me)) {
          if (measure_) ++measures_.bound_guarded;
        } else if (bound_on_) {
          if (measure_) ++measures_.bound_fired;
          return bound;
        } else {
          bound_fails_low = true;  // Measured only.
        }
      }
    }
    // Enhanced transposition cutoffs (Features::etc_depth): a child whose table entry already
    // shows this node's value at least beta ends it, before any child is searched.
    std::vector<Action>& moves = move_buffers_[depth];
    bool listed = false;  // `moves` holds the legal moves.
    if (active_.etc_depth > 0 && depth >= active_.etc_depth && entry != nullptr) {
      s->LegalActionsInto(&moves);
      listed = true;
      for (Action action : moves) {
        s->ApplyAction(action);
        bool cut = false;
        int value = 0;
        if (!s->IsTerminal()) {
          const uint64_t child_key = Key(*s, depth - 1);
          const Entry& child = table_[child_key & table_mask_];
          if (child.depth == depth - 1 && child.key == child_key &&
              (child.bound == kExact || child.bound == kUpper) && -child.value >= beta) {
            cut = true;
            value = -child.value;  // The child at most its value: this node at least the negation.
          }
        }
        s->UndoAction(me, action);
        if (cut) {
          if (measure_) ++measures_.etc_cutoffs;
          *entry = {key, static_cast<int16_t>(value), static_cast<int16_t>(action),
                    static_cast<int8_t>(depth), kLower};
          return value;
        }
      }
    }
    const Action previous = active_.countermoves && !s->FullHistory().empty()
                                ? s->FullHistory().back().action
                                : kInvalidAction;
    int best = -kInfinity;
    Action best_move = kInvalidAction;
    int tried = 0;
    // One move tried (PVS: after the first, a null window first, searched again if it lands
    // inside the window); true at a cut-off, the killers, the history and the countermove kept.
    auto visit = [&](Action action) {
      ++tried;
      s->ApplyAction(action);
      int value;
      if (active_.pvs && tried > 1 && beta - alpha > 1) {
        value = -Search(s, depth - 1, -alpha - 1, -alpha, 1 - me);
        if (value > alpha && value < beta) value = -Search(s, depth - 1, -beta, -alpha, 1 - me);
      } else {
        value = -Search(s, depth - 1, -beta, -alpha, 1 - me);
      }
      s->UndoAction(me, action);
      if (value > best) {
        best = value;
        best_move = action;
      }
      if (best > alpha) alpha = best;
      if (alpha < beta) return false;
      if (measure_) {
        ++measures_.cutoffs;
        measures_.first_cutoffs += tried == 1;
      }
      if (s->Captures(action) == 0) {
        if (killers_on_) {
          auto& k = killer_moves_[depth];
          if (k[0] != action) k = {action, k[0]};
        }
        if (active_.history) history_[me][action] += depth * depth;
        if (previous != kInvalidAction) countermove_[previous] = action;
      }
      return true;
    };
    if (!active_.staged) {
      if (!listed) s->LegalActionsInto(&moves);
      SPIEL_DCHECK_FALSE(moves.empty());  // A battle not over always has a move.
      Order(*s, depth, me, table_move, &moves);
      for (Action action : moves) {
        if (visit(action)) break;
      }
    } else {
      // Staged (Features::staged): the moves tried in Order's order — the table's move, the
      // captures by their gain, the killers, the rest as listed — each stage listed only when the
      // ones before have not cut off (the rest, most of the moves, last). With the history
      // heuristic the rest by their history; with countermoves the countermove after the killers;
      // with the exchange order a troll's captures that leave it to a hurl after its safe ones.
      std::array<Action, 4> done{table_move, kInvalidAction, kInvalidAction, kInvalidAction};
      bool cut = false;
      if (table_move != kInvalidAction && s->IsLegalAction(table_move)) {
        cut = visit(table_move);
      } else {
        done[0] = kInvalidAction;
      }
      if (!cut && captures_first_) {
        // Order's capture order — the most taken first, ties as listed — in this depth's own
        // buffer (the search below reuses the others).
        auto& captures = capture_buffers_[depth];
        s->CaptureActionsInto(&captures_listed_[depth]);
        captures.clear();
        for (Action action : captures_listed_[depth]) {
          int priority = 4 * s->Captures(action);
          if (active_.exchange_order && me == thud::kTrollPlayer) {
            priority += 2 - LeavesTrollToHurl(s, action);  // Safe before costly, a tie.
          }
          captures.push_back({priority, action});
        }
        std::stable_sort(captures.begin(), captures.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        for (const auto& [priority, action] : captures) {
          if (action == done[0]) continue;
          if ((cut = visit(action))) break;
        }
      }
      if (!cut && killers_on_) {
        for (int k = 0; k < 2 && !cut; ++k) {
          const Action killer = killer_moves_[depth][k];
          if (killer == kInvalidAction || killer == done[0] || !s->IsLegalAction(killer) ||
              (captures_first_ && s->Captures(killer) > 0)) {
            continue;
          }
          done[1 + k] = killer;
          cut = visit(killer);
        }
      }
      if (!cut && previous != kInvalidAction) {
        const Action counter = countermove_[previous];
        if (counter != kInvalidAction && counter != done[0] && counter != done[1] &&
            counter != done[2] && s->IsLegalAction(counter) && s->Captures(counter) == 0) {
          done[3] = counter;
          cut = visit(counter);
        }
      }
      if (!cut) {
        if (!listed) s->LegalActionsInto(&moves);
        listed = true;
        auto skip = [&](Action action) {
          return action == done[0] || action == done[1] || action == done[2] ||
                 action == done[3] || (captures_first_ && s->Captures(action) > 0);
        };
        if (active_.history) {
          auto& rest = rest_buffers_[depth];
          rest.clear();
          for (Action action : moves) {
            if (!skip(action)) rest.push_back(action);
          }
          std::stable_sort(rest.begin(), rest.end(), [&](Action a, Action b) {
            return history_[me][a] > history_[me][b];
          });
          for (Action action : rest) {
            if (visit(action)) break;
          }
        } else {
          for (Action action : moves) {
            if (!skip(action) && visit(action)) break;
          }
        }
      }
    }
    if (measure_) {
      ++measures_.interior;
      if (depth == 2) {
        ++measures_.depth2;
        measures_.depth2_moves += listed || !active_.staged ? moves.size() : 0;
        measures_.depth2_fail_low += best <= alpha_before;
        measures_.depth2_bound += bound_fails_low;
        measures_.depth2_bound_broken += bound_fails_low && best > alpha_before;
      }
    }
    if (entry != nullptr) {  // Fail-soft: below the window an upper bound, above it a lower.
      SPIEL_DCHECK_LT(best_move, 1 << 15);
      SPIEL_DCHECK_LE(std::abs(best), 1 << 14);
      *entry = {key, static_cast<int16_t>(best), static_cast<int16_t>(best_move),
                static_cast<int8_t>(depth),
                best <= alpha_before ? kUpper : best >= beta ? kLower : kExact};
    }
    return best;
  }

  // Whether the troll capture `action` leaves the troll to a hurl at once (the exchange order).
  bool LeavesTrollToHurl(thud::ThudState* s, Action action) {
    const thud::DecodedAction m = thud::DecodeAction(action);
    const thud::Coord c = thud::SquareCoord(m.square);
    const int landing = thud::SquareIndex(c.row + thud::kRowStep[m.direction] * m.distance,
                                          c.col + thud::kColStep[m.direction] * m.distance);
    const Player me = s->CurrentPlayer();
    s->ApplyAction(action);
    const bool hurled = !s->IsTerminal() && s->DwarfsCanHurlOnto(landing);
    s->UndoAction(me, action);
    return hurled;
  }

  // The bound one ply above the frontier (Search): whether the bound of `s`, `me` to move two
  // plies above the leaves, is at most alpha, and that bound (in units) — the guard aside. Its
  // material and the slack first: if even the largest capture cannot lift them above alpha, no
  // scan; else the best capture.
  bool BoundAtMostAlpha(const thud::ThudState& s, Player me, int alpha, int* bound) const {
    const int worth = (me == thud::kDwarfPlayer ? thud::kTrollValue : thud::kDwarfValue) * unit_;
    const int most = me == thud::kDwarfPlayer ? 1 : 7;  // A hurl takes a troll; a troll move <= 7.
    const int base = Evaluate(s, me) + bound_slack_[me];
    if (base > alpha) return false;  // Even without a capture above alpha.
    *bound = base + most * worth;
    if (*bound > alpha) {
      *bound = base + s.BestCapture() * worth;
      if (*bound > alpha) return false;
    }
    return true;
  }

  // Whether the frontier side keeps a quiet move after any move of `me` at `s` — the bound's
  // guard, needed only with a threat term (without one the frontier is worth at least its
  // material whatever it has): two trolls with two empty squares next to each (a dwarf move takes
  // one square and at most one troll), or eight dwarfs so (a troll move takes one square and at
  // most seven dwarfs); a piece with an empty square next to it has a quiet move.
  bool FrontierKeepsQuietMove(const thud::ThudState& s, Player me) const {
    if (threat_ == Threat::kOff) return true;
    const Player them = 1 - me;
    const int need = them == thud::kTrollPlayer ? 2 : 8;
    return s.PiecesWithEmptyNeighbors(them, 2, need) >= need;
  }

  // A frontier node's value with the threat term (Threat, above), from `me`'s view, fail-soft
  // (a value at least beta is a lower bound). In units.
  int ThreatFrontier(thud::ThudState* s, int alpha, int beta, Player me) {
    const int material = Evaluate(*s, me);
    const int mine = (me == thud::kDwarfPlayer ? thud::kDwarfValue : thud::kTrollValue) * unit_;
    const int theirs = (me == thud::kDwarfPlayer ? thud::kTrollValue : thud::kDwarfValue) * unit_;
    // A move ends the battle if it reaches the turn limit, a quiet one also the no-capture
    // limit; then the opponent never gets to carry out a threat.
    const bool any_move_ends = s->TurnsPlayed() + 1 >= max_turns_;
    const bool quiet_move_ends =
        any_move_ends || s->TurnsWithoutCapture() + 1 >= max_turns_without_capture_;
    if (measure_) {
      ++measures_.frontier;
      if (threat_weights_[me] != 0 && s->HasQuietMove()) {
        if (material <= alpha) {
          ++measures_.frontier_low;
        } else if (material - bound_slack_[1 - me] >= beta) {
          ++measures_.frontier_high;
        }
      }
    }
    // The penalty w x T from SetThreat's table, by the opponent's best capture (the scan); with w
    // 0 it is 0 and the scan is skipped (2026-11-27, a speed-up: the trolls' weight is 0 in the
    // run). Features::lazy_threat (2026-11-27): the scan only where the window needs it — the
    // penalty, from 0 to bound_slack_[1 - me], only lowers a value, so the value without it is an
    // upper bound, enough where it is at or below alpha (fail-soft), and the quiet value less the
    // largest penalty a lower bound, enough where it is at or above beta. Off: the scan first, as
    // before.
    const bool lazy = active_.lazy_threat;
    int penalty = 0;
    bool known = threat_weights_[me] == 0;
    auto scanned = [&] {
      if (!known) {
        const int count = s->BestCaptureFor(1 - me);
        SPIEL_DCHECK_LT(count, kPenaltyCounts);
        penalty = penalty_[me][count];
        known = true;
      }
      return penalty;
    };
    auto done = [&](int value) {
      if (measure_ && !known) ++measures_.frontier_skipped;
      return value;
    };
    if (!lazy) scanned();
    int best = -kInfinity;
    if (s->HasQuietMove()) {
      if (quiet_move_ends) {
        best = material;
      } else if (lazy && !known && material <= alpha) {
        best = material;  // At least the quiet value, at most alpha: an upper bound.
      } else if (lazy && !known && material - bound_slack_[1 - me] >= beta) {
        return done(material - bound_slack_[1 - me]);  // At most the quiet value: a lower bound.
      } else {
        best = material - scanned();
      }
    }
    if (best >= beta) return done(best);
    if (threat_ == Threat::kScan) {
      const int capture = s->BestCapture();
      if (capture > 0) {
        const int top = material + capture * theirs;  // The capture's value without the penalty.
        best = std::max(best, any_move_ends || (lazy && !known && top <= alpha)
                                  ? top
                                  : top - scanned());
      }
      return done(best);
    }
    // A capture is worth at most the material after it (the game's return at the end of a battle
    // is that material; the opponent's best capture after it only lowers it), so at most the
    // material plus the most one move takes (a hurl one troll, a troll's move 7 dwarfs). With
    // lazy_threat (2026-11-27, the re-profile: the opponent's scan after each capture most of the
    // rest): where even that cannot lift the value above both alpha and the best so far, the
    // captures are not listed (an upper bound where at most alpha, else the best's exact value);
    // and a capture whose material after it cannot do so is not scanned.
    if (lazy) {
      const int most = material + (me == thud::kDwarfPlayer ? 1 : 7) * theirs;
      if (most <= std::max(alpha, best)) {
        if (measure_) ++measures_.frontier_loops_spared;
        return done(std::max(best, most));
      }
    }
    // Into a buffer (2026-11-27, the re-profile: a vector a call ~2% of the time); this function
    // calls no Search, so one buffer serves.
    s->CaptureActionsInto(&frontier_captures_);
    for (Action action : frontier_captures_) {
      s->ApplyAction(action);
      int value;
      if (s->IsTerminal()) {
        value = static_cast<int>(std::lround(s->PlayerReturn(me) * thud::kMaxMargin)) * unit_;
      } else {
        value = Evaluate(*s, me);
        if (!lazy || value > std::max(alpha, best)) {
          value -= s->BestCapture() * mine;
        } else if (measure_) {
          ++measures_.frontier_captures_spared;
        }
      }
      if (measure_) ++measures_.frontier_captures;
      s->UndoAction(me, action);
      best = std::max(best, value);
      if (best >= beta) break;
    }
    return done(best);
  }

#ifndef NDEBUG
  // The frontier node searched in full, for the rule's check: every move applied, each
  // child scored by Evaluate(), or by the game's return (in points) if the battle ends.
  int FullFrontier(thud::ThudState* s, Player me) {
    int best = -kInfinity;
    for (Action action : s->LegalActions()) {
      s->ApplyAction(action);
      const int value =
          s->IsTerminal()
              ? static_cast<int>(std::lround(s->PlayerReturn(me) * thud::kMaxMargin))
              : Evaluate(*s, me);
      s->UndoAction(me, action);
      best = std::max(best, value);
    }
    return best;
  }
  int64_t frontier_checks_ = 0;
#endif

  // The table's move first (`first`, if it is among the moves); then captures, the
  // largest gain first; then the killers; then the rest, as listed — the order a stable sort
  // of all the moves by priority gives, but only the few moves above priority 0 are sorted
  // (a profile at depth 5, 2026-10-23: the full sort was a quarter of the time).
  void Order(const thud::ThudState& s, int depth, Player me, Action first,
             std::vector<Action>* moves) {
    if (!captures_first_ && !killers_on_ && first == kInvalidAction) return;
    const int worth = me == thud::kDwarfPlayer ? thud::kTrollValue : thud::kDwarfValue;
    ranked_.clear();  // (priority, index) of the moves above priority 0.
    const auto& k = killer_moves_[depth];
    for (size_t i = 0; i < moves->size(); ++i) {
      const Action action = (*moves)[i];
      int priority = 0;
      if (action == first) {
        priority = 1 << 24;  // Above any capture's 1000 x 7 x 4.
      } else {
        if (captures_first_) priority = 1000 * s.Captures(action) * worth;
        if (priority == 0 && killers_on_) {
          priority = action == k[0] ? 2 : action == k[1] ? 1 : 0;
        }
      }
      if (priority > 0) ranked_.push_back({priority, static_cast<int>(i)});
    }
    if (ranked_.empty()) return;
    std::stable_sort(ranked_.begin(), ranked_.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    unordered_.assign(moves->begin(), moves->end());
    size_t out = 0;
    for (const auto& [priority, i] : ranked_) {
      (*moves)[out++] = unordered_[i];
      unordered_[i] = kInvalidAction;  // Placed.
    }
    for (Action action : unordered_) {
      if (action != kInvalidAction) (*moves)[out++] = action;
    }
  }

  const Evaluation evaluation_;
  const bool captures_first_, killers_on_;
  // BestCaptureFor's counts: 0 or 1 troll, 0 to 7 dwarfs.
  static constexpr int kPenaltyCounts = 9;
  std::array<std::array<int, kPenaltyCounts>, 2> penalty_{};  // SetThreat's: [me][count].
  bool measure_ = false;  // SetMeasure's.
  bool bound_on_ = true;  // SetFrontierBound's.
  Features features_;     // SetFeatures'.
  Features active_ = None();  // The ones in use, set by each Scores() and Value().
  // A depth's buffers (no vector a node): its legal moves, its captures as listed and in order.
  std::array<std::vector<Action>, kMaxDepth> move_buffers_, captures_listed_, rest_buffers_;
  std::vector<Action> frontier_captures_;  // ThreatFrontier's captures.
  std::array<std::vector<std::pair<int, Action>>, kMaxDepth> capture_buffers_;
  // The history heuristic's counts [me][action] and the countermoves [previous action],
  // cleared by each Scores().
  std::array<std::vector<int>, 2> history_;
  std::vector<Action> countermove_;
  std::array<int, 2> bound_slack_{};  // SetThreat's: [me], in units.
  Measures measures_;
  Threat threat_ = Threat::kOff;  // SetThreat's.
  std::array<double, 2> threat_weights_ = {0, 0};
  int unit_ = 1;  // The search's unit: a point, or with a threat term kThreatUnit to a point.
  std::array<std::array<Action, 2>, kMaxDepth> killer_moves_{};
  std::vector<std::pair<int, int>> ranked_;  // Order()'s, reused (no recursion inside it).
  std::vector<Action> unordered_;
  std::vector<int> root_index_;  // Scores()': an action's index among the legal ones.
  std::vector<Entry> table_;
  uint64_t table_mask_ = 0;
  int max_turns_ = 0, max_turns_without_capture_ = 0;  // The game's, set by Scores().
  int64_t nodes_ = 0, table_cutoffs_ = 0;
};

}  // namespace thud_az
}  // namespace open_spiel

#endif  // THUD_AZ_MATERIAL_SEARCH_H_

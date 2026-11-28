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

#ifndef THUD_AZ_ALPHABETA_PLAYER_H_
#define THUD_AZ_ALPHABETA_PLAYER_H_

#include <algorithm>
#include <array>
#include <tuple>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "open_spiel/algorithms/minimax.h"
#include "thud/az/material_search.h"
#include "thud/az/teacher_terms.h"
#include "open_spiel/games/thud/thud.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace thud_az {

// A Thud player without a network: OpenSpiel's alpha-beta search
// (algorithms/minimax.h) to `depth` plies. At its depth limit it scores a position as
// the battle is scored — by material, the dwarfs left less 4 per troll left, over 32
// (a battle's return, which the search uses at terminal positions) — plus a tie-break
// of under a quarter of a point, random but fixed by the game's seed and the moves
// played, so that among equal scores it neither always plays the first legal action
// nor changes its mind within a search. Random leaf values also favour moves that keep
// more options open (Beal and Smith, "Random evaluations in chess", ICCA Journal 17(1),
// 1994). The search makes and undoes its moves in place (ThudState::UndoAction), material
// is read from the state's piece counts, and the tie-break's hash carries on from the
// root's (2026-10-23: the search had copied the state at every node, scanning the board
// took ~73% of the teacher's time, and hashing a leaf's whole history ran over every move
// of the game; the same values either way — teacher_identity_test).
//
// The opponent of az_match's b=alphabeta:DEPTH and, in training, of the games against
// alpha-beta (thud/PLAN.md, How we evaluate networks: training against alpha-beta). Since
// 2026-10-26 it can instead play as kickstarting's teacher (Mode::kTeacher: az_match's
// b=teacher:DEPTH, the trainer's --alphabeta_player=teacher).
class AlphaBetaPlayer {
 public:
  // How Choose picks its move (2026-10-26; the user: a training opponent as strong as the
  // teacher). kSearch, as since 2026-10-07: OpenSpiel's alpha-beta with the random values at
  // its leaves, which favour moves that keep options open. kTeacher: kickstarting's teacher
  // as a player — Scores, the teacher's own fast search, and a move drawn among those it
  // scores best by a hash of the game's seed and the moves so far (the same move each time
  // in the same game; another seed, other draws). Material alone: no leaf noise.
  enum class Mode { kSearch, kTeacher };

  AlphaBetaPlayer(const Game& game, int depth) : AlphaBetaPlayer(game, {depth, depth}) {}
  // Our change (2026-10-24; the trainer's player_kickstart_depth): a depth per side to move
  // — Choose and Scores search depths[the player to move] plies.
  AlphaBetaPlayer(const Game& game, std::array<int, 2> depths) : game_(game), depths_(depths) {
    for (int depth : depths_) SPIEL_CHECK_GE(depth, 1);
  }

  // Fixes the tie-break for the next game.
  void NewGame(uint64_t seed) { seed_ = seed; }

  void SetMode(Mode mode) { mode_ = mode; }
  Mode mode() const { return mode_; }

  // Our change (2026-11-07): how many moves Mode::kTeacher's move was chosen among — the moves
  // tied for its best score, and the effective number of its draw among them (the exp of the
  // draw's entropy: the tied count when the draw is even, fewer with positional terms). The
  // trainer logs the training opponent's (thud/PLAN.md, *The teacher's finer evaluation*:
  // the finer opponent's ties fewer, so its games less varied).
  struct Choice {
    int tied = 0;
    double effective = 0;
  };

  // With `choice`, Mode::kTeacher's choice set there; Mode::kSearch's leaves it untouched.
  Action Choose(const State& state, Choice* choice = nullptr) const {
    if (mode_ == Mode::kTeacher) return ChooseByScores(state, choice);
    const Player me = state.CurrentPlayer();
    const uint64_t root_hash = HistoryHash(mix(seed_), state, 0);
    const size_t root_length = state.FullHistory().size();
    auto value = [this, me, root_hash, root_length](const State& leaf) {
      return Material(leaf, me) + TieBreak(HistoryHash(root_hash, leaf, root_length));
    };
    return algorithms::AlphaBetaSearch(game_, &state, value, depths_[me], me,
                                       /*use_undo=*/true)
        .second;
  }

  // Mode::kTeacher's move: one of the moves Scores rates best, drawn by the game's seed and
  // the moves so far. Since 2026-10-27 the scores with a root window of 1 (material_search.h):
  // only the best moves' scores are exact, the others' bounds stay below them, so the moves
  // tied for the best — and the move drawn — are those of exact scores.
  // Our change (2026-11-04): with positional terms (SetPositionalTerms) the move is drawn
  // among the best by the terms' softmax (TermsScores over the temperature), by the same
  // hash; without them evenly, as before. With `choice`, how many moves it chose among
  // (Choice); the move is the same either way.
  Action ChooseByScores(const State& state, Choice* choice = nullptr) const {
    const std::vector<Action> legal = state.LegalActions();
    const std::vector<double> scores = Scores(state, /*margin=*/1);
    const double best = *std::max_element(scores.begin(), scores.end());
    std::vector<Action> tied;
    std::vector<size_t> tied_index;
    for (size_t i = 0; i < legal.size(); ++i) {
      if (scores[i] == best) {
        tied.push_back(legal[i]);
        tied_index.push_back(i);
      }
    }
    const uint64_t hash = mix(HistoryHash(mix(seed_), state, 0));
    if (choice != nullptr) *choice = {static_cast<int>(tied.size()),
                                      static_cast<double>(tied.size())};
    if (!has_positional_terms() || tied.size() == 1) return tied[hash % tied.size()];
    const std::vector<double> terms = TermsScores(state);
    double top = -std::numeric_limits<double>::infinity();
    for (size_t i : tied_index) top = std::max(top, terms[i]);
    std::vector<double> weights;
    double sum = 0;
    for (size_t i : tied_index) {
      weights.push_back(std::exp((terms[i] - top) / terms_temperature_));
      sum += weights.back();
    }
    if (choice != nullptr) {
      double entropy = 0;
      for (double w : weights) {
        if (w > 0) entropy -= w / sum * std::log(w / sum);
      }
      choice->effective = std::exp(entropy);
    }
    double u = (hash >> 11) * 0x1.0p-53 * sum;  // [0, sum)
    for (size_t k = 0; k < tied.size(); ++k) {
      if (u < weights[k]) return tied[k];
      u -= weights[k];
    }
    return tied.back();
  }

  // Our change (2026-11-04; thud/PLAN.md, *The teacher's finer evaluation*): the threat term at
  // the search's frontier (MaterialSearch::SetThreat) for Scores and the teacher's choice;
  // Threat::kOff, the default, the material search as before.
  void SetThreat(Threat threat, std::array<double, 2> weights) {
    SPIEL_CHECK_TRUE(threat != Threat::kOff || (weights[0] == 0 && weights[1] == 0));
    threat_ = threat;
    threat_weights_ = weights;
  }
  Threat threat() const { return threat_; }
  const std::array<double, 2>& threat_weights() const { return threat_weights_; }
  // Our change (2026-11-27): the searches' transposition table, 2^bits entries a thread (default
  // MaterialSearch::kTeacherTableBits, 4 MB) — larger for the stops' deep matches (az_match's
  // teacher_table_bits=), where a depth-7 search visits tens of millions of nodes; the scores
  // the same whatever the size.
  void SetTableBits(int bits) {
    SPIEL_CHECK_GE(bits, 0);
    SPIEL_CHECK_LE(bits, 28);
    table_bits_ = bits;
  }

  // Our change (2026-11-04): the positional terms (teacher_terms.h) with `weights` (hurl
  // reach, troll pairs; points of final margin from the dwarfs' view) at `temperature`: the
  // teacher's move drawn among its best by them (ChooseByScores), and the trainer's
  // kickstart_ties=positional sharing each group of equal scores by them (TeacherTiesByTerms).
  void SetPositionalTerms(std::array<double, 2> weights, double temperature) {
    SPIEL_CHECK_GT(temperature, 0);
    terms_weights_ = weights;
    terms_temperature_ = temperature;
    has_terms_ = true;
  }
  bool has_positional_terms() const { return has_terms_; }
  double terms_temperature() const { return terms_temperature_; }
  const std::array<double, 2>& terms_weights() const { return terms_weights_; }

  // Each legal action's positional score (PositionalScore of the position after it) from the
  // side to move's view, in LegalActions() order. Requires SetPositionalTerms.
  std::vector<double> TermsScores(const State& state) const {
    SPIEL_CHECK_TRUE(has_terms_);
    const Player me = state.CurrentPlayer();
    std::unique_ptr<State> copy = state.Clone();
    auto& s = down_cast<thud::ThudState&>(*copy);
    std::vector<double> scores;
    for (Action action : s.LegalActions()) {
      s.ApplyAction(action);
      const double dwarfs = PositionalScore(ComputePositionalTerms(s), terms_weights_);
      s.UndoAction(me, action);
      scores.push_back(me == thud::kDwarfPlayer ? dwarfs : -dwarfs);
    }
    return scores;
  }

  // The depth it searches with `player` to move.
  int depth(Player player) const { return depths_[player]; }

  // Our change (thud/PLAN.md, kickstarting): each legal action's score, in points of
  // material from the side to move's view — the material after it, the opponent
  // replying as OpenSpiel's alpha-beta search to depth(to move) - 1 plies would (depth 1: the
  // material right after the move; depth 2: after the opponent's best reply). No
  // tie-break: a teacher's scores are the same every time. In LegalActions() order.
  //
  // Our change (2026-10-27): with a root margin (SetRootMargin; 0, the default: every score
  // exact) the moves that many points or more below the best get an upper bound instead, at
  // most best - margin (MaterialSearch::Scores' root window). Kickstarting's teacher in the
  // trainer uses MaterialSearch::kTeacherRootMargin.
  std::vector<double> Scores(const State& state) const { return Scores(state, root_margin_); }
  void SetRootMargin(int margin) {
    SPIEL_CHECK_GE(margin, 0);
    root_margin_ = margin;
  }

 private:
  std::vector<double> Scores(const State& state, int margin) const {
    // Since 2026-10-23 MaterialSearch (material_search.h: the same values, its moves
    // ordered and its frontier counted without applying moves), with its transposition
    // table: one a thread, kept from call to call — since 2026-11-04 one a thread for each
    // threat setting in use, since the table's values depend on it.
    // Since 2026-11-27 also one for each table size.
    thread_local std::vector<std::pair<std::tuple<Threat, std::array<double, 2>, int>,
                                       std::unique_ptr<MaterialSearch>>>
        searches;
    MaterialSearch* search = nullptr;
    const auto setting = std::make_tuple(threat_, threat_weights_, table_bits_);
    for (auto& [key, s] : searches) {
      if (key == setting) search = s.get();
    }
    if (search == nullptr) {
      searches.emplace_back(setting, std::make_unique<MaterialSearch>(
                                         Evaluation::kMaterial, /*captures_first=*/true,
                                         /*killers=*/true, table_bits_));
      search = searches.back().second.get();
      search->SetThreat(threat_, threat_weights_);
    }
    return search->Scores(state, depths_[state.CurrentPlayer()], margin);
  }

  static double Material(const State& state, Player me) {
    const auto& thud_state = down_cast<const thud::ThudState&>(state);
    const int margin = thud_state.NumDwarfs() * thud::kDwarfValue -
                       thud_state.NumTrolls() * thud::kTrollValue;  // The dwarfs'.
    return static_cast<double>(me == thud::kDwarfPlayer ? margin : -margin) /
           thud::kMaxMargin;
  }

  // SplitMix64's finaliser.
  static uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  // The tie-break's hash, mix(seed) then each move mixed in, carried on from `hash` (the
  // hash of the first `from` moves) over the moves after them.
  static uint64_t HistoryHash(uint64_t hash, const State& state, size_t from) {
    const std::vector<State::PlayerAction>& history = state.FullHistory();
    for (size_t i = from; i < history.size(); ++i) {
      hash = mix(hash ^ static_cast<uint64_t>(history[i].action));
    }
    return hash;
  }

  static double TieBreak(uint64_t hash) {
    const double uniform = (hash >> 11) * 0x1.0p-53;  // [0, 1)
    return (uniform - 0.5) * 0.5 / thud::kMaxMargin;  // [-1/4, 1/4) of a point
  }

  const Game& game_;
  const std::array<int, 2> depths_;  // By the player to move.
  uint64_t seed_ = 0;
  Mode mode_ = Mode::kSearch;
  int root_margin_ = 0;  // Scores()'s root window (SetRootMargin): 0, every score exact.
  int table_bits_ = MaterialSearch::kTeacherTableBits;  // SetTableBits'.
  Threat threat_ = Threat::kOff;  // SetThreat's.
  std::array<double, 2> threat_weights_ = {0, 0};
  bool has_terms_ = false;  // SetPositionalTerms'.
  std::array<double, 2> terms_weights_ = {0, 0};
  double terms_temperature_ = 1;
};

}  // namespace thud_az
}  // namespace open_spiel

#endif  // THUD_AZ_ALPHABETA_PLAYER_H_

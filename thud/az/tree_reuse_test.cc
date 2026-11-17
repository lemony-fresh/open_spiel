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

// Tests tree reuse (2026-11-16; the user: one tree shared by both sides —
// thud/experiments/az_tree_reuse.cc measured on R8_825 that the trolls' searches would start
// with 58% of their 200 visits, the dwarfs' with 12% of their 400): MCTSBot::MCTSearch from a
// reused subtree, DetachChild, CountNodes, ReusableFor, and PlayGame's tree_reuse, with a
// stand-in evaluator on Thud.
//
//   1. Without a subtree MCTSearch is what it was: the same seed, the same tree (the control
//      that the new path leaves the old one alone).
//   2. DetachChild: the child with its subtree; nullptr for an action not among the children.
//   3. Re-rooting with no new simulation: the root is the player's to move (its player the
//      current one, its reward negated — the game is zero-sum — its action none, its prior 1),
//      its visits and its children's as they were.
//   4. Re-rooting with N simulations: N visits more at the root; the children's visits one
//      fewer than the root's in all; none lost; the root's reward changed exactly as its
//      children's together (the control that the root's player is the one choosing there:
//      with the old player it would change by minus theirs); the search reports the visits
//      it was given.
//   5. Root noise on a reused root: applied at the search's start (the children's priors
//      changed, still summing to 1); the control, without noise, unchanged.
//   6. Memory: the reused tree's nodes count against the limit — a search of one simulation
//      on a large reused tree with a 1 MB limit collects, on a fresh root it does not.
//   7. ReusableFor: true for the subtree at its own position, false at another.
//   8. PlayGame with tree_reuse: every search after the first given visits from the previous
//      one, and both sides some; the first search's target the same as without reuse (nothing
//      to reuse yet, the same seed); the control, without reuse, no visits given anywhere.
//   9. PlayGame with tree_reuse against the alpha-beta opponent (the trainer's alphabeta_share;
//      added 2026-11-16 before R8 used it): the network's side keeps its own tree across the
//      opponent's move — only its positions recorded, its searches after the first given
//      visits, each fewer than its search before held, every root its visits given plus its
//      budget; the control, without reuse, no visits given.

#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/utils/logger.h"
#include "thud/az/alpha_zero.h"
#include "thud/az/mcts.h"

namespace {

using open_spiel::Action;
using open_spiel::ActionsAndProbs;
using open_spiel::State;
using open_spiel::thud_az::ChildSelectionPolicy;
using open_spiel::thud_az::CountNodes;
using open_spiel::thud_az::DetachChild;
using open_spiel::thud_az::MCTSBot;
using open_spiel::thud_az::ReusableFor;
using open_spiel::thud_az::SearchNode;
namespace az = open_spiel::thud_az::torch_az;

int failures = 0;

void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
  failures += !ok;
}

// A fixed uneven prior over the legal moves, and a value from a hash of the position (as
// search_settings_test's).
class StandIn : public open_spiel::thud_az::Evaluator {
 public:
  std::vector<double> Evaluate(const State& state) override {
    const double v = 0.3 * std::sin(std::hash<std::string>{}(state.ToString()) % 1000);
    return {v, -v};
  }
  ActionsAndProbs Prior(const State& state) override {
    ActionsAndProbs prior;
    double sum = 0;
    for (Action a : state.LegalActions()) {
      const double w = 1 + (a * 7919) % 13;
      prior.push_back({a, w});
      sum += w;
    }
    for (auto& [a, p] : prior) p /= sum;
    return prior;
  }
};

std::unique_ptr<MCTSBot> Bot(const open_spiel::Game& game,
                             std::shared_ptr<open_spiel::thud_az::Evaluator> eval, int sims,
                             int seed = 1, double alpha = 0, double epsilon = 0,
                             int memory_mb = 100) {
  return std::make_unique<MCTSBot>(game, eval, /*uct_c=*/0.75, sims, memory_mb,
                                   /*solve=*/false, seed, /*verbose=*/false,
                                   ChildSelectionPolicy::PUCT, alpha, epsilon,
                                   /*dont_return_chance_node=*/true);
}

bool SameTree(const SearchNode& a, const SearchNode& b) {
  if (a.action != b.action || a.player != b.player || a.explore_count != b.explore_count ||
      a.total_reward != b.total_reward || a.prior != b.prior ||
      a.children.size() != b.children.size()) {
    return false;
  }
  for (size_t i = 0; i < a.children.size(); ++i) {
    if (!SameTree(a.children[i], b.children[i])) return false;
  }
  return true;
}

int ChildVisits(const SearchNode& node) {
  int n = 0;
  for (const SearchNode& c : node.children) n += c.explore_count;
  return n;
}

double ChildRewards(const SearchNode& node) {
  double r = 0;
  for (const SearchNode& c : node.children) r += c.total_reward;
  return r;
}

// A copy of a tree (SearchNode copies deeply: its children are a vector of nodes).
SearchNode Copy(const SearchNode& node) { return node; }

class Capture : public open_spiel::Logger {
 public:
  void Print(const std::string& str) override {}
};

}  // namespace

int main(int argc, char** argv) {
  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame("thud");
  auto eval = std::make_shared<StandIn>();
  // A position some moves in, the dwarfs to move.
  std::unique_ptr<State> s = game->NewInitialState();
  {
    std::mt19937 rng(20261116);
    for (int i = 0; i < 6; ++i) {
      std::vector<Action> legal = s->LegalActions();
      s->ApplyAction(legal[std::uniform_int_distribution<int>(0, legal.size() - 1)(rng)]);
    }
  }

  // 1. Without a subtree, the search as before.
  {
    std::unique_ptr<SearchNode> a = Bot(*game, eval, 200)->MCTSearch(*s);
    std::unique_ptr<SearchNode> b = Bot(*game, eval, 200)->MCTSearch(*s, nullptr);
    Check(SameTree(*a, *b) && a->explore_count == 200,
          "1. MCTSearch(state, nullptr) is MCTSearch(state): the same seed, the same tree");
  }

  // The tree to reuse: a 400-simulation search; its most visited move played.
  std::unique_ptr<SearchNode> root = Bot(*game, eval, 400)->MCTSearch(*s);
  const Action move = root->BestChild().action;
  const SearchNode before = Copy(root->BestChild());
  std::unique_ptr<State> next = s->Child(move);

  // 2. DetachChild.
  {
    SearchNode spare = Copy(*root);
    std::unique_ptr<SearchNode> child = DetachChild(&spare, move);
    Check(child != nullptr && SameTree(*child, before),
          "2. DetachChild: the played move's node, with its subtree");
    Check(DetachChild(&spare, -12345) == nullptr, "2. DetachChild: nullptr for an absent move");
  }

  // 3. Re-rooting, no new simulation.
  {
    auto subtree = std::make_unique<SearchNode>(Copy(before));
    std::unique_ptr<SearchNode> r = Bot(*game, eval, 0)->MCTSearch(*next, std::move(subtree));
    bool same_children = r->children.size() == before.children.size();
    for (size_t i = 0; same_children && i < before.children.size(); ++i) {
      same_children = r->children[i].explore_count == before.children[i].explore_count &&
                      r->children[i].total_reward == before.children[i].total_reward;
    }
    Check(before.player != next->CurrentPlayer() && r->player == next->CurrentPlayer() &&
              r->total_reward == -before.total_reward &&
              r->explore_count == before.explore_count &&
              r->action == open_spiel::kInvalidAction && r->prior == 1 && same_children,
          "3. re-rooted: the current player's root, its reward negated, its visits and its "
          "children's kept");
  }

  // 4. Re-rooting with N simulations.
  {
    const int n = 200;
    auto bot = Bot(*game, eval, n);
    std::unique_ptr<SearchNode> r =
        bot->MCTSearch(*next, std::make_unique<SearchNode>(Copy(before)));
    bool none_lost = true;
    for (const SearchNode& old : before.children) {
      for (const SearchNode& c : r->children) {
        if (c.action == old.action) none_lost &= c.explore_count >= old.explore_count;
      }
    }
    const double root_change = r->total_reward - (-before.total_reward);
    const double children_change = ChildRewards(*r) - ChildRewards(before);
    Check(r->explore_count == before.explore_count + n &&
              ChildVisits(*r) == r->explore_count - 1 && none_lost,
          "4. N simulations more at the root; its children's visits one fewer in all; none lost");
    Check(std::abs(root_change - children_change) < 1e-9 && std::abs(children_change) > 1e-6,
          "4. the root's reward changed as its children's together (its player the one to move)");
    Check(bot->last_search_reused_visits() == before.explore_count,
          "4. the search reports the visits it was given");
    std::unique_ptr<SearchNode> fresh = bot->MCTSearch(*next);
    Check(bot->last_search_reused_visits() == 0, "4. ... and 0 for a fresh root");
  }

  // 5. Root noise on a reused root.
  {
    std::unique_ptr<SearchNode> noisy = Bot(*game, eval, 0, 1, 0.3, 0.25)
                                            ->MCTSearch(*next, std::make_unique<SearchNode>(Copy(before)));
    std::unique_ptr<SearchNode> clean = Bot(*game, eval, 0, 1, 0, 0)
                                            ->MCTSearch(*next, std::make_unique<SearchNode>(Copy(before)));
    int changed = 0;
    double sum = 0;
    for (size_t i = 0; i < before.children.size(); ++i) {
      changed += noisy->children[i].prior != before.children[i].prior;
      sum += noisy->children[i].prior;
    }
    bool unchanged = true;
    for (size_t i = 0; i < before.children.size(); ++i) {
      unchanged &= clean->children[i].prior == before.children[i].prior;
    }
    Check(changed > 0 && std::abs(sum - 1) < 1e-9,
          "5. root noise on the reused root at the search's start, the priors still summing to 1");
    Check(unchanged, "5. the control: without noise the reused priors unchanged");
  }

  // 6. Memory.
  {
    const int64_t nodes = CountNodes(before);
    auto small = Bot(*game, eval, 1, 1, 0, 0, /*memory_mb=*/1);
    std::unique_ptr<SearchNode> r = small->MCTSearch(*next, std::make_unique<SearchNode>(Copy(before)));
    const int collections = small->last_search_collections();
    const int peak = small->last_search_peak_nodes();
    small->MCTSearch(*next);
    Check(nodes * MCTSBot::NodeBytes() > (1 << 20) && collections > 0 && peak >= nodes &&
              small->last_search_collections() == 0,
          "6. the reused tree's nodes count against the limit: a 1 MB search collects on it "
          "(peak at least its nodes), not on a fresh root");
  }

  // 7. ReusableFor.
  Check(ReusableFor(before, *next) && !ReusableFor(before, *s),
        "7. ReusableFor: at its own position, not at the one before");

  // 8. PlayGame with tree_reuse.
  {
    auto play = [&](bool reuse) {
      std::vector<std::unique_ptr<MCTSBot>> bots;
      bots.push_back(Bot(*game, eval, 40, 3));
      bots.push_back(Bot(*game, eval, 20, 4));
      std::mt19937 rng(7);
      Capture logger;
      return az::PlayGame(&logger, 1, *game, &bots, &rng, /*temperature=*/1,
                          /*temperature_drop=*/10, /*cutoff_value=*/2, false, nullptr, 0, 0.75,
                          nullptr, open_spiel::kInvalidPlayer, nullptr, 0, 1, {}, nullptr, 1,
                          false, false, nullptr, reuse);
    };
    const az::Trajectory with = play(true), without = play(false);
    bool after_first = with.states.size() > 10 && with.states[0].reused_visits == 0;
    int64_t given[2] = {0, 0};
    for (size_t i = 1; i < with.states.size(); ++i) {
      after_first &= with.states[i].reused_visits >= 0;
      given[with.states[i].current_player] += with.states[i].reused_visits;
    }
    bool none = true;
    for (const auto& st : without.states) none &= st.reused_visits == 0;
    Check(after_first && given[0] > 0 && given[1] > 0,
          "8. PlayGame with tree_reuse: visits given to the searches after the first, both sides");
    Check(with.states[0].policy == without.states[0].policy,
          "8. the first search's target the same with reuse (nothing to reuse yet, the same seed)");
    Check(none, "8. the control: without reuse no visits given anywhere");
  }

  // 9. PlayGame with tree_reuse against the alpha-beta opponent: the dwarfs the network's (40
  // simulations), the trolls alpha-beta's at depth 1.
  {
    open_spiel::thud_az::AlphaBetaPlayer opponent(*game, 1);
    auto play = [&](bool reuse) {
      std::vector<std::unique_ptr<MCTSBot>> bots;
      bots.push_back(Bot(*game, eval, 40, 5));
      bots.push_back(Bot(*game, eval, 20, 6));
      opponent.NewGame(11);
      std::mt19937 rng(9);
      Capture logger;
      return az::PlayGame(&logger, 1, *game, &bots, &rng, /*temperature=*/1,
                          /*temperature_drop=*/10, /*cutoff_value=*/2, false, nullptr, 0, 0.75,
                          &opponent, /*opponent_player=*/1, nullptr, 0, 1, {}, nullptr, 1,
                          false, false, nullptr, reuse);
    };
    const az::Trajectory with = play(true), without = play(false);
    bool ours = with.states.size() > 5 && with.states[0].reused_visits == 0;
    bool fewer = true, sums = true;
    int64_t given = 0;
    for (size_t i = 0; i < with.states.size(); ++i) {
      const auto& st = with.states[i];
      ours &= st.current_player == 0;
      sums &= st.root_visits == st.reused_visits + 40;
      if (i > 0) fewer &= st.reused_visits >= 0 && st.reused_visits < with.states[i - 1].root_visits;
      given += st.reused_visits;
    }
    bool none = !without.states.empty();
    for (const auto& st : without.states) none &= st.reused_visits == 0;
    Check(ours && given > 0,
          "9. against alpha-beta: only the network's positions, its searches after the first given "
          "visits from its own tree across the opponent's move");
    Check(fewer && sums,
          "9. ... each given fewer than its search before held; every root its visits given plus 40");
    Check(none, "9. the control: without reuse no visits given against alpha-beta");
  }

  std::cout << (failures ? "FAILED" : "ALL PASSED") << std::endl;
  return failures ? 1 : 0;
}

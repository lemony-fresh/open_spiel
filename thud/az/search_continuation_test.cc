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

// Tests MCTSBot::ContinueSearch (2026-11-21; the surprise search, thud/PLAN.md,
// #plan-surprise-search, test 1): more simulations on the root the bot's last search returned,
// exactly as if that search had run them all. Without LibTorch, so that it also runs under the
// sanitizers (the continuation touches the tree's memory; thud/run_tests.sh --sanitized). A
// stand-in evaluator on Thud, root noise on.
//
//   1. A fresh root: a search of 60 simulations, and one of 40 continued by 20, the same seed —
//      the same tree (every node's action, player, visits, reward and prior), the same peak.
//   2. A reused root (tree reuse): the same, from identical reused subtrees; the visits the
//      search was given reported alike.
//   3. Garbage collection at a 1 MB limit: the same tree and the same number of collections, and
//      at least one (else the case tests nothing).
//   4. The continuation mixes no root noise again: the root's children's priors as the search
//      left them, and noisy (unlike the evaluator's plain prior). The control, that the test
//      sees a second mixing: a search from the root as a reused one (MCTSearch(state, root))
//      mixes fresh noise and changes them.
//   5. The control of 1-3: another seed gives a different tree, so the comparisons can fail.

#include <cmath>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "thud/az/mcts.h"

namespace {

using open_spiel::Action;
using open_spiel::ActionsAndProbs;
using open_spiel::State;
using open_spiel::thud_az::ChildSelectionPolicy;
using open_spiel::thud_az::DetachChild;
using open_spiel::thud_az::MCTSBot;
using open_spiel::thud_az::SearchNode;

int failures = 0;

void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
  failures += !ok;
}

// A fixed uneven prior over the legal moves, and a value from a hash of the position (as
// tree_reuse_test's).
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

// Root noise on (α 0.3, ε 0.25), as self-play searches.
std::unique_ptr<MCTSBot> Bot(const open_spiel::Game& game,
                             std::shared_ptr<open_spiel::thud_az::Evaluator> eval, int sims,
                             int seed, int memory_mb = 100) {
  return std::make_unique<MCTSBot>(game, eval, /*uct_c=*/0.75, sims, memory_mb,
                                   /*solve=*/false, seed, /*verbose=*/false,
                                   ChildSelectionPolicy::PUCT, /*dirichlet_alpha=*/0.3,
                                   /*dirichlet_epsilon=*/0.25, /*dont_return_chance_node=*/true);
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

}  // namespace

int main(int argc, char** argv) {
  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame("thud");
  auto eval = std::make_shared<StandIn>();
  // A position some moves in, the dwarfs to move.
  std::unique_ptr<State> s = game->NewInitialState();
  {
    std::mt19937 rng(20261121);
    for (int i = 0; i < 6; ++i) {
      std::vector<Action> legal = s->LegalActions();
      s->ApplyAction(legal[std::uniform_int_distribution<int>(0, legal.size() - 1)(rng)]);
    }
  }
  SPIEL_CHECK_EQ(s->CurrentPlayer(), 0);

  // 1. A fresh root.
  {
    auto whole = Bot(*game, eval, 60, 5);
    std::unique_ptr<SearchNode> a = whole->MCTSearch(*s);
    auto parts = Bot(*game, eval, 40, 5);
    std::unique_ptr<SearchNode> b = parts->MCTSearch(*s);
    const int after_first = b->explore_count;
    parts->ContinueSearch(*s, b.get(), 20);
    Check(after_first == 40 && a->explore_count == 60 && SameTree(*a, *b),
          "1. a fresh root: 40 continued by 20 is the search of 60, the same seed (every node)");
    Check(whole->last_search_peak_nodes() == parts->last_search_peak_nodes() &&
              whole->last_search_collections() == 0 && parts->last_search_collections() == 0,
          "1. ... the same peak node count, no collection");
  }

  // 2. A reused root: identical subtrees from identical searches of the position, under the
  // most visited move; the trolls to move there.
  {
    auto subtree = [&]() {
      std::unique_ptr<SearchNode> root = Bot(*game, eval, 300, 11)->MCTSearch(*s);
      const Action move = root->BestChild().action;
      return std::make_pair(move, DetachChild(root.get(), move));
    };
    auto [move_a, sub_a] = subtree();
    auto [move_b, sub_b] = subtree();
    std::unique_ptr<State> next = s->Child(move_a);
    const int inherited = sub_a->explore_count;
    auto whole = Bot(*game, eval, 50, 7);
    std::unique_ptr<SearchNode> a = whole->MCTSearch(*next, std::move(sub_a));
    auto parts = Bot(*game, eval, 30, 7);
    std::unique_ptr<SearchNode> b = parts->MCTSearch(*next, std::move(sub_b));
    parts->ContinueSearch(*next, b.get(), 20);
    Check(move_a == move_b && inherited > 1 && a->explore_count == inherited + 50 &&
              SameTree(*a, *b),
          "2. a reused root: 30 continued by 20 is the search of 50 on the same subtree");
    Check(whole->last_search_reused_visits() == inherited &&
              parts->last_search_reused_visits() == inherited,
          "2. ... the visits given reported alike (the continuation adds none to them)");
  }

  // 3. Garbage collection at a 1 MB limit.
  {
    auto whole = Bot(*game, eval, 400, 9, /*memory_mb=*/1);
    std::unique_ptr<SearchNode> a = whole->MCTSearch(*s);
    auto parts = Bot(*game, eval, 250, 9, /*memory_mb=*/1);
    std::unique_ptr<SearchNode> b = parts->MCTSearch(*s);
    parts->ContinueSearch(*s, b.get(), 150);
    Check(whole->last_search_collections() > 0 &&
              whole->last_search_collections() == parts->last_search_collections() &&
              whole->last_search_peak_nodes() == parts->last_search_peak_nodes() &&
              SameTree(*a, *b),
          "3. garbage collection at 1 MB: 250 continued by 150 is the search of 400 — the same "
          "tree, peak and collections (" + std::to_string(whole->last_search_collections()) +
              ")");
  }

  // 4. No root noise mixed in again.
  {
    auto bot = Bot(*game, eval, 40, 13);
    std::unique_ptr<SearchNode> root = bot->MCTSearch(*s);
    std::vector<double> before;
    for (const SearchNode& c : root->children) before.push_back(c.prior);
    bot->ContinueSearch(*s, root.get(), 30);
    bool kept = root->children.size() == before.size();
    for (size_t i = 0; kept && i < before.size(); ++i) kept &= root->children[i].prior == before[i];
    // The evaluator's plain prior, by move: the search's root priors differ (noise is there).
    ActionsAndProbs plain = eval->Prior(*s);
    double moved = 0;
    for (const SearchNode& c : root->children) {
      for (const auto& [a, p] : plain) {
        if (a == c.action) moved += std::abs(c.prior - p);
      }
    }
    Check(kept && moved > 0.01,
          "4. the continuation leaves the root's noisy priors as they were");
    // The control: searching on from the root as a reused one mixes fresh noise.
    auto other = Bot(*game, eval, 1, 13);
    std::vector<double> kept_priors;
    for (const SearchNode& c : root->children) kept_priors.push_back(c.prior);
    std::unique_ptr<SearchNode> again = other->MCTSearch(*s, std::move(root));
    bool changed = false;
    for (size_t i = 0; i < kept_priors.size(); ++i) {
      changed |= again->children[i].prior != kept_priors[i];
    }
    Check(changed, "4. the control: a search from the root as a reused one changes them");
  }

  // 5. The control of 1-3: another seed, another tree.
  {
    std::unique_ptr<SearchNode> a = Bot(*game, eval, 60, 5)->MCTSearch(*s);
    auto parts = Bot(*game, eval, 40, 6);
    std::unique_ptr<SearchNode> b = parts->MCTSearch(*s);
    parts->ContinueSearch(*s, b.get(), 20);
    Check(!SameTree(*a, *b), "5. the control: with another seed the trees differ");
  }

  std::cout << (failures ? "FAILED" : "ALL PASSED") << std::endl;
  return failures ? 1 : 0;
}

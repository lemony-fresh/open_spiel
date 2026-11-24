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

// Tests the surprise search (2026-11-21; thud/PLAN.md, #plan-surprise-search, tests 2 and 3):
// the selection of the searches to deepen (SelectDeep, SurpriseWindows, RootSurprise) and
// self-play with it (PlayGame's `deep`), with a stand-in evaluator on Thud. The continuation
// itself is search_continuation_test's.
//
//   2a. Share 0: nothing deepened and no random number drawn, by either rule.
//   2b. Random: share 1 deepens every search; 0.25 deepens 25% ± 1 point of 20,000.
//   2c. Surprise, a hand-made window (1..100): its threshold at 0.25 is 76, a surprise of 76
//       deepened and one of 75.5 not; the threshold reported with the decision.
//   2d. Surprise, an independent stream (exponential, 30,000 after a full window of 4,000): 25%
//       ± 1 point of the last 20,000 deepened.
//   2e. The sides apart: the trolls' window (1000..1099) leaves the dwarfs' threshold at 76 and
//       has its own, 1075.
//   2f. The warm-up: below a tenth of the window, no threshold (NaN) and random at the share —
//       25% ± 2 points of 8,000, the generator advanced.
//   2g. RootSurprise: KL(visits ‖ prior) of a hand-made root, the visits over the root's own
//       count (as the trainer's instrumentation), unvisited moves contributing nothing.
//   3a. PlayGame: deep search off (none given), and on at share 0 by either rule, play the same
//       game bit for bit (no number drawn, no search continued) — the control of 3b-3d; with it
//       off no position is marked as selected or not.
//   3b. Random at share 1, the deep budgets 60 and 30 against the own 40 and 20, with and
//       without tree reuse: every recorded root holds its side's deep budget plus the visits
//       it was given, every position marked deepened.
//   3c. Surprise at 0.25 (a window of 40): every position with a threshold deepened exactly
//       when its surprise reached it; both sides some deepened, some not.
//   3d. With tree reuse the next search inherits the deepened tree: at share 1 the searches are
//       given more visits than at share 0 (the trees are larger), mean ratio above 1.2.
//   4.  The deepening's movement (2026-11-21, the user: log it): MaybeDeepen reports how far the
//       continuation moved the root's visit distribution (total variation, computed here by hand
//       from the visits before and after) and whether its most visited move changed (likewise);
//       a search not deepened reports neither (NaN, -1). In PlayGame every deepened position
//       carries them, some moved, none negative; positions not deepened, and games with deep
//       search off, none.
//   5.  How far the deepening's visits carry with tree reuse (2026-11-22, the user):
//   5a. DeepCarried, by hand on a twin: the visits the continuation added at the root, under the
//       move played and under each of that child's children, from the visits before and after;
//       a search not deepened carries none (-1).
//   5b. PlayGame at share 1 with reuse: every deepened position its continuation's visits (the
//       deep budget's difference), those under the move played at most these and at most what the
//       next search was given, those under the reply at most those and at most what the side's
//       own next search was given; some carried at both levels (the positive control); without
//       reuse, and with deep search off, none.

#include <cmath>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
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
using open_spiel::thud_az::MCTSBot;
using open_spiel::thud_az::SearchNode;
namespace az = open_spiel::thud_az::torch_az;

int failures = 0;

void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
  failures += !ok;
}

// As search_continuation_test's.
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
                             int seed) {
  return std::make_unique<MCTSBot>(game, eval, /*uct_c=*/0.75, sims, /*max_memory_mb=*/100,
                                   /*solve=*/false, seed, /*verbose=*/false,
                                   ChildSelectionPolicy::PUCT, /*dirichlet_alpha=*/0.3,
                                   /*dirichlet_epsilon=*/0.25, /*dont_return_chance_node=*/true);
}

class Capture : public open_spiel::Logger {
 public:
  void Print(const std::string& str) override {}
};

az::DeepSearch Deep(az::DeepSearch::Selection selection, double share,
                    az::SurpriseWindows* windows = nullptr,
                    open_spiel::thud_az::Evaluator* prior = nullptr) {
  az::DeepSearch deep;
  deep.selection = selection;
  deep.share = {share, share};
  deep.simulations = {60, 30};
  deep.windows = windows;
  deep.prior = prior;
  return deep;
}

bool SameGame(const az::Trajectory& a, const az::Trajectory& b) {
  if (a.states.size() != b.states.size() || a.returns != b.returns) return false;
  for (size_t i = 0; i < a.states.size(); ++i) {
    const auto& x = a.states[i];
    const auto& y = b.states[i];
    if (x.action != y.action || x.policy != y.policy || x.value != y.value ||
        x.root_visits != y.root_visits || x.reused_visits != y.reused_visits) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  using Selection = az::DeepSearch::Selection;
  const double nan = std::numeric_limits<double>::quiet_NaN();

  // 2a. Share 0.
  {
    az::SurpriseWindows windows(100);
    for (Selection sel : {Selection::kRandom, Selection::kSurprise}) {
      const az::DeepSearch deep = Deep(sel, 0, &windows);
      std::mt19937 rng(3);
      const std::mt19937 before = rng;
      bool none = true;
      for (int i = 0; i < 1000; ++i) none &= !az::SelectDeep(deep, i % 2, 0.1 * i, &rng).deepened;
      Check(none && rng == before && windows.Count(0) == 0,
            std::string("2a. share 0 (") + (sel == Selection::kRandom ? "random" : "surprise") +
                "): nothing deepened, no number drawn, nothing added to the window");
    }
  }

  // 2b. Random.
  {
    std::mt19937 rng(4);
    const az::DeepSearch all = Deep(Selection::kRandom, 1);
    bool every = true;
    for (int i = 0; i < 1000; ++i) every &= az::SelectDeep(all, i % 2, nan, &rng).deepened;
    const az::DeepSearch quarter = Deep(Selection::kRandom, 0.25);
    int deepened = 0;
    for (int i = 0; i < 20000; ++i) deepened += az::SelectDeep(quarter, i % 2, nan, &rng).deepened;
    Check(every, "2b. random at share 1: every search deepened");
    Check(std::abs(deepened / 20000.0 - 0.25) <= 0.01,
          "2b. random at 0.25: " + std::to_string(deepened) + " of 20,000 deepened (25% ± 1)");
  }

  // 2c and 2e. Hand-made windows.
  {
    az::SurpriseWindows windows(100);
    for (int v = 1; v <= 100; ++v) windows.Add(0, v);
    const double t0 = windows.Threshold(0, 0.25);
    for (int v = 1000; v <= 1099; ++v) windows.Add(1, v);
    const az::DeepSearch deep = Deep(Selection::kSurprise, 0.25, &windows);
    std::mt19937 rng(5);
    const std::mt19937 before = rng;
    const az::DeepDecision at = az::SelectDeep(deep, 0, 76, &rng);
    const az::DeepDecision below = az::SelectDeep(deep, 0, 75.5, &rng);
    Check(t0 == 76 && at.deepened && at.threshold == 76 && at.surprise == 76 && !below.deepened &&
              below.threshold == 76 && rng == before,
          "2c. a window of 1..100 at 0.25: threshold 76, 76 deepened, 75.5 not, the threshold "
          "reported; no number drawn");
    Check(windows.Threshold(0, 0.25) == 76 && windows.Threshold(1, 0.25) == 1075,
          "2e. the sides apart: the trolls' window leaves the dwarfs' threshold, has its own (1075)");
  }

  // 2d. An independent stream.
  {
    az::SurpriseWindows windows(4000);
    const az::DeepSearch deep = Deep(Selection::kSurprise, 0.25, &windows);
    std::mt19937 rng(6), values(66);
    std::exponential_distribution<double> exp(1.0);
    for (int i = 0; i < 4000; ++i) windows.Add(0, exp(values));
    int deepened = 0;
    for (int i = 0; i < 30000; ++i) {
      const az::DeepDecision d = az::SelectDeep(deep, 0, exp(values), &rng);
      if (i >= 10000) deepened += d.deepened;
    }
    Check(std::abs(deepened / 20000.0 - 0.25) <= 0.01,
          "2d. surprise on an independent stream: " + std::to_string(deepened) +
              " of the last 20,000 deepened (25% ± 1)");
  }

  // 2f. The warm-up.
  {
    az::SurpriseWindows windows(100000);  // Warm until 10,000 values.
    const az::DeepSearch deep = Deep(Selection::kSurprise, 0.25, &windows);
    std::mt19937 rng(8);
    const std::mt19937 before = rng;
    int deepened = 0;
    bool no_threshold = true;
    for (int i = 0; i < 8000; ++i) {
      const az::DeepDecision d = az::SelectDeep(deep, 0, 1.0 + i, &rng);
      deepened += d.deepened;
      no_threshold &= std::isnan(d.threshold) && d.surprise == 1.0 + i;
    }
    Check(no_threshold && std::isnan(windows.Threshold(0, 0.25)) && windows.Count(0) == 8000,
          "2f. the warm-up: no threshold below a tenth of the window; every surprise added");
    Check(std::abs(deepened / 8000.0 - 0.25) <= 0.02 && !(rng == before),
          "2f. ... random at the share meanwhile: " + std::to_string(deepened) +
              " of 8,000 (25% ± 2), the generator advanced");
  }

  // 2g. RootSurprise.
  {
    SearchNode root(open_spiel::kInvalidAction, 0, 1);
    root.explore_count = 10;
    root.children.emplace_back(1, 0, 0.5);
    root.children.emplace_back(2, 0, 0.25);
    root.children.emplace_back(3, 0, 0.25);
    root.children[0].explore_count = 4;
    root.children[1].explore_count = 6;
    const ActionsAndProbs prior = {{1, 0.5}, {2, 0.25}, {3, 0.25}};
    const double want = 0.4 * std::log(0.4 / 0.5) + 0.6 * std::log(0.6 / 0.25);
    Check(std::abs(az::RootSurprise(root, prior) - want) < 1e-12,
          "2g. RootSurprise: KL(visits || prior) of a hand-made root");
  }

  // 3. PlayGame.
  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame("thud");
  // 4. The deepening's movement, by hand: the visits before and after on a copy of the root.
  {
    auto eval4 = std::make_shared<StandIn>();
    std::unique_ptr<State> s4 = game->NewInitialState();
    std::mt19937 walk(4);
    for (int i = 0; i < 5; ++i) {
      std::vector<Action> legal = s4->LegalActions();
      s4->ApplyAction(legal[std::uniform_int_distribution<int>(0, legal.size() - 1)(walk)]);
    }
    const int p = s4->CurrentPlayer();
    const az::DeepSearch all = Deep(Selection::kRandom, 1);
    // Two identical bots: one deepened by MaybeDeepen, the other by hand for the expected values.
    auto bot = Bot(*game, eval4, p == 0 ? 40 : 20, 9), twin = Bot(*game, eval4, p == 0 ? 40 : 20, 9);
    std::unique_ptr<SearchNode> root = bot->MCTSearch(*s4), other = twin->MCTSearch(*s4);
    std::vector<double> before;
    double total = 0;
    for (const SearchNode& c : other->children) total += c.explore_count;
    for (const SearchNode& c : other->children) before.push_back(c.explore_count / total);
    const Action top_before = other->BestChild().action;
    twin->ContinueSearch(*s4, other.get(), all.simulations[p] - twin->max_simulations());
    double after_total = 0, want = 0;
    for (const SearchNode& c : other->children) after_total += c.explore_count;
    for (size_t i = 0; i < before.size(); ++i) {
      want += std::abs(other->children[i].explore_count / after_total - before[i]) / 2;
    }
    const int want_top = other->BestChild().action != top_before;
    std::mt19937 rng(1);
    const az::DeepDecision d = az::MaybeDeepen(all, bot.get(), *s4, root.get(), &rng);
    Check(d.deepened && std::abs(d.change - want) < 1e-12 && d.top_changed == want_top && want > 0,
          "4. MaybeDeepen's movement: the visits' total variation (" + std::to_string(want) +
              ") and the top move's change as computed by hand");
    const az::DeepDecision none =
        az::MaybeDeepen(Deep(Selection::kRandom, 0), bot.get(), *s4, root.get(), &rng);
    Check(!none.deepened && std::isnan(none.change) && none.top_changed == -1,
          "4. ... a search not deepened reports none");
  }
  auto eval = std::make_shared<StandIn>();
  auto play = [&](const az::DeepSearch* deep, bool reuse) {
    std::vector<std::unique_ptr<MCTSBot>> bots;
    bots.push_back(Bot(*game, eval, 40, 3));
    bots.push_back(Bot(*game, eval, 20, 4));
    std::mt19937 rng(7);
    Capture logger;
    return az::PlayGame(&logger, 1, *game, &bots, &rng, /*temperature=*/1,
                        /*temperature_drop=*/10, /*cutoff_value=*/2, false, nullptr, 0, 0.75,
                        nullptr, open_spiel::kInvalidPlayer, nullptr, 0, 1, {}, nullptr, 1,
                        false, false, nullptr, reuse, deep);
  };
  const int deep_budget[2] = {60, 30};

  // 3a.
  {
    az::SurpriseWindows windows(40);
    const az::DeepSearch random0 = Deep(Selection::kRandom, 0);
    const az::DeepSearch surprise0 = Deep(Selection::kSurprise, 0, &windows, eval.get());
    for (bool reuse : {false, true}) {
      const az::Trajectory off = play(nullptr, reuse);
      bool unmarked = off.states.size() > 10;
      for (const auto& st : off.states) unmarked &= st.deepened == -1;
      Check(SameGame(off, play(&random0, reuse)) && SameGame(off, play(&surprise0, reuse)),
            std::string("3a. ") + (reuse ? "with" : "without") +
                " reuse: off and on at share 0 (either rule) play the same game bit for bit");
      Check(unmarked, std::string("3a. ... ") + (reuse ? "with" : "without") +
                          " reuse, off: no position marked");
    }
  }

  // 3b.
  double given_mean[2] = {0, 0};  // At share 0 and 1, with reuse: for 3d.
  for (bool reuse : {false, true}) {
    const az::DeepSearch all = Deep(Selection::kRandom, 1);
    const az::Trajectory t = play(&all, reuse);
    bool ok = t.states.size() > 10;
    int counted = 0;
    for (const auto& st : t.states) {
      ok &= st.deepened == 1;
      if (st.legal_actions.size() < 2) continue;
      ok &= st.root_visits == st.reused_visits + deep_budget[st.current_player];
      ++counted;
    }
    Check(ok && counted > 10,
          std::string("3b. random at share 1, ") + (reuse ? "with" : "without") +
              " reuse: every root its side's deep budget (60, 30) plus the visits given; every "
              "position marked deepened");
    if (reuse) {
      const az::DeepSearch none = Deep(Selection::kRandom, 0);
      const az::Trajectory t0 = play(&none, true);
      double sum = 0, sum0 = 0;
      for (const auto& st : t.states) sum += st.reused_visits;
      for (const auto& st : t0.states) sum0 += st.reused_visits;
      given_mean[1] = sum / t.states.size();
      given_mean[0] = sum0 / t0.states.size();
    }
  }

  // 3c.
  {
    az::SurpriseWindows windows(40);
    const az::DeepSearch deep = Deep(Selection::kSurprise, 0.25, &windows, eval.get());
    const az::Trajectory t = play(&deep, true);
    bool exact = true;
    int thresholded = 0, deepened[2] = {0, 0}, other[2] = {0, 0};
    for (const auto& st : t.states) {
      exact &= st.deepened == 0 || st.deepened == 1;
      exact &= !std::isnan(st.selection_surprise);
      if (!std::isnan(st.selection_threshold)) {
        ++thresholded;
        exact &= (st.deepened == 1) == (st.selection_surprise >= st.selection_threshold);
      }
      (st.deepened == 1 ? deepened : other)[st.current_player] += 1;
      if (st.deepened == 1 && st.legal_actions.size() > 1) {
        exact &= st.root_visits == st.reused_visits + deep_budget[st.current_player];
      }
    }
    Check(exact && thresholded > 20,
          "3c. surprise at 0.25: each of " + std::to_string(thresholded) +
              " positions with a threshold deepened exactly when its surprise reached it; "
              "deepened roots hold the deep budget");
    Check(deepened[0] > 0 && deepened[1] > 0 && other[0] > 0 && other[1] > 0,
          "3c. ... both sides some deepened (" + std::to_string(deepened[0]) + ", " +
              std::to_string(deepened[1]) + "), some not (" + std::to_string(other[0]) + ", " +
              std::to_string(other[1]) + ")");
  }

  // 4, in PlayGame.
  {
    az::SurpriseWindows windows(40);
    const az::DeepSearch deep = Deep(Selection::kSurprise, 0.25, &windows, eval.get());
    const az::Trajectory t = play(&deep, true), off = play(nullptr, true);
    bool ok = true;
    int moved = 0, deepened = 0;
    for (const auto& st : t.states) {
      if (st.deepened == 1) {
        ++deepened;
        ok &= !std::isnan(st.deep_change) && st.deep_change >= 0 &&
              (st.deep_top_changed == 0 || st.deep_top_changed == 1);
        moved += st.deep_change > 0;
      } else {
        ok &= std::isnan(st.deep_change) && st.deep_top_changed == -1;
      }
    }
    for (const auto& st : off.states) ok &= std::isnan(st.deep_change) && st.deep_top_changed == -1;
    Check(ok && deepened > 0 && moved > 0,
          "4. PlayGame: every deepened position its movement (" + std::to_string(moved) + " of " +
              std::to_string(deepened) + " moved), none elsewhere or with deep search off");
  }

  // 5a. DeepCarried, by hand on a twin.
  {
    auto eval5 = std::make_shared<StandIn>();
    std::unique_ptr<State> s5 = game->NewInitialState();
    std::mt19937 walk(5);
    for (int i = 0; i < 7; ++i) {
      std::vector<Action> legal = s5->LegalActions();
      s5->ApplyAction(legal[std::uniform_int_distribution<int>(0, legal.size() - 1)(walk)]);
    }
    const int p = s5->CurrentPlayer();
    const az::DeepSearch all = Deep(Selection::kRandom, 1);
    auto bot = Bot(*game, eval5, p == 0 ? 40 : 20, 11), twin = Bot(*game, eval5, p == 0 ? 40 : 20, 11);
    std::unique_ptr<SearchNode> root = bot->MCTSearch(*s5), other = twin->MCTSearch(*s5);
    std::map<Action, int> child_before;
    std::map<Action, std::map<Action, int>> grand_before;
    for (const SearchNode& c : other->children) {
      child_before[c.action] = c.explore_count;
      for (const SearchNode& g : c.children) grand_before[c.action][g.action] = g.explore_count;
    }
    const int root_before = other->explore_count;
    twin->ContinueSearch(*s5, other.get(), all.simulations[p] - twin->max_simulations());
    const Action played = other->BestChild().action;
    int want_next = -1;
    std::map<Action, int> want_grand;
    for (const SearchNode& c : other->children) {
      if (c.action != played) continue;
      want_next = c.explore_count - child_before[c.action];
      for (const SearchNode& g : c.children) {
        const int added = g.explore_count - grand_before[c.action][g.action];
        if (added > 0) want_grand[g.action] = added;
      }
    }
    std::mt19937 rng(1);
    const az::DeepDecision d = az::MaybeDeepen(all, bot.get(), *s5, root.get(), &rng);
    const az::DeepCarry carry = az::DeepCarried(d, *root, played);
    const std::map<Action, int> got_grand(carry.grand.begin(), carry.grand.end());
    int grand_sum = 0;
    for (const auto& [a, n] : got_grand) grand_sum += n;
    Check(d.extra == other->explore_count - root_before && d.extra > 0 &&
              carry.next == want_next && want_next > 0 && got_grand == want_grand &&
              grand_sum <= carry.next,
          "5a. DeepCarried by hand: the continuation added " + std::to_string(d.extra) +
              " visits, " + std::to_string(want_next) + " under the move played, " +
              std::to_string(grand_sum) + " under its " + std::to_string(want_grand.size()) +
              " replies — each as computed on the twin");
    const az::DeepDecision none =
        az::MaybeDeepen(Deep(Selection::kRandom, 0), bot.get(), *s5, root.get(), &rng);
    Check(none.extra == -1 && az::DeepCarried(none, *root, played).next == -1,
          "5a. ... a search not deepened carries none");
  }
  // 5b. In PlayGame.
  {
    const az::DeepSearch all = Deep(Selection::kRandom, 1);
    const az::Trajectory t = play(&all, true), plain = play(&all, false), off = play(nullptr, true);
    bool ok = !t.states.empty();
    int64_t extra = 0, next = 0, own = 0, next_measured = 0, own_measured = 0, full_extra = 0;
    for (size_t i = 0; i < t.states.size(); ++i) {
      const auto& st = t.states[i];
      const int want_extra = st.legal_actions.size() > 1 ? deep_budget[st.current_player] -
                                                               (st.current_player == 0 ? 40 : 20)
                                                         : 0;
      // The continuation stops early at a solved root or a single move (ContinueSearch).
      ok &= st.deepened == 1 && (st.deep_extra == want_extra || st.deep_extra == 0);
      full_extra += want_extra > 0 && st.deep_extra == want_extra;
      if (st.deep_reused_next >= 0) {
        ++next_measured;
        next += st.deep_reused_next;
        ok &= st.deep_reused_next <= st.deep_extra && i + 1 < t.states.size() &&
              t.states[i + 1].reused_visits >= st.deep_reused_next;
      }
      if (st.deep_reused_own >= 0) {
        ++own_measured;
        own += st.deep_reused_own;
        ok &= st.deep_reused_own <= std::max(st.deep_reused_next, 0);
        if (i + 2 < t.states.size()) ok &= t.states[i + 2].reused_visits >= st.deep_reused_own;
      }
      extra += st.deep_extra;
    }
    // Every position but the game's last one or two followed by a search, so measured.
    ok &= next_measured + 1 >= static_cast<int64_t>(t.states.size()) &&
          own_measured + 1 >= static_cast<int64_t>(t.states.size());
    for (const auto& st : plain.states) ok &= st.deep_reused_next == -1 && st.deep_reused_own == -1;
    for (const auto& st : off.states) {
      ok &= st.deep_extra == -1 && st.deep_reused_next == -1 && st.deep_reused_own == -1;
    }
    ok &= 2 * full_extra >= static_cast<int64_t>(t.states.size());  // Most ran the whole continuation.
    Check(ok && next > 0 && own > 0,
          "5b. PlayGame at share 1 with reuse: of " + std::to_string(extra) +
              " visits the continuations added, " + std::to_string(next) +
              " given to the next search under the move played, " + std::to_string(own) +
              " passed on under the reply; each within what those searches were given; none "
              "without reuse or with deep search off");
  }

  // 3d.
  Check(given_mean[0] > 0 && given_mean[1] > 1.2 * given_mean[0],
        "3d. with reuse the next search inherits the deepened tree: visits given a search " +
            std::to_string(given_mean[1]) + " at share 1 against " +
            std::to_string(given_mean[0]) + " at 0");

  std::cout << (failures ? "FAILED" : "ALL PASSED") << std::endl;
  return failures ? 1 : 0;
}

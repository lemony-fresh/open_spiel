// Copyright 2021 DeepMind Technologies Limited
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

// Changed by the Thud-on-OpenSpiel authors, 2026: copied from
// open_spiel/algorithms/mcts.cc at upstream commit 540bba6e (2026-06-18)
// by thud/az/import_from_upstream.py, which renames the namespace
// open_spiel::algorithms to open_spiel::thud_az, points the includes at
// the copies and renames the header guard. Later changes: git history
// and thud/PLAN.md, Phase 6.

#include "thud/az/mcts.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "open_spiel/abseil-cpp/absl/algorithm/container.h"
#include "open_spiel/abseil-cpp/absl/container/flat_hash_map.h"
#include "open_spiel/abseil-cpp/absl/random/distributions.h"
#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/abseil-cpp/absl/time/clock.h"
#include "open_spiel/abseil-cpp/absl/time/time.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_globals.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace thud_az {

int MIN_GC_LIMIT = 5;

int MemoryUsedMb(int nodes) {
  return nodes * sizeof(SearchNode) / (1 << 20);
}

std::vector<double> RandomRolloutEvaluator::Evaluate(const State& state) {
  std::vector<double> result;
  for (int i = 0; i < n_rollouts_; ++i) {
    std::unique_ptr<State> working_state = state.Clone();
    while (!working_state->IsTerminal()) {
      if (working_state->IsChanceNode()) {
        ActionsAndProbs outcomes = working_state->ChanceOutcomes();
        working_state->ApplyAction(SampleAction(outcomes, rng_).first);
      } else {
        std::vector<Action> actions = working_state->LegalActions();
        working_state->ApplyAction(
            actions[absl::Uniform(rng_, 0u, actions.size())]);
      }
    }

    std::vector<double> returns = working_state->Returns();
    if (result.empty()) {
      result.swap(returns);
    } else {
      SPIEL_CHECK_EQ(returns.size(), result.size());
      for (int i = 0; i < result.size(); ++i) {
        result[i] += returns[i];
      }
    }
  }
  for (int i = 0; i < result.size(); ++i) {
    result[i] /= n_rollouts_;
  }
  return result;
}

ActionsAndProbs RandomRolloutEvaluator::Prior(const State& state) {
  // Returns equal probability for all actions.
  if (state.IsChanceNode()) {
    return state.ChanceOutcomes();
  } else {
    std::vector<Action> legal_actions = state.LegalActions();
    ActionsAndProbs prior;
    prior.reserve(legal_actions.size());
    for (const Action& action : legal_actions) {
      prior.emplace_back(action, 1.0 / legal_actions.size());
    }
    return prior;
  }
}

// UCT value of given child
double SearchNode::UCTValue(int parent_explore_count, double uct_c) const {
  if (!outcome.empty()) {
    return outcome[player];
  }

  if (explore_count == 0) return std::numeric_limits<double>::infinity();

  // The "greedy-value" of choosing a given child is always with respect to
  // the current player for this node.
  return total_reward / explore_count +
         uct_c * std::sqrt(std::log(parent_explore_count) / explore_count);
}

double SearchNode::PUCTValue(int parent_explore_count, double uct_c) const {
  // Returns the PUCT value of this node.
  if (!outcome.empty()) {
    return outcome[player];
  }

  return ((explore_count != 0 ? total_reward / explore_count : 0) +
          uct_c * prior * std::sqrt(parent_explore_count) /
              (explore_count + 1));
}

double SearchNode::PUCTValue(int parent_explore_count, double uct_c,
                             double untried_value) const {
  if (!outcome.empty()) {
    return outcome[player];
  }

  return ((explore_count != 0 ? total_reward / explore_count : untried_value) +
          uct_c * prior * std::sqrt(parent_explore_count) /
              (explore_count + 1));
}

UntriedMoveValue UntriedMoveValueFromString(const std::string& name) {
  if (name == "upstream") return UntriedMoveValue::kUpstream;
  if (name == "sibling_mean_minus_reduction") {
    return UntriedMoveValue::kSiblingMeanMinusReduction;
  }
  if (name == "loss") return UntriedMoveValue::kLoss;
  SpielFatalError(absl::StrCat("Unknown untried move value: ", name,
                               " (upstream, sibling_mean_minus_reduction, loss)"));
}

double MCTSBot::UntriedValue(const SearchNode& node) const {
  switch (untried_move_value_) {
    case UntriedMoveValue::kUpstream:
      return 0;
    case UntriedMoveValue::kLoss:
      return min_utility_;
    case UntriedMoveValue::kSiblingMeanMinusReduction: {
      double reward = 0, prior_mass = 0;
      int visits = 0;
      for (const SearchNode& child : node.children) {
        if (child.explore_count == 0) continue;
        reward += child.total_reward;
        visits += child.explore_count;
        prior_mass += child.prior;
      }
      if (visits == 0) return 0;
      return reward / visits - untried_move_reduction_ * std::sqrt(prior_mass);
    }
  }
  SpielFatalError("Unknown untried move value");
}

std::vector<std::pair<Action, double>> PrunedRootVisits(const SearchNode& root,
                                                        double uct_c, double k) {
  std::vector<std::pair<Action, double>> visits;
  if (root.children.empty()) return visits;
  // Our change (2026-10-27): BestChild() prefers an unvisited child to children whose
  // battles ended in a loss, so on a battle's last move — every move ending it, the side to
  // move losing — it had no playouts (its mean 0/0, no PUCT bound) and every other child was
  // pruned to 0: a target of 0/0, NaN. Then the most visited child is the best, as KataGo's
  // c* (the child with the most playouts); otherwise BestChild(), as before.
  const SearchNode* best_child = &root.BestChild();
  if (best_child->explore_count == 0) {
    for (const SearchNode& child : root.children) {
      if (child.explore_count > best_child->explore_count) best_child = &child;
    }
  }
  const SearchNode& best = *best_child;
  double playouts = 0;
  for (const SearchNode& child : root.children) playouts += child.explore_count;
  // PUCT with the mean value held at `mean` and `n` playouts, as PUCTValue.
  auto puct = [&](double mean, double prior, double n) {
    return mean + uct_c * prior * std::sqrt(root.explore_count) / (n + 1);
  };
  const double best_puct = puct(best.total_reward / best.explore_count, best.prior,
                                best.explore_count);
  for (const SearchNode& child : root.children) {
    double n = child.explore_count;
    if (&child != &best && n > 0) {
      const double mean = child.total_reward / child.explore_count;
      const double forced = std::sqrt(k * child.prior * playouts);
      while (n > 0 && child.explore_count - (n - 1) <= forced &&
             puct(mean, child.prior, n - 1) < best_puct) {
        n -= 1;
      }
      if (n == 1) n = 0;
    }
    visits.push_back({child.action, n});
  }
  return visits;
}

std::vector<double> TransformedCompletedQ(const SearchNode& node,
                                          const std::vector<double>& child_priors,
                                          double raw_value,
                                          const CompletedQSettings& settings) {
  const size_t n = node.children.size();
  SPIEL_CHECK_EQ(child_priors.size(), n);
  const double tiny = std::numeric_limits<double>::min();
  std::vector<double> q(n, 0);
  double playouts = 0, most = 0, visited_prior = 0;
  for (size_t i = 0; i < n; ++i) {
    const SearchNode& child = node.children[i];
    playouts += child.explore_count;
    most = std::max(most, static_cast<double>(child.explore_count));
    if (child.explore_count > 0) {
      q[i] = child.total_reward / child.explore_count;
      visited_prior += std::max(tiny, child_priors[i]);
    }
  }
  // The mixed value (mctx's _compute_mixed_value): the raw value and the visited children's
  // prior-weighted mean Q, weighted 1 : playouts.
  double weighted_q = 0;
  for (size_t i = 0; i < n; ++i) {
    if (node.children[i].explore_count > 0) {
      weighted_q += std::max(tiny, child_priors[i]) * q[i] / visited_prior;
    }
  }
  const double mixed = (raw_value + playouts * weighted_q) / (playouts + 1);
  double low = std::numeric_limits<double>::infinity(), high = -low;
  for (size_t i = 0; i < n; ++i) {
    if (node.children[i].explore_count == 0) q[i] = mixed;  // Completed.
    low = std::min(low, q[i]);
    high = std::max(high, q[i]);
  }
  const double scale = (settings.maxvisit_init + most) * settings.value_scale /
                       std::max(high - low, settings.epsilon);
  for (double& v : q) v = scale * (v - low);
  return q;
}

std::vector<std::pair<Action, double>> CompletedQPolicy(
    const SearchNode& root, const std::vector<std::pair<Action, double>>& prior,
    double raw_value, const CompletedQSettings& settings) {
  const size_t n = root.children.size();
  std::vector<std::pair<Action, double>> policy;
  if (n == 0) return policy;
  absl::flat_hash_map<Action, double> prior_of(prior.begin(), prior.end());
  const double tiny = std::numeric_limits<double>::min();
  std::vector<double> p(n);
  for (size_t i = 0; i < n; ++i) {
    const auto it = prior_of.find(root.children[i].action);
    p[i] = std::max(tiny, it == prior_of.end() ? 0.0 : it->second);
  }
  const std::vector<double> sigma = TransformedCompletedQ(root, p, raw_value, settings);
  // softmax(log p + sigma), stably.
  std::vector<double> logits(n);
  double top = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {
    logits[i] = std::log(p[i]) + sigma[i];
    top = std::max(top, logits[i]);
  }
  double sum = 0;
  for (size_t i = 0; i < n; ++i) sum += std::exp(logits[i] - top);
  policy.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    policy.emplace_back(root.children[i].action, std::exp(logits[i] - top) / sum);
  }
  return policy;
}

std::vector<int> GumbelConsideredVisits(int max_considered, int num_simulations) {
  std::vector<int> sequence;
  if (max_considered <= 1) {
    for (int i = 0; i < num_simulations; ++i) sequence.push_back(i);
    return sequence;
  }
  const int log2max = static_cast<int>(std::ceil(std::log2(max_considered)));
  std::vector<int> visits(max_considered, 0);
  int considered = max_considered;
  while (sequence.size() < num_simulations) {
    const int extra = std::max(
        1, static_cast<int>(static_cast<double>(num_simulations) / (log2max * considered)));
    for (int e = 0; e < extra; ++e) {
      sequence.insert(sequence.end(), visits.begin(), visits.begin() + considered);
      for (int i = 0; i < considered; ++i) ++visits[i];
    }
    considered = std::max(2, considered / 2);
  }
  sequence.resize(num_simulations);
  return sequence;
}

namespace {
// The children's priors as the search uses them, in their order.
std::vector<double> ChildPriors(const SearchNode& node) {
  std::vector<double> p;
  p.reserve(node.children.size());
  for (const SearchNode& c : node.children) p.push_back(c.prior);
  return p;
}
// mctx's score_considered: gumbel + log prior less its maximum + sigma, at least -1e9, for
// the children with `considered_visit` playouts; the best one's index, -1 if none.
int BestConsidered(const SearchNode& node, const std::vector<double>& gumbel,
                   int considered_visit, double raw_value, const CompletedQSettings& settings) {
  const std::vector<double> p = ChildPriors(node);
  const std::vector<double> sigma = TransformedCompletedQ(node, p, raw_value, settings);
  const double tiny = std::numeric_limits<double>::min();
  double top_logit = -std::numeric_limits<double>::infinity();
  for (double x : p) top_logit = std::max(top_logit, std::log(std::max(tiny, x)));
  int best = -1;
  double best_score = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < node.children.size(); ++i) {
    if (node.children[i].explore_count != considered_visit) continue;
    const double score =
        std::max(-1e9, gumbel[i] + std::log(std::max(tiny, p[i])) - top_logit + sigma[i]);
    if (best < 0 || score > best_score) {  // The first of equal scores, as jnp.argmax.
      best = i;
      best_score = score;
    }
  }
  return best;
}
}  // namespace

int GumbelRootSelect(const SearchNode& root, const std::vector<double>& gumbel,
                     int considered_visit, double raw_value, const CompletedQSettings& settings) {
  SPIEL_CHECK_EQ(gumbel.size(), root.children.size());
  return BestConsidered(root, gumbel, considered_visit, raw_value, settings);
}

int GumbelInteriorSelect(const SearchNode& node, double raw_value,
                         const CompletedQSettings& settings) {
  const size_t n = node.children.size();
  SPIEL_CHECK_GT(n, 0);
  const std::vector<double> p = ChildPriors(node);
  const std::vector<double> sigma = TransformedCompletedQ(node, p, raw_value, settings);
  const double tiny = std::numeric_limits<double>::min();
  std::vector<double> logits(n);
  double top = -std::numeric_limits<double>::infinity(), playouts = 0;
  for (size_t i = 0; i < n; ++i) {
    logits[i] = std::log(std::max(tiny, p[i])) + sigma[i];
    top = std::max(top, logits[i]);
    playouts += node.children[i].explore_count;
  }
  double sum = 0;
  for (size_t i = 0; i < n; ++i) sum += std::exp(logits[i] - top);
  int best = 0;
  double best_score = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < n; ++i) {
    const double score =
        std::exp(logits[i] - top) / sum - node.children[i].explore_count / (1 + playouts);
    if (score > best_score) {
      best = i;
      best_score = score;
    }
  }
  return best;
}

Action MCTSBot::GumbelAction(const SearchNode& root) const {
  SPIEL_CHECK_TRUE(gumbel_);
  SPIEL_CHECK_EQ(root_gumbel_.size(), root.children.size());
  int most = 0;
  for (const SearchNode& c : root.children) most = std::max(most, c.explore_count);
  const int best = BestConsidered(root, root_gumbel_, most, root.raw_value, {});
  SPIEL_CHECK_GE(best, 0);
  return root.children[best].action;
}

bool SearchNode::CompareFinal(const SearchNode& b) const {
  double out = (player >= 0 && player < outcome.size() ? outcome[player] : 0);
  double out_b =
      (b.player >= 0 && b.player < b.outcome.size() ? b.outcome[b.player] : 0);
  if (out != out_b) {
    return out < out_b;
  }
  if (explore_count != b.explore_count) {
    return explore_count < b.explore_count;
  }
  return total_reward < b.total_reward;
}

const SearchNode& SearchNode::BestChild() const {
  // Returns the best action from this node, either proven or most visited.
  //
  // This ordering leads to choosing:
  // - Highest proven score > 0 over anything else, including a promising but
  //   unproven action.
  // - A proven draw only if it has higher exploration than others that are
  //   uncertain, or the others are losses.
  // - Uncertain action with most exploration over loss of any difficulty
  // - Hardest loss if everything is a loss
  // - Highest expected reward if explore counts are equal (unlikely).
  // - Longest win, if multiple are proven (unlikely due to early stopping).
  return *std::max_element(children.begin(), children.end(),
                           [](const SearchNode& a, const SearchNode& b) {
                             return a.CompareFinal(b);
                           });
}

std::string SearchNode::ChildrenStr(const State& state) const {
  std::string out;
  if (!children.empty()) {
    std::vector<const SearchNode*> refs;  // Sort a list of refs, not a copy.
    refs.reserve(children.size());
    for (const SearchNode& child : children) {
      refs.push_back(&child);
    }
    std::sort(refs.begin(), refs.end(),
              [](const SearchNode* a, const SearchNode* b) {
                return b->CompareFinal(*a);
              });
    for (const SearchNode* child : refs) {
      absl::StrAppend(&out, child->ToString(state), "\n");
    }
  }
  return out;
}

std::string SearchNode::ToString(const State& state) const {
  return absl::StrFormat(
      "%6s: player: %d, prior: %5.3f, value: %6.3f, sims: %5d, outcome: %s, "
      "%3d children",
      (action != kInvalidAction ? state.ActionToString(player, action)
                                : "none"),
      player, prior, (explore_count ? total_reward / explore_count : 0.),
      explore_count,
      (outcome.empty()
           ? "none"
           : absl::StrFormat("%4.1f",
                             outcome[player == kChancePlayerId ? 0 : player])),
      children.size());
}

Action SearchNode::SampleFromPrior(const State& state,
                                   Evaluator* evaluator,
                                   std::mt19937* rng) const {
  std::unique_ptr<State> working_state = state.Clone();
  ActionsAndProbs prior = evaluator->Prior(*working_state);
  Action chosen_action = SampleAction(prior, *rng).first;
  return chosen_action;
}

void ApplyPolicyTemperature(double temperature, ActionsAndProbs* prior) {
  if (temperature == 1) return;  // Exactly as it was (renormalising would round).
  double sum = 0;
  for (auto& [action, p] : *prior) {
    p = p > 0 ? std::pow(p, 1 / temperature) : 0;
    sum += p;
  }
  if (sum > 0) {
    for (auto& [action, p] : *prior) p /= sum;
  }
}

void ApplyPriorFloor(double floor, const std::vector<bool>& marked,
                     ActionsAndProbs* prior) {
  SPIEL_CHECK_EQ(marked.size(), prior->size());
  double mass = 0;
  int count = 0;
  for (int i = 0; i < prior->size(); ++i) {
    if (!marked[i]) continue;
    mass += (*prior)[i].second;
    ++count;
  }
  if (count == 0 || mass >= floor) return;
  for (int i = 0; i < prior->size(); ++i) {
    double& p = (*prior)[i].second;
    if (marked[i]) {
      p = mass > 0 ? p * floor / mass : floor / count;
    } else {
      p *= mass < 1 ? (1 - floor) / (1 - mass) : 0;
    }
  }
}

std::vector<double> dirichlet_noise(int count, double alpha,
                                    std::mt19937* rng) {
  std::vector<double> noise;
  noise.reserve(count);

  std::gamma_distribution<double> gamma(alpha, 1.0);
  for (int i = 0; i < count; ++i) {
    noise.emplace_back(gamma(*rng));
  }

  double sum = absl::c_accumulate(noise, 0.0);
  for (double& v : noise) {
    v /= sum;
  }
  return noise;
}

MCTSBot::MCTSBot(const Game& game, std::shared_ptr<Evaluator> evaluator,
                 double uct_c, int max_simulations, int64_t max_memory_mb,
                 bool solve, int seed, bool verbose,
                 ChildSelectionPolicy child_selection_policy,
                 double dirichlet_alpha, double dirichlet_epsilon,
                 bool dont_return_chance_node, double max_wall_clock_time,
                 UntriedMoveValue untried_move_value,
                 double untried_move_reduction, double forced_playouts_k)
    : uct_c_{uct_c},
      max_simulations_{max_simulations},
      max_wall_clock_time_{max_wall_clock_time},
      max_nodes_((max_memory_mb << 20) / sizeof(SearchNode) + 1),
      nodes_(0),
      gc_limit_(MIN_GC_LIMIT),
      verbose_(verbose),
      solve_(solve),
      max_utility_(game.MaxUtility()),
      min_utility_(game.MinUtility()),
      untried_move_value_(untried_move_value),
      untried_move_reduction_(untried_move_reduction),
      forced_playouts_k_(forced_playouts_k),
      dirichlet_alpha_(dirichlet_alpha),
      dirichlet_epsilon_(dirichlet_epsilon),
      dont_return_chance_node_(dont_return_chance_node),
      rng_(seed),
      child_selection_policy_(child_selection_policy),
      evaluator_(evaluator) {
  GameType game_type = game.GetType();
  if (game_type.reward_model != GameType::RewardModel::kTerminal)
    SpielFatalError("Game must have terminal rewards.");
  if (game_type.dynamics != GameType::Dynamics::kSequential)
    SpielFatalError("Game must have sequential turns.");
  // Our change (2026-11-16): tree reuse negates a reused root's reward (MCTSearch).
  zero_sum_two_players_ =
      game.NumPlayers() == 2 && game_type.utility == GameType::Utility::kZeroSum;
}

Action MCTSBot::Step(const State& state) {
  absl::Time start = absl::Now();
  std::unique_ptr<SearchNode> root = MCTSearch(state);

  if (max_simulations_ <= 1) {
    // sample from prior
    return root->SampleFromPrior(state, evaluator_.get(), &rng_);
  } else {
    // return best action
    const SearchNode& best = root->BestChild();

    if (verbose_) {
      double seconds = absl::ToDoubleSeconds(absl::Now() - start);
      std::cerr << absl::StrFormat(
                       ("Finished %d sims in %.3f secs, %.1f sims/s, "
                        "tree size: %d nodes / %d mb."),
                       root->explore_count, seconds,
                       (root->explore_count / seconds), nodes_,
                       MemoryUsedMb(nodes_))
                << std::endl;
      std::cerr << "Root:" << std::endl;
      std::cerr << root->ToString(state) << std::endl;
      std::cerr << "Children:" << std::endl;
      std::cerr << root->ChildrenStr(state) << std::endl;
      if (!best.children.empty()) {
        std::unique_ptr<State> chosen_state = state.Clone();
        chosen_state->ApplyAction(best.action);
        std::cerr << "Children of chosen:" << std::endl;
        std::cerr << best.ChildrenStr(*chosen_state) << std::endl;
      }
    }
    return best.action;
  }
}

std::pair<ActionsAndProbs, Action> MCTSBot::StepWithPolicy(const State& state) {
  Action action = Step(state);
  return {{{action, 1.}}, action};
}

std::unique_ptr<State> MCTSBot::ApplyTreePolicy(
    SearchNode* root, const State& state,
    std::vector<SearchNode*>* visit_path) {
  visit_path->push_back(root);
  std::unique_ptr<State> working_state = state.Clone();
  SearchNode* current_node = root;
  while ((!working_state->IsTerminal() && current_node->explore_count > 0) ||
         (working_state->IsChanceNode() && dont_return_chance_node_)) {
    if (current_node->children.empty()) {
      // For a new node, initialize its state, then choose a child as normal.
      ActionsAndProbs legal_actions = evaluator_->Prior(*working_state);
      // Our change: the policy softmax temperature (SetPolicyTemperatures).
      const Player to_move = working_state->CurrentPlayer();
      if (to_move >= 0 && to_move < policy_temperatures_.size() &&
          policy_temperatures_[to_move] != 1) {
        ApplyPolicyTemperature(policy_temperatures_[to_move], &legal_actions);
      }
      // Our change: a floor under marked actions' prior (SetPriorFloors).
      if (to_move >= 0 && to_move < prior_floors_.size() && prior_floors_[to_move] > 0) {
        std::vector<bool> marked;
        marked.reserve(legal_actions.size());
        for (const auto& [action, p] : legal_actions) {
          marked.push_back(prior_floor_marked_(*working_state, action));
        }
        ApplyPriorFloor(prior_floors_[to_move], marked, &legal_actions);
      }
      if (current_node == root && dirichlet_alpha_ > 0 && !gumbel_) {
        // Our change (2026-11-16): or the noise given by move (SetRootNoise).
        std::vector<double> noise;
        if (root_noise_.empty()) {
          noise = dirichlet_noise(legal_actions.size(), dirichlet_alpha_, &rng_);
        } else {
          for (const auto& [action, p] : legal_actions) noise.push_back(GivenRootNoise(action));
        }
        for (int i = 0; i < legal_actions.size(); i++) {
          legal_actions[i].second =
              (1 - dirichlet_epsilon_) * legal_actions[i].second +
              dirichlet_epsilon_ * noise[i];
        }
      }
      // Reduce bias from move generation order.
      std::shuffle(legal_actions.begin(), legal_actions.end(), rng_);
      Player player = working_state->CurrentPlayer();
      current_node->children.reserve(legal_actions.size());
      for (auto [action, prior] : legal_actions) {
        current_node->children.emplace_back(action, player, prior);
      }
      nodes_ += current_node->children.capacity();
      // Our change (SetGumbel): the root's Gumbel draws and its halving schedule.
      if (gumbel_ && current_node == root) {
        root_gumbel_.clear();
        for (size_t i = 0; i < current_node->children.size(); ++i) {
          const double u = std::uniform_real_distribution<double>(
              std::numeric_limits<double>::min(), 1.0)(rng_);
          root_gumbel_.push_back(gumbel_scale_ * -std::log(-std::log(u)));
        }
        gumbel_schedule_ = GumbelConsideredVisits(
            std::min<int>(gumbel_considered_, current_node->children.size()), max_simulations_);
      }
    }

    Action selected_action;
    if (current_node->children.empty()) {
      // no children, sample from prior
      selected_action = current_node->SampleFromPrior(state, evaluator_.get(),
                                                      &rng_);
    } else {
      // look at children
      SearchNode* chosen_child = nullptr;
      if (working_state->IsChanceNode()) {
        // For chance nodes, rollout according to chance node's probability
        // distribution
        Action chosen_action =
            SampleAction(working_state->ChanceOutcomes(), rng_).first;

        for (SearchNode& child : current_node->children) {
          if (child.action == chosen_action) {
            chosen_child = &child;
            break;
          }
        }
      } else if (gumbel_) {  // Our change (SetGumbel): the Gumbel rules.
        int chosen;
        if (current_node == root) {
          int simulation = 0;
          for (const SearchNode& c : root->children) simulation += c.explore_count;
          SPIEL_CHECK_LT(simulation, gumbel_schedule_.size());
          chosen = GumbelRootSelect(*root, root_gumbel_, gumbel_schedule_[simulation],
                                    root->raw_value);
          SPIEL_CHECK_GE(chosen, 0);
        } else {
          chosen = GumbelInteriorSelect(*current_node, current_node->raw_value);
        }
        chosen_child = &current_node->children[chosen];
      } else {
        // Otherwise choose node with largest UCT value.
        double max_value = -std::numeric_limits<double>::infinity();
        const double untried_value =
            child_selection_policy_ == ChildSelectionPolicy::PUCT
                ? UntriedValue(*current_node)
                : 0;
        // Our change: KataGo's forced playouts at the root (see the constructor).
        const bool forced = forced_playouts_k_ > 0 && current_node == root;
        double root_playouts = 0;
        if (forced) {
          for (const SearchNode& child : current_node->children) {
            root_playouts += child.explore_count;
          }
        }
        for (SearchNode& child : current_node->children) {
          double val;
          switch (child_selection_policy_) {
            case ChildSelectionPolicy::UCT:
              val = child.UCTValue(current_node->explore_count, uct_c_);
              break;
            case ChildSelectionPolicy::PUCT:
              val = child.PUCTValue(current_node->explore_count, uct_c_,
                                    untried_value);
              break;
          }
          if (forced && child.explore_count > 0 &&
              child.explore_count <
                  std::sqrt(forced_playouts_k_ * child.prior * root_playouts)) {
            val = std::numeric_limits<double>::infinity();
          }
          if (val > max_value) {
            max_value = val;
            chosen_child = &child;
          }
        }
      }
      selected_action = chosen_child->action;
      current_node = chosen_child;
    }

    working_state->ApplyAction(selected_action);
    visit_path->push_back(current_node);
  }

  return working_state;
}

std::unique_ptr<SearchNode> MCTSBot::MCTSearch(const State& state) {
  return MCTSearch(state, nullptr);  // Our change (2026-11-16): see the overload.
}

std::unique_ptr<SearchNode> DetachChild(SearchNode* node, Action action) {
  for (SearchNode& child : node->children) {
    if (child.action == action) return std::make_unique<SearchNode>(std::move(child));
  }
  return nullptr;
}

int64_t CountNodes(const SearchNode& node) {
  int64_t n = 1;
  std::vector<const SearchNode*> stack = {&node};
  while (!stack.empty()) {
    const SearchNode* current = stack.back();
    stack.pop_back();
    n += current->children.capacity();
    for (const SearchNode& child : current->children) stack.push_back(&child);
  }
  return n;
}

bool ReusableFor(const SearchNode& node, const State& state) {
  if (state.IsTerminal()) return false;
  if (node.children.empty()) return true;
  std::vector<Action> legal = state.LegalActions();
  std::sort(legal.begin(), legal.end());
  for (const SearchNode& child : node.children) {
    if (!std::binary_search(legal.begin(), legal.end(), child.action)) return false;
  }
  return true;
}

void ResetRootVisits(SearchNode* root) {
  if (root->explore_count == 0) return;
  const double mean = root->total_reward / root->explore_count;
  int visited = 0;
  for (SearchNode& child : root->children) {
    if (child.explore_count == 0) continue;
    child.total_reward /= child.explore_count;
    child.explore_count = 1;
    ++visited;
  }
  root->explore_count = 1 + visited;
  root->total_reward = mean * root->explore_count;
}

void MCTSBot::SetRootNoise(std::vector<std::pair<Action, double>> noise) {
  std::sort(noise.begin(), noise.end());
  root_noise_ = std::move(noise);
}

double MCTSBot::GivenRootNoise(Action action) const {
  auto it = std::lower_bound(root_noise_.begin(), root_noise_.end(),
                             std::make_pair(action, -std::numeric_limits<double>::infinity()));
  if (it == root_noise_.end() || it->first != action) {
    SpielFatalError(absl::StrCat("SetRootNoise: no noise given for the root move ", action));
  }
  return it->second;
}

std::unique_ptr<SearchNode> MCTSBot::MCTSearch(const State& state,
                                               std::unique_ptr<SearchNode> reused) {
  gc_limit_ = MIN_GC_LIMIT;
  last_collections_ = 0;
  // Our change (2026-11-16): tree reuse — a reused subtree as the root (see mcts.h).
  last_reused_visits_ = 0;
  std::unique_ptr<SearchNode> root;
  if (reused == nullptr) {
    nodes_ = 1;
    root = std::make_unique<SearchNode>(kInvalidAction, state.CurrentPlayer(), 1);
  } else {
    if (gumbel_) SpielFatalError("MCTSearch: tree reuse with the Gumbel search");
    if (!ReusableFor(*reused, state)) {
      SpielFatalError("MCTSearch: the reused tree does not fit the state");
    }
    root = std::move(reused);
    if (root->player != state.CurrentPlayer()) {
      if (!zero_sum_two_players_) {
        SpielFatalError("MCTSearch: tree reuse needs a zero-sum game of two players");
      }
      root->total_reward = -root->total_reward;
      root->player = state.CurrentPlayer();
    }
    root->action = kInvalidAction;
    root->prior = 1;
    last_reused_visits_ = root->explore_count;
    nodes_ = CountNodes(*root);
    // Root noise, as ApplyTreePolicy mixes it into a fresh root's priors at its expansion.
    if (!root->children.empty() && dirichlet_alpha_ > 0) {
      std::vector<double> noise;
      if (root_noise_.empty()) {
        noise = dirichlet_noise(root->children.size(), dirichlet_alpha_, &rng_);
      } else {
        for (const SearchNode& child : root->children) noise.push_back(GivenRootNoise(child.action));
      }
      for (size_t i = 0; i < root->children.size(); ++i) {
        root->children[i].prior = (1 - dirichlet_epsilon_) * root->children[i].prior +
                                  dirichlet_epsilon_ * noise[i];
      }
    }
  }
  last_peak_nodes_ = nodes_;  // Our change (2026-11-01): the tree's size, for the trainer's log.
  // Our change (2026-11-21; ContinueSearch): the loop below in RunSimulations, unchanged.
  RunSimulations(root.get(), state, max_simulations_ + (gumbel_ ? 1 : 0));
  last_root_ = root.get();
  return root;
}

// Our change (2026-11-21; the surprise search, thud/PLAN.md #plan-surprise-search): see mcts.h.
void MCTSBot::ContinueSearch(const State& state, SearchNode* root, int simulations) {
  if (gumbel_) SpielFatalError("ContinueSearch: not with the Gumbel search");
  if (max_wall_clock_time_ > 0) SpielFatalError("ContinueSearch: not with a wall-clock limit");
  if (root == nullptr || root != last_root_) {
    SpielFatalError("ContinueSearch: not the root of this bot's last search");
  }
  // As the loop stops after a simulation that finds these (so that the search of all the
  // simulations at once would have stopped there too).
  if (simulations <= 0 || !root->outcome.empty() || root->children.size() == 1) return;
  RunSimulations(root, state, simulations);
}

// MCTSearch's simulation loop as it was (our change, 2026-11-21: moved here for ContinueSearch).
void MCTSBot::RunSimulations(SearchNode* root_node, const State& state, int simulations) {
  SearchNode* const root = root_node;
  std::vector<SearchNode*> visit_path;
  std::vector<double> returns;
  visit_path.reserve(64);
  absl::Time start_time = absl::Now();
  for (int i = 0; (max_wall_clock_time_ > 0
                       ? absl::ToDoubleSeconds(absl::Now() - start_time) <
                             max_wall_clock_time_
                       : i < simulations);
       ++i) {
    visit_path.clear();
    returns.clear();

    std::unique_ptr<State> working_state =
        ApplyTreePolicy(root, state, &visit_path);

    bool solved;
    if (working_state->IsTerminal()) {
      returns = working_state->Returns();
      visit_path[visit_path.size() - 1]->outcome = returns;
      solved = solve_;
    } else {
      returns = evaluator_->Evaluate(*working_state);
      solved = false;
      // Our change (SetGumbel): the node's own value for its player to move.
      visit_path.back()->raw_value = returns[working_state->CurrentPlayer()];
    }

    // Propagate values back.
    while (!visit_path.empty()) {
      int decision_node_idx = visit_path.size() - 1;
      SearchNode* node = visit_path[decision_node_idx];

      // If it's a chance node, find the parent player id.
      while (visit_path[decision_node_idx]->player == kChancePlayerId) {
        decision_node_idx--;
      }

      node->total_reward += returns[visit_path[decision_node_idx]->player];
      node->explore_count += 1;
      visit_path.pop_back();

      // Back up solved results as well.
      if (solved && !node->children.empty()) {
        Player player = node->children[0].player;
        if (player == kChancePlayerId) {
          // Only back up chance nodes if all have the same outcome.
          // An alternative would be to back up the weighted average of
          // outcomes if all children are solved, but that is less clear.
          const std::vector<double>& outcome = node->children[0].outcome;
          if (!outcome.empty() &&
              std::all_of(node->children.begin() + 1, node->children.end(),
                          [&outcome](const SearchNode& c) {
                            return c.outcome == outcome;
                          })) {
            node->outcome = outcome;
          } else {
            solved = false;
          }
        } else {
          // If any have max utility (won?), or all children are solved,
          // choose the one best for the player choosing.
          const SearchNode* best = nullptr;
          bool all_solved = true;
          for (const SearchNode& child : node->children) {
            if (child.outcome.empty()) {
              all_solved = false;
            } else if (best == nullptr ||
                       child.outcome[player] > best->outcome[player]) {
              best = &child;
            }
          }
          if (best != nullptr &&
              (all_solved || best->outcome[player] == max_utility_)) {
            node->outcome = best->outcome;
          } else {
            solved = false;
          }
        }
      }
    }

    last_peak_nodes_ = std::max(last_peak_nodes_, nodes_);  // Our change (2026-11-01).
    if (!root->outcome.empty() ||  // Full game tree is solved.
        root->children.size() == 1) {
      break;
    }
    if (max_nodes_ > 1 && nodes_ >= max_nodes_) {
      ++last_collections_;  // Our change (2026-11-01).
      // Note that actual memory used as counted by ps/top might exceed the
      // counted value here, possibly by a significant margin (1.5x even!). Part
      // of that is not counting the outcome array, but most of that is due to
      // memory fragmentation and is out of our control without writing our own
      // memory manager.
      if (verbose_) {
        std::cerr << absl::StrFormat(
            ("Approx %d mb in %d nodes after %d sims, garbage collecting with "
             "limit %d ... "),
            MemoryUsedMb(nodes_), nodes_, i, gc_limit_);
      }
      GarbageCollect(root);

      // Slowly increase or decrease to target releasing half the memory.
      gc_limit_ *= (nodes_ > max_nodes_ / 2 ? 1.25 : 0.9);
      gc_limit_ = std::max(MIN_GC_LIMIT, gc_limit_);
      if (verbose_) {
        std::cerr << absl::StrFormat(
            "%d mb in %d nodes remaining\n",
            MemoryUsedMb(nodes_), nodes_);
      }
    }
  }
}

void MCTSBot::GarbageCollect(SearchNode* node) {
  if (node->children.empty()) {
    return;
  }
  bool clear_children = node->explore_count < gc_limit_;
  for (SearchNode& child : node->children) {
    GarbageCollect(&child);
  }
  if (clear_children) {
    nodes_ -= node->children.capacity();
    node->children.clear();
    node->children.shrink_to_fit();  // release the memory
  }
}

}  // namespace thud_az
}  // namespace open_spiel

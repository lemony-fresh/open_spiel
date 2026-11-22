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

// Is kickstarting's teacher still ahead of the search? (thud/PLAN.md, the Phase 6 roadmap,
// *After the depth-5 teacher*: the trigger for tapering the teacher; the user, 2026-10-24.)
// On a run's own recent self-play positions (its actors' logs, games against alpha-beta
// left out: the last `last` games of each actor, an even sample of `max` positions a side),
// with the run's own settings (RUN_DIR/config.json: its game, simulations, root noise,
// policy temperatures and untried-move rule per side, the teacher's depths, weights and
// temperature, the inference precision) and its network at `step`, the candidate policy
// targets:
//   visitsN  the trainer's own search's visit counts at N simulations, each N in `sims`
//            (the first the trainer's own, default the run's) — what it records without a
//            teacher; more budgets answer whether more simulations bring the visits closer
//            to the reference or only spread them (the recheck of 2026-10-04's az_noise_probe,
//            whose question — two root-noise seeds disagreeing — no longer applies to the
//            dwarfs, who search without root noise since run N's recipe);
//   completed_q  (2026-10-29) the completed-Q target of the trainer's own search (Gumbel
//            AlphaZero's, CompletedQTarget: from the root's values, not its visit counts);
//   teacher  the teacher's policy (TeacherPolicy at the run's depths per side), with the
//            run's finer evaluation and its ties shared as the trainer shares them
//            (ConfigureTeacher, TeacherTies; since 2026-11-06);
//   target   what the trainer records: (1 - w) x the first visits + w x teacher, w per side;
//   cq_target  (2026-10-29) what it would record with --policy_target=completed_q:
//            (1 - w) x completed_q + w x teacher;
//   mixW     (2026-10-29, `mixes=W,...`) the target at the teacher's weight W, both sides;
//   gumbel   (2026-10-29, `gumbel=1`) the completed-Q target of a Gumbel search (16 actions,
//            scale 1) at the run's own simulations; gumbel_target, it mixed with the teacher;
//            gumbel_move (2026-10-29), the move that search plays (GumbelAction), all its
//            probability on it; with `considered=M,...` one search of each M sampled actions,
//            the names gumbelM, gumbelM_target and gumbelM_move, and `gumbel_scale` its noise;
//            with `gumbel_sims=N,...` (2026-10-30) at each budget N too (0: the run's own), the
//            names then ending _sN (gumbel16_s400_target);
//   targetN  (2026-10-30) for each budget N in `sims` but the first, what the trainer would
//            record at N: (1 - w) x visitsN + w x teacher;
//   visits_cC, target_cC  (2026-11-12, `uct_cs=C,...`) the trainer's own search (the run's
//            budget, root noise and policy temperatures) at exploration weight C instead of the
//            run's uct_c, and it mixed with the teacher as `target` mixes the visits: do the
//            searches that play better at a lower uct_c (az_match's sweep; thud/PLAN.md,
//            *Search settings never tuned*) also record targets closer to the long search?
//            Seeded as the run's own search, so the root noise is the same at every C (each
//            pair differs by the weight alone) and at the run's own C they are `visits` and
//            `target` exactly;
//   teacher_tT, target_tT  (2026-11-14, `temperatures=T,...`; the user: sweep the teacher's
//            temperature — since the threat term scores in quarter points, 0.25 points is soft
//            for them) the teacher's policy at temperature T, its ties shared as the run shares
//            them (the positional terms at T too, as the trainer's kickstart_temperature sets
//            both), and the target with it; named by T to two decimals; at the run's own T they
//            are `teacher` and `target` exactly;
//   uniform  every legal move alike — the floor: a candidate no closer than it says nothing;
// each compared with the references — the same network's search without root noise at each
// budget in `refs`, the run's settings otherwise (the first the reference proper; each deeper
// one is compared with it: how stable the reference is, the closest a candidate can be
// expected to come); `ref_uct_c=C` (2026-11-12) their exploration weight instead of the run's:
//   agrees        the chance that the candidate's most likely move is the reference's most
//                 visited one, ties shared: 1/k when the reference's move is among the k
//                 moves tied for the candidate's highest probability (the teacher ties many);
//   mass_on_best  the candidate's probability on the reference's most visited move;
//   distance      the total variation distance (half the summed absolute differences);
// and each candidate's effective moves (the exponential of its entropy: how spread it is).
// And (2026-11-14; the user: how well does the network predict the teacher? — the taper's first
// signal, thud/PLAN.md, *Then taper the teacher*) the teacher's best-scored moves, those tied
// for its best score (its material after the run's depth, with the run's finer evaluation):
// for the network's prior (as the evaluator gives it, before the search's policy temperature),
// the run's own search's visits and the first reference, `top_in`, the chance that the
// policy's most likely move is one of them (ties shared, as `agrees`), and `mass`, its
// probability on them; with the teacher's own policy (its ties shared as the run shares them,
// so its top move can lie outside them: a large group of slightly worse moves shared onto one
// — R8_785, 5 of 40 dwarf positions) and the uniform one (top_in and mass their share of the
// legal moves) in each position's line. Since 2026-11-16 (the user: the taper's first signal as
// the network against the long search, and the teacher at a deeper depth as an outside judge,
// thud/experiments/teacher_absorbed.py) also the moves themselves: `best_actions`, the
// best-scored moves, and `tops`, the moves tied for the most likely one of the prior, the
// visits, the first reference and the teacher's policy — so that two runs at different
// `depths` on the same positions (the same run, step, logs, `last`, `max` and seed) can be
// paired move by move.
// Per side and reference: means with 95% intervals, and paired per position each candidate
// minus the first visits. The reading: once the search's visits come closer to the
// reference than the teacher's policy (a smaller distance, more mass on its best move), the
// teacher no longer leads the search and holds the network back. The reference is the
// network's own longer search — the best estimate at hand, not the truth: it shares the
// network's blind spots, so it judges the search's direction more kindly than the teacher's.
//
//   thud/build_programs.sh az_teacher_vs_search
//   OMP_NUM_THREADS=4 build-shared/az_teacher_vs_search run=RUN_DIR step=STEP \
//     [sims=(the run's) refs=2000,4000 last=2 max=100 threads=32 batch=32
//      inference_threads=2 seed=1 precision=(the run's) layout=(the run's)
//      depths=(the run's teacher's)
//      mixes=W,... gumbel=0 considered=16 gumbel_scale=1 gumbel_sims=0
//      uct_cs=C,... ref_uct_c=(the run's) temperatures=T,...]
//
// `depths` ("5,5"): the teacher's depths per side instead of the run's.
//
// `judge_depths` ("6,6") with `judge_out=FILE` (2026-11-21; the stop's judge in one pass, the user:
// the judge's own probes repeated this probe's searches): a second teacher at those depths per side
// (the run's finer evaluation, as the first), and per position a line in FILE as this probe's lines
// carry it — position, side, legal, "teacher_best" with the deeper teacher's best-scored moves
// (`best_actions`), the network's, the search's and the long search's top moves met against them,
// and the same `tops` (the deeper teacher's own under "teacher") — for teacher_absorbed.py judge,
// this probe's output its SHALLOW, FILE its DEEP: both judged against the very same searches.
//
// Prints one JSON line per position, then one summary line per side and reference, then per
// side a line with "teacher_best": true (and no "summary" key, so that readers of the summary
// lines written before it skip it). Checks its comparisons on hand-made distributions first
// and stops if they are wrong.

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/match.h"
#include "open_spiel/abseil-cpp/absl/strings/numbers.h"
#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/abseil-cpp/absl/strings/str_split.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"
#include "open_spiel/utils/file.h"
#include "open_spiel/utils/json.h"
#include "thud/az/alpha_zero.h"
#include "thud/az/alphabeta_player.h"
#include "thud/az/device_manager.h"
#include "thud/az/mcts.h"
#include "thud/az/vpevaluator.h"
#include "thud/az/vpnet.h"

namespace {

using open_spiel::Action;
using open_spiel::State;
using open_spiel::thud_az::AlphaBetaPlayer;
using open_spiel::thud_az::MCTSBot;
using open_spiel::thud_az::SearchNode;
using open_spiel::thud_az::torch_az::AlphaZeroConfig;
using open_spiel::thud_az::torch_az::DeviceManager;
using open_spiel::thud_az::torch_az::VPNetEvaluator;
using open_spiel::thud_az::torch_az::VPNetModel;
using Policy = std::map<Action, double>;

// KataGo's forced playouts, as the trainer's (alpha_zero.cc's kForcedPlayoutsK).
constexpr double kForcedPlayoutsK = 2;

// The root's visit counts, normalised: the trainer's policy target without a teacher.
Policy Visits(const SearchNode& root) {
  Policy visits;
  double total = 0;
  for (const SearchNode& c : root.children) total += c.explore_count;
  for (const SearchNode& c : root.children) {
    if (c.explore_count > 0) visits[c.action] = c.explore_count / total;
  }
  return visits;
}

struct Comparison {
  double agrees, mass_on_best, distance;
};

// Cheap signals of a search's root (2026-10-30; the user: could playout caps choose which
// moves get the deep search instead of drawing them?), to see which predicts where a longer
// search changes the target most: how close its two most visited moves are (their visits'
// difference over all the children's); whether its most visited move is not its best valued
// among the moves with at least 5% of the visits (Huang, Coulom and Lin 2010, "unstable
// evaluation": search on); how far its visits moved from the network's prior, KL(visits ||
// prior) (KataGo's "policy surprise"); and its visits' effective moves.
struct Signals {
  double top2_gap = 0, surprise = 0, moves = 1;
  int unstable = 0;
};

double EffectiveMoves(const Policy& p);  // Below.

Signals SearchSignals(const SearchNode& root, const open_spiel::ActionsAndProbs& prior) {
  Signals s;
  std::vector<int> counts;
  double total = 0;
  for (const SearchNode& c : root.children) {
    counts.push_back(c.explore_count);
    total += c.explore_count;
  }
  if (total <= 0) return s;
  std::sort(counts.begin(), counts.end(), std::greater<int>());
  s.top2_gap = (counts[0] - (counts.size() > 1 ? counts[1] : 0)) / total;
  const SearchNode& most = root.BestChild();
  const SearchNode* best_valued = nullptr;
  for (const SearchNode& c : root.children) {
    if (c.explore_count < std::max(1.0, 0.05 * total)) continue;
    if (best_valued == nullptr || c.total_reward / c.explore_count >
                                      best_valued->total_reward / best_valued->explore_count) {
      best_valued = &c;
    }
  }
  s.unstable = best_valued != nullptr && best_valued->action != most.action;
  std::map<Action, double> p(prior.begin(), prior.end());
  const Policy visits = Visits(root);
  for (const auto& [a, v] : visits) s.surprise += v * std::log(v / std::max(p[a], 1e-30));
  s.moves = EffectiveMoves(visits);
  return s;
}

// The exponential of the entropy: as many moves as an even spread with the same entropy.
double EffectiveMoves(const Policy& p) {
  double h = 0;
  for (const auto& [a, q] : p) {
    if (q > 0) h -= q * std::log(q);
  }
  return std::exp(h);
}

// `candidate` against `reference` (both summing to 1; moves missing have probability 0).
Comparison Compare(const Policy& candidate, const Policy& reference) {
  Action best = reference.begin()->first;  // The reference's most visited: the first such.
  for (const auto& [a, p] : reference) {
    if (p > reference.at(best)) best = a;
  }
  double top = 0;
  for (const auto& [a, p] : candidate) top = std::max(top, p);
  int tied = 0;
  bool best_tied = false;
  for (const auto& [a, p] : candidate) {
    if (p >= top - 1e-12) {
      ++tied;
      best_tied |= a == best;
    }
  }
  double distance = 0;
  for (const auto& [a, p] : candidate) {
    auto it = reference.find(a);
    distance += std::abs(p - (it == reference.end() ? 0 : it->second));
  }
  for (const auto& [a, p] : reference) {
    if (!candidate.count(a)) distance += p;
  }
  auto it = candidate.find(best);
  return {best_tied ? 1.0 / tied : 0.0, it == candidate.end() ? 0.0 : it->second, distance / 2};
}

// How `policy` meets the moves in `best` (2026-11-14): the chance that its most likely move is
// one of them, ties shared, and its probability on them.
struct Meet {
  double top_in, mass;
};

Meet MeetBest(const Policy& policy, const std::set<Action>& best) {
  double top = 0, mass = 0;
  for (const auto& [a, p] : policy) {
    top = std::max(top, p);
    if (best.count(a)) mass += p;
  }
  int tied = 0, in = 0;
  for (const auto& [a, p] : policy) {
    if (top > 0 && p >= top - 1e-12) {
      ++tied;
      in += best.count(a);
    }
  }
  return {tied > 0 ? static_cast<double>(in) / tied : 0.0, mass};
}

// The moves tied for `policy`'s highest probability, as MeetBest counts them (2026-11-16):
// ascending, empty for an empty policy.
std::vector<Action> TopActions(const Policy& policy) {
  double top = 0;
  for (const auto& [a, p] : policy) top = std::max(top, p);
  std::vector<Action> tops;
  for (const auto& [a, p] : policy) {
    if (top > 0 && p >= top - 1e-12) tops.push_back(a);
  }
  return tops;  // Ascending: the map's order.
}

// A JSON list of actions, "[3, 17]".
std::string ActionList(const std::vector<Action>& actions) {
  std::string out = "[";
  for (size_t i = 0; i < actions.size(); ++i) {
    absl::StrAppend(&out, i > 0 ? ", " : "", actions[i]);
  }
  return out + "]";
}

// The comparison on hand-made distributions; stops on a wrong result.
void SelfTest() {
  {  // MeetBest (2026-11-14): a top move inside, outside, and tied across the edge.
    auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
    const Policy p = {{1, 0.5}, {2, 0.3}, {3, 0.2}};
    const Meet inside = MeetBest(p, {1});
    const Meet outside = MeetBest(p, {2, 3});
    const Meet tied = MeetBest({{1, 0.4}, {2, 0.4}, {3, 0.2}}, {2});
    if (!(near(inside.top_in, 1) && near(inside.mass, 0.5) && near(outside.top_in, 0) &&
          near(outside.mass, 0.5) && near(tied.top_in, 0.5) && near(tied.mass, 0.4))) {
      open_spiel::SpielFatalError("az_teacher_vs_search: MeetBest's self-test failed");
    }
    // TopActions and ActionList (2026-11-16): one top move, two tied, none.
    if (TopActions(p) != std::vector<Action>{1} ||
        TopActions({{1, 0.4}, {2, 0.4}, {3, 0.2}}) != std::vector<Action>{1, 2} ||
        !TopActions({}).empty() || ActionList({3, 17}) != "[3, 17]" || ActionList({}) != "[]") {
      open_spiel::SpielFatalError("az_teacher_vs_search: TopActions' self-test failed");
    }
  }
  auto near = [](double a, double b) { return std::abs(a - b) < 1e-12; };
  const Policy reference = {{1, 0.6}, {2, 0.3}, {3, 0.1}};
  const Comparison same = Compare(reference, reference);
  const Comparison tied = Compare({{1, 0.25}, {2, 0.25}, {4, 0.25}, {5, 0.25}}, reference);
  const Comparison wrong = Compare({{2, 0.9}, {3, 0.1}}, reference);
  const bool ok = near(same.agrees, 1) && near(same.mass_on_best, 0.6) && near(same.distance, 0) &&
                  near(tied.agrees, 0.25) && near(tied.mass_on_best, 0.25) &&
                  near(tied.distance, 0.5) &&  // (0.35 + 0.05 + 0.1 + 0.25 + 0.25) / 2.
                  near(wrong.agrees, 0) && near(wrong.mass_on_best, 0) && near(wrong.distance, 0.6);
  const bool spread_ok = near(EffectiveMoves({{1, 0.5}, {2, 0.5}}), 2) &&
                         near(EffectiveMoves({{1, 1}}), 1) &&
                         near(EffectiveMoves({{1, 0.25}, {2, 0.25}, {3, 0.25}, {4, 0.25}}), 4);
  if (!ok || !spread_ok) {
    open_spiel::SpielFatalError("az_teacher_vs_search: the comparison's self-test failed");
  }
}

struct Stats {
  double mean, low, high;
};

Stats MeanInterval(const std::vector<double>& v) {
  const int n = v.size();
  double m = 0;
  for (double x : v) m += x;
  m /= std::max(n, 1);
  double var = 0;
  for (double x : v) var += (x - m) * (x - m);
  const double half = n > 1 ? 1.96 * std::sqrt(var / (n - 1) / n) : 0;
  return {m, m - half, m + half};
}

std::string Json(const Stats& s) { return absl::StrFormat("[%.4f, %.4f, %.4f]", s.mean, s.low, s.high); }

Action Find(const State& state, const std::string& move) {
  for (Action a : state.LegalActions()) {
    if (state.ActionToString(a) == move) return a;
  }
  open_spiel::SpielFatalError("No legal action " + move);
}

}  // namespace

int main(int argc, char** argv) {
  SelfTest();
  std::map<std::string, std::string> args;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    const size_t eq = arg.find('=');
    if (eq == std::string::npos) open_spiel::SpielFatalError("Expected key=value: " + arg);
    args[arg.substr(0, eq)] = arg.substr(eq + 1);
  }
  std::vector<std::string> used;
  auto get = [&](const std::string& k, const std::string& d) {
    used.push_back(k);
    return args.count(k) ? args[k] : d;
  };
  const std::string run = get("run", "");
  const int step = std::stoi(get("step", "-1"));
  const std::string sims_arg = get("sims", "");
  // mixes=W,... (2026-10-29: how far to taper the teacher?): for each weight W a candidate
  // mixW, (1 - W) x the first visits + W x teacher, for both sides (the trainer's weights
  // are per side: `target`); empty, the default, none.
  // gumbel=1 (2026-10-29; Gumbel, part two): the candidates gumbel, the completed-Q target of
  // a Gumbel search (MCTSBot::SetGumbel: 16 actions, Gumbel scale 1) at the run's own
  // simulations, and gumbel_target, it mixed with the teacher as `target` mixes the visits.
  // considered=M,... (2026-10-29; the dwarfs' ~250 legal moves under a flat prior: are 16
  // too few?): one Gumbel search for each M; gumbel_scale=S its Gumbel noise (0: the top M
  // by prior, mctx's setting for evaluating perfect-information games).
  const bool with_gumbel = get("gumbel", "0") == "1";
  std::vector<int> considered;
  for (absl::string_view m : absl::StrSplit(get("considered", "16"), ',', absl::SkipEmpty())) {
    int v;
    if (!absl::SimpleAtoi(m, &v) || v < 1) open_spiel::SpielFatalError("considered=M,M,...");
    considered.push_back(v);
  }
  const double gumbel_scale = std::stod(get("gumbel_scale", "1"));
  // gumbel_sims=N,... (2026-10-30; the user: much better targets at a reasonable cost — how
  // does Gumbel do with 400 and 800 simulations?): the Gumbel searches at each budget N, 0 the
  // run's own per side (the default, alone); N both sides', as `sims`.
  std::vector<int> gumbel_sims;
  for (absl::string_view n : absl::StrSplit(get("gumbel_sims", "0"), ',', absl::SkipEmpty())) {
    int v;
    if (!absl::SimpleAtoi(n, &v) || v < 0) open_spiel::SpielFatalError("gumbel_sims=N,N,...");
    gumbel_sims.push_back(v);
  }
  std::vector<double> mixes;
  for (absl::string_view w : absl::StrSplit(get("mixes", ""), ',', absl::SkipEmpty())) {
    mixes.push_back(std::stod(std::string(w)));
  }
  const std::string depths_arg = get("depths", "");  // The teacher's depths per side instead.
  const std::string judge_depths = get("judge_depths", "");  // 2026-11-21: the judge's teacher.
  const std::string judge_out = get("judge_out", "");
  // uct_cs=C,... (2026-11-12; the user: does the lower uct_c that plays better also give
  // better targets?): for each C the candidates visits_cC and target_cC, named by C as given;
  // ref_uct_c=C the references' exploration weight (empty, the default: the run's).
  std::vector<double> uct_cs;
  std::vector<std::string> uct_names;
  for (absl::string_view c : absl::StrSplit(get("uct_cs", ""), ',', absl::SkipEmpty())) {
    double v;
    if (!absl::SimpleAtod(c, &v) || v < 0) open_spiel::SpielFatalError("uct_cs=C,C,...");
    uct_cs.push_back(v);
    uct_names.push_back(std::string(c));
  }
  const std::string ref_uct_c_arg = get("ref_uct_c", "");
  std::vector<double> temperatures;  // temperatures=T,... (2026-11-14): teacher_tT, target_tT.
  for (absl::string_view t : absl::StrSplit(get("temperatures", ""), ',', absl::SkipEmpty())) {
    double v;
    if (!absl::SimpleAtod(t, &v) || v <= 0) open_spiel::SpielFatalError("temperatures=T,T,...");
    temperatures.push_back(v);
  }
  std::vector<int> refs;
  for (absl::string_view s : absl::StrSplit(get("refs", "2000,4000"), ',')) {
    int v;
    if (!absl::SimpleAtoi(s, &v)) open_spiel::SpielFatalError("refs=N,N,...");
    refs.push_back(v);
  }
  const int last = std::stoi(get("last", "2")), max_positions = std::stoi(get("max", "100"));
  const int threads = std::stoi(get("threads", "32")), batch = std::stoi(get("batch", "32"));
  const int inference_threads = std::stoi(get("inference_threads", "2"));
  const int seed = std::stoi(get("seed", "1"));
  const std::string precision_arg = get("precision", "");
  const std::string layout_arg = get("layout", "");  // 2026-11-11: the inference layout.
  for (const auto& [k, v] : args) {
    if (std::find(used.begin(), used.end(), k) == used.end()) {
      open_spiel::SpielFatalError("Unknown argument " + k);
    }
  }
  if (run.empty()) {
    std::cerr << "Usage: az_teacher_vs_search run=RUN_DIR step=STEP [...]" << std::endl;
    return 1;
  }

  // The run's settings.
  AlphaZeroConfig config;
  {
    open_spiel::file::File file(run + "/config.json", "r");
    config.FromJson(open_spiel::json::FromString(file.ReadContents()).value().GetObject());
  }
  namespace az = open_spiel::thud_az::torch_az;
  if (!depths_arg.empty()) config.player_kickstart_depth = depths_arg;
  const std::vector<double> weights = az::KickstartWeights(config);
  // The teacher keeps a reference to its game (2026-11-14: before, to a temporary that was gone
  // at once — unread in the teacher's mode, but dangling): the game kept alive here.
  const std::shared_ptr<const open_spiel::Game> teacher_game = open_spiel::LoadGame(config.game);
  AlphaBetaPlayer teacher(*teacher_game, az::KickstartDepths(config));
  // The run's finer evaluation and ties, as its trainer sets them (2026-11-06): before, this
  // probe's teacher was the plain one with even ties whatever the run's config said.
  az::ConfigureTeacher(config, &teacher);
  const bool ties_by_search = config.kickstart_ties == "search";
  // The judge's deeper teacher (2026-11-21), set up as the run's with its depths.
  if (judge_depths.empty() != judge_out.empty()) {
    open_spiel::SpielFatalError("judge_depths=D,T and judge_out=FILE go together");
  }
  std::unique_ptr<AlphaBetaPlayer> judge_teacher;
  std::ofstream judge_file;
  if (!judge_depths.empty()) {
    AlphaZeroConfig judge_config = config;
    judge_config.player_kickstart_depth = judge_depths;
    judge_teacher =
        std::make_unique<AlphaBetaPlayer>(*teacher_game, az::KickstartDepths(judge_config));
    az::ConfigureTeacher(judge_config, judge_teacher.get());
    judge_file.open(judge_out);
    if (!judge_file) open_spiel::SpielFatalError("judge_out: cannot write " + judge_out);
  }
  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame(config.game);
  // A teacher per temperature in `temperatures`, set up as the run's with kickstart_temperature
  // T (its scores the same: the search's table is one a thread and threat setting, shared).
  std::vector<std::unique_ptr<AlphaBetaPlayer>> tempered_teachers;
  for (double t : temperatures) {
    AlphaZeroConfig tempered_config = config;
    tempered_config.kickstart_temperature = t;
    tempered_teachers.push_back(
        std::make_unique<AlphaBetaPlayer>(*game, az::KickstartDepths(tempered_config)));
    az::ConfigureTeacher(tempered_config, tempered_teachers.back().get());
  }
  const std::string precision = precision_arg.empty() ? config.inference_precision : precision_arg;
  const std::string layout = layout_arg.empty() ? config.inference_layout : layout_arg;
  double ref_uct_c = config.uct_c;
  if (!ref_uct_c_arg.empty() && (!absl::SimpleAtod(ref_uct_c_arg, &ref_uct_c) || ref_uct_c < 0)) {
    open_spiel::SpielFatalError("ref_uct_c=C");
  }
  // The budgets: the trainer's own first (as its config sets it per side), then the others.
  std::vector<int> sims = {0};  // 0: the run's own, per side.
  for (absl::string_view b : absl::StrSplit(sims_arg, ',', absl::SkipEmpty())) {
    int v;
    if (!absl::SimpleAtoi(b, &v) || v <= 0) open_spiel::SpielFatalError("sims=N,N,...");
    sims.push_back(v);
  }
  std::vector<std::string> candidates;
  for (int b : sims) candidates.push_back(b == 0 ? "visits" : absl::StrCat("visits", b));
  // Since 2026-10-29 (Gumbel targets, part one): completed_q, the completed-Q target of the
  // run's own search (CompletedQTarget), and cq_target, the target the trainer would record
  // with it (--policy_target=completed_q: it mixed with the teacher as `target` mixes the
  // visits).
  for (const char* c : {"completed_q", "teacher", "target", "cq_target", "uniform"}) {
    candidates.push_back(c);
  }
  for (double w : mixes) candidates.push_back(absl::StrFormat("mix%.2f", w));
  for (int b = 1; b < sims.size(); ++b) candidates.push_back(absl::StrCat("target", sims[b]));
  // The Gumbel searches, budget by budget, then by count; their candidates' names plain for
  // the default single search of 16, else with M, and with _sN for a budget N but the run's own.
  std::vector<std::pair<int, int>> gumbel_settings;  // (budget, considered).
  for (int n : gumbel_sims) {
    for (int m : considered) {
      if (with_gumbel) gumbel_settings.emplace_back(n, m);
    }
  }
  const bool plain_gumbel = considered == std::vector<int>{16};
  for (const auto& [n, m] : gumbel_settings) {
    const std::string name = absl::StrCat(plain_gumbel ? "gumbel" : absl::StrCat("gumbel", m),
                                          n == 0 ? "" : absl::StrCat("_s", n));
    for (const char* suffix : {"", "_target", "_move"}) candidates.push_back(name + suffix);
  }
  for (const std::string& c : uct_names) {
    candidates.push_back("visits_c" + c);
    candidates.push_back("target_c" + c);
  }
  for (double t : temperatures) {
    candidates.push_back(absl::StrFormat("teacher_t%.2f", t));
    candidates.push_back(absl::StrFormat("target_t%.2f", t));
  }
  std::cerr << absl::StrFormat("az_teacher_vs_search: %s step %d, game %s, the teacher's depths %d, %d, "
                               "weights %g, %g, temperature %g, ties %s, threat %s (%s), positional "
                               "terms %s; precision %s, layout %s; uct_c %g, the references' %g",
                               run, step, config.game, teacher.depth(0), teacher.depth(1),
                               weights[0], weights[1], config.kickstart_temperature,
                               config.kickstart_ties, config.teacher_threat,
                               config.teacher_threat_weights,
                               config.kickstart_ties == "positional" ? config.teacher_terms_weights
                                                                     : "off",
                               precision, layout, config.uct_c, ref_uct_c)
            << std::endl;

  // The positions: each actor's last games, an even sample a side.
  std::vector<std::unique_ptr<State>> by_side[2];
  {
    std::vector<std::string> paths;
    for (const auto& entry : std::filesystem::directory_iterator(run)) {
      const std::string name = entry.path().filename().string();
      if (absl::StartsWith(name, "log-actor-")) paths.push_back(entry.path().string());
    }
    std::sort(paths.begin(), paths.end());
    for (const std::string& path : paths) {
      std::vector<std::string> lines;
      std::ifstream in(path);
      for (std::string line; std::getline(in, line);) {
        if (absl::StrContains(line, "Actions: ") && !absl::StrContains(line, "Opponent:")) {
          lines.push_back(line);
        }
      }
      for (int i = std::max<int>(0, lines.size() - last); i < lines.size(); ++i) {
        std::unique_ptr<State> state = game->NewInitialState();
        const std::string actions = lines[i].substr(lines[i].find("Actions: ") + 9);
        for (absl::string_view move : absl::StrSplit(actions, ' ', absl::SkipEmpty())) {
          if (state->IsTerminal()) break;
          by_side[state->CurrentPlayer()].push_back(state->Clone());
          state->ApplyAction(Find(*state, std::string(move)));
        }
      }
    }
  }
  std::vector<std::unique_ptr<State>> positions;
  for (auto& all : by_side) {
    for (size_t i = 0; i < all.size(); ++i) {
      if (all.size() > max_positions &&
          i * max_positions / all.size() == (i + 1) * max_positions / all.size()) {
        continue;  // An even sample.
      }
      positions.push_back(std::move(all[i]));
    }
  }
  std::cerr << positions.size() << " positions" << std::endl;

  // The network and the searches.
  DeviceManager devices;
  {
    VPNetModel model(*game, run, config.graph_def, "/cpu:0");
    model.LoadCheckpoint(step);
    model.SetInferencePrecision(precision);
    model.SetInferenceLayout(layout);
    devices.AddDevice(std::move(model));
  }
  auto eval = std::make_shared<VPNetEvaluator>(&devices, batch, inference_threads,
                                               /*cache_size=*/1 << 18, /*shards=*/1);
  // As InitAZBot (alpha_zero.cc) builds the trainer's self-play search for `player`, with its
  // own seed and memory; `reference`: no root noise and `simulations` simulations; `uct_c`
  // its exploration weight.
  const std::vector<double> simulations = az::PerPlayerValues(config.player_simulations);
  const std::vector<double> alphas = az::PerPlayerValues(config.player_policy_alpha);
  const std::vector<double> epsilons = az::PerPlayerValues(config.player_policy_epsilon);
  // `budget` 0: the run's own simulations for `player`.
  auto make_bot = [&](int player, bool reference, int budget, int bot_seed, double uct_c) {
    const int own = player < simulations.size() ? static_cast<int>(simulations[player])
                                                : config.max_simulations;
    const int n = budget > 0 ? budget : own;
    const bool listed = player < epsilons.size();
    const double epsilon = reference ? 0 : listed ? epsilons[player] : config.policy_epsilon;
    const double alpha = reference || (listed && epsilon == 0) ? 0
                         : player < alphas.size()              ? alphas[player]
                                                               : config.policy_alpha;
    auto bot = std::make_unique<MCTSBot>(
        *game, eval, uct_c, n, /*max_memory_mb=*/reference ? 2000 : 200,
        /*solve=*/false, bot_seed, /*verbose=*/false,
        open_spiel::thud_az::ChildSelectionPolicy::PUCT, alpha, epsilon,
        /*dont_return_chance_node=*/true, /*max_wall_clock_time=*/-1,
        open_spiel::thud_az::UntriedMoveValueFromString(config.untried_move_value),
        config.untried_move_reduction,
        !reference && config.policy_target_pruning ? kForcedPlayoutsK : 0);
    bot->SetPolicyTemperatures(az::PerPlayerValues(config.player_policy_temperature));
    return bot;
  };

  // Each position: the references, then the candidates, each compared with every reference.
  const int nr = refs.size(), nc = candidates.size(), nb = sims.size();
  // results[i][r][c]: candidate c against reference r; stable[i][r]: reference r against 0.
  std::vector<std::vector<std::vector<Comparison>>> results(
      positions.size(), std::vector<std::vector<Comparison>>(nr));
  std::vector<std::vector<Comparison>> stable(positions.size());
  std::vector<std::vector<double>> spread(positions.size());  // Effective moves per candidate.
  // The teacher's best-scored moves (2026-11-14): their share of the legal moves, then the
  // prior's, the run's own visits' and the first reference's top_in and mass.
  std::vector<std::array<double, 7>> teacher_best(positions.size());
  std::vector<int> side(positions.size());
  std::mutex mu;
  {
    std::atomic<int> next{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
      workers.emplace_back([&, t]() {
        std::vector<std::unique_ptr<MCTSBot>> searches[2];  // By side, then budget.
        for (int p = 0; p < 2; ++p) {
          for (int b = 0; b < nb; ++b) {
            searches[p].push_back(
                make_bot(p, false, sims[b], seed * 1000 + 64 * t + 8 * b + p, config.uct_c));
          }
        }
        // By side, then setting (gumbel_settings), each its own seeds, apart from the others'.
        std::vector<std::unique_ptr<MCTSBot>> gumbel_searches[2];
        for (int p = 0; p < 2; ++p) {
          for (int k = 0; k < gumbel_settings.size(); ++k) {
            gumbel_searches[p].push_back(make_bot(p, false, gumbel_settings[k].first,
                                                  1000000 * (k + 1) + seed * 1000 + 64 * t + 40 + p,
                                                  config.uct_c));
            gumbel_searches[p].back()->SetGumbel(gumbel_settings[k].second, gumbel_scale);
          }
        }
        std::vector<std::unique_ptr<MCTSBot>> references[2];
        for (int p = 0; p < 2; ++p) {
          for (int r = 0; r < nr; ++r) {
            references[p].push_back(make_bot(p, true, refs[r], seed, ref_uct_c));
          }
        }
        // By side, then weight (uct_cs): each seeded as the run's own search (the first budget).
        std::vector<std::unique_ptr<MCTSBot>> uct_searches[2];
        for (int p = 0; p < 2; ++p) {
          for (double c : uct_cs) {
            uct_searches[p].push_back(make_bot(p, false, sims[0], seed * 1000 + 64 * t + p, c));
          }
        }
        for (int i = next++; i < positions.size(); i = next++) {
          const State& state = *positions[i];
          const int p = state.CurrentPlayer();
          side[i] = p;
          std::vector<Policy> ref;
          for (int r = 0; r < nr; ++r) ref.push_back(Visits(*references[p][r]->MCTSearch(state)));
          std::vector<Policy> visits;
          Policy completed_q, cq_target;
          Signals signals;  // Of the run's own search (the first budget).
          for (int b = 0; b < nb; ++b) {
            std::unique_ptr<SearchNode> root = searches[p][b]->MCTSearch(state);
            visits.push_back(Visits(*root));
            if (b == 0) {
              for (const auto& [a, q] : az::CompletedQTarget(*root, state, eval.get())) {
                completed_q[a] = q;
              }
              signals = SearchSignals(*root, eval->Prior(state));
            }
          }
          Policy teacher_policy, target, uniform;
          // The teacher's policy as the trainer mixes it into the target: its ties shared as
          // the run shares them (by the run's own budget's visits with kickstart_ties=search,
          // so the other budgets' and the Gumbel targets use those too).
          const open_spiel::ActionsAndProbs raw_teacher =
              az::TeacherPolicy(state, teacher, config.kickstart_temperature);
          for (const auto& [a, q] : az::TeacherTies(
                   raw_teacher, state, teacher, ties_by_search,
                   open_spiel::ActionsAndProbs(visits[0].begin(), visits[0].end()))) {
            teacher_policy[a] = q;
          }
          const std::vector<Action> legal = state.LegalActions();
          // Tied for the teacher's best score: the softmax of equal scores gives exactly equal
          // probabilities (TeacherTiesBySearch's groups alike).
          double best_q = 0;
          for (const auto& [a, q] : raw_teacher) best_q = std::max(best_q, q);
          std::set<Action> best;
          for (const auto& [a, q] : raw_teacher) {
            if (q == best_q) best.insert(a);
          }
          const open_spiel::ActionsAndProbs prior_list = eval->Prior(state);
          const Policy prior(prior_list.begin(), prior_list.end());
          for (Action a : legal) {
            auto it = visits[0].find(a);
            target[a] = (1 - weights[p]) * (it == visits[0].end() ? 0 : it->second) +
                        weights[p] * teacher_policy[a];
            cq_target[a] = (1 - weights[p]) * completed_q[a] + weights[p] * teacher_policy[a];
            uniform[a] = 1.0 / legal.size();
          }
          std::vector<const Policy*> policies;
          for (const Policy& v : visits) policies.push_back(&v);
          for (const Policy* q : {&completed_q, &teacher_policy, &target, &cq_target, &uniform}) {
            policies.push_back(q);
          }
          std::vector<Policy> mixed(mixes.size());
          for (size_t m = 0; m < mixes.size(); ++m) {
            for (Action a : legal) {
              auto it = visits[0].find(a);
              mixed[m][a] = (1 - mixes[m]) * (it == visits[0].end() ? 0 : it->second) +
                            mixes[m] * teacher_policy[a];
            }
            policies.push_back(&mixed[m]);
          }
          std::vector<Policy> budget_targets(nb);  // targetN for the budgets but the first.
          for (int b = 1; b < nb; ++b) {
            for (Action a : legal) {
              auto it = visits[b].find(a);
              budget_targets[b][a] = (1 - weights[p]) * (it == visits[b].end() ? 0 : it->second) +
                                     weights[p] * teacher_policy[a];
            }
            policies.push_back(&budget_targets[b]);
          }
          // Per considered count: the target, it mixed with the teacher, and the move.
          std::vector<Policy> gumbel(3 * gumbel_searches[p].size());
          for (int m = 0; m < gumbel_searches[p].size(); ++m) {
            Policy& gumbel_policy = gumbel[3 * m];
            Policy& gumbel_target = gumbel[3 * m + 1];
            Policy& gumbel_move = gumbel[3 * m + 2];
            std::unique_ptr<SearchNode> groot = gumbel_searches[p][m]->MCTSearch(state);
            for (const auto& [a, q] : az::CompletedQTarget(*groot, state, eval.get())) {
              gumbel_policy[a] = q;
            }
            for (Action a : legal) {
              gumbel_target[a] = (1 - weights[p]) * gumbel_policy[a] + weights[p] * teacher_policy[a];
              gumbel_move[a] = 0;
            }
            gumbel_move[gumbel_searches[p][m]->GumbelAction(*groot)] = 1;
            for (const Policy* q : {&gumbel_policy, &gumbel_target, &gumbel_move}) policies.push_back(q);
          }
          // Per exploration weight: the visits, and the target from them.
          std::vector<Policy> uct(2 * uct_cs.size());
          for (size_t k = 0; k < uct_cs.size(); ++k) {
            Policy& uct_visits = uct[2 * k];
            Policy& uct_target = uct[2 * k + 1];
            uct_visits = Visits(*uct_searches[p][k]->MCTSearch(state));
            for (Action a : legal) {
              auto it = uct_visits.find(a);
              uct_target[a] = (1 - weights[p]) * (it == uct_visits.end() ? 0 : it->second) +
                              weights[p] * teacher_policy[a];
            }
            policies.push_back(&uct_visits);
            policies.push_back(&uct_target);
          }
          // Per teacher temperature (2026-11-14): its policy, ties shared as `teacher_policy`
          // shares them, and the target with it.
          std::vector<Policy> tempered(2 * tempered_teachers.size());
          for (size_t k = 0; k < tempered_teachers.size(); ++k) {
            Policy& tempered_policy = tempered[2 * k];
            Policy& tempered_target = tempered[2 * k + 1];
            const AlphaBetaPlayer& t = *tempered_teachers[k];
            for (const auto& [a, q] : az::TeacherTies(
                     az::TeacherPolicy(state, t, temperatures[k]), state, t, ties_by_search,
                     open_spiel::ActionsAndProbs(visits[0].begin(), visits[0].end()))) {
              tempered_policy[a] = q;
            }
            for (Action a : legal) {
              auto it = visits[0].find(a);
              tempered_target[a] = (1 - weights[p]) * (it == visits[0].end() ? 0 : it->second) +
                                   weights[p] * tempered_policy[a];
            }
            policies.push_back(&tempered_policy);
            policies.push_back(&tempered_target);
          }
          SPIEL_CHECK_EQ(policies.size(), nc);  // In the order of `candidates`.
          for (const Policy* q : policies) spread[i].push_back(EffectiveMoves(*q));
          std::string line = absl::StrFormat("{\"position\": %d, \"side\": \"%s\", \"legal\": %d", i,
                                             p == 0 ? "dwarfs" : "trolls", legal.size());
          // The signals (2026-10-30), and the teacher's: its best score's lead over the second
          // best in points (its temperature x the log of their probabilities' ratio; 0 if tied).
          std::vector<double> taught;
          for (const auto& [a, q] : teacher_policy) taught.push_back(q);
          std::sort(taught.begin(), taught.end(), std::greater<double>());
          const double teacher_gap =
              taught.size() > 1 && taught[1] > 0
                  ? config.kickstart_temperature * std::log(taught[0] / taught[1])
                  : 99;
          absl::StrAppendFormat(&line,
                                ", \"signals\": {\"top2_gap\": %.4f, \"unstable\": %d, "
                                "\"surprise\": %.4f, \"moves\": %.3f, \"teacher_gap\": %.3f}",
                                signals.top2_gap, signals.unstable, signals.surprise,
                                signals.moves, teacher_gap);
          {
            const Meet mp = MeetBest(prior, best), mv = MeetBest(visits[0], best),
                       mr = MeetBest(ref[0], best), mt = MeetBest(teacher_policy, best),
                       mn = MeetBest(uniform, best);
            const double share = static_cast<double>(best.size()) / legal.size();
            teacher_best[i] = {share, mp.top_in, mp.mass, mv.top_in, mv.mass, mr.top_in, mr.mass};
            absl::StrAppendFormat(
                &line,
                ", \"teacher_best\": {\"moves\": %d, \"share\": %.4f, \"prior\": [%.4f, %.4f], "
                "\"visits\": [%.4f, %.4f], \"ref\": [%.4f, %.4f], \"teacher\": [%.4f, %.4f], "
                "\"uniform\": [%.4f, %.6f], \"best_actions\": %s, \"tops\": {\"prior\": %s, "
                "\"visits\": %s, \"ref\": %s, \"teacher\": %s}}",
                best.size(), share, mp.top_in, mp.mass, mv.top_in, mv.mass, mr.top_in, mr.mass,
                mt.top_in, mt.mass, mn.top_in, mn.mass,
                ActionList(std::vector<Action>(best.begin(), best.end())),
                ActionList(TopActions(prior)), ActionList(TopActions(visits[0])),
                ActionList(TopActions(ref[0])), ActionList(TopActions(teacher_policy)));
          }
          for (int r = 1; r < nr; ++r) {
            const Comparison c = Compare(ref[0], ref[r]);
            stable[i].push_back(c);
            absl::StrAppendFormat(&line, ", \"ref%d_vs_ref%d\": {\"agrees\": %.3f, \"distance\": %.4f}",
                                  refs[0], refs[r], c.agrees, c.distance);
          }
          for (int r = 0; r < nr; ++r) {
            for (int c = 0; c < nc; ++c) {
              const Comparison x = Compare(*policies[c], ref[r]);
              results[i][r].push_back(x);
              absl::StrAppendFormat(&line,
                                    ", \"%s_ref%d\": {\"agrees\": %.3f, \"mass_on_best\": %.4f, "
                                    "\"distance\": %.4f}",
                                    candidates[c], refs[r], x.agrees, x.mass_on_best, x.distance);
            }
          }
          // The judge's line (2026-11-21): the deeper teacher's best-scored moves against the same
          // searches' top moves.
          std::string judge_line;
          if (judge_teacher != nullptr) {
            const open_spiel::ActionsAndProbs raw_judge =
                az::TeacherPolicy(state, *judge_teacher, config.kickstart_temperature);
            double judge_q = 0;
            for (const auto& [a, q] : raw_judge) judge_q = std::max(judge_q, q);
            std::set<Action> deep_best;
            for (const auto& [a, q] : raw_judge) {
              if (q == judge_q) deep_best.insert(a);
            }
            const Policy judge_policy(raw_judge.begin(), raw_judge.end());
            const Meet jp = MeetBest(prior, deep_best), jv = MeetBest(visits[0], deep_best),
                       jr = MeetBest(ref[0], deep_best), jt = MeetBest(judge_policy, deep_best),
                       jn = MeetBest(uniform, deep_best);
            judge_line = absl::StrFormat(
                "{\"position\": %d, \"side\": \"%s\", \"legal\": %d, \"depths\": \"%s\", "
                "\"teacher_best\": {\"moves\": %d, \"share\": %.4f, \"prior\": [%.4f, %.4f], "
                "\"visits\": [%.4f, %.4f], \"ref\": [%.4f, %.4f], \"teacher\": [%.4f, %.4f], "
                "\"uniform\": [%.4f, %.6f], \"best_actions\": %s, \"tops\": {\"prior\": %s, "
                "\"visits\": %s, \"ref\": %s, \"teacher\": %s}}}",
                i, p == 0 ? "dwarfs" : "trolls", legal.size(), judge_depths, deep_best.size(),
                static_cast<double>(deep_best.size()) / legal.size(), jp.top_in, jp.mass,
                jv.top_in, jv.mass, jr.top_in, jr.mass, jt.top_in, jt.mass, jn.top_in, jn.mass,
                ActionList(std::vector<Action>(deep_best.begin(), deep_best.end())),
                ActionList(TopActions(prior)), ActionList(TopActions(visits[0])),
                ActionList(TopActions(ref[0])), ActionList(TopActions(judge_policy)));
          }
          std::lock_guard<std::mutex> lock(mu);
          std::cout << line << "}" << std::endl;
          if (!judge_line.empty()) judge_file << judge_line << std::endl;
        }
      });
    }
    for (auto& w : workers) w.join();
  }

  // Per side: the references' stability, then per reference each candidate, and the
  // teacher and the target against the visits, paired.
  for (int s = 0; s < 2; ++s) {
    for (int r = 1; r < nr; ++r) {
      std::vector<double> agrees, distance;
      for (size_t i = 0; i < positions.size(); ++i) {
        if (side[i] != s) continue;
        agrees.push_back(stable[i][r - 1].agrees);
        distance.push_back(stable[i][r - 1].distance);
      }
      std::cout << absl::StrFormat("{\"summary\": true, \"stability\": true, \"side\": \"%s\", "
                                   "\"ref\": %d, \"deeper_ref\": %d, \"positions\": %d, "
                                   "\"agrees\": %s, \"distance\": %s}",
                                   s == 0 ? "dwarfs" : "trolls", refs[0], refs[r], agrees.size(),
                                   Json(MeanInterval(agrees)), Json(MeanInterval(distance)))
                << std::endl;
    }
    for (int r = 0; r < nr; ++r) {
      for (int c = 0; c < nc; ++c) {
        std::vector<double> agrees, mass, distance, d_agrees, d_mass, d_distance, moves;
        for (size_t i = 0; i < positions.size(); ++i) {
          if (side[i] != s) continue;
          moves.push_back(spread[i][c]);
          const Comparison& x = results[i][r][c];
          const Comparison& visits = results[i][r][0];
          agrees.push_back(x.agrees);
          mass.push_back(x.mass_on_best);
          distance.push_back(x.distance);
          d_agrees.push_back(x.agrees - visits.agrees);
          d_mass.push_back(x.mass_on_best - visits.mass_on_best);
          d_distance.push_back(x.distance - visits.distance);
        }
        std::cout << absl::StrFormat(
                         "{\"summary\": true, \"side\": \"%s\", \"candidate\": \"%s\", \"ref\": %d, "
                         "\"positions\": %d, \"agrees\": %s, \"mass_on_best\": %s, \"distance\": %s, "
                         "\"effective_moves\": %s, "
                         "\"minus_visits\": {\"agrees\": %s, \"mass_on_best\": %s, \"distance\": %s}}",
                         s == 0 ? "dwarfs" : "trolls", candidates[c], refs[r], agrees.size(),
                         Json(MeanInterval(agrees)), Json(MeanInterval(mass)),
                         Json(MeanInterval(distance)), Json(MeanInterval(moves)),
                         Json(MeanInterval(d_agrees)),
                         Json(MeanInterval(d_mass)), Json(MeanInterval(d_distance)))
                  << std::endl;
      }
    }
  }
  // Per side: the teacher's best-scored moves (2026-11-14), no "summary" key (above).
  for (int s = 0; s < 2; ++s) {
    std::vector<std::vector<double>> v(7);
    for (size_t i = 0; i < positions.size(); ++i) {
      if (side[i] != s) continue;
      for (int k = 0; k < 7; ++k) v[k].push_back(teacher_best[i][k]);
    }
    std::cout << absl::StrFormat(
                     "{\"teacher_best\": true, \"side\": \"%s\", \"ref\": %d, \"positions\": %d, "
                     "\"best_share\": %s, \"prior_top_in\": %s, \"prior_mass\": %s, "
                     "\"visits_top_in\": %s, \"visits_mass\": %s, \"ref_top_in\": %s, "
                     "\"ref_mass\": %s}",
                     s == 0 ? "dwarfs" : "trolls", refs[0], v[0].size(), Json(MeanInterval(v[0])),
                     Json(MeanInterval(v[1])), Json(MeanInterval(v[2])), Json(MeanInterval(v[3])),
                     Json(MeanInterval(v[4])), Json(MeanInterval(v[5])), Json(MeanInterval(v[6])))
              << std::endl;
  }
  return 0;
}

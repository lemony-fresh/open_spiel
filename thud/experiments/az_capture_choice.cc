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

// Do the trolls' non-captures make sense, where a capture is available? (thud/PLAN.md, the
// regression gates: the trolls' captures gate failed R8_665, its prior's top move a capture
// in 0.870 of the positions against N161's 1.000; the share fell with the depth-5 teacher,
// R5_331, 2026-11-09.)
//
// Takes the positions az_capture_targets takes — the troll positions with a capture among
// their legal moves, from a run's actor logs, the same even sample — and for each the
// network's prior's top move, scored with every other legal move by kickstarting's teacher's
// search on material alone (MaterialSearch, no threat term, every score exact) at each depth
// of `depths`: the points for the trolls after that many plies. Per position: the best
// score, the best capture's, the prior's move's; and a control, a non-capture drawn at random
// (seeded by `seed` and the position), scored alike — if the teacher rated random
// non-captures as well as captures, it could not tell a sound non-capture from a forgotten
// capture.
//
//   thud/az/build.sh thud/experiments/az_capture_choice.cc
//   OMP_NUM_THREADS=1 build-shared/az_capture_choice a=RUN_DIR:STEP logs=RUN_DIR \
//     [depths=4,5,6 last=3 max=200 threads=8 seed=1]
//
// Prints one JSON line per position, then a summary line per depth and group: the positions
// whose prior's top move is a non-capture, those whose is a capture, and the control.
//
// Since 2026-11-23 (the user: do our dwarfs capture what a 6-ply alpha-beta would? thud/PLAN.md,
// #plan-opponent-taper, step 1) also:
//   side=dwarfs   the dwarfs' positions with a capture (a hurl) among their legal moves instead,
//                 scored from the dwarfs' side (default trolls, as before);
//   sims=N        also the network's search's move, searched as it plays (our copy of MCTSBot,
//                 no root noise, a fresh tree: `uct_c`, default 0.75, R8's; `untried` and
//                 `reduction`, default sibling_mean_minus_reduction and 0.2; `temperature` the
//                 policy temperatures per player, e.g. 1,1), scored alike (default 0: none);
//   positions_out=FILE  the positions examined, one a line as the moves from the start, so that
//                 later networks are probed on the very same ones: positions=FILE reads them,
//                 every one (`max` ignored; and needs no logs=).
// And a summary line per depth, verdict and chooser — the verdict the teacher's at that depth:
// "capture needed" (the best capture scores above every non-capture: the position asks for a
// capture), "capture tied" (the best capture and the best non-capture score alike) and "capture
// loses" (some non-capture scores above every capture); the choosers the prior's top move, the
// search's move and, as the control, a legal move drawn uniformly (its expected values, exact):
// the share of positions where the chooser's move captures, where it scores the best, and its
// mean score below the best. A network that captured what the teacher would has a capture share
// near 1 where a capture is needed; the uniform chooser's share there is the captures' share of
// the legal moves, a few percent.

#include <algorithm>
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
#include <thread>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/match.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/abseil-cpp/absl/strings/str_join.h"
#include "open_spiel/abseil-cpp/absl/strings/str_split.h"
#include "open_spiel/games/thud/thud.h"
#include "open_spiel/spiel.h"
#include "thud/az/alpha_zero.h"
#include "thud/az/device_manager.h"
#include "thud/az/material_search.h"
#include "thud/az/mcts.h"
#include "thud/az/vpevaluator.h"
#include "thud/az/vpnet.h"

namespace {

using open_spiel::Action;
using open_spiel::State;
using open_spiel::thud_az::MaterialSearch;
using open_spiel::thud_az::MCTSBot;
using open_spiel::thud_az::torch_az::DeviceManager;
using open_spiel::thud_az::torch_az::VPNetEvaluator;
using open_spiel::thud_az::torch_az::VPNetModel;
namespace thud = open_spiel::thud;

Action Find(const State& state, const std::string& move) {
  for (Action a : state.LegalActions()) {
    if (state.ActionToString(a) == move) return a;
  }
  open_spiel::SpielFatalError("No legal action " + move);
}

bool IsCapture(const State& state, Action a) {
  return absl::EndsWith(state.ActionToString(a), "x");
}

// A number for JSON: null where there is none (NAN).
std::string Num(double v, int decimals) {
  return std::isnan(v) ? "null" : absl::StrFormat("%.*f", decimals, v);
}

// One position's facts at one depth: the scores of the moves that matter.
struct Scored {
  double best = 0;          // The best score of any legal move.
  double best_capture = 0;  // The best capture's.
  double move = 0;          // The prior's top move's.
  double control = NAN;     // The random non-capture's (NAN: the position has none).
  bool capture_best = false;  // A capture among the moves with the best score.
  double best_quiet = NAN;  // The best non-capture's (NAN: the position has none).
  double search = NAN;      // The search's move's (NAN: no search).
  // A uniformly drawn legal move's expectations: it captures, it scores the best, its score
  // less the best.
  double uniform_capture = 0, uniform_best = 0, uniform_gap = 0;
};

struct Position {
  std::unique_ptr<State> state;
  std::vector<Action> legal;
  Action move = -1;     // The prior's top move.
  double move_prior = 0;
  Action control = -1;  // The random non-capture (-1: none).
  Action search = -1;   // The search's move (-1: no search).
  std::vector<std::string> moves;  // The moves from the start to the position.
  std::vector<Scored> scored;  // One a depth.
  std::vector<double> seconds;
};

void Summarise(const std::string& network, int depth, const std::string& group,
               const std::vector<const Scored*>& rows, bool control) {
  int n = 0, best = 0, capture_best = 0, above = 0, equal = 0, below = 0;
  double gap = 0, worst = 0;
  for (const Scored* s : rows) {
    const double v = control ? s->control : s->move;
    if (std::isnan(v)) continue;
    ++n;
    best += v == s->best;
    capture_best += s->capture_best;
    const double d = v - s->best_capture;  // Against the best capture: > 0 better.
    gap += d;
    worst = std::min(worst, d);
    above += d > 0;
    equal += d == 0;
    below += d < 0;
  }
  std::cout << absl::StrFormat(
                   "{\"summary\": true, \"a\": \"%s\", \"depth\": %d, \"group\": \"%s\", "
                   "\"positions\": %d, \"move_best\": %s, \"capture_best\": %s, "
                   "\"move_minus_best_capture\": %s, \"worst\": %.0f, "
                   "\"above_best_capture\": %d, \"equal\": %d, \"below\": %d}",
                   network, depth, group, n, Num(n ? double(best) / n : NAN, 3),
                   Num(n ? double(capture_best) / n : NAN, 3), Num(n ? gap / n : NAN, 3), worst,
                   above, equal, below)
            << std::endl;
}

// The verdict of a position's scores at one depth: the capture needed, tied or losing.
std::string Verdict(const Scored& s) {
  if (std::isnan(s.best_quiet) || s.best_capture > s.best_quiet) return "capture needed";
  return s.best_capture == s.best_quiet ? "capture tied" : "capture loses";
}

// The choosers' readings over the positions of one verdict (or every position: "all").
void SummariseVerdict(const std::string& network, const std::string& side, int depth,
                      const std::string& verdict,
                      const std::vector<std::pair<const Scored*, const Position*>>& rows,
                      bool searched) {
  struct Reading {
    int n = 0;
    double capture = 0, best = 0, gap = 0;
  };
  Reading prior, search, uniform;
  for (const auto& [s, p] : rows) {
    if (verdict != "all" && Verdict(*s) != verdict) continue;
    ++prior.n;
    prior.capture += IsCapture(*p->state, p->move);
    prior.best += s->move == s->best;
    prior.gap += s->best - s->move;
    if (searched) {
      ++search.n;
      search.capture += IsCapture(*p->state, p->search);
      search.best += s->search == s->best;
      search.gap += s->best - s->search;
    }
    ++uniform.n;
    uniform.capture += s->uniform_capture;
    uniform.best += s->uniform_best;
    uniform.gap += s->uniform_gap;
  }
  auto fields = [](const std::string& name, const Reading& r) {
    return absl::StrFormat("\"%s_capture\": %s, \"%s_best\": %s, \"%s_below_best\": %s", name,
                           Num(r.n ? r.capture / r.n : NAN, 3), name,
                           Num(r.n ? r.best / r.n : NAN, 3), name,
                           Num(r.n ? r.gap / r.n : NAN, 3));
  };
  std::cout << absl::StrFormat(
                   "{\"summary\": true, \"a\": \"%s\", \"side\": \"%s\", \"depth\": %d, "
                   "\"verdict\": \"%s\", \"positions\": %d, %s, %s, %s}",
                   network, side, depth, verdict, prior.n, fields("prior", prior),
                   searched ? fields("search", search)
                            : std::string("\"search_capture\": null"),
                   fields("uniform", uniform))
            << std::endl;
}

}  // namespace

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
  const std::string spec = get("a", ""), logs = get("logs", "");
  const int last = std::stoi(get("last", "3")), max_positions = std::stoi(get("max", "200"));
  const int threads = std::stoi(get("threads", "8")), seed = std::stoi(get("seed", "1"));
  const std::string side = get("side", "trolls");
  if (side != "trolls" && side != "dwarfs") open_spiel::SpielFatalError("side=trolls|dwarfs");
  const open_spiel::Player mover = side == "dwarfs" ? thud::kDwarfPlayer : thud::kTrollPlayer;
  const int sims = std::stoi(get("sims", "0"));
  const double uct_c = std::stod(get("uct_c", "0.75")), reduction = std::stod(get("reduction", "0.2"));
  const std::string untried = get("untried", "sibling_mean_minus_reduction");
  const std::string temperature = get("temperature", "");
  const std::string positions_in = get("positions", ""), positions_out = get("positions_out", "");
  std::vector<int> depths;
  for (absl::string_view d : absl::StrSplit(get("depths", "4,5,6"), ',')) {
    depths.push_back(std::stoi(std::string(d)));
  }
  if (spec.empty() || (logs.empty() == positions_in.empty())) {
    std::cerr << "Usage: az_capture_choice a=DIR:STEP logs=RUN_DIR|positions=FILE [...]"
              << std::endl;
    return 1;
  }
  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame("thud");

  // The side's positions with a capture available, as az_capture_targets takes the trolls'.
  std::vector<std::unique_ptr<State>> all;
  std::vector<std::vector<std::string>> all_moves;  // Each one's moves from the start.
  std::vector<std::string> paths;
  if (!logs.empty()) {
    for (const auto& entry : std::filesystem::directory_iterator(logs)) {
      const std::string name = entry.path().filename().string();
      if (absl::StartsWith(name, "log-actor-")) paths.push_back(entry.path().string());
    }
  }
  std::sort(paths.begin(), paths.end());
  int games = 0;
  if (!positions_in.empty()) {  // A frozen set: every line one position's moves.
    std::ifstream in(positions_in);
    if (!in) open_spiel::SpielFatalError("Cannot read " + positions_in);
    for (std::string line; std::getline(in, line);) {
      std::unique_ptr<State> state = game->NewInitialState();
      std::vector<std::string> moves;
      for (absl::string_view move : absl::StrSplit(line, ' ', absl::SkipEmpty())) {
        state->ApplyAction(Find(*state, std::string(move)));
        moves.emplace_back(move);
      }
      bool capture = false;
      for (Action a : state->LegalActions()) capture = capture || IsCapture(*state, a);
      if (state->IsTerminal() || state->CurrentPlayer() != mover || !capture) {
        open_spiel::SpielFatalError("Not a " + side + " position with a capture: " + line);
      }
      all.push_back(std::move(state));
      all_moves.push_back(std::move(moves));
    }
  }
  for (const std::string& path : paths) {
    std::vector<std::string> lines;
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
      if (absl::StrContains(line, "Actions: ") && !absl::StrContains(line, "Opponent:")) {
        lines.push_back(line);
      }
    }
    for (int i = std::max<int>(0, lines.size() - last); i < lines.size(); ++i) {
      ++games;
      const std::string actions = lines[i].substr(lines[i].find("Actions: ") + 9);
      std::unique_ptr<State> state = game->NewInitialState();
      std::vector<std::string> moves;
      for (absl::string_view move : absl::StrSplit(actions, ' ', absl::SkipEmpty())) {
        if (state->IsTerminal()) break;
        if (state->CurrentPlayer() == mover) {
          for (Action a : state->LegalActions()) {
            if (IsCapture(*state, a)) {
              all.push_back(state->Clone());
              all_moves.push_back(moves);
              break;
            }
          }
        }
        state->ApplyAction(Find(*state, std::string(move)));
        moves.emplace_back(move);
      }
    }
  }
  std::vector<Position> positions;
  for (int i = 0; i < all.size(); ++i) {
    if (positions_in.empty() && all.size() > max_positions &&
        i * max_positions / all.size() == (i + 1) * max_positions / all.size()) {
      continue;  // An even sample, as az_capture_targets' (a frozen set read whole).
    }
    Position p;
    p.state = std::move(all[i]);
    p.moves = std::move(all_moves[i]);
    positions.push_back(std::move(p));
  }
  std::cerr << absl::StrFormat("%d games, %d %s positions with a capture, %d examined\n", games,
                               all.size(), side == "dwarfs" ? "dwarf" : "troll", positions.size());
  if (!positions_out.empty()) {
    std::ofstream out(positions_out);
    for (const Position& p : positions) out << absl::StrJoin(p.moves, " ") << "\n";
    if (!out) open_spiel::SpielFatalError("Cannot write " + positions_out);
  }

  // The network's prior's top move, and the control's random non-capture.
  DeviceManager devices;
  const size_t colon = spec.rfind(':');
  VPNetModel model(*game, spec.substr(0, colon), "vpnet.pb", "/cpu:0");
  model.LoadCheckpoint(std::stoi(spec.substr(colon + 1)));
  devices.AddDevice(std::move(model));
  auto eval = std::make_shared<VPNetEvaluator>(&devices, /*batch=*/1, /*threads=*/1,
                                               /*cache=*/1 << 12, /*cache_shards=*/1);
  for (int i = 0; i < positions.size(); ++i) {
    Position& p = positions[i];
    p.legal = p.state->LegalActions();
    double best_p = -1;
    for (const auto& [a, prob] : eval->Prior(*p.state)) {
      if (prob > best_p) {
        best_p = prob;
        p.move = a;
      }
    }
    p.move_prior = best_p;
    std::vector<Action> quiet;
    for (Action a : p.legal) {
      if (!IsCapture(*p.state, a)) quiet.push_back(a);
    }
    if (!quiet.empty()) {
      std::mt19937 rng(seed * 1000003 + i);
      p.control = quiet[std::uniform_int_distribution<int>(0, quiet.size() - 1)(rng)];
    }
  }
  if (sims > 0) {  // The search's move, as the network plays (no root noise, a fresh tree).
    MCTSBot bot(*game, eval, uct_c, sims, /*max_memory_mb=*/1000, /*solve=*/false, seed,
                /*verbose=*/false, open_spiel::thud_az::ChildSelectionPolicy::PUCT, 0, 0,
                /*dont_return_chance_node=*/false, /*max_wall_clock_time=*/-1,
                open_spiel::thud_az::UntriedMoveValueFromString(untried), reduction);
    bot.SetPolicyTemperatures(open_spiel::thud_az::torch_az::PerPlayerValues(temperature));
    const auto t0 = std::chrono::steady_clock::now();
    for (Position& p : positions) p.search = bot.Step(*p.state);
    std::cerr << absl::StrFormat(
        "searched %d positions at %d simulations in %.0f s\n", positions.size(), sims,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }

  // The teacher's scores, each thread its own search (and table) over a share of positions.
  auto work = [&](int t) {
    MaterialSearch search(open_spiel::thud_az::Evaluation::kMaterial, /*captures_first=*/true,
                          /*killers=*/true, MaterialSearch::kTeacherTableBits);
    for (int i = t; i < positions.size(); i += threads) {
      Position& p = positions[i];
      for (int depth : depths) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<double> scores = search.Scores(*p.state, depth);
        p.seconds.push_back(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        Scored s;
        s.best = *std::max_element(scores.begin(), scores.end());
        s.best_capture = -1e9;
        for (int k = 0; k < p.legal.size(); ++k) {
          const bool capture = IsCapture(*p.state, p.legal[k]);
          if (capture) s.best_capture = std::max(s.best_capture, scores[k]);
          if (!capture) s.best_quiet = std::isnan(s.best_quiet) ? scores[k]
                                                                : std::max(s.best_quiet, scores[k]);
          if (capture && scores[k] == s.best) s.capture_best = true;
          if (p.legal[k] == p.move) s.move = scores[k];
          if (p.legal[k] == p.control) s.control = scores[k];
          if (p.legal[k] == p.search) s.search = scores[k];
          s.uniform_capture += capture;
          s.uniform_best += scores[k] == s.best;
          s.uniform_gap += s.best - scores[k];
        }
        s.uniform_capture /= p.legal.size();
        s.uniform_best /= p.legal.size();
        s.uniform_gap /= p.legal.size();
        p.scored.push_back(s);
      }
    }
  };
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; ++t) pool.emplace_back(work, t);
  for (std::thread& th : pool) th.join();

  for (const Position& p : positions) {
    std::vector<std::string> per_depth;
    for (int d = 0; d < depths.size(); ++d) {
      const Scored& s = p.scored[d];
      per_depth.push_back(absl::StrFormat(
          "{\"depth\": %d, \"best\": %.0f, \"best_capture\": %.0f, \"move\": %.0f, "
          "\"control\": %s, \"capture_best\": %d, \"best_quiet\": %s, \"search\": %s, "
          "\"verdict\": \"%s\", \"seconds\": %.3f}",
          depths[d], s.best, s.best_capture, s.move, Num(s.control, 0), s.capture_best,
          Num(s.best_quiet, 0), Num(s.search, 0), Verdict(s), p.seconds[d]));
    }
    std::cout << absl::StrFormat(
                     "{\"side\": \"%s\", \"turn\": %d, \"legal\": %d, \"move\": \"%s\", "
                     "\"move_is_capture\": %d, \"move_prior\": %.4f, \"search\": \"%s\", "
                     "\"search_is_capture\": %s, \"control\": \"%s\", \"depths\": [%s]}",
                     side, p.moves.size(), p.legal.size(), p.state->ActionToString(p.move),
                     IsCapture(*p.state, p.move) ? 1 : 0, p.move_prior,
                     p.search >= 0 ? p.state->ActionToString(p.search) : "",
                     p.search >= 0 ? (IsCapture(*p.state, p.search) ? "1" : "0") : "null",
                     p.control >= 0 ? p.state->ActionToString(p.control) : "",
                     absl::StrJoin(per_depth, ", "))
              << std::endl;
  }
  for (int d = 0; d < depths.size(); ++d) {
    std::vector<const Scored*> quiet, capture, every;
    for (const Position& p : positions) {
      (IsCapture(*p.state, p.move) ? capture : quiet).push_back(&p.scored[d]);
      every.push_back(&p.scored[d]);
    }
    Summarise(spec, depths[d], "prior top a non-capture", quiet, false);
    Summarise(spec, depths[d], "prior top a capture", capture, false);
    Summarise(spec, depths[d], "control: a random non-capture", every, true);
    std::vector<std::pair<const Scored*, const Position*>> rows;
    for (const Position& p : positions) rows.emplace_back(&p.scored[d], &p);
    for (const char* verdict : {"capture needed", "capture tied", "capture loses", "all"}) {
      SummariseVerdict(spec, side, depths[d], verdict, rows, sims > 0);
    }
  }
  return 0;
}

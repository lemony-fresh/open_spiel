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
#include "thud/az/vpevaluator.h"
#include "thud/az/vpnet.h"

namespace {

using open_spiel::Action;
using open_spiel::State;
using open_spiel::thud_az::MaterialSearch;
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
};

struct Position {
  std::unique_ptr<State> state;
  std::vector<Action> legal;
  Action move = -1;     // The prior's top move.
  double move_prior = 0;
  Action control = -1;  // The random non-capture (-1: none).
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
  std::vector<int> depths;
  for (absl::string_view d : absl::StrSplit(get("depths", "4,5,6"), ',')) {
    depths.push_back(std::stoi(std::string(d)));
  }
  if (spec.empty() || logs.empty()) {
    std::cerr << "Usage: az_capture_choice a=DIR:STEP logs=RUN_DIR [...]" << std::endl;
    return 1;
  }
  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame("thud");

  // The troll positions with a capture available, as az_capture_targets takes them.
  std::vector<std::unique_ptr<State>> all;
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
    for (int i = std::max<int>(0, lines.size() - last); i < lines.size(); ++i) {
      ++games;
      const std::string actions = lines[i].substr(lines[i].find("Actions: ") + 9);
      std::unique_ptr<State> state = game->NewInitialState();
      for (absl::string_view move : absl::StrSplit(actions, ' ', absl::SkipEmpty())) {
        if (state->IsTerminal()) break;
        if (state->CurrentPlayer() == thud::kTrollPlayer) {
          for (Action a : state->LegalActions()) {
            if (IsCapture(*state, a)) {
              all.push_back(state->Clone());
              break;
            }
          }
        }
        state->ApplyAction(Find(*state, std::string(move)));
      }
    }
  }
  std::vector<Position> positions;
  for (int i = 0; i < all.size(); ++i) {
    if (all.size() > max_positions &&
        i * max_positions / all.size() == (i + 1) * max_positions / all.size()) {
      continue;  // An even sample, as az_capture_targets'.
    }
    Position p;
    p.state = std::move(all[i]);
    positions.push_back(std::move(p));
  }
  std::cerr << absl::StrFormat("%d games, %d troll positions with a capture, %d examined\n",
                               games, all.size(), positions.size());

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
          if (capture && scores[k] == s.best) s.capture_best = true;
          if (p.legal[k] == p.move) s.move = scores[k];
          if (p.legal[k] == p.control) s.control = scores[k];
        }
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
          "\"control\": %s, \"capture_best\": %d, \"seconds\": %.3f}",
          depths[d], s.best, s.best_capture, s.move, Num(s.control, 0), s.capture_best,
          p.seconds[d]));
    }
    std::cout << absl::StrFormat(
                     "{\"legal\": %d, \"move\": \"%s\", \"move_is_capture\": %d, "
                     "\"move_prior\": %.4f, \"control\": \"%s\", \"depths\": [%s]}",
                     p.legal.size(), p.state->ActionToString(p.move),
                     IsCapture(*p.state, p.move) ? 1 : 0, p.move_prior,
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
  }
  return 0;
}

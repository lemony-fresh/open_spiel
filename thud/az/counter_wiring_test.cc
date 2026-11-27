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

// Tests where the quiet-turn counter's reading (2026-11-26; thud/az/network_observation.h,
// thud/PLAN.md #plan-new-planes, the counter) reaches the network: the evaluator, the recorded
// trajectories and the trainer's config. counter_reading_test tests the values themselves.
//   1. VPNetEvaluator: by default (upstream's) the network's outputs on the game's own
//      observation; with SetCounterReading(kTurnsLeft) its outputs on NetworkObservation's.
//      At L = 200 and c = 150 the two priors differ (the control: the network's outputs
//      depend on the counter plane, so a reading not passed on would fail; the prior, since a
//      fresh network's value head may have every rectifier off, its value a constant); at
//      L = 100 they are the same, bit for bit.
//   2. PlayGame records each position's observation in the reading it is given: at L = 101
//      (so that the readings differ from the second quiet turn on) every recorded
//      observation equals NetworkObservation in that reading of the position replayed from
//      the recorded moves, and without the argument the game's own; the control: some
//      positions have c >= 2, where the two differ.
//   3. AlphaZeroConfig: counter_game_limit false by default, written by ToJson, read back
//      both ways, and false from a config.json without it (a run's before 2026-11-26).
// A small network with random weights (16 filters, 2 blocks, the input planes, as our
// runs' structure); the games' searches with a stand-in evaluator (no network).
//
//   thud/run_tests.sh counter_wiring_test   # builds and runs it

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

#include "open_spiel/games/thud/thud.h"
#include "open_spiel/spiel.h"
#include "open_spiel/utils/logger.h"
#include "thud/az/alpha_zero.h"
#include "thud/az/device_manager.h"
#include "thud/az/mcts.h"
#include "thud/az/network_observation.h"
#include "thud/az/thud_features.h"
#include "thud/az/vpevaluator.h"
#include "thud/az/vpnet.h"

namespace {

namespace az = open_spiel::thud_az;
namespace thud = open_spiel::thud;
using az::CounterReading;
using az::NetworkObservation;
using az::torch_az::VPNetModel;

int failures = 0;
void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
  failures += !ok;
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// A state of `game` after `turns` quiet turns from the start (a capture only when no quiet
// move is left), seeded.
std::unique_ptr<open_spiel::State> AfterQuietTurns(const open_spiel::Game& game, int turns,
                                                   unsigned seed) {
  std::mt19937 rng(seed);
  std::unique_ptr<open_spiel::State> s = game.NewInitialState();
  for (int t = 0; t < turns && !s->IsTerminal(); ++t) {
    const auto& ts = static_cast<const thud::ThudState&>(*s);
    std::vector<open_spiel::Action> quiet, legal = s->LegalActions();
    for (open_spiel::Action a : legal) {
      if (ts.Captures(a) == 0) quiet.push_back(a);
    }
    const auto& from = quiet.empty() ? legal : quiet;
    s->ApplyAction(from[rng() % from.size()]);
  }
  return s;
}

int Counter(const open_spiel::State& s) {
  return static_cast<const thud::ThudState&>(s).TurnsWithoutCapture();
}

// The evaluator's value and prior for `state`, with the reading set or left at its default.
std::pair<double, open_spiel::ActionsAndProbs> Evaluated(az::torch_az::DeviceManager* devices,
                                                         const open_spiel::State& state,
                                                         const CounterReading* reading) {
  az::torch_az::VPNetEvaluator eval(devices, /*batch_size=*/1, /*threads=*/0,
                                    /*cache_size=*/0, /*cache_shards=*/1);
  if (reading != nullptr) eval.SetCounterReading(*reading);
  return {eval.Evaluate(state)[0], eval.Prior(state)};
}

std::pair<double, open_spiel::ActionsAndProbs> Direct(az::torch_az::DeviceManager* devices,
                                                      const open_spiel::State& state,
                                                      const std::vector<float>& observation) {
  auto out = devices->Get(1)->Inference({{state.LegalActions(), observation}})[0];
  return {out.value, out.policy};
}

// A fixed prior skewed by the action's number, value 0 (late_sampling_test's).
class StandIn : public az::Evaluator {
 public:
  std::vector<double> Evaluate(const open_spiel::State& state) override { return {0, 0}; }
  open_spiel::ActionsAndProbs Prior(const open_spiel::State& state) override {
    const std::vector<open_spiel::Action> legal = state.LegalActions();
    open_spiel::ActionsAndProbs prior;
    double total = 0;
    for (open_spiel::Action a : legal) {
      const double w = 1.0 / (1 + (a * 7919) % 50);
      prior.push_back({a, w});
      total += w;
    }
    for (auto& [a, p] : prior) p /= total;
    return prior;
  }
};

az::torch_az::Trajectory Play(const open_spiel::Game& game, const CounterReading* reading) {
  auto eval = std::make_shared<StandIn>();
  std::vector<std::unique_ptr<az::MCTSBot>> bots;
  for (int p = 0; p < 2; ++p) {
    bots.push_back(std::make_unique<az::MCTSBot>(
        game, eval, /*uct_c=*/2, /*max_simulations=*/24, /*max_memory_mb=*/10, /*solve=*/false,
        /*seed=*/p + 1, /*verbose=*/false, az::ChildSelectionPolicy::PUCT, 0, 0,
        /*dont_return_chance_node=*/true));
  }
  std::mt19937 rng(7);
  open_spiel::NoopLogger logger;
  if (reading == nullptr) {
    return az::torch_az::PlayGame(&logger, 1, game, &bots, &rng, /*temperature=*/1,
                                  /*temperature_drop=*/10, /*cutoff_value=*/2);
  }
  return az::torch_az::PlayGame(&logger, 1, game, &bots, &rng, 1, 10, 2, false, nullptr, 0, 0,
                                nullptr, open_spiel::kInvalidPlayer, nullptr, 0, 1, {}, nullptr,
                                1, false, false, nullptr, false, nullptr, 0, 0, *reading);
}

}  // namespace

int main() {
  // 1. The evaluator.
  {
    auto game = open_spiel::LoadGame("thud");
    const std::string dir =
        (std::filesystem::temp_directory_path() /
         ("counter_wiring_test_" + std::to_string(getpid()))).string();
    std::filesystem::create_directories(dir);
    SPIEL_CHECK_TRUE(az::torch_az::CreateGraphDef(*game, 0.001, 0.0001, dir, "vpnet.pb",
                                                  "resnet_conv_policy", 16, 2,
                                                  /*verbose=*/false, az::kNumFeaturePlanes));
    torch::manual_seed(3);
    az::torch_az::DeviceManager devices;
    devices.AddDevice(VPNetModel(*game, dir, "vpnet.pb", "/cpu:0"));
    const CounterReading turns_left = CounterReading::kTurnsLeft;

    auto s200 = AfterQuietTurns(*game, 150, 11);
    const auto old_direct = Direct(&devices, *s200, s200->ObservationTensor());
    const auto new_direct = Direct(&devices, *s200, NetworkObservation(*s200, turns_left));
    const auto by_default = Evaluated(&devices, *s200, nullptr);
    const auto by_new = Evaluated(&devices, *s200, &turns_left);
    Check(Counter(*s200) == 150, "1. the L = 200 position: c = " + std::to_string(Counter(*s200)));
    Check(by_default == old_direct,
          "1. L = 200: by default the evaluator's value and prior the network's on the game's "
          "observation");
    Check(by_new == new_direct,
          "1. L = 200: with kTurnsLeft its value and prior the network's on NetworkObservation's");
    double prior_apart = 0;
    for (size_t i = 0; i < old_direct.second.size() && i < new_direct.second.size(); ++i) {
      prior_apart = std::max(prior_apart, std::abs(old_direct.second[i].second -
                                                   new_direct.second[i].second));
    }
    Check(prior_apart > 1e-6,
          "1. control: the network's prior differs between the two readings (by up to " +
              std::to_string(prior_apart) + "; the value " + std::to_string(old_direct.first) +
              " against " + std::to_string(new_direct.first) + ")");

    auto game100 = open_spiel::LoadGame("thud(max_turns_without_capture=100)");
    auto s100 = AfterQuietTurns(*game100, 70, 12);
    Check(Counter(*s100) == 70 &&
              Evaluated(&devices, *s100, nullptr) == Evaluated(&devices, *s100, &turns_left),
          "1. L = 100, c = " + std::to_string(Counter(*s100)) +
              ": the two readings' outputs the same, bit for bit");
    std::filesystem::remove_all(dir);
  }

  // 2. The recorded trajectories.
  {
    auto game = open_spiel::LoadGame("thud(max_turns_without_capture=101,max_turns=40)");
    for (const CounterReading reading : {CounterReading::kTurnsLeft, CounterReading::kGameLimit}) {
      const auto t = Play(*game, &reading);
      std::unique_ptr<open_spiel::State> s = game->NewInitialState();
      bool all = !t.states.empty();
      int differing = 0;
      for (const auto& recorded : t.states) {
        all = all && SameBits(recorded.observation, NetworkObservation(*s, reading));
        differing += Counter(*s) >= 2;
        s->ApplyAction(recorded.action);
      }
      Check(all, "2. " + az::CounterReadingName(reading) + ": all " +
                     std::to_string(t.states.size()) +
                     " recorded observations NetworkObservation's in that reading");
      Check(differing > 0, "2. control: " + std::to_string(differing) +
                               " of the positions with c >= 2, where the readings differ");
    }
    const auto t = Play(*game, nullptr);
    std::unique_ptr<open_spiel::State> s = game->NewInitialState();
    bool all = !t.states.empty();
    for (const auto& recorded : t.states) {
      all = all && SameBits(recorded.observation, s->ObservationTensor());
      s->ApplyAction(recorded.action);
    }
    Check(all, "2. without the argument: the game's own observations");
  }

  // 3. The config.
  {
    az::torch_az::AlphaZeroConfig config;
    config.game = "thud";
    config.nn_model = "resnet";
    Check(!config.counter_game_limit, "3. counter_game_limit false by default");
    open_spiel::json::Object j = config.ToJson();
    Check(j.count("counter_game_limit") && j.at("counter_game_limit").GetBool() == false,
          "3. ToJson writes counter_game_limit");
    az::torch_az::AlphaZeroConfig back;
    config.counter_game_limit = true;
    back.FromJson(config.ToJson());
    Check(back.counter_game_limit, "3. true read back");
    j.erase("counter_game_limit");
    az::torch_az::AlphaZeroConfig old;
    old.counter_game_limit = true;
    old.FromJson(j);
    Check(!old.counter_game_limit, "3. a config.json without it reads false");
  }

  std::cout << (failures == 0 ? "ALL PASSED" : std::to_string(failures) + " FAILED") << std::endl;
  return failures == 0 ? 0 : 1;
}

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

// The observation as the network reads it (2026-11-26; thud/PLAN.md #plan-new-planes, the
// counter). The game's observation divides the quiet-turn counter c (turns without a capture)
// by the game's limit L (thud::kNoCaptureCountPlane): 100 in self-play, 200 in the stops'
// matches, so in a match the network read the turns left at half their number. The
// turns-left reading gives the plane 1 − min(L − c, 100) / 100 instead, that is
// max(0, c − (L − 100)) / 100: at L = 100 bit for bit the game's c / 100, and at any limit the
// turns left as self-play taught them, capped at the 100 it has seen. The game itself is
// unchanged; the reading is applied in our copy's input path — VPNetEvaluator, the trainer's
// recorded positions — where the trainer and az_match choose it (the old reading, the game's,
// behind a switch: the trainer's --counter_game_limit, az_match's counter_a=, counter_b=).
// Header-only, so tests without LibTorch can use it.

#ifndef THUD_AZ_NETWORK_OBSERVATION_H_
#define THUD_AZ_NETWORK_OBSERVATION_H_

#include <algorithm>
#include <string>
#include <vector>

#include "open_spiel/abseil-cpp/absl/types/span.h"
#include "open_spiel/games/thud/thud.h"
#include "open_spiel/spiel.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace thud_az {

enum class CounterReading {
  kGameLimit,  // The game's own: c / L (upstream's input).
  kTurnsLeft,  // 1 − min(L − c, kCounterHorizon) / kCounterHorizon.
};

// The turns left the turns-left reading distinguishes: self-play's limit.
inline constexpr int kCounterHorizon = 100;

// The counter plane's value in `reading` for a battle `c` turns without a capture whose
// limit is `limit`.
inline float CounterValue(int c, int limit, CounterReading reading) {
  if (reading == CounterReading::kGameLimit) return static_cast<float>(c) / limit;
  return static_cast<float>(std::max(0, c - (limit - kCounterHorizon))) / kCounterHorizon;
}

// Sets the counter plane of `values`, the game's observation of `state`, to `reading`'s
// value. A state of another game is left as it is (our copy's tests use other games too).
inline void ApplyCounterReading(const State& state, CounterReading reading,
                                absl::Span<float> values) {
  if (reading == CounterReading::kGameLimit) return;
  const auto* thud_state = dynamic_cast<const thud::ThudState*>(&state);
  if (thud_state == nullptr) return;
  const auto* game = dynamic_cast<const thud::ThudGame*>(state.GetGame().get());
  SPIEL_CHECK_TRUE(game != nullptr);
  constexpr int kPlane = thud::kBoardSize * thud::kBoardSize;
  SPIEL_CHECK_EQ(values.size(), thud::kNumObservationPlanes * kPlane);
  const float value = CounterValue(thud_state->TurnsWithoutCapture(),
                                   game->max_turns_without_capture(), reading);
  std::fill(values.begin() + thud::kNoCaptureCountPlane * kPlane,
            values.begin() + (thud::kNoCaptureCountPlane + 1) * kPlane, value);
}

// The game's observation of `state` (for its own player to move) in `reading`.
inline std::vector<float> NetworkObservation(const State& state, CounterReading reading) {
  std::vector<float> values = state.ObservationTensor();
  ApplyCounterReading(state, reading, absl::MakeSpan(values));
  return values;
}

inline std::string CounterReadingName(CounterReading reading) {
  return reading == CounterReading::kTurnsLeft ? "turns_left" : "game_limit";
}

inline CounterReading CounterReadingFromString(const std::string& name) {
  if (name == "turns_left") return CounterReading::kTurnsLeft;
  if (name == "game_limit") return CounterReading::kGameLimit;
  SpielFatalError("Unknown counter reading '" + name + "' (turns_left or game_limit)");
}

}  // namespace thud_az
}  // namespace open_spiel

#endif  // THUD_AZ_NETWORK_OBSERVATION_H_

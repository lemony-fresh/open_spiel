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

// Tests how the network reads the quiet-turn counter (2026-11-26; thud/PLAN.md
// #plan-new-planes, the counter; thud/az/network_observation.h): the plane as the turns left
// capped at 100, 1 − min(L − c, 100) / 100 = max(0, c − (L − 100)) / 100, for c turns without
// a capture in a game whose limit is L; the old reading, the game's own c / L, behind a switch.
// On states of games played mostly with quiet moves (a capture only when no quiet move is
// left), so the counter runs up to the limit:
//   1. At L = 100 (self-play's) both readings are the game's observation, bit for bit, at
//      every state (counters 0-99 seen: the counter varied).
//   2. At L = 200 (the stops' matches) the turns-left reading's counter plane is
//      max(0, c − 100) / 100 on all 225 squares and every other plane the game's; the old
//      reading the game's observation bit for bit. Worked values: c = 0 and 100 → 0, 101 →
//      0.01, 150 → 0.5, 199 → 0.99 (the old: 0, 0.5, 0.505, 0.75, 0.995).
//      Control: the two readings differ at exactly the states with c > 0, so a reading that
//      returned the game's observation fails 2.
//   3. At L = 50 the turns left are at most 50: c = 0 → 0.5, c = 25 → 0.75.
//   4. A state of another game (tic-tac-toe) is left as the game gives it.
//   5. The names: "turns_left" and "game_limit" each way.
//
//   thud/run_tests.sh counter_reading_test   # builds and runs it (also sanitized)

#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "open_spiel/games/thud/thud.h"
#include "open_spiel/spiel.h"
#include "thud/az/network_observation.h"

namespace {

using open_spiel::thud_az::CounterReading;
using open_spiel::thud_az::CounterReadingFromString;
using open_spiel::thud_az::CounterReadingName;
using open_spiel::thud_az::NetworkObservation;
namespace thud = open_spiel::thud;

int failures = 0;
void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
  failures += !ok;
}

constexpr int kPlane = thud::kBoardSize * thud::kBoardSize;

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// The non-terminal states of `games` games played with a random quiet move whenever there is
// one.
std::vector<std::unique_ptr<open_spiel::State>> QuietStates(const open_spiel::Game& game,
                                                            int games, unsigned seed) {
  std::mt19937 rng(seed);
  std::vector<std::unique_ptr<open_spiel::State>> out;
  for (int g = 0; g < games; ++g) {
    std::unique_ptr<open_spiel::State> s = game.NewInitialState();
    while (!s->IsTerminal()) {  // The observation is of a player to move.
      out.push_back(s->Clone());
      const auto& t = static_cast<const thud::ThudState&>(*s);
      std::vector<open_spiel::Action> quiet, legal = s->LegalActions();
      for (open_spiel::Action a : legal) {
        if (t.Captures(a) == 0) quiet.push_back(a);
      }
      const std::vector<open_spiel::Action>& from = quiet.empty() ? legal : quiet;
      s->ApplyAction(from[rng() % from.size()]);
    }
  }
  return out;
}

int Counter(const open_spiel::State& s) {
  return static_cast<const thud::ThudState&>(s).TurnsWithoutCapture();
}

// Whether `obs`'s counter plane holds `value` on every square and its other planes are
// `game`'s.
bool CounterPlaneIs(const std::vector<float>& obs, const std::vector<float>& game, float value) {
  if (obs.size() != game.size()) return false;
  for (size_t i = 0; i < obs.size(); ++i) {
    const bool counter = i / kPlane == thud::kNoCaptureCountPlane;
    if (counter ? obs[i] != value : obs[i] != game[i]) return false;
  }
  return true;
}

}  // namespace

int main() {
  // 1. L = 100.
  {
    auto game = open_spiel::LoadGame("thud(max_turns_without_capture=100)");
    const auto states = QuietStates(*game, 3, 1);
    bool same = true;
    int highest = 0;
    for (const auto& s : states) {
      const std::vector<float> obs = s->ObservationTensor();
      same = same && SameBits(NetworkObservation(*s, CounterReading::kTurnsLeft), obs) &&
             SameBits(NetworkObservation(*s, CounterReading::kGameLimit), obs);
      highest = std::max(highest, Counter(*s));
    }
    Check(same && highest == 99,
          "1. L = 100: both readings the game's observation bit for bit at all " +
              std::to_string(states.size()) + " states (counters up to " +
              std::to_string(highest) + ")");
  }

  // 2. L = 200.
  {
    auto game = open_spiel::LoadGame("thud");  // max_turns_without_capture 200, the default.
    const auto states = QuietStates(*game, 3, 2);
    bool planes = true, old_same = true, differ_where_due = true;
    std::map<int, std::pair<float, float>> seen;  // c -> (new, old) counter value.
    for (const auto& s : states) {
      const int c = Counter(*s);
      const std::vector<float> obs = s->ObservationTensor();
      const std::vector<float> now = NetworkObservation(*s, CounterReading::kTurnsLeft);
      const std::vector<float> old = NetworkObservation(*s, CounterReading::kGameLimit);
      const float expected = static_cast<float>(std::max(0, c - 100)) / 100;
      planes = planes && CounterPlaneIs(now, obs, expected);
      old_same = old_same && SameBits(old, obs);
      differ_where_due = differ_where_due && (SameBits(now, old) == (c == 0));
      seen[c] = {now[thud::kNoCaptureCountPlane * kPlane],
                 old[thud::kNoCaptureCountPlane * kPlane + 17]};
    }
    Check(planes, "2. L = 200: the counter plane max(0, c - 100) / 100 on every square, the "
                  "other planes the game's, at all " + std::to_string(states.size()) + " states");
    Check(old_same, "2. L = 200: the old reading the game's observation bit for bit");
    Check(differ_where_due,
          "2. control: the two readings differ at exactly the states with c > 0");
    const std::vector<std::pair<int, std::pair<float, float>>> worked = {
        {0, {0.0f, 0.0f}},       {100, {0.0f, 0.5f}},     {101, {0.01f, 0.505f}},
        {150, {0.5f, 0.75f}},    {199, {0.99f, 0.995f}}};
    for (const auto& [c, values] : worked) {
      const auto it = seen.find(c);
      Check(it != seen.end() && it->second == values,
            "2. L = 200, c = " + std::to_string(c) + ": " + std::to_string(values.first) +
                " (the old reading " + std::to_string(values.second) + ")" +
                (it == seen.end() ? " — not reached" : ""));
    }
  }

  // 3. L = 50.
  {
    auto game = open_spiel::LoadGame("thud(max_turns_without_capture=50)");
    const auto states = QuietStates(*game, 1, 3);
    std::map<int, float> seen;
    for (const auto& s : states) {
      seen[Counter(*s)] = NetworkObservation(*s, CounterReading::kTurnsLeft)
          [thud::kNoCaptureCountPlane * kPlane + 100];
    }
    Check(seen.count(0) && seen[0] == 0.5f && seen.count(25) && seen[25] == 0.75f,
          "3. L = 50: c = 0 reads 0.5, c = 25 reads 0.75 (the turns left at most 50)");
  }

  // 4. Another game.
  {
    auto game = open_spiel::LoadGame("tic_tac_toe");
    std::unique_ptr<open_spiel::State> s = game->NewInitialState();
    s->ApplyAction(4);
    Check(SameBits(NetworkObservation(*s, CounterReading::kTurnsLeft), s->ObservationTensor()),
          "4. tic-tac-toe: the observation as the game gives it");
  }

  // 5. The names.
  Check(CounterReadingFromString("turns_left") == CounterReading::kTurnsLeft &&
            CounterReadingFromString("game_limit") == CounterReading::kGameLimit &&
            CounterReadingName(CounterReading::kTurnsLeft) == "turns_left" &&
            CounterReadingName(CounterReading::kGameLimit) == "game_limit",
        "5. the readings' names each way");

  std::cout << (failures == 0 ? "ALL PASSED" : std::to_string(failures) + " FAILED") << std::endl;
  return failures == 0 ? 0 : 1;
}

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

// A run's checkpoints widened to the tactical planes (2026-12-02; thud/PLAN.md
// #plan-new-planes): for a run that goes on with the 62 planes from the rules (the 50 and the 12
// tactical ones, thud/az/thud_features.h) instead of the 50, every checkpoint it holds made
// into one of the new structure that computes exactly what it did — so that whatever reads the
// run's networks by step (the stops' matches against earlier networks, the rungs, the probes)
// goes on reading them from the run's folder, whose vpnet.pb then describes the new structure.
//
// `to` (must not exist) gets vpnet.pb — the source's, with the first convolution taking the 62
// planes — and, for every checkpoint-STEP of `from` (checkpoint--1, the latest, included), the
// same checkpoint widened: the first convolution's new input channels at zero
// (VPNetModel::CopyParametersFrom's widen_inputs), the optimizer's state taken over with zero
// moments for them (VPNetModel::CopyOptimizerStateFrom; az_restructure input_planes=2
// optimizer=source tests that one learning step then moves every old weight as the source's own
// step does). Tests, fatal: every checkpoint's values and policies on `positions` positions of
// random games equal the source's exactly, in float32 and at bfloat16 with folded batch norms,
// channels-last (the trainer's inference); as many optimizer states as the source's. The source
// is only read.
//
//   thud/build_programs.sh az_widen_run
//   OMP_NUM_THREADS=2 build-shared/az_widen_run from=RUN_DIR to=NEW_DIR [positions=200 seed=1 \
//     device=/cpu:0]

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <regex>
#include <string>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/games/thud/thud.h"
#include "open_spiel/spiel.h"
#include "thud/az/model.h"
#include "thud/az/thud_features.h"
#include "thud/az/vpnet.h"

namespace {

using open_spiel::thud_az::torch_az::ModelConfig;
using open_spiel::thud_az::torch_az::VPNetModel;

std::vector<VPNetModel::InferenceInputs> RandomPositions(const open_spiel::Game& game,
                                                         std::mt19937* rng, int count) {
  std::vector<VPNetModel::InferenceInputs> out;
  while (out.size() < count) {
    std::unique_ptr<open_spiel::State> s = game.NewInitialState();
    for (int ply = 0; !s->IsTerminal() && ply < 300 && out.size() < count; ++ply) {
      if (ply % 7 == 3) out.push_back({s->LegalActions(), s->ObservationTensor()});
      const std::vector<open_spiel::Action> legal = s->LegalActions();
      s->ApplyAction(legal[(*rng)() % legal.size()]);
    }
  }
  return out;
}

// The largest differences of the values and of the policies' probabilities.
std::pair<double, double> Differences(VPNetModel& a, VPNetModel& b,
                                      const std::vector<VPNetModel::InferenceInputs>& in) {
  const auto va = a.Inference(in), vb = b.Inference(in);
  double value = 0, policy = 0;
  for (size_t i = 0; i < in.size(); ++i) {
    value = std::max(value, std::abs(va[i].value - vb[i].value));
    for (size_t j = 0; j < va[i].policy.size(); ++j) {
      policy = std::max(policy, std::abs(va[i].policy[j].second - vb[i].policy[j].second));
    }
  }
  return {value, policy};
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
  const std::string from = get("from", ""), to = get("to", "");
  if (from.empty() || to.empty()) {
    std::cerr << "Usage: az_widen_run from=RUN_DIR to=NEW_DIR [positions=200 seed=1 "
                 "device=/cpu:0]" << std::endl;
    return 1;
  }
  if (std::filesystem::exists(to)) open_spiel::SpielFatalError(to + " exists already");
  const std::string device = get("device", "/cpu:0");
  std::mt19937 rng(std::stoull(get("seed", "1")));
  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame("thud");

  ModelConfig config;
  {
    std::ifstream in(from + "/vpnet.pb");
    in >> config;
  }
  const int observation_planes = game->ObservationTensorShape()[0];
  if (config.observation_tensor_shape[0] !=
      observation_planes + open_spiel::thud_az::kNumFeaturePlanes) {
    open_spiel::SpielFatalError(absl::StrCat(from, " does not take the 50 planes from the rules"));
  }
  std::filesystem::create_directories(to);
  SPIEL_CHECK_TRUE(open_spiel::thud_az::torch_az::CreateGraphDef(
      *game, config.learning_rate, config.weight_decay, to, "vpnet.pb", config.nn_model,
      config.nn_width, config.nn_depth, /*verbose=*/false,
      open_spiel::thud_az::kNumFeaturePlanesWithTactics, config.value_filters,
      config.value_units));

  // The checkpoints, by step (-1, the latest, first).
  std::vector<int> steps;
  const std::regex name("checkpoint-(-?[0-9]+)\\.pt");
  for (const auto& entry : std::filesystem::directory_iterator(from)) {
    std::smatch m;
    const std::string file = entry.path().filename().string();
    if (std::regex_match(file, m, name)) steps.push_back(std::stoi(m[1]));
  }
  std::sort(steps.begin(), steps.end());
  if (steps.empty()) open_spiel::SpielFatalError(absl::StrCat("No checkpoint in ", from));

  const auto check = RandomPositions(*game, &rng, std::stoi(get("positions", "200")));
  auto everything = [](const std::string&) { return true; };
  double worst_32 = 0, worst_16 = 0;
  for (int step : steps) {
    VPNetModel source(*game, from, "vpnet.pb", device), model(*game, to, "vpnet.pb", device);
    source.LoadCheckpoint(step);
    model.CopyParametersFrom(source, everything, /*widen_inputs=*/true);
    const int states = model.CopyOptimizerStateFrom(source, /*widen_inputs=*/true);
    SPIEL_CHECK_TRUE(model.TakesTacticalPlanes());
    const auto [value, policy] = Differences(model, source, check);
    for (VPNetModel* m : {&model, &source}) {
      m->SetInferencePrecision("bfloat16");
      m->SetInferenceLayout("folded_channels_last");
    }
    const auto [value16, policy16] = Differences(model, source, check);
    for (VPNetModel* m : {&model, &source}) {
      m->SetInferencePrecision("float32");
      m->SetInferenceLayout("plain");
    }
    worst_32 = std::max({worst_32, value, policy});
    worst_16 = std::max({worst_16, value16, policy16});
    if (value > 0 || policy > 0 || value16 > 0 || policy16 > 0) {
      open_spiel::SpielFatalError(absl::StrFormat(
          "checkpoint %d: the widened network differs from the source's (values %g, policies "
          "%g; at bfloat16 %g, %g)", step, value, policy, value16, policy16));
    }
    model.SaveCheckpoint(step);
    // The saved files read back: the optimizer's states as many as the source's.
    VPNetModel reread(*game, to, "vpnet.pb", device), counter(*game, to, "vpnet.pb", device);
    reread.LoadCheckpoint(step);
    const int reread_states = counter.CopyOptimizerStateFrom(reread);
    const auto [again_value, again_policy] = Differences(reread, source, check);
    if (reread_states != states || again_value > 0 || again_policy > 0) {
      open_spiel::SpielFatalError(absl::StrFormat(
          "checkpoint %d: read back, %d optimizer states against %d, values %g, policies %g",
          step, reread_states, states, again_value, again_policy));
    }
  }
  std::cout << absl::StrFormat(
                   "{\"summary\": true, \"from\": \"%s\", \"to\": \"%s\", \"checkpoints\": %d, "
                   "\"first\": %d, \"last\": %d, \"positions\": %d, \"largest_difference\": %g, "
                   "\"largest_difference_bfloat16\": %g}",
                   from, to, steps.size(), steps.front(), steps.back(), check.size(), worst_32,
                   worst_16)
            << std::endl;
  return 0;
}

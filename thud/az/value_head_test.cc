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

// Tests the value head's size as model options (2026-11-26; thud/PLAN.md #plan-value-head):
// ModelConfig's value_filters and value_units, carried in vpnet.pb.
//   1. By default the file is exactly upstream's line (no new field), and the head is
//      upstream's: a 1x1 convolution to 1 filter, nn_width hidden units — so every earlier
//      network loads as before.
//   2. value_filters 4 and value_units 32, for both heads ("resnet", "resnet_conv_policy"):
//      the file ends " value_head 4 32", reads back to the same sizes, and the head's
//      parameters have those shapes (the convolution 4 x nn_width, its batch norm 4, the
//      hidden layer 32 x 4·225, the output 1 x 32).
//   3. A checkpoint of the wider head reloads to the same outputs, bit for bit.
//   4. The inference layouts with the wider head (several filters, where channels-last no
//      longer equals the plain layout in memory): folded_channels_last's outputs within 1e-5
//      of plain's.
//   5. The wider head learns: 60 learning steps on one batch (Adam at 0.001; at 0.01 the
//      convolutional head's run diverged) lower its value loss below half its first; the
//      control: at a learning rate of 0 it does not fall (so 5 can fail).
//
//   thud/run_tests.sh value_head_test   # builds and runs it

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/match.h"
#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/games/thud/thud.h"
#include "open_spiel/spiel.h"
#include "thud/az/thud_features.h"
#include "thud/az/vpnet.h"

namespace {

namespace az = open_spiel::thud_az;
using az::torch_az::VPNetModel;

int failures = 0;
void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
  failures += !ok;
}

std::string Read(const std::string& path) {
  std::ifstream in(path);
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}

std::vector<int64_t> Shape(VPNetModel& model, const std::string& suffix) {
  for (auto& [name, t] : model.NamedTensors()) {
    if (absl::EndsWith(name, suffix)) return t.sizes().vec();
  }
  return {};
}

std::vector<std::unique_ptr<open_spiel::State>> Positions(const open_spiel::Game& game, int n) {
  std::mt19937 rng(5);
  std::vector<std::unique_ptr<open_spiel::State>> out;
  while (out.size() < n) {
    std::unique_ptr<open_spiel::State> s = game.NewInitialState();
    for (int ply = 0; !s->IsTerminal() && ply < 200 && out.size() < n; ++ply) {
      if (ply % 7 == 3) out.push_back(s->Clone());
      const auto legal = s->LegalActions();
      s->ApplyAction(legal[rng() % legal.size()]);
    }
  }
  return out;
}

std::vector<VPNetModel::InferenceInputs> Inputs(
    const std::vector<std::unique_ptr<open_spiel::State>>& positions) {
  std::vector<VPNetModel::InferenceInputs> in;
  for (const auto& p : positions) in.push_back({p->LegalActions(), p->ObservationTensor()});
  return in;
}

double Apart(const std::vector<VPNetModel::InferenceOutputs>& a,
             const std::vector<VPNetModel::InferenceOutputs>& b) {
  double worst = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    worst = std::max(worst, std::abs(a[i].value - b[i].value));
    for (size_t j = 0; j < a[i].policy.size(); ++j) {
      worst = std::max(worst, std::abs(a[i].policy[j].second - b[i].policy[j].second));
    }
  }
  return worst;
}

bool Same(const std::vector<VPNetModel::InferenceOutputs>& a,
          const std::vector<VPNetModel::InferenceOutputs>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (a[i].value != b[i].value || a[i].policy != b[i].policy) return false;
  }
  return true;
}

// The value loss's first and last over `steps` learning steps on one batch.
std::pair<double, double> LearnOn(VPNetModel& model,
                                  const std::vector<std::unique_ptr<open_spiel::State>>& positions,
                                  int steps) {
  std::mt19937 rng(9);
  std::uniform_real_distribution<double> value(-0.8, 0.8);
  std::vector<VPNetModel::TrainInputs> batch;
  for (const auto& p : positions) {
    const auto legal = p->LegalActions();
    open_spiel::ActionsAndProbs policy;
    for (auto a : legal) policy.push_back({a, 1.0 / legal.size()});
    batch.push_back({legal, p->ObservationTensor(), policy, value(rng)});
  }
  double first = 0, last = 0;
  for (int i = 0; i < steps; ++i) {
    const double v = model.Learn(batch).Value();
    if (i == 0) first = v;
    last = v;
  }
  return {first, last};
}

}  // namespace

int main() {
  auto game = open_spiel::LoadGame("thud");
  const std::string base = (std::filesystem::temp_directory_path() /
                            ("value_head_test_" + std::to_string(getpid()))).string();
  const auto positions = Positions(*game, 64);
  const auto inputs = Inputs(positions);

  // 1. The default.
  {
    const std::string dir = base + "/default";
    std::filesystem::create_directories(dir);
    SPIEL_CHECK_TRUE(az::torch_az::CreateGraphDef(*game, 0.001, 0.0001, dir, "vpnet.pb",
                                                  "resnet_conv_policy", 16, 2, false,
                                                  az::kNumFeaturePlanes));
    Check(Read(dir + "/vpnet.pb") == "56 15 15 19800 2 16 0.001 0.0001 resnet_conv_policy",
          "1. by default vpnet.pb is upstream's line exactly: '" + Read(dir + "/vpnet.pb") + "'");
    VPNetModel model(*game, dir, "vpnet.pb", "/cpu:0");
    Check(Shape(model, "value_conv.weight") == std::vector<int64_t>{1, 16, 1, 1} &&
              Shape(model, "value_linear_1.weight") == std::vector<int64_t>{16, 225} &&
              Shape(model, "value_linear_2.weight") == std::vector<int64_t>{1, 16},
          "1. by default the head is upstream's: 1 filter, nn_width (16) hidden units");
  }

  // 2-5. The wider head.
  for (const std::string nn_model : {"resnet", "resnet_conv_policy"}) {
    const std::string dir = base + "/" + nn_model;
    std::filesystem::create_directories(dir);
    const int planes = nn_model == "resnet" ? 0 : az::kNumFeaturePlanes;
    SPIEL_CHECK_TRUE(az::torch_az::CreateGraphDef(*game, 0.001, 0.0001, dir, "vpnet.pb",
                                                  nn_model, 16, 2, false, planes, 4, 32));
    const std::string text = Read(dir + "/vpnet.pb");
    Check(absl::EndsWith(text, " " + nn_model + " value_head 4 32") &&
              absl::StrContains(text, " 0.001 0.0001 "),
          "2. " + nn_model + ": vpnet.pb ends ' value_head 4 32': '" + text + "'");
    const auto config = az::torch_az::LoadModelConfig(dir, "vpnet.pb");
    Check(config.value_filters == 4 && config.value_units == 32 && config.nn_width == 16,
          "2. " + nn_model + ": the file reads back to 4 filters, 32 units");
    torch::manual_seed(2);
    VPNetModel model(*game, dir, "vpnet.pb", "/cpu:0");
    Check(Shape(model, "value_conv.weight") == std::vector<int64_t>{4, 16, 1, 1} &&
              Shape(model, "value_batch_norm.weight") == std::vector<int64_t>{4} &&
              Shape(model, "value_linear_1.weight") == std::vector<int64_t>{32, 4 * 225} &&
              Shape(model, "value_linear_2.weight") == std::vector<int64_t>{1, 32},
          "2. " + nn_model + ": the head's parameters 4 x 16 x 1 x 1, 4, 32 x 900, 1 x 32");

    // 3. A checkpoint.
    const auto before = model.Inference(inputs);
    model.SaveCheckpoint(0);
    VPNetModel again(*game, dir, "vpnet.pb", "/cpu:0");
    const auto fresh = again.Inference(inputs);
    again.LoadCheckpoint(0);
    Check(Same(again.Inference(inputs), before) && !Same(fresh, before),
          "3. " + nn_model + ": a checkpoint reloads to the same outputs bit for bit (a fresh "
          "network's differ)");

    // 4. The layouts (the convolutional head's channels-last path).
    if (nn_model == "resnet_conv_policy") {
      VPNetModel laid(*game, dir, "vpnet.pb", "/cpu:0");
      laid.LoadCheckpoint(0);
      laid.SetInferenceLayout("folded_channels_last");
      const double apart = Apart(laid.Inference(inputs), before);
      Check(apart < 1e-5, absl::StrCat("4. ", nn_model, ": folded_channels_last within 1e-5 of "
                                       "plain (", apart, ")"));
    }

    // 5. Learning.
    const auto [first, last] = LearnOn(model, positions, 60);
    Check(last < 0.5 * first, absl::StrCat("5. ", nn_model, ": the value loss ", first, " -> ",
                                           last, " in 60 steps, below half"));
  }
  {  // 5's control: a learning rate of 0.
    const std::string dir = base + "/still";
    std::filesystem::create_directories(dir);
    SPIEL_CHECK_TRUE(az::torch_az::CreateGraphDef(*game, 0.0, 0.0, dir, "vpnet.pb",
                                                  "resnet_conv_policy", 16, 2, false,
                                                  az::kNumFeaturePlanes, 4, 32));
    VPNetModel still(*game, dir, "vpnet.pb", "/cpu:0");
    const auto [first, last] = LearnOn(still, positions, 60);
    Check(!(last < 0.5 * first), absl::StrCat("5. control: at a learning rate of 0 the loss ",
                                              first, " -> ", last, ", not below half"));
  }
  std::filesystem::remove_all(base);
  std::cout << (failures == 0 ? "ALL PASSED" : std::to_string(failures) + " FAILED") << std::endl;
  return failures == 0 ? 0 : 1;
}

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

// Tests the inference layout (VPNetModel::SetInferenceLayout, 2026-11-11; thud/PLAN.md, the
// speed levers): the batch norms folded into the convolutions, the channels-last memory
// layout, and both. One torch thread, so that equal inputs give equal results.
//
//   1. On bare models (ModelImpl, small: 4 x 5 x 5 inputs, 3 policy planes, width 8, depth
//      2; random weights and batch norms), float32, the convolutional head and the linear
//      one: each layout computes the plain copy's values and logits, through
//      ValueAndPolicyAt and forward(), within 1e-5. Controls: (a) a folded copy skips its
//      batch norms — changing their statistics changes nothing, bit for bit, while the
//      same change in a plain copy moves the outputs by more than 1e-3; (b) a fold that
//      ignores ε is more than 1e-5 away, so the tolerance tells an ε-sized error apart;
//      (c) the channels-last copies compute in that layout — their 3x3 weights and the
//      rectifiers' outputs in the head are channels-last and not NCHW-contiguous, the plain
//      copy's NCHW (so the channels-last map is the one read, and is tested by 1).
//   2. On Thud networks (the convolutional head with the input planes, as our runs, width
//      16, depth 2), 120 positions of random games: "plain" set explicitly infers bit for
//      bit as by default (float32 and bfloat16); each layout infers as the plain copy of
//      its precision — within 1e-5 in float32, 0.01 in mixed and bfloat16 (precision_test's
//      tolerance against float32) — through both policy computations. Control: another
//      network is more than 0.01 away.
//   3. The copy follows the weights: after 3 learning steps a folded channels-last
//      bfloat16 network infers bit for bit as a fresh one that loads its checkpoint, the
//      layout set before or after loading (the fold redone at every refresh). Control: it
//      moved from before learning.
//   4. Learning is unchanged: a folded channels-last bfloat16 network learns as a plain
//      float32 one — the same losses bit for bit over 3 steps, the same weights.
//   5. The order does not matter: the layout then the precision infers bit for bit as the
//      precision then the layout.
//
//   thud/run_tests.sh layout_test   # builds and runs it
//   build-tests/bin/layout_test

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/match.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/abseil-cpp/absl/strings/str_join.h"
#include "open_spiel/spiel.h"
#include "thud/az/model.h"
#include "thud/az/thud_features.h"
#include "thud/az/vpnet.h"

namespace {

namespace az = open_spiel::thud_az;
using az::torch_az::ConvBatchNorm;
using az::torch_az::Model;
using az::torch_az::ModelConfig;
using az::torch_az::VPNetModel;

int failures = 0;

void Check(bool ok, const std::string& what) {
  std::cout << (ok ? "PASS " : "FAIL ") << what << std::endl;
  if (!ok) ++failures;
}

const char* kLayouts[] = {"folded", "channels_last", "folded_channels_last"};

// Random batch norms, as a trained network's would be (not 1, 0, 0, 1).
void RandomiseBatchNorms(const std::vector<std::pair<std::string, torch::Tensor>>& named,
                         unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> scale(0.5, 1.5), shift(-0.3, 0.3), mean(-0.5, 0.5),
      variance(0.2, 3.0);
  torch::NoGradGuard no_grad;
  for (const auto& [name, t] : named) {
    if (!absl::StrContains(name, "batch_norm")) continue;
    std::uniform_real_distribution<float>* d =
        absl::EndsWith(name, ".weight")         ? &scale
        : absl::EndsWith(name, ".bias")         ? &shift
        : absl::EndsWith(name, ".running_mean") ? &mean
        : absl::EndsWith(name, ".running_var")  ? &variance
                                                : nullptr;
    if (d == nullptr) continue;
    std::vector<float> v(t.numel());
    for (float& x : v) x = (*d)(rng);
    torch::Tensor src = torch::tensor(v).view(t.sizes());
    torch::Tensor target = t;
    target.copy_(src);
  }
}

std::vector<std::pair<std::string, torch::Tensor>> Named(Model& m) {
  std::vector<std::pair<std::string, torch::Tensor>> out;
  for (const auto& p : m->named_parameters()) out.push_back({p.key(), p.value()});
  for (const auto& b : m->named_buffers()) out.push_back({b.key(), b.value()});
  return out;
}

void CopyInto(Model& from, Model& to) {
  torch::NoGradGuard no_grad;
  for (const auto& [name, t] : Named(from)) {
    torch::Tensor* target = to->named_parameters().find(name);
    if (target == nullptr) target = to->named_buffers().find(name);
    SPIEL_CHECK_TRUE(target != nullptr);
    target->copy_(t);
  }
}

double MaxApart(const std::vector<torch::Tensor>& a, const std::vector<torch::Tensor>& b) {
  double out = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    out = std::max(out, (a[i].to(torch::kFloat64) - b[i].to(torch::kFloat64))
                            .abs().max().item<double>());
  }
  return out;
}

// 1. Bare models.
void BareModels() {
  for (const std::string nn_model : {"resnet_conv_policy", "resnet"}) {
    ModelConfig config;
    config.observation_tensor_shape = {4, 5, 5};
    config.number_of_actions = 50;
    config.nn_depth = 2;
    config.nn_width = 8;
    config.learning_rate = 0.001;
    config.weight_decay = 0.0001;
    config.nn_model = nn_model;
    config.policy_planes = 3;
    std::vector<int64_t> entries(3 * 25);
    std::iota(entries.begin(), entries.end(), 0);
    std::shuffle(entries.begin(), entries.end(), std::mt19937(5));
    config.policy_map.assign(entries.begin(), entries.begin() + 50);

    torch::manual_seed(1);
    Model source(config, "cpu");
    RandomiseBatchNorms(Named(source), 1);
    source->eval();
    torch::manual_seed(2);
    const torch::Tensor x = torch::randn({6, 4 * 25});
    torch::Tensor rows = torch::arange(6).repeat_interleave(20);
    torch::Tensor actions = torch::randint(0, 50, {120}, torch::kInt64);
    torch::Tensor mask = torch::rand({6, 50}) < 0.5;
    torch::NoGradGuard no_grad;
    auto run = [&](Model& m) {
      std::vector<torch::Tensor> out = m->ValueAndPolicyAt(x, rows, actions);
      for (const torch::Tensor& t : m->forward(x, mask)) out.push_back(t);
      return out;
    };
    const std::vector<torch::Tensor> reference = run(source);
    auto copy = [&](bool fold, bool channels_last) {
      Model m(config, "cpu");
      CopyInto(source, m);
      m->SetInferenceLayout(fold, channels_last);
      if (fold) az::torch_az::FoldBatchNorms(*source, *m);
      m->eval();
      return m;
    };

    double worst = 0;
    for (int layout = 0; layout < 3; ++layout) {
      Model m = copy(layout != 1, layout != 0);
      worst = std::max(worst, MaxApart(run(m), reference));
    }
    Check(worst <= 1e-5, absl::StrFormat("1. %s: every layout computes the plain values and "
                                         "logits within %.2g (1e-5 allowed)",
                                         nn_model, worst));

    // (a) The folded copy skips its batch norms; a plain copy does not.
    auto shake = [](Model& m) {
      for (const ConvBatchNorm& pair : m->ConvBatchNorms()) {
        pair.second->running_var.fill_(100);
        pair.second->running_mean.fill_(5);
      }
    };
    Model folded = copy(true, false), plain = copy(false, false);
    const std::vector<torch::Tensor> folded_before = run(folded);
    shake(folded);
    shake(plain);
    const double folded_moved = MaxApart(run(folded), folded_before);
    const double plain_moved = MaxApart(run(plain), reference);
    Check(folded_moved == 0 && plain_moved > 1e-3,
          absl::StrFormat("1. %s, control (a): the folded copy skips its batch norms (moved "
                          "%.2g by changing them, 0 required), a plain copy does not (%.2g, "
                          "more than 1e-3 required)",
                          nn_model, folded_moved, plain_moved));

    // (b) A fold that ignores ε.
    Model wrong = copy(true, false);
    {
      const std::vector<ConvBatchNorm> from = source->ConvBatchNorms(), to = wrong->ConvBatchNorms();
      for (size_t i = 0; i < from.size(); ++i) {
        const auto& norm = from[i].second;
        torch::Tensor scale = norm->weight / torch::sqrt(norm->running_var);
        to[i].first->weight.copy_(from[i].first->weight * scale.view({-1, 1, 1, 1}));
        to[i].first->bias.copy_((from[i].first->bias - norm->running_mean) * scale + norm->bias);
      }
    }
    const double wrong_apart = MaxApart(run(wrong), reference);
    Check(wrong_apart > 1e-5,
          absl::StrFormat("1. %s, control (b): a fold without ε is %.2g away (more than 1e-5 "
                          "required)", nn_model, wrong_apart));

    // (c) The layouts' memory formats.
    auto formats = [](Model& m, bool channels_last) {
      for (const torch::Tensor& p : m->parameters()) {
        if (p.dim() != 4 || p.size(2) == 1) continue;  // 1x1 kernels: both at once.
        if (channels_last != (p.is_contiguous(torch::MemoryFormat::ChannelsLast) &&
                              !p.is_contiguous())) {
          return false;
        }
      }
      return true;
    };
    bool layouts = formats(plain, false);
    for (int layout = 1; layout < 3; ++layout) {
      Model m = copy(layout == 2, true);
      layouts = layouts && formats(m, true);
      for (const auto& [name, t] : m->ReluOutputs(x)) {
        if (name != "policy_conv" && name != "torso_2_b") continue;
        layouts = layouts && t.is_contiguous(torch::MemoryFormat::ChannelsLast) &&
                  !t.is_contiguous();
      }
    }
    Check(layouts, absl::StrFormat("1. %s, control (c): the channels-last copies' 3x3 weights, "
                                   "torso and head compute channels-last, the plain copy's NCHW",
                                   nn_model));
  }
}

// precision_test's network: random weights (seeded), random batch norms, a peaked prior.
std::unique_ptr<VPNetModel> Network(const open_spiel::Game& game, const std::string& dir,
                                    unsigned seed) {
  torch::manual_seed(seed);
  auto model = std::make_unique<VPNetModel>(game, dir, "vpnet.pb", "/cpu:0");
  {
    torch::NoGradGuard no_grad;
    for (auto& [name, t] : model->NamedTensors()) {
      if (absl::StrContains(name, ".policy_conv_2.")) t.mul_(5);
    }
  }
  RandomiseBatchNorms(model->NamedTensors(), seed);
  model->RefreshInference();
  return model;
}

std::vector<std::unique_ptr<open_spiel::State>> Positions(const open_spiel::Game& game, int count) {
  std::mt19937 rng(23);
  std::vector<std::unique_ptr<open_spiel::State>> out;
  while (static_cast<int>(out.size()) < count) {
    std::unique_ptr<open_spiel::State> s = game.NewInitialState();
    for (int ply = 0; !s->IsTerminal() && ply < 400 && static_cast<int>(out.size()) < count;
         ++ply) {
      if (ply % 5 == 1) out.push_back(s->Clone());
      const std::vector<open_spiel::Action> legal = s->LegalActions();
      s->ApplyAction(legal[rng() % legal.size()]);
    }
  }
  return out;
}

std::vector<VPNetModel::InferenceOutputs> Infer(
    VPNetModel& model, bool legal, const std::vector<std::unique_ptr<open_spiel::State>>& ps) {
  model.SetLegalPolicy(legal);
  std::vector<VPNetModel::InferenceOutputs> out;
  for (size_t i = 0; i < ps.size(); i += 32) {
    std::vector<VPNetModel::InferenceInputs> in;
    for (size_t j = i; j < std::min(ps.size(), i + 32); ++j) {
      in.push_back({ps[j]->LegalActions(), ps[j]->ObservationTensor()});
    }
    for (auto& o : model.Inference(in)) out.push_back(std::move(o));
  }
  return out;
}

// The largest difference in values or priors (same moves required: else infinite).
double Apart(const std::vector<VPNetModel::InferenceOutputs>& a,
             const std::vector<VPNetModel::InferenceOutputs>& b) {
  double out = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    out = std::max(out, std::abs(a[i].value - b[i].value));
    if (a[i].policy.size() != b[i].policy.size()) return INFINITY;
    for (size_t j = 0; j < a[i].policy.size(); ++j) {
      if (a[i].policy[j].first != b[i].policy[j].first) return INFINITY;
      out = std::max(out, std::abs(a[i].policy[j].second - b[i].policy[j].second));
    }
  }
  return out;
}

std::vector<VPNetModel::TrainInputs> Batch(
    const std::vector<std::unique_ptr<open_spiel::State>>& ps, int first, int count) {
  std::vector<VPNetModel::TrainInputs> out;
  for (int i = first; i < first + count; ++i) {
    const auto legal = ps[i % ps.size()]->LegalActions();
    open_spiel::ActionsAndProbs policy;
    for (auto a : legal) policy.push_back({a, 1.0 / legal.size()});
    out.push_back({legal, ps[i % ps.size()]->ObservationTensor(), policy, (i % 9 - 4) / 4.0});
  }
  return out;
}

}  // namespace

int main() {
  torch::set_num_threads(1);
  BareModels();

  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame("thud");
  const std::string dir =
      (std::filesystem::temp_directory_path() / ("layout_test_" + std::to_string(getpid())))
          .string();
  std::filesystem::create_directories(dir);
  SPIEL_CHECK_TRUE(az::torch_az::CreateGraphDef(*game, 0.001, 0.0001, dir, "vpnet.pb",
                                                "resnet_conv_policy", 16, 2,
                                                /*verbose=*/false, az::kNumFeaturePlanes));
  const auto positions = Positions(*game, 120);

  // 2. Thud networks, every precision and layout.
  {
    bool same = true;
    for (const std::string precision : {"float32", "bfloat16"}) {
      auto by_default = Network(*game, dir, 1), plain = Network(*game, dir, 1);
      by_default->SetInferencePrecision(precision);
      plain->SetInferencePrecision(precision);
      plain->SetInferenceLayout("plain");
      for (bool legal : {true, false}) {
        same = same && Apart(Infer(*by_default, legal, positions),
                             Infer(*plain, legal, positions)) == 0;
      }
    }
    Check(same, "2. \"plain\" set explicitly infers bit for bit as by default (float32 and "
                "bfloat16, both policy computations)");
    for (const std::string precision : {"float32", "mixed", "bfloat16"}) {
      const double tolerance = precision == "float32" ? 1e-5 : 0.01;
      auto plain = Network(*game, dir, 1);
      plain->SetInferencePrecision(precision);
      std::vector<std::string> found;
      bool ok = true;
      for (const char* layout : kLayouts) {
        auto net = Network(*game, dir, 1);
        net->SetInferencePrecision(precision);
        net->SetInferenceLayout(layout);
        SPIEL_CHECK_EQ(net->InferenceLayout(), layout);
        double worst = 0;
        for (bool legal : {true, false}) {
          worst = std::max(worst, Apart(Infer(*plain, legal, positions),
                                        Infer(*net, legal, positions)));
        }
        ok = ok && worst <= tolerance;
        found.push_back(absl::StrFormat("%s %.2g", layout, worst));
      }
      Check(ok, absl::StrFormat("2. %s: each layout infers as the plain copy within %g (%s), "
                                "both policy computations",
                                precision, tolerance, absl::StrJoin(found, ", ")));
    }
    auto net = Network(*game, dir, 1), other = Network(*game, dir, 9);
    const double apart = Apart(Infer(*net, true, positions), Infer(*other, true, positions));
    Check(apart > 0.01, absl::StrFormat("2. control: another network is %.2g away (more than "
                                        "0.01 required)", apart));
  }

  // 3. The copy follows the weights.
  {
    auto learner = Network(*game, dir, 2);
    learner->SetInferencePrecision("bfloat16");
    learner->SetInferenceLayout("folded_channels_last");
    const auto before = Infer(*learner, true, positions);
    for (int step = 0; step < 3; ++step) learner->Learn(Batch(positions, step * 40, 40));
    learner->SaveCheckpoint(7);
    const auto after = Infer(*learner, true, positions);
    VPNetModel loaded_then_set(*game, dir, "vpnet.pb", "/cpu:0");
    loaded_then_set.LoadCheckpoint(7);
    loaded_then_set.SetInferencePrecision("bfloat16");
    loaded_then_set.SetInferenceLayout("folded_channels_last");
    VPNetModel set_then_loaded(*game, dir, "vpnet.pb", "/cpu:0");
    set_then_loaded.SetInferenceLayout("folded_channels_last");
    set_then_loaded.SetInferencePrecision("bfloat16");
    set_then_loaded.LoadCheckpoint(7);
    const double a = Apart(after, Infer(loaded_then_set, true, positions));
    const double b = Apart(after, Infer(set_then_loaded, true, positions));
    const double moved = Apart(before, after);
    Check(a == 0 && b == 0 && moved > 1e-4,
          absl::StrFormat("3. after 3 learning steps the folded channels-last bfloat16 copy "
                          "infers bit for bit as a fresh network's that loads the checkpoint, "
                          "the layout set before or after (%.2g, %.2g); control: it moved by "
                          "%.2g from before learning",
                          a, b, moved));
  }

  // 4. Learning is unchanged.
  {
    auto f32 = Network(*game, dir, 3), laid = Network(*game, dir, 3);
    laid->SetInferencePrecision("bfloat16");
    laid->SetInferenceLayout("folded_channels_last");
    bool same = true;
    for (int step = 0; step < 3; ++step) {
      const auto batch = Batch(positions, step * 40, 40);
      const auto a = f32->Learn(batch), b = laid->Learn(batch);
      same = same && a.Policy() == b.Policy() && a.Value() == b.Value() && a.L2() == b.L2();
    }
    bool weights = true;
    const auto a = f32->NamedTensors(), b = laid->NamedTensors();
    for (size_t i = 0; i < a.size() && weights; ++i) {
      weights = a[i].first == b[i].first && torch::equal(a[i].second, b[i].second);
    }
    Check(same && weights,
          absl::StrFormat("4. a folded channels-last bfloat16 network learns as a plain float32 "
                          "one: the same losses bit for bit over 3 steps (%s), the same weights "
                          "(%s)", same ? "yes" : "no", weights ? "yes" : "no"));
  }

  // 5. The order of the settings.
  {
    auto first = Network(*game, dir, 4), second = Network(*game, dir, 4);
    first->SetInferenceLayout("folded");
    first->SetInferencePrecision("mixed");
    second->SetInferencePrecision("mixed");
    second->SetInferenceLayout("folded");
    const double apart = Apart(Infer(*first, true, positions), Infer(*second, true, positions));
    Check(apart == 0, absl::StrFormat("5. the layout then the precision infers bit for bit as "
                                      "the precision then the layout (%.2g)", apart));
  }

  std::filesystem::remove_all(dir);
  std::cout << (failures == 0 ? "ALL PASSED" : std::to_string(failures) + " FAILED")
            << std::endl;
  return failures == 0 ? 0 : 1;
}

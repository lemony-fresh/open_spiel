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

// A network of a new structure from a trained one and its replay buffer (thud/PLAN.md,
// a tool to restructure a network; the user, 2026-10-10: build it, to test whether a
// convolutional policy head lets the network act on the multi-square hurls that the
// linear head ignores).
//
// Builds the new network (`nn_model`, by default the source's width and depth), copies
// into it every parameter and buffer of the source whose name holds no "policy" and
// whose shape still fits (the trunk and the value head: identical names in both
// models' output blocks), and, with freeze=copied, freezes them — no gradient, and
// their batch norms kept in evaluation mode — so that only the new policy head learns,
// on the trunk the source trained. Then trains it on the saved replay buffer (the
// trainer's loss, learning rate `learning_rate`, Thud's 8 symmetries at random, as the
// trainer's augmentation), holding out every 20th block of 1,024 positions; every
// `eval_every` batches it reports the held-out losses (per side), and keeps the best
// network by the held-out policy loss, stopping after `patience` reports without a
// better one or at `max_batches`.
//
// Tests, printed and fatal if they fail: before training the new network's values
// equal the source's on held-out positions (the copy); after it, with freeze=copied,
// again (the freeze, batch norms included). Reported for comparison: the source's own
// held-out policy loss (its linear head on the same positions).
//
// Output: `to` (must not exist) with vpnet.pb (the new structure, `learning_rate`) and
// checkpoint-STEP (the best), which az_match and the probes read like any run's.
//
// Net surgery (mode 1, thud/PLAN.md, the input planes; 2026-10-11): input_planes=1 builds
// the new network with the 50 input planes from the rules (thud/az/thud_features.h)
// besides the observation; copy=all copies the policy head too; the first convolution,
// wider now, gets the source's channels and zeros for the new ones (CopyParametersFrom's
// widen_inputs). The test then requires the values and the policies to equal the
// source's exactly. With max_batches=0 nothing is trained (no buffer needed: the test
// uses positions of random games) and the network is saved with a fresh optimizer at
// `learning_rate`. When the new network takes the input planes and is trained, each
// report adds how its new input weights grow: their size per plane (the median and the
// largest over the planes), their spread across the filters, and how much the outputs
// move when they are zeroed (the planes' effect: half the policies' L1 distance, and
// the values' mean absolute difference, on the test positions).
//
// Training on with another value-loss weight (2026-10-17; thud/DESIGN_dwarf_signal.md,
// E1, the offline sweep): with copy=all, freeze=none and the source's structure, the
// source's network itself, trained on its buffer — with optimizer=source with the
// source's own optimizer (its checkpoint's, as the trainer would go on; a fresh one
// first damages the network: N161's held-out value loss 0.031 -> 0.16 in 40 batches at
// 0.0001), tested at the start: one learning step of it equals the source's own, the
// control a fresh optimizer's, which differs;
// value_loss_weight=W weights the value loss (VPNetModel::SetValueLossWeight; the losses
// reported stay unweighted), warmup_batches=N raises the learning rate linearly over the
// first N batches (batch b at b/N of it), and keep=every keeps a checkpoint at every
// report — checkpoint-B, B the batches so far, from checkpoint-0 (the copy), with no early
// stop — instead of the best by the held-out policy loss. Every report carries the
// learning rate and the trunk's gradient sizes on the 1,024 test positions
// (VPNetModel::Gradients: the policy loss's, the value loss's unweighted, the L2 term's,
// the cosine between the first two, and W x value / policy — where the weight puts the
// value's pull on the trunk against the policy's). augment=0 trains without the
// symmetries. batch_norms=evaluation learns as our trainer has in effect learnt (its
// inference threads keep the shared network's batch norms in evaluation mode during its
// learning steps: VPNetModel::SetBatchNormsInEvaluation) — needed for results that carry
// over to it: in training mode N161's value loss on its own buffer is 0.13, not 0.03. The summary's held-out losses are then
// the last network's.
//
//   thud/build_programs.sh az_restructure
//   OMP_NUM_THREADS=8 build-shared/az_restructure from=RUN_DIR:STEP to=NEW_DIR \
//     buffer=RUN_DIR/replay_buffer.data [buffer_size=458752 nn_model=resnet_conv_policy \
//     freeze=copied learning_rate=0.001 batch_size=1024 eval_every=250 patience=4 \
//     max_batches=20000 step=STEP seed=1 input_planes=0 copy=not_policy device=/cpu:0 \
//     value_loss_weight=1 warmup_batches=0 keep=best optimizer=fresh augment=1 \
//     batch_norms=training value_filters=1 value_units=0 redo=0 positions_out=FILE]
//   build-shared/az_restructure from=RUN_DIR:STEP to=NEW_DIR input_planes=1 copy=all \
//     freeze=none max_batches=0 learning_rate=0.0001   # net surgery alone
//   build-shared/az_restructure from=RUN_DIR:STEP to=NEW_DIR input_planes=2 copy=all \
//     freeze=none max_batches=0 optimizer=source        # the tactical planes, as the run goes on
//
// The tactical planes (2026-12-02; thud/PLAN.md #plan-new-planes): input_planes=2 builds the
// network with the 62 planes from the rules (the 50 and the 12 tactical ones), the first
// convolution's new channels at zero, so that it computes what the source does (the test
// above, exactly). With max_batches=0 and optimizer=source the source's optimizer comes too
// (VPNetModel::CopyOptimizerStateFrom: Adam's moments for the new channels at zero, its step
// counts and learning rate the source's) — for a run that goes on with the planes from that
// checkpoint, whose optimizer a fresh one would replace badly. Its test, fatal: one learning
// step of a copy of the new network on 200 random positions, against the source's own step from
// its checkpoint: every tensor the source has (the first convolution's old channels) moves
// alike, to 1e-6; the new channels move (they get gradients); the control, the same step with a
// fresh optimizer, differs by more than 1e-6.
//
// A fresh network trained on the buffer (2026-10-18; thud/DESIGN_dwarf_signal.md §10,
// the capacity tests: a reset that keeps the replay buffer, as in Nikishin, Schwarzer,
// D'Oro, Bacon and Courville, "The Primacy Bias in Deep Reinforcement Learning", ICML
// 2022): copy=none copies nothing — LibTorch's initialisation, the source giving only the
// structure — with freeze=none and optimizer=fresh; there is no copy to test.
//
// The value head tested offline (2026-11-26; thud/PLAN.md #plan-value-head): copy=not_value
// copies everything but the value head (the trunk and the policy head) and, with
// freeze=copied, freezes it, so that a new value head learns on the trained trunk —
// `value_filters=F value_units=U` its size (by default the source's; vpnet.pb carries it);
// freeze=not_value with copy=all freezes everything but the copied value head, which
// learns on (the control: the source's own head trained on). In both only the value head
// learns, so the network kept is the best by the held-out value loss, and the tests are on
// the policies: before training they equal the source's (the copy), and after it again
// (the freeze, batch norms included). redo=TAU (with copy=all freeze=not_value) applies ReDo
// (Sokar, Agarwal, Castro and Evci, "The Dormant Neuron Phenomenon in Deep Reinforcement
// Learning", ICML 2023) to the value head's hidden layer first: each unit τ-dormant on the
// held-out positions — its mean activation at most τ times the layer's mean, as
// az_dormant_probe counts it — gets fresh incoming weights and bias (LibTorch's
// initialisation of a linear layer, uniform within ±1/sqrt(inputs)) and zero outgoing
// weights. Its tests, fatal: exactly those units' incoming rows changed and outgoing
// weights zero, every other tensor the source's bit for bit, and the outputs those of the
// source with only the outgoing weights zeroed (so the network then computes the source's
// function less the dormant units' small contributions — exactly the source's where they
// are dead; with no unit dormant, a note and the network unchanged). positions_out=FILE
// writes the kept network's value on each held-out position (its index, side, target), to
// pair the variants by position.
//
// Fresh networks trained to convergence (2026-12-18; thud/PLAN.md #plan-capacity-probe, part 2):
// `lr_decay=F lr_decays=N` (keep=best) — on a plateau, `patience` reports without a new best,
// the learning rate times F, up to N times, before stopping; the weights go on from where they
// are, the best network kept as before; each eval line carries its learning rate, each decay a
// line of its own ("plateau": true). `data_share=S` (0 < S <= 1) trains on one contiguous block
// of the training positions, the last S of the buffer's slots — fewer games rather than fewer
// positions of each — the held-out positions all of them. The summary records both, the
// network's width and depth, and the positions trained on.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/match.h"
#include "open_spiel/abseil-cpp/absl/strings/str_cat.h"
#include "open_spiel/abseil-cpp/absl/strings/str_format.h"
#include "open_spiel/games/thud/thud.h"
#include "open_spiel/spiel.h"
#include "thud/az/model.h"
#include "thud/az/position_buffer.h"
#include "thud/az/thud_features.h"
#include "thud/az/vpnet.h"

namespace {

using open_spiel::thud_az::PositionBuffer;
using open_spiel::thud_az::torch_az::ModelConfig;
using open_spiel::thud_az::torch_az::VPNetModel;
namespace thud = open_spiel::thud;

// The trainer's buffer (its positions compact: At(i) decompresses one).
using Buffer = PositionBuffer<VPNetModel::TrainInputs>;

// The held-out losses over `positions`, in batches.
VPNetModel::LossInfo HeldOut(VPNetModel& model,
                             const std::vector<VPNetModel::TrainInputs>& positions) {
  VPNetModel::LossInfo total;
  for (size_t start = 0; start < positions.size(); start += 1024) {
    std::vector<VPNetModel::TrainInputs> batch(
        positions.begin() + start,
        positions.begin() + std::min(positions.size(), start + 1024));
    total += model.Loss(batch);
  }
  return total;
}

// The largest differences between two networks' values and policies on `positions`.
std::pair<double, double> Differences(VPNetModel& a, VPNetModel& b,
                                      const std::vector<VPNetModel::TrainInputs>& positions) {
  std::vector<VPNetModel::InferenceInputs> in;
  for (const auto& p : positions) in.push_back({p.legal_actions, p.observations});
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

// Positions of random games, for the tests when there is no buffer.
std::vector<VPNetModel::TrainInputs> RandomPositions(const open_spiel::Game& game,
                                                     std::mt19937* rng, int count) {
  std::vector<VPNetModel::TrainInputs> out;
  while (out.size() < count) {
    std::unique_ptr<open_spiel::State> s = game.NewInitialState();
    for (int ply = 0; !s->IsTerminal() && ply < 300 && out.size() < count; ++ply) {
      if (ply % 7 == 3) out.push_back({s->LegalActions(), s->ObservationTensor(), {}, 0});
      const std::vector<open_spiel::Action> legal = s->LegalActions();
      s->ApplyAction(legal[(*rng)() % legal.size()]);
    }
  }
  return out;
}

// The new input weights (the first convolution's channels past the observation's):
// their size per plane (median, largest), their spread across the filters (the mean
// over planes of the standard deviation over filters of each filter's weights' size),
// and the planes' effect — how much the outputs move when those weights are zeroed.
std::string InputPlaneStats(VPNetModel& model,
                            const std::vector<VPNetModel::TrainInputs>& positions) {
  torch::Tensor w = model.Parameter("layers.0.input_conv.weight");
  const int64_t first = thud::kNumObservationPlanes;
  std::vector<double> norms;
  double spread = 0;
  {
    torch::NoGradGuard no_grad;
    for (int64_t c = first; c < w.size(1); ++c) {
      torch::Tensor channel = w.select(1, c);                    // filters x 3 x 3
      norms.push_back(channel.norm().item<double>());
      spread += channel.flatten(1).norm(2, 1).std().item<double>();
    }
  }
  spread /= norms.size();
  std::vector<double> sorted = norms;
  std::sort(sorted.begin(), sorted.end());
  std::vector<VPNetModel::InferenceInputs> in;
  for (const auto& p : positions) in.push_back({p.legal_actions, p.observations});
  const auto with = model.Inference(in);
  torch::Tensor saved;
  {
    torch::NoGradGuard no_grad;
    saved = w.slice(1, first).clone();
    w.slice(1, first).zero_();
  }
  const auto without = model.Inference(in);
  {
    torch::NoGradGuard no_grad;
    w.slice(1, first).copy_(saved);
  }
  double policy = 0, value = 0;
  for (size_t i = 0; i < in.size(); ++i) {
    double l1 = 0;
    for (size_t j = 0; j < with[i].policy.size(); ++j) {
      l1 += std::abs(with[i].policy[j].second - without[i].policy[j].second);
    }
    policy += l1 / 2;
    value += std::abs(with[i].value - without[i].value);
  }
  return absl::StrFormat(
      "\"input_planes\": {\"norm_median\": %.5f, \"norm_max\": %.5f, \"spread\": %.5f, "
      "\"policy_effect\": %.5f, \"value_effect\": %.5f}",
      sorted[sorted.size() / 2], sorted.back(), spread, policy / in.size(),
      value / in.size());
}

std::string Losses(const VPNetModel::LossInfo& l) {
  return absl::StrFormat(
      "\"policy\": %.4f, \"value\": %.4f, \"policy_dwarfs\": %.4f, \"policy_trolls\": %.4f, "
      "\"value_dwarfs\": %.5f, \"value_trolls\": %.5f",  // The values' per side: 2026-11-26.
      l.Policy(), l.Value(), l.Policy(0), l.Policy(1), l.Value(0), l.Value(1));
}

// A tensor of `model` by the end of its name (the value head's: one of each).
torch::Tensor Named(VPNetModel& model, const std::string& suffix) {
  for (auto& [name, t] : model.NamedTensors()) {
    if (absl::EndsWith(name, suffix)) return t;
  }
  open_spiel::SpielFatalError("No tensor " + suffix);
}

// ReDo on the value head's hidden layer (the header): the units τ-dormant on `positions`
// re-initialised in `model`; returns them.
std::vector<int64_t> Redo(VPNetModel& model, const std::vector<VPNetModel::TrainInputs>& positions,
                          double tau, std::mt19937* rng) {
  torch::Tensor sum;
  int64_t count = 0;
  for (size_t start = 0; start < positions.size(); start += 1024) {
    std::vector<VPNetModel::InferenceInputs> in;
    for (size_t i = start; i < std::min(positions.size(), start + 1024); ++i) {
      in.push_back({positions[i].legal_actions, positions[i].observations});
    }
    for (auto& [name, t] : model.ReluOutputs(in)) {
      if (name != "value_linear") continue;
      const torch::Tensor s = t.to(torch::kFloat64).sum(0);
      sum = sum.defined() ? sum + s : s;
      count += t.size(0);
    }
  }
  const torch::Tensor mean = sum / count;
  const double layer_mean = mean.mean().item<double>();
  std::vector<int64_t> dormant;
  for (int64_t u = 0; u < mean.size(0); ++u) {
    if (mean[u].item<double>() <= tau * layer_mean) dormant.push_back(u);
  }
  torch::Tensor w1 = Named(model, "value_linear_1.weight"), b1 = Named(model, "value_linear_1.bias"),
                w2 = Named(model, "value_linear_2.weight");
  const double bound = 1 / std::sqrt(static_cast<double>(w1.size(1)));
  std::uniform_real_distribution<float> fresh(-bound, bound);
  {
    torch::NoGradGuard no_grad;
    for (int64_t u : dormant) {
      std::vector<float> row(w1.size(1));
      for (float& x : row) x = fresh(*rng);
      w1[u].copy_(torch::tensor(row));
      b1[u].fill_(fresh(*rng));
      w2.select(1, u).zero_();
    }
  }
  model.RefreshInference();
  return dormant;
}

// The learning rate and the trunk's gradient sizes, for a report.
std::string Gradients(VPNetModel& model, const std::vector<VPNetModel::TrainInputs>& check) {
  auto trunk = [](const std::string& name) {
    return name.find("policy") == std::string::npos && name.find("value") == std::string::npos;
  };
  const VPNetModel::GradientSizes g = model.Gradients(check, trunk);
  return absl::StrFormat(
      "\"learning_rate\": %.6g, \"gradients\": {\"policy\": %.6g, \"value\": %.6g, "
      "\"l2\": %.6g, \"cosine\": %.4f, \"weighted_value_to_policy\": %s}",
      model.LearningRate(), g.policy, g.value, g.l2, g.cosine,
      g.policy > 0 ? absl::StrFormat("%.4f", model.ValueLossWeight() * g.value / g.policy)
                   : "null");  // A frozen trunk.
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
  const std::string from = get("from", ""), to = get("to", ""), buffer_path = get("buffer", "");
  const int max_batches = std::stoi(get("max_batches", "20000"));
  if (from.empty() || to.empty() || (buffer_path.empty() && max_batches > 0)) {
    std::cerr << "Usage: az_restructure from=DIR:STEP to=NEW_DIR buffer=PATH [...]"
              << std::endl;
    return 1;
  }
  const size_t colon = from.rfind(':');
  const std::string from_dir = from.substr(0, colon);
  const int from_step = std::stoi(from.substr(colon + 1));
  const std::string nn_model = get("nn_model", "resnet_conv_policy");
  // freeze=copied, none or (2026-11-26) not_value: everything but the value head.
  const std::string freeze_mode = get("freeze", "copied");
  if (freeze_mode != "copied" && freeze_mode != "none" && freeze_mode != "not_value") {
    open_spiel::SpielFatalError("freeze=copied, freeze=none or freeze=not_value");
  }
  const bool freeze = freeze_mode != "none";
  const double learning_rate = std::stod(get("learning_rate", "0.001"));
  const int batch_size = std::stoi(get("batch_size", "1024"));
  const int eval_every = std::stoi(get("eval_every", "250"));
  const int patience = std::stoi(get("patience", "4"));
  const int buffer_size = std::stoi(get("buffer_size", "458752"));
  const int step = std::stoi(get("step", std::to_string(from_step)));
  const std::string input_planes_arg = get("input_planes", "0");
  if (input_planes_arg != "0" && input_planes_arg != "1" && input_planes_arg != "2") {
    open_spiel::SpielFatalError("input_planes=0, 1 (the 50 planes) or 2 (the 62, tactical too)");
  }
  const bool input_planes = input_planes_arg != "0";
  const int extra_planes = input_planes_arg == "2"
                               ? open_spiel::thud_az::kNumFeaturePlanesWithTactics
                           : input_planes ? open_spiel::thud_az::kNumFeaturePlanes
                                          : 0;
  const std::string copy = get("copy", "not_policy");
  if (copy != "not_policy" && copy != "all" && copy != "none" && copy != "not_value") {
    open_spiel::SpielFatalError("copy=not_policy, copy=all, copy=none or copy=not_value");
  }
  const bool copy_all = copy == "all", copy_none = copy == "none";
  // 2026-11-26 (the value head): only the value head learns — a new one on the copied trunk
  // and policy head, or the copied one on its frozen network.
  const bool value_only =
      (copy == "not_value" && freeze_mode == "copied") || freeze_mode == "not_value";
  if (freeze_mode == "not_value" && !copy_all) {
    open_spiel::SpielFatalError("freeze=not_value needs copy=all");
  }
  const double redo_tau = std::stod(get("redo", "0"));
  if (redo_tau > 0 && (freeze_mode != "not_value" || max_batches == 0)) {
    open_spiel::SpielFatalError("redo= needs copy=all freeze=not_value and a buffer");
  }
  const std::string positions_out = get("positions_out", "");
  const double value_loss_weight = std::stod(get("value_loss_weight", "1"));
  const int warmup_batches = std::stoi(get("warmup_batches", "0"));
  const std::string keep = get("keep", "best");
  if (keep != "best" && keep != "every") open_spiel::SpielFatalError("keep=best or keep=every");
  const bool keep_every = keep == "every";
  // Training to convergence (2026-12-18; thud/PLAN.md #plan-capacity-probe, part 2): on a
  // plateau — `patience` reports without a new best — the learning rate times lr_decay, up to
  // lr_decays times, before stopping (keep=best only; the weights go on from where they are).
  const double lr_decay = std::stod(get("lr_decay", "1"));
  const int lr_decays = std::stoi(get("lr_decays", "0"));
  if (lr_decays < 0 || (lr_decays > 0 && (keep_every || !(lr_decay > 0 && lr_decay < 1)))) {
    open_spiel::SpielFatalError("lr_decays=N needs keep=best and 0 < lr_decay < 1");
  }
  // data_share=S (2026-12-18, the same part): train on a share S of the training positions
  // only — one contiguous block of the buffer's slots, the last, so fewer games rather than
  // fewer positions of each (the block may straddle the buffer's wrap, the oldest position).
  // The held-out positions stay all of them.
  const double data_share = std::stod(get("data_share", "1"));
  if (!(data_share > 0 && data_share <= 1)) {
    open_spiel::SpielFatalError("data_share=S needs 0 < S <= 1");
  }
  const bool augment = get("augment", "1") == "1";  // Thud's symmetries at random.
  const std::string batch_norms = get("batch_norms", "training");
  if (batch_norms != "training" && batch_norms != "evaluation") {
    open_spiel::SpielFatalError("batch_norms=training or batch_norms=evaluation");
  }
  const std::string optimizer = get("optimizer", "fresh");
  if (optimizer != "fresh" && optimizer != "source") {
    open_spiel::SpielFatalError("optimizer=fresh or optimizer=source");
  }
  if (optimizer == "source" && (!copy_all || get("freeze", "copied") != "none")) {
    open_spiel::SpielFatalError("optimizer=source needs copy=all and freeze=none");
  }
  if (copy_none && (get("freeze", "copied") != "none" || optimizer != "fresh" ||
                    max_batches == 0)) {
    open_spiel::SpielFatalError("copy=none needs freeze=none, optimizer=fresh and batches");
  }
  if (keep_every && max_batches % eval_every != 0) {
    open_spiel::SpielFatalError("keep=every needs max_batches a multiple of eval_every");
  }
  // Added 2026-10-15 (thud/PLAN.md, the GPU readiness checklist): where the networks run
  // and train (cpu, cuda:0, ...).
  const std::string device = get("device", "/cpu:0");
  std::mt19937 rng(std::stoull(get("seed", "1")));
  if (std::filesystem::exists(to)) open_spiel::SpielFatalError(to + " exists already");

  std::shared_ptr<const open_spiel::Game> game = open_spiel::LoadGame("thud");
  ModelConfig source_config;
  {
    std::ifstream in(from_dir + "/vpnet.pb");
    in >> source_config;
  }
  const int nn_width = std::stoi(get("nn_width", std::to_string(source_config.nn_width)));
  const int nn_depth = std::stoi(get("nn_depth", std::to_string(source_config.nn_depth)));
  const int value_filters =
      std::stoi(get("value_filters", std::to_string(source_config.value_filters)));
  const int value_units = std::stoi(get("value_units", std::to_string(source_config.value_units)));
  VPNetModel source(*game, from_dir, "vpnet.pb", device);
  source.LoadCheckpoint(from_step);

  std::filesystem::create_directories(to);
  SPIEL_CHECK_TRUE(open_spiel::thud_az::torch_az::CreateGraphDef(
      *game, learning_rate, source_config.weight_decay, to, "vpnet.pb", nn_model, nn_width,
      nn_depth, /*verbose=*/false,
      extra_planes, value_filters, value_units));
  VPNetModel model(*game, to, "vpnet.pb", device);
  model.SetValueLossWeight(value_loss_weight);
  model.SetBatchNormsInEvaluation(batch_norms == "evaluation");
  auto not_policy = [](const std::string& name) {
    return name.find("policy") == std::string::npos;
  };
  auto not_value = [](const std::string& name) {
    return name.find("value") == std::string::npos;
  };
  auto everything = [](const std::string&) { return true; };
  auto nothing = [](const std::string&) { return false; };
  const std::function<bool(const std::string&)> include =
      copy_none          ? std::function<bool(const std::string&)>(nothing)
      : copy_all         ? std::function<bool(const std::string&)>(everything)
      : copy == "not_value" ? std::function<bool(const std::string&)>(not_value)
                         : std::function<bool(const std::string&)>(not_policy);
  const std::vector<std::string> copied =
      model.CopyParametersFrom(source, include, /*widen_inputs=*/true);
  std::cerr << absl::StrFormat("copied %d tensors from %s:%d (%s, %d x %d) into %s (%s)\n",
                               copied.size(), from_dir, from_step, source_config.nn_model,
                               source_config.nn_width, source_config.nn_depth, to, nn_model);
  if (freeze) {
    const std::function<bool(const std::string&)> frozen =
        freeze_mode == "not_value" ? std::function<bool(const std::string&)>(not_value)
                                   : include;
    std::cerr << absl::StrFormat("froze %d parameters\n", model.Freeze(frozen).size());
  }

  if (max_batches == 0) {  // Net surgery alone: test and save.
    const auto check = RandomPositions(*game, &rng, 200);
    const auto [value, policy] = Differences(model, source, check);
    std::cerr << absl::StrFormat(
        "test: on %d positions of random games the values differ from the source's by %g "
        "at most, the policies by %g%s\n",
        check.size(), value, policy, copy_all ? " (copy=all: both must be 0)" : "");
    if (value > 0 || (copy_all && policy > 0)) {
      open_spiel::SpielFatalError("The new network does not compute what the source does");
    }
    if (input_planes_arg == "2") {
      // 2026-12-02: and as the trainer infers (bfloat16, folded batch norms, channels-last),
      // reported: the wider first convolution may sum in another order.
      VPNetModel a(*game, to, "vpnet.pb", device), b(*game, from_dir, "vpnet.pb", device);
      a.CopyParametersFrom(model, everything);
      b.CopyParametersFrom(source, everything);
      for (VPNetModel* m : {&a, &b}) {
        m->SetInferencePrecision("bfloat16");
        m->SetInferenceLayout("folded_channels_last");
      }
      const auto [v16, p16] = Differences(a, b, check);
      std::cerr << absl::StrFormat(
          "the same at bfloat16, folded_channels_last (the trainer's inference): the values "
          "differ by %g at most, the policies by %g\n", v16, p16);
    }
    if (optimizer == "source") {  // 2026-12-02: the source's optimizer, widened (see above).
      const int states = model.CopyOptimizerStateFrom(source, /*widen_inputs=*/true);
      const double rate = source.LearningRate();
      std::cerr << absl::StrFormat("the source's optimizer: %d parameters' states, learning "
                                   "rate %g\n", states, rate);
      // The test, on copies: the saved network stays unstepped.
      VPNetModel stepped(*game, to, "vpnet.pb", device), fresh(*game, to, "vpnet.pb", device);
      stepped.CopyParametersFrom(model, everything);
      stepped.CopyOptimizerStateFrom(model);
      fresh.CopyParametersFrom(source, everything, /*widen_inputs=*/true);
      for (VPNetModel* m : {&stepped, &fresh, &source}) {
        m->SetLearningRate(rate);
        m->SetBatchNormsInEvaluation(batch_norms == "evaluation");
        m->Learn(check);
      }
      // The largest difference of each tensor's old part from the source's, and of the new.
      auto compare = [&](VPNetModel& m) {
        std::map<std::string, torch::Tensor> theirs;
        for (auto& [name, t] : source.NamedTensors()) theirs[name] = t;
        double old_part = 0, new_part = 0;
        for (auto& [name, t] : m.NamedTensors()) {
          const torch::Tensor& s = theirs.at(name);
          torch::Tensor mine = t;
          if (t.sizes() != s.sizes()) {
            mine = t.slice(/*dim=*/1, 0, s.size(1));
            new_part = std::max(
                new_part, t.slice(/*dim=*/1, s.size(1)).abs().max().item<double>());
          }
          if (s.numel() > 0) {
            old_part = std::max(
                old_part, (mine.to(torch::kDouble) - s.to(torch::kDouble)).abs().max()
                              .item<double>());
          }
        }
        return std::make_pair(old_part, new_part);
      };
      const auto [same, moved] = compare(stepped);
      const auto [control, control_moved] = compare(fresh);
      std::cerr << absl::StrFormat(
          "test: after one learning step on %d positions, the copy with the source's optimizer "
          "differs from the source's own step by %g at most (every tensor the source has), its "
          "new channels moved by up to %g; the control with a fresh optimizer differs by %g\n",
          check.size(), same, moved, control);
      if (same > 1e-6 || moved == 0 || control <= 1e-6) {
        open_spiel::SpielFatalError("The source's optimizer was not taken over");
      }
    }
    model.SaveCheckpoint(step);
    std::cout << absl::StrFormat(
                     "{\"summary\": true, \"from\": \"%s\", \"to\": \"%s\", \"nn_model\": "
                     "\"%s\", \"input_planes\": %s, \"copied\": %d, \"learning_rate\": %g}",
                     from, to, nn_model, input_planes_arg == "2" ? "\"tactical\""
                                         : input_planes          ? "true"
                                                                 : "false",
                     copied.size(),
                     model.LearningRate())
              << std::endl;
    return 0;
  }

  Buffer buffer(buffer_size);
  buffer.LoadBuffer(buffer_path);
  std::vector<int> train;
  std::vector<VPNetModel::TrainInputs> held_out;
  for (int i = 0; i < buffer.Size(); ++i) {
    if ((i / 1024) % 20 == 0) {
      held_out.push_back(buffer.At(i));
    } else {
      train.push_back(i);
    }
  }
  const size_t all_train = train.size();
  if (data_share < 1) {
    const size_t kept = std::max<size_t>(1, std::llround(data_share * all_train));
    train.erase(train.begin(), train.end() - kept);
  }
  std::cerr << absl::StrFormat("%d positions: %d to train on (data_share %g of %d), %d held out\n",
                               buffer.Size(), train.size(), data_share, all_train,
                               held_out.size());
  const std::vector<VPNetModel::TrainInputs> check(
      held_out.begin(), held_out.begin() + std::min<size_t>(1024, held_out.size()));

  // ReDo (2026-11-26) and its tests, on the held-out positions.
  std::vector<int64_t> redone;
  if (redo_tau > 0) {
    VPNetModel zeroed(*game, to, "vpnet.pb", device);  // The source, outgoing weights zeroed.
    zeroed.CopyParametersFrom(source, everything, /*widen_inputs=*/true);
    std::map<std::string, torch::Tensor> before;
    for (auto& [name, t] : model.NamedTensors()) before[name] = t.clone();
    redone = Redo(model, held_out, redo_tau, &rng);
    {
      torch::NoGradGuard no_grad;
      for (int64_t u : redone) Named(zeroed, "value_linear_2.weight").select(1, u).zero_();
    }
    zeroed.RefreshInference();
    bool exact = true;
    for (auto& [name, t] : model.NamedTensors()) {
      const torch::Tensor& b = before[name];
      if (absl::EndsWith(name, "value_linear_1.weight") || absl::EndsWith(name, "value_linear_1.bias")) {
        for (int64_t u = 0; u < t.size(0); ++u) {
          const bool was = std::find(redone.begin(), redone.end(), u) != redone.end();
          exact = exact && (was != torch::equal(t[u], b[u]));
        }
      } else if (absl::EndsWith(name, "value_linear_2.weight")) {
        for (int64_t u = 0; u < t.size(1); ++u) {
          const bool was = std::find(redone.begin(), redone.end(), u) != redone.end();
          exact = exact && (was ? t.select(1, u).abs().max().item<double>() == 0
                                : torch::equal(t.select(1, u), b.select(1, u)));
        }
      } else {
        exact = exact && torch::equal(t, b);
      }
    }
    const auto [z_value, z_policy] = Differences(model, zeroed, check);
    const auto [s_value, s_policy] = Differences(model, source, check);
    std::string units;
    for (int64_t u : redone) absl::StrAppend(&units, units.empty() ? "" : ",", u);
    std::cerr << absl::StrFormat(
        "redo at tau %g: %d of %d hidden units re-initialised (%s); test: only their incoming "
        "rows changed and outgoing weights zeroed: %s; the outputs differ from the source's "
        "with those weights zeroed by %g (values) and %g (policies), from the source's by %g "
        "(values)\n",
        redo_tau, redone.size(), Named(model, "value_linear_2.weight").size(1), units,
        exact ? "yes" : "NO", z_value, z_policy, s_value);
    if (!exact || z_value > 1e-6 || z_policy > 0) {
      open_spiel::SpielFatalError("ReDo did not change exactly the dormant units");
    }
    if (redone.empty()) std::cerr << "redo: no unit dormant at this tau: the network unchanged\n";
  }

  // The copy's test: the same values as the source (and policies, with copy=all);
  // with only the value head learning (2026-11-26), the policies (a new head: not the values).
  const auto [copy_value, copy_policy] = Differences(model, source, check);
  std::cerr << absl::StrFormat(
      "test: values differ from the source's by %g at most, policies by %g\n", copy_value,
      copy_policy);
  if (copy_none) {
    std::cerr << "copy=none: a fresh network, no copy to test\n";
  } else if (value_only) {
    if (copy_policy > 1e-5 || (copy_all && redo_tau == 0 && copy_value > 1e-5)) {
      open_spiel::SpielFatalError("The copy changed the network's outputs");
    }
  } else if (copy_value > 1e-5 || (copy_all && copy_policy > 1e-5)) {
    open_spiel::SpielFatalError("The copy changed the network's outputs");
  }

  // The source's optimizer, and its test: one learning step of a network so loaded
  // equals the source's own step (to 1e-6); the control, a fresh optimizer's, differs.
  if (optimizer == "source") {
    const std::string checkpoint = absl::StrCat(from_dir, "/checkpoint-", from_step);
    model.LoadCheckpoint(checkpoint);
    std::cerr << absl::StrFormat("the source's optimizer: learning rate %g; training at %g\n",
                                 model.LearningRate(), learning_rate);
    model.SetLearningRate(learning_rate);
    VPNetModel twin(*game, to, "vpnet.pb", device), fresh(*game, to, "vpnet.pb", device),
        reference(*game, from_dir, "vpnet.pb", device);
    twin.LoadCheckpoint(checkpoint);
    reference.LoadCheckpoint(checkpoint);
    fresh.CopyParametersFrom(source, include, /*widen_inputs=*/true);
    for (VPNetModel* m : {&twin, &reference, &fresh}) {
      m->SetLearningRate(learning_rate);
      m->Learn(check);
    }
    const double same = Differences(twin, reference, check).first;
    const double control = Differences(fresh, reference, check).first;
    std::cerr << absl::StrFormat(
        "test: a learning step with the source's optimizer differs from the source's own by "
        "%g at most (the values), the control with a fresh one by %g\n",
        same, control);
    if (same > 1e-6 || control <= 1e-6) {
      open_spiel::SpielFatalError("The source's optimizer was not taken over");
    }
  }

  const VPNetModel::LossInfo source_loss = HeldOut(source, held_out);
  VPNetModel::LossInfo best = HeldOut(model, held_out);
  std::cout << absl::StrFormat("{\"source\": true, %s}", Losses(source_loss)) << std::endl;
  std::cout << absl::StrFormat("{\"batches\": 0, \"held_out\": {%s}, %s%s}", Losses(best),
                               Gradients(model, check),
                               model.TakesInputPlanes()
                                   ? ", " + InputPlaneStats(model, check)
                                   : std::string())
            << std::endl;
  model.SaveCheckpoint(keep_every ? 0 : step);
  int best_batches = 0, since_best = 0, last_batches = 0, decays_done = 0;
  double rate = learning_rate;  // The learning rate after the warm-up, lowered on plateaus.
  VPNetModel::LossInfo last = best;
  std::uniform_int_distribution<int> pick(0, train.size() - 1);
  std::uniform_int_distribution<int> symmetry(0, thud::kNumSymmetries - 1);
  VPNetModel::LossInfo trained;
  const auto start = std::chrono::steady_clock::now();
  for (int b = 1; b <= max_batches; ++b) {
    if (b <= warmup_batches) {
      model.SetLearningRate(learning_rate * b / warmup_batches);
    } else if (b == warmup_batches + 1 && warmup_batches > 0) {
      model.SetLearningRate(rate);
    }
    std::vector<VPNetModel::TrainInputs> batch;
    batch.reserve(batch_size);
    for (int j = 0; j < batch_size; ++j) {
      const VPNetModel::TrainInputs position = buffer.At(train[pick(rng)]);
      batch.push_back(augment ? open_spiel::thud_az::torch_az::SymmetricTrainInputs(
                                    position, symmetry(rng))
                              : position);
    }
    trained += model.Learn(batch);
    if (b % eval_every == 0) {
      const VPNetModel::LossInfo now = HeldOut(model, held_out);
      // The best by the loss that learns (2026-11-26: the value's when only its head does).
      const bool better = value_only ? now.Value() < best.Value() : now.Policy() < best.Policy();
      std::cout << absl::StrFormat(
                       "{\"batches\": %d, \"seconds\": %.0f, \"learning_rate\": %g, "
                       "\"trained\": {%s}, \"held_out\": {%s}, \"best\": %s, %s%s}",
                       b,
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                           .count(),
                       b <= warmup_batches ? learning_rate * b / warmup_batches : rate,
                       Losses(trained), Losses(now), better ? "true" : "false",
                       Gradients(model, check),
                       model.TakesInputPlanes() ? ", " + InputPlaneStats(model, check)
                                                : std::string())
                << std::endl;
      trained = VPNetModel::LossInfo();
      if (better) {
        best = now;
        best_batches = b;
        since_best = 0;
      }
      if (keep_every) {
        model.SaveCheckpoint(b);
        last_batches = b;
        last = now;
      } else if (better) {
        model.SaveCheckpoint(step);
      } else if (++since_best >= patience) {
        if (decays_done >= lr_decays) break;
        rate *= lr_decay;
        ++decays_done;
        since_best = 0;
        if (b > warmup_batches) model.SetLearningRate(rate);
        std::cout << absl::StrFormat(
                         "{\"batches\": %d, \"plateau\": true, \"learning_rate\": %g, "
                         "\"decays\": %d}",
                         b, rate, decays_done)
                  << std::endl;
      }
    }
  }

  // The network kept (the best, or with keep=every the last), and the freeze's test.
  VPNetModel saved(*game, to, "vpnet.pb", device);
  saved.LoadCheckpoint(keep_every ? last_batches : step);
  const auto [saved_value, saved_policy] = Differences(saved, source, check);
  // With only the value head learning the frozen part is the trunk and the policy head.
  const double freeze_difference = value_only ? saved_policy : saved_value;
  std::cerr << absl::StrFormat(
      "test: the saved network's %s differ from the source's by %g at most%s\n",
      value_only ? "policies" : "values", freeze_difference,
      freeze ? " (frozen: must be ~0)" : "");
  if (freeze && freeze_difference > 1e-5) {
    open_spiel::SpielFatalError(value_only ? "The frozen trunk or policy head changed"
                                           : "The frozen trunk or value head changed");
  }
  if (!positions_out.empty()) {  // 2026-11-26: each held-out position's value, to pair.
    std::ofstream out(positions_out);
    for (size_t start = 0; start < held_out.size(); start += 1024) {
      std::vector<VPNetModel::InferenceInputs> in;
      for (size_t i = start; i < std::min(held_out.size(), start + 1024); ++i) {
        in.push_back({held_out[i].legal_actions, held_out[i].observations});
      }
      const auto outputs = saved.Inference(in);
      for (size_t i = 0; i < in.size(); ++i) {
        const auto& p = held_out[start + i];
        const int side = p.observations[thud::kTrollsToMovePlane * thud::kBoardSize *
                                        thud::kBoardSize] > 0.5;
        out << absl::StrFormat("{\"i\": %d, \"side\": %d, \"target\": %.6f, \"value\": %.6f}\n",
                               start + i, side, p.value, outputs[i].value);
      }
    }
  }
  std::cout << absl::StrFormat(
                   "{\"summary\": true, \"from\": \"%s\", \"to\": \"%s\", \"nn_model\": "
                   "\"%s\", \"freeze\": %s, \"best_batches\": %d, \"source_held_out\": {%s}, "
                   "\"held_out\": {%s}, \"value_loss_weight\": %g, \"warmup_batches\": %d, "
                   "\"keep\": \"%s\", \"last_batches\": %d, \"optimizer\": \"%s\", "
                   "\"batch_norms\": \"%s\", \"augment\": %s, \"copy\": \"%s\", "
                   "\"freeze_mode\": \"%s\", \"value_filters\": %d, \"value_units\": %d, "
                   "\"redo\": %g, \"redone\": %d, \"nn_width\": %d, \"nn_depth\": %d, "
                   "\"lr_decay\": %g, \"lr_decays\": %d, \"decays_done\": %d, "
                   "\"final_learning_rate\": %g, \"data_share\": %g, \"train_positions\": %d}",
                   from, to, nn_model, freeze ? "true" : "false", best_batches,
                   Losses(source_loss), Losses(keep_every ? last : best), value_loss_weight,
                   warmup_batches,
                   keep, last_batches, optimizer, batch_norms, augment ? "true" : "false", copy,
                   freeze_mode, value_filters, value_units, redo_tau, redone.size(), nn_width,
                   nn_depth, lr_decay, lr_decays, decays_done, rate, data_share, train.size())
            << std::endl;
  return 0;
}

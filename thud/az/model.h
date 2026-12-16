// Copyright 2021 DeepMind Technologies Limited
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

// Changed by the Thud-on-OpenSpiel authors, 2026: copied from
// open_spiel/algorithms/alpha_zero_torch/model.h at upstream commit 540bba6e (2026-06-18)
// by thud/az/import_from_upstream.py, which renames the namespace
// open_spiel::algorithms to open_spiel::thud_az, points the includes at
// the copies and renames the header guard. Later changes: git history
// and thud/PLAN.md, Phase 6.

#ifndef THUD_AZ_MODEL_H_
#define THUD_AZ_MODEL_H_

#include <torch/torch.h>

#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace open_spiel {
namespace thud_az {
namespace torch_az {

struct ResInputBlockConfig {
  int input_channels;
  int input_height;
  int input_width;
  int filters;
  int kernel_size;
  int padding;
};

struct ResTorsoBlockConfig {
  int input_channels;
  int filters;
  int kernel_size;
  int padding;
  int layer;
};

struct ResOutputBlockConfig {
  int input_channels;
  int value_filters;
  int policy_filters;
  int kernel_size;
  int padding;
  int value_linear_in_features;
  int value_linear_out_features;
  int policy_linear_in_features;
  int policy_linear_out_features;
  int value_observation_size;
  int policy_observation_size;
};

// Information for the model. This should be enough for any type of model
// (residual, convultional, or MLP). It needs to be saved/loaded to/from
// a file so the input and output stream operators are overload.
struct ModelConfig {
  std::vector<int> observation_tensor_shape;
  int number_of_actions;
  int nn_depth;
  int nn_width;
  double learning_rate;
  double weight_decay;
  std::string nn_model = "resnet";
  // Our change, for nn_model "resnet_conv_policy": the number of policy
  // planes, and each action's entry in them, (plane * height + row) * width +
  // col. They are not saved with the rest: VPNetModel takes them from the game.
  int policy_planes = 0;
  std::vector<int64_t> policy_map;
  // Our change (2026-11-26; thud/PLAN.md #plan-value-head): the value head's 1x1
  // convolution's filters and its hidden layer's units (0: nn_width) — upstream's 1 and
  // nn_width by default. Saved in vpnet.pb only when they differ ("value_head F U" after
  // the model's name), so every earlier network's file and structure stay as they were.
  int value_filters = 1;
  int value_units = 0;
};
std::istream& operator>>(std::istream& stream, ModelConfig& config);
std::ostream& operator<<(std::ostream& stream, const ModelConfig& config);

// A block of the residual model's network that handles the input. It consists
// of one convolutional layer (CONV) and one batch normalization (BN) layer, and
// the output is passed through a rectified linear unit function (RELU).
//
// Illustration:
//   [Input Tensor] --> CONV --> BN --> RELU
//
// There is only one input block per model.
//
// Our change (the inference layout, 2026-11-11; ModelImpl::SetInferenceLayout): every
// residual block can skip its batch norms, for an inference copy whose convolutions hold
// them folded in (FoldBatchNorms), and lists its (convolution, batch norm) pairs; the
// input block and the convolutional policy head can also compute in the channels-last
// memory layout (NHWC).
using ConvBatchNorm = std::pair<torch::nn::Conv2d, torch::nn::BatchNorm2d>;

class ResInputBlockImpl : public torch::nn::Module {
 public:
  ResInputBlockImpl(const ResInputBlockConfig& config);
  torch::Tensor forward(torch::Tensor x);
  // Our change (the inference layout): the batch norm skipped (folded), the input
  // turned to channels-last.
  void SetLayout(bool folded, bool channels_last) {
    folded_ = folded;
    channels_last_ = channels_last;
  }
  std::vector<ConvBatchNorm> ConvBatchNorms() const { return {{conv_, batch_norm_}}; }

 private:
  int channels_;
  int height_;
  int width_;
  torch::nn::Conv2d conv_;
  torch::nn::BatchNorm2d batch_norm_;
  bool folded_ = false;         // Our change (the inference layout).
  bool channels_last_ = false;  // Our change (the inference layout).
};
TORCH_MODULE(ResInputBlock);

// A block of the residual model's network that makes up the 'torso'. It
// consists of two convolutional layers (CONV) and two batchnormalization layers
// (BN). The activation function is rectified linear unit (RELU). The input to
// the layer is added to the output before the final activation function.
//
// Illustration:
//   [Input Tensor] --> CONV --> BN --> RELU --> CONV --> BN --> + --> RELU
//          \___________________________________________________/
//
// Unlike the input and output blocks, one can specify how many of these torso
// blocks they want in their model.
class ResTorsoBlockImpl : public torch::nn::Module {
 public:
  ResTorsoBlockImpl(const ResTorsoBlockConfig& config, int layer);
  torch::Tensor forward(torch::Tensor x);
  // Our change (the dormant-channel probe, 2026-10-18): the outputs of its two
  // rectifiers — after the first batch norm, and the block's output — from one pass.
  std::vector<torch::Tensor> ReluOutputs(torch::Tensor x);
  // Our change (the inference layout): the batch norms skipped (folded).
  void SetFolded(bool folded) { folded_ = folded; }
  std::vector<ConvBatchNorm> ConvBatchNorms() const {
    return {{conv1_, batch_norm1_}, {conv2_, batch_norm2_}};
  }

 private:
  torch::nn::Conv2d conv1_;
  torch::nn::Conv2d conv2_;
  torch::nn::BatchNorm2d batch_norm1_;
  torch::nn::BatchNorm2d batch_norm2_;
  bool folded_ = false;  // Our change (the inference layout).
};
TORCH_MODULE(ResTorsoBlock);

// A block of the residual model's network that creates the output. It consists
// of a value and policy head. The value head takes the input through one
// convoluational layer (CONV), one batch normalization layers (BN), and two
// linear layers (LIN). The output activation function is tanh (TANH), the
// rectified linear activation function (RELU) is within. The policy head
// consists of one convolutional layer, batch normalization layer, and linear
// layer. There is no softmax activation function in this layer. The softmax
// on the output is applied in the forward function of the residual model.
// This design was chosen because the loss function of the residual model
// requires the policy logits, not the policy distribution. By providing the
// policy logits as output, the residual model can either apply the softmax
// activation function, or calculate the loss using Torch's log softmax
// function.
//
// Illustration:
//                    --> CONV --> BN --> RELU --> LIN --> RELU --> LIN --> TANH
//   [Input Tensor] --
//                    --> CONV --> BN --> RELU --> LIN (no SOFTMAX here)
//
// There is only one output block per model.
class ResOutputBlockImpl : public torch::nn::Module {
 public:
  ResOutputBlockImpl(const ResOutputBlockConfig& config);
  std::vector<torch::Tensor> forward(torch::Tensor x, torch::Tensor mask);
  // Our change (the legal policy, thud/PLAN.md: the batching path): the value, and
  // the policy logits only at (rows[i], actions[i]) — no mask, no other action.
  std::vector<torch::Tensor> ValueAndPolicyAt(torch::Tensor x, torch::Tensor rows,
                                              torch::Tensor actions);
  // Our change (thud/PLAN.md, the feature probe): the policy head's rectified
  // planes (policy_filters of them), the input of its linear layer.
  torch::Tensor PolicyPlanes(torch::Tensor x);
  // Our change (the dormant-channel probe, 2026-10-18): the outputs of the head's
  // rectifiers — the value's convolution, its first linear layer, the policy's
  // convolution — and the value, from one pass.
  std::vector<torch::Tensor> ReluOutputs(torch::Tensor x);
  // Our change (the inference layout): the batch norms skipped (folded).
  void SetFolded(bool folded) { folded_ = folded; }
  std::vector<ConvBatchNorm> ConvBatchNorms() const {
    return {{value_conv_, value_batch_norm_}, {policy_conv_, policy_batch_norm_}};
  }

 private:
  torch::nn::Conv2d value_conv_;
  torch::nn::BatchNorm2d value_batch_norm_;
  torch::nn::Linear value_linear1_;
  torch::nn::Linear value_linear2_;
  int value_observation_size_;
  torch::nn::Conv2d policy_conv_;
  torch::nn::BatchNorm2d policy_batch_norm_;
  torch::nn::Linear policy_linear_;
  int policy_observation_size_;
  bool folded_ = false;  // Our change (the inference layout).
};
TORCH_MODULE(ResOutputBlock);

// Our change: an output block whose policy head is convolutional, built as
// AlphaZero's for chess and shogi ("an additional rectified, batch-normalized
// convolutional layer, followed by a final convolution of 73 filters",
// Silver et al., Science 2018, supplementary materials) and Leela Chess Zero's
// (lczero-training, tf/tfprocess.py: two 3x3 convolutions, the second with a
// bias, then a fixed map from its 80 planes to its 1,858 moves). The value head
// is the residual model's.
//
// Illustration:
//                    --> CONV --> BN --> RELU --> LIN --> RELU --> LIN --> TANH
//   [Input Tensor] --
//                    --> CONV --> BN --> RELU --> CONV --> MAP
//
// The policy convolutions are 3x3; the last one gives policy_planes planes
// and MAP takes each action's logit from its own entry in them
// (ModelConfig::policy_map). There is no weight per action: for Thud, at
// width 64, the head has ~0.1M weights where the linear layer has ~8.9M.
class ResConvPolicyOutputBlockImpl : public torch::nn::Module {
 public:
  ResConvPolicyOutputBlockImpl(const ResOutputBlockConfig& config,
                               int policy_planes,
                               const std::vector<int64_t>& policy_map);
  std::vector<torch::Tensor> forward(torch::Tensor x, torch::Tensor mask);
  // Our change (the legal policy, thud/PLAN.md: the batching path): the value, and
  // the policy logits only at (rows[i], actions[i]) — no mask, no other action.
  std::vector<torch::Tensor> ValueAndPolicyAt(torch::Tensor x, torch::Tensor rows,
                                              torch::Tensor actions);
  // The planes the policy logits are taken from, for tests.
  torch::Tensor PolicyPlanes(torch::Tensor x);
  // Our change (the dormant-channel probe, 2026-10-18): as ResOutputBlock's — the
  // value's convolution, its first linear layer, the policy's first convolution — and
  // the value.
  std::vector<torch::Tensor> ReluOutputs(torch::Tensor x);
  // Our change (the inference layout): the batch norms skipped (folded); the planes
  // read in channels-last order (each square's planes together), through
  // policy_map_nhwc_, so that they need not be copied back to NCHW first.
  void SetLayout(bool folded, bool channels_last) {
    folded_ = folded;
    channels_last_ = channels_last;
  }
  std::vector<ConvBatchNorm> ConvBatchNorms() const {
    return {{value_conv_, value_batch_norm_}, {policy_conv1_, policy_batch_norm_}};
  }
  // Our change (2026-12-16, thud/PLAN.md #plan-machine-switch): the maps, which are no
  // registered buffers, follow the network to its device, so that forward() need not
  // copy them there for every batch (on a GPU a copy, and a wait for it, each time;
  // forward() still moves them if they are elsewhere). Their type stays int64.
  using torch::nn::Module::to;
  void to(torch::Device device, torch::Dtype dtype, bool non_blocking = false) override;
  void to(torch::Device device, bool non_blocking = false) override;

 private:
  // Our change (the inference layout): the planes as one row a position, with the
  // map that indexes that row — NCHW's flatten and policy_map_, or channels-last's.
  std::pair<torch::Tensor, torch::Tensor> PlanesAndMap(torch::Tensor x);

  torch::nn::Conv2d value_conv_;
  torch::nn::BatchNorm2d value_batch_norm_;
  torch::nn::Linear value_linear1_;
  torch::nn::Linear value_linear2_;
  int value_observation_size_;
  torch::nn::Conv2d policy_conv1_;
  torch::nn::BatchNorm2d policy_batch_norm_;
  torch::nn::Conv2d policy_conv2_;
  // Not a registered buffer, so checkpoints hold only what is learned.
  torch::Tensor policy_map_;
  // Our change (the inference layout): each action's entry when the planes are laid
  // out channels-last — plane p, square s: s * planes + p instead of p * squares + s.
  torch::Tensor policy_map_nhwc_;
  bool folded_ = false;
  bool channels_last_ = false;
};
TORCH_MODULE(ResConvPolicyOutputBlock);

// A dense block with ReLU activation.
class MLPBlockImpl : public torch::nn::Module {
 public:
  MLPBlockImpl(const int in_features, const int out_features);
  torch::Tensor forward(torch::Tensor x);

 private:
  torch::nn::Linear linear_;
};
TORCH_MODULE(MLPBlock);

class MLPOutputBlockImpl : public torch::nn::Module {
 public:
  MLPOutputBlockImpl(const int nn_width, const int policy_linear_out_features);
  std::vector<torch::Tensor> forward(torch::Tensor x, torch::Tensor mask);
  // Our change (the legal policy, thud/PLAN.md: the batching path): the value, and
  // the policy logits only at (rows[i], actions[i]) — no mask, no other action.
  std::vector<torch::Tensor> ValueAndPolicyAt(torch::Tensor x, torch::Tensor rows,
                                              torch::Tensor actions);

 private:
  torch::nn::Linear value_linear1_;
  torch::nn::Linear value_linear2_;
  torch::nn::Linear policy_linear1_;
  torch::nn::Linear policy_linear2_;
};
TORCH_MODULE(MLPOutputBlock);

// The model class that interacts with the VPNet. The ResInputBlock,
// ResTorsoBlock, and ResOutputBlock are not to be used by the VPNet directly.
class ModelImpl : public torch::nn::Module {
 public:
  ModelImpl(const ModelConfig& config, const std::string& device);
  std::vector<torch::Tensor> forward(torch::Tensor x, torch::Tensor mask);
  // Our change (the legal policy, thud/PLAN.md: the batching path): the value and the
  // policy logits only at the positions' legal moves, (rows[i], actions[i]) — what
  // VPNetModel::Inference turns into the priors without the full-width mask and
  // softmax forward() computes over every distinct action.
  std::vector<torch::Tensor> ValueAndPolicyAt(torch::Tensor x, torch::Tensor rows,
                                              torch::Tensor actions);
  // Our change (thud/PLAN.md, the feature probe), for "resnet" only: from one
  // pass, the torso's output, the policy head's planes, and the value and the
  // policy forward() returns — so a caller can check the activations are the
  // ones that make the outputs.
  std::vector<torch::Tensor> Activations(torch::Tensor x, torch::Tensor mask);
  // Our change (the dormant-channel probe, 2026-10-18; thud/DESIGN_dwarf_signal.md §10),
  // for "resnet" and "resnet_conv_policy": every rectifier's output by name, from one
  // pass — "input", "torso_K_a" and "torso_K_b" (block K's two), "value_conv",
  // "value_linear", "policy_conv" — and last "value", the value forward() returns, so
  // that a caller can check these are the activations that make it.
  std::vector<std::pair<std::string, torch::Tensor>> ReluOutputs(torch::Tensor x);
  // Our change (bfloat16 inference, 2026-10-19; thud/PLAN.md, mixed precision), for
  // "resnet" and "resnet_conv_policy": the trunk's (the input block and the torso) and the
  // output block's floating-point type, their parameters and buffers converted in place —
  // for an inference copy of a network (VPNetModel::SetInferencePrecision). forward() and
  // ValueAndPolicyAt() then cast the input to the trunk's type and the trunk's output to
  // the head's, and return float32. Float32 for both, the default, computes as before.
  void SetPrecision(torch::Dtype trunk, torch::Dtype head);
  // Our change (the inference layout, 2026-11-11; thud/PLAN.md, the speed levers), for
  // "resnet" and "resnet_conv_policy", for an inference copy of a network
  // (VPNetModel::SetInferenceLayout): `fold_batch_norms` skips every batch norm — the
  // copy's convolutions must then hold them folded in, FoldBatchNorms, after every change
  // of the weights; `channels_last` converts the convolutions' weights and the input to
  // the channels-last memory layout (NHWC), which LibTorch's convolutions then keep. The
  // function computed is the same up to rounding. Call after SetPrecision.
  void SetInferenceLayout(bool fold_batch_norms, bool channels_last);
  // Our change (the inference layout): every (convolution, batch norm) pair, the input
  // block's first, then the torso's, then the head's.
  std::vector<ConvBatchNorm> ConvBatchNorms() const;
  // The policy, value and L2 losses; our change: then each position's policy and
  // value loss, detached (thud/PLAN.md, Instrumentation: statistics per side).
  std::vector<torch::Tensor> losses(torch::Tensor inputs, torch::Tensor masks,
                                    torch::Tensor policy_targets,
                                    torch::Tensor value_targets);

 private:
  std::vector<torch::Tensor> forward_(torch::Tensor x, torch::Tensor mask);
  // Our change (SetPrecision): whether forward_ and ValueAndPolicyAt cast between types.
  bool Cast() const {
    return trunk_dtype_ != torch::kFloat32 || head_dtype_ != torch::kFloat32;
  }
  torch::Dtype trunk_dtype_ = torch::kFloat32;
  torch::Dtype head_dtype_ = torch::kFloat32;
  bool channels_last_ = false;  // Our change (SetInferenceLayout).
  torch::nn::ModuleList layers_;
  torch::Device device_;
  int num_torso_blocks_;
  double weight_decay_;
  std::string nn_model_;
};
TORCH_MODULE(Model);

// Our change (the inference layout, 2026-11-11): writes into `target`'s convolutions
// `source`'s convolutions with their batch norms (in evaluation mode: the running
// statistics) folded in — weight * γ / √(var + ε) and (bias − mean) * γ / √(var + ε) + β,
// computed in double from `source`'s values and rounded once to `target`'s type. The two
// must have the same structure; `target` is an inference copy set to skip its batch
// norms (ModelImpl::SetInferenceLayout).
void FoldBatchNorms(const ModelImpl& source, ModelImpl& target);

}  // namespace torch_az
}  // namespace thud_az
}  // namespace open_spiel

#endif  // THUD_AZ_MODEL_H_

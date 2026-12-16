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
// open_spiel/algorithms/alpha_zero_torch/model.cc at upstream commit 540bba6e (2026-06-18)
// by thud/az/import_from_upstream.py, which renames the namespace
// open_spiel::algorithms to open_spiel::thud_az, points the includes at
// the copies and renames the header guard. Later changes: git history
// and thud/PLAN.md, Phase 6.

#include "thud/az/model.h"

#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "open_spiel/abseil-cpp/absl/strings/match.h"
#include "open_spiel/spiel_utils.h"

namespace open_spiel {
namespace thud_az {
namespace torch_az {

namespace {

// Our change (the inference layout, 2026-11-11): a batch norm, or nothing when the
// convolution before it holds it folded in (FoldBatchNorms).
torch::Tensor Norm(bool folded, torch::nn::BatchNorm2d& norm, const torch::Tensor& x) {
  return folded ? x : norm(x);
}

}  // namespace

std::istream& operator>>(std::istream& stream, ModelConfig& config) {
  int channels;
  int height;
  int width;

  stream >> channels >> height >> width >> config.number_of_actions >>
      config.nn_depth >> config.nn_width >> config.learning_rate >>
      config.weight_decay >> config.nn_model;

  config.observation_tensor_shape = {channels, height, width};
  // Our change (2026-11-26): the value head's size, if the file gives it.
  std::string field;
  if (stream >> field) {
    if (field != "value_head") SpielFatalError("Unknown model config field " + field);
    stream >> config.value_filters >> config.value_units;
    if (!stream || config.value_filters < 1 || config.value_units < 0) {
      SpielFatalError("Malformed value_head in the model config");
    }
  }

  return stream;
}

std::ostream& operator<<(std::ostream& stream, const ModelConfig& config) {
  int shape_dim = config.observation_tensor_shape.size();
  int height = shape_dim > 1 ? config.observation_tensor_shape[1] : 1;
  int width = shape_dim > 2 ? config.observation_tensor_shape[2] : 1;

  stream << config.observation_tensor_shape[0] << " " << height << " " << width
         << " " << config.number_of_actions << " " << config.nn_depth << " "
         << config.nn_width << " " << config.learning_rate << " "
         << config.weight_decay << " " << config.nn_model;
  if (config.value_filters != 1 || config.value_units != 0) {  // Our change, 2026-11-26.
    stream << " value_head " << config.value_filters << " " << config.value_units;
  }
  return stream;
}

ResInputBlockImpl::ResInputBlockImpl(const ResInputBlockConfig& config)
    : conv_(torch::nn::Conv2dOptions(
                /*input_channels=*/config.input_channels,
                /*output_channels=*/config.filters,
                /*kernel_size=*/config.kernel_size)
                .stride(1)
                .padding(config.padding)
                .dilation(1)
                .groups(1)
                .bias(true)
                .padding_mode(torch::kZeros)),
      batch_norm_(torch::nn::BatchNorm2dOptions(
                      /*num_features=*/config.filters)
                      .eps(0.001)      // Make it the same as TF.
                      .momentum(0.01)  // Torch momentum = 1 - TF momentum.
                      .affine(true)
                      .track_running_stats(true)) {
  channels_ = config.input_channels;
  height_ = config.input_height;
  width_ = config.input_width;

  register_module("input_conv", conv_);
  register_module("input_batch_norm", batch_norm_);
}

torch::Tensor ResInputBlockImpl::forward(torch::Tensor x) {
  torch::Tensor output = x.view({-1, channels_, height_, width_});
  // Our change (the inference layout): the convolutions after it keep the layout.
  if (channels_last_) output = output.contiguous(torch::MemoryFormat::ChannelsLast);
  output = torch::relu(Norm(folded_, batch_norm_, conv_(output)));

  return output;
}

ResTorsoBlockImpl::ResTorsoBlockImpl(const ResTorsoBlockConfig& config,
                                     int layer)
    : conv1_(torch::nn::Conv2dOptions(
                 /*input_channels=*/config.input_channels,
                 /*output_channels=*/config.filters,
                 /*kernel_size=*/config.kernel_size)
                 .stride(1)
                 .padding(config.padding)
                 .dilation(1)
                 .groups(1)
                 .bias(true)
                 .padding_mode(torch::kZeros)),
      conv2_(torch::nn::Conv2dOptions(
                 /*input_channels=*/config.filters,
                 /*output_channels=*/config.filters,
                 /*kernel_size=*/config.kernel_size)
                 .stride(1)
                 .padding(config.padding)
                 .dilation(1)
                 .groups(1)
                 .bias(true)
                 .padding_mode(torch::kZeros)),
      batch_norm1_(torch::nn::BatchNorm2dOptions(
                       /*num_features=*/config.filters)
                       .eps(0.001)      // Make it the same as TF.
                       .momentum(0.01)  // Torch momentum = 1 - TF momentum.
                       .affine(true)
                       .track_running_stats(true)),
      batch_norm2_(torch::nn::BatchNorm2dOptions(
                       /*num_features=*/config.filters)
                       .eps(0.001)      // Make it the same as TF.
                       .momentum(0.01)  // Torch momentum = 1 - TF momentum.
                       .affine(true)
                       .track_running_stats(true)) {
  register_module("res_" + std::to_string(layer) + "_conv_1", conv1_);
  register_module("res_" + std::to_string(layer) + "_conv_2", conv2_);
  register_module("res_" + std::to_string(layer) + "_batch_norm_1",
                  batch_norm1_);
  register_module("res_" + std::to_string(layer) + "_batch_norm_2",
                  batch_norm2_);
}

torch::Tensor ResTorsoBlockImpl::forward(torch::Tensor x) {
  torch::Tensor residual = x;

  torch::Tensor output = torch::relu(Norm(folded_, batch_norm1_, conv1_(x)));
  output = Norm(folded_, batch_norm2_, conv2_(output));
  output += residual;
  output = torch::relu(output);

  return output;
}

std::vector<torch::Tensor> ResTorsoBlockImpl::ReluOutputs(torch::Tensor x) {
  torch::Tensor first = torch::relu(Norm(folded_, batch_norm1_, conv1_(x)));
  torch::Tensor output = Norm(folded_, batch_norm2_, conv2_(first));
  output += x;
  return {first, torch::relu(output)};
}

ResOutputBlockImpl::ResOutputBlockImpl(const ResOutputBlockConfig& config)
    : value_conv_(torch::nn::Conv2dOptions(
                      /*input_channels=*/config.input_channels,
                      /*output_channels=*/config.value_filters,
                      /*kernel_size=*/config.kernel_size)
                      .stride(1)
                      .padding(config.padding)
                      .dilation(1)
                      .groups(1)
                      .bias(true)
                      .padding_mode(torch::kZeros)),
      value_batch_norm_(
          torch::nn::BatchNorm2dOptions(
              /*num_features=*/config.value_filters)
              .eps(0.001)      // Make it the same as TF.
              .momentum(0.01)  // Torch momentum = 1 - TF momentum.
              .affine(true)
              .track_running_stats(true)),
      value_linear1_(torch::nn::LinearOptions(
                         /*in_features=*/config.value_linear_in_features,
                         /*out_features=*/config.value_linear_out_features)
                         .bias(true)),
      value_linear2_(torch::nn::LinearOptions(
                         /*in_features=*/config.value_linear_out_features,
                         /*out_features=*/1)
                         .bias(true)),
      value_observation_size_(config.value_observation_size),
      policy_conv_(torch::nn::Conv2dOptions(
                       /*input_channels=*/config.input_channels,
                       /*output_channels=*/config.policy_filters,
                       /*kernel_size=*/config.kernel_size)
                       .stride(1)
                       .padding(config.padding)
                       .dilation(1)
                       .groups(1)
                       .bias(true)
                       .padding_mode(torch::kZeros)),
      policy_batch_norm_(
          torch::nn::BatchNorm2dOptions(
              /*num_features=*/config.policy_filters)
              .eps(0.001)      // Make it the same as TF.
              .momentum(0.01)  // Torch momentum = 1 - TF momentum.
              .affine(true)
              .track_running_stats(true)),
      policy_linear_(torch::nn::LinearOptions(
                         /*in_features=*/config.policy_linear_in_features,
                         /*out_features=*/config.policy_linear_out_features)
                         .bias(true)),
      policy_observation_size_(config.policy_observation_size) {
  register_module("value_conv", value_conv_);
  register_module("value_batch_norm", value_batch_norm_);
  register_module("value_linear_1", value_linear1_);
  register_module("value_linear_2", value_linear2_);
  register_module("policy_conv", policy_conv_);
  register_module("policy_batch_norm", policy_batch_norm_);
  register_module("policy_linear", policy_linear_);
}

std::vector<torch::Tensor> ResOutputBlockImpl::forward(torch::Tensor x,
                                                       torch::Tensor mask) {
  torch::Tensor value_output =
      torch::relu(Norm(folded_, value_batch_norm_, value_conv_(x)));
  value_output = value_output.view({-1, value_observation_size_});
  value_output = torch::relu(value_linear1_(value_output));
  value_output = torch::tanh(value_linear2_(value_output));

  torch::Tensor policy_logits =
      torch::relu(Norm(folded_, policy_batch_norm_, policy_conv_(x)));
  policy_logits = policy_logits.view({-1, policy_observation_size_});
  policy_logits = policy_linear_(policy_logits);
  policy_logits = torch::where(mask, policy_logits,
                               -(1 << 16) * torch::ones_like(policy_logits));

  return {value_output, policy_logits};
}

std::vector<torch::Tensor> ResOutputBlockImpl::ValueAndPolicyAt(torch::Tensor x,
                                                                torch::Tensor rows,
                                                                torch::Tensor actions) {
  torch::Tensor value_output =
      torch::relu(Norm(folded_, value_batch_norm_, value_conv_(x)));
  value_output = value_output.view({-1, value_observation_size_});
  value_output = torch::relu(value_linear1_(value_output));
  value_output = torch::tanh(value_linear2_(value_output));

  torch::Tensor policy_logits =
      torch::relu(Norm(folded_, policy_batch_norm_, policy_conv_(x)));
  policy_logits = policy_logits.view({-1, policy_observation_size_});
  policy_logits = policy_linear_(policy_logits);
  return {value_output, policy_logits.index({rows, actions})};
}

ResConvPolicyOutputBlockImpl::ResConvPolicyOutputBlockImpl(
    const ResOutputBlockConfig& config, int policy_planes,
    const std::vector<int64_t>& policy_map)
    : value_conv_(torch::nn::Conv2dOptions(
                      /*input_channels=*/config.input_channels,
                      /*output_channels=*/config.value_filters,
                      /*kernel_size=*/config.kernel_size)
                      .stride(1)
                      .padding(config.padding)
                      .dilation(1)
                      .groups(1)
                      .bias(true)
                      .padding_mode(torch::kZeros)),
      value_batch_norm_(
          torch::nn::BatchNorm2dOptions(
              /*num_features=*/config.value_filters)
              .eps(0.001)      // Make it the same as TF.
              .momentum(0.01)  // Torch momentum = 1 - TF momentum.
              .affine(true)
              .track_running_stats(true)),
      value_linear1_(torch::nn::LinearOptions(
                         /*in_features=*/config.value_linear_in_features,
                         /*out_features=*/config.value_linear_out_features)
                         .bias(true)),
      value_linear2_(torch::nn::LinearOptions(
                         /*in_features=*/config.value_linear_out_features,
                         /*out_features=*/1)
                         .bias(true)),
      value_observation_size_(config.value_observation_size),
      policy_conv1_(torch::nn::Conv2dOptions(
                        /*input_channels=*/config.input_channels,
                        /*output_channels=*/config.input_channels,
                        /*kernel_size=*/3)
                        .stride(1)
                        .padding(1)
                        .dilation(1)
                        .groups(1)
                        .bias(true)
                        .padding_mode(torch::kZeros)),
      policy_batch_norm_(
          torch::nn::BatchNorm2dOptions(
              /*num_features=*/config.input_channels)
              .eps(0.001)      // Make it the same as TF.
              .momentum(0.01)  // Torch momentum = 1 - TF momentum.
              .affine(true)
              .track_running_stats(true)),
      policy_conv2_(torch::nn::Conv2dOptions(
                        /*input_channels=*/config.input_channels,
                        /*output_channels=*/policy_planes,
                        /*kernel_size=*/3)
                        .stride(1)
                        .padding(1)
                        .dilation(1)
                        .groups(1)
                        .bias(true)
                        .padding_mode(torch::kZeros)),
      policy_map_(torch::tensor(policy_map, torch::kInt64)) {
  // Every action needs its own entry in the planes, or two would share a logit.
  // (2026-11-26: the value head's size is its filters times the squares.)
  const int64_t squares = config.value_observation_size / config.value_filters;
  const int64_t entries = static_cast<int64_t>(policy_planes) * squares;
  // Our change (the inference layout): plane p = entry / squares, square s = entry %
  // squares; channels-last puts it at s * planes + p.
  policy_map_nhwc_ = torch::remainder(policy_map_, squares) * policy_planes +
                     torch::div(policy_map_, squares, /*rounding_mode=*/"floor");
  std::vector<int64_t> sorted = policy_map;
  std::sort(sorted.begin(), sorted.end());
  if (static_cast<int>(sorted.size()) != config.policy_linear_out_features ||
      sorted.empty() || sorted.front() < 0 || sorted.back() >= entries ||
      std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
    throw std::runtime_error(
        "The policy map must give every action its own entry in the planes.");
  }
  register_module("value_conv", value_conv_);
  register_module("value_batch_norm", value_batch_norm_);
  register_module("value_linear_1", value_linear1_);
  register_module("value_linear_2", value_linear2_);
  register_module("policy_conv_1", policy_conv1_);
  register_module("policy_batch_norm", policy_batch_norm_);
  register_module("policy_conv_2", policy_conv2_);
}

torch::Tensor ResConvPolicyOutputBlockImpl::PolicyPlanes(torch::Tensor x) {
  return policy_conv2_(
      torch::relu(Norm(folded_, policy_batch_norm_, policy_conv1_(x))));
}

void ResConvPolicyOutputBlockImpl::to(torch::Device device, torch::Dtype dtype,
                                      bool non_blocking) {
  torch::nn::Module::to(device, dtype, non_blocking);
  policy_map_ = policy_map_.to(device);
  policy_map_nhwc_ = policy_map_nhwc_.to(device);
}

void ResConvPolicyOutputBlockImpl::to(torch::Device device, bool non_blocking) {
  torch::nn::Module::to(device, non_blocking);
  policy_map_ = policy_map_.to(device);
  policy_map_nhwc_ = policy_map_nhwc_.to(device);
}

std::pair<torch::Tensor, torch::Tensor> ResConvPolicyOutputBlockImpl::PlanesAndMap(
    torch::Tensor x) {
  torch::Tensor planes = PolicyPlanes(x);
  if (!channels_last_) return {planes.flatten(/*start_dim=*/1), policy_map_};
  // Channels-last planes, (N, C, H, W) with C's stride 1: as (N, H, W, C) they are
  // contiguous, so this is a view, not a copy. (Were they not, reshape would copy, and
  // the entries would still be right.)
  return {planes.permute({0, 2, 3, 1}).reshape({planes.size(0), -1}), policy_map_nhwc_};
}

std::vector<torch::Tensor> ResConvPolicyOutputBlockImpl::forward(
    torch::Tensor x, torch::Tensor mask) {
  torch::Tensor value_output =
      torch::relu(Norm(folded_, value_batch_norm_, value_conv_(x)));
  // Our change: reshape, a view as before, also for channels-last (one channel).
  value_output = value_output.reshape({-1, value_observation_size_});
  value_output = torch::relu(value_linear1_(value_output));
  value_output = torch::tanh(value_linear2_(value_output));

  auto [planes, map] = PlanesAndMap(x);  // Our change (the inference layout).
  torch::Tensor policy_logits = planes.index_select(1, map.to(x.device()));
  policy_logits = torch::where(mask, policy_logits,
                               -(1 << 16) * torch::ones_like(policy_logits));

  return {value_output, policy_logits};
}

std::vector<torch::Tensor> ResConvPolicyOutputBlockImpl::ValueAndPolicyAt(
    torch::Tensor x, torch::Tensor rows, torch::Tensor actions) {
  torch::Tensor value_output =
      torch::relu(Norm(folded_, value_batch_norm_, value_conv_(x)));
  value_output = value_output.reshape({-1, value_observation_size_});
  value_output = torch::relu(value_linear1_(value_output));
  value_output = torch::tanh(value_linear2_(value_output));

  // Each legal move's entry read from the planes directly — its plane and square,
  // policy_map_[action] — with no logits for the other actions.
  auto [planes, map] = PlanesAndMap(x);
  torch::Tensor entries = map.to(x.device()).index_select(0, actions);
  return {value_output, planes.index({rows, entries})};
}

MLPBlockImpl::MLPBlockImpl(const int in_features, const int out_features)
    : linear_(torch::nn::LinearOptions(
                         /*in_features=*/in_features,
                         /*out_features=*/out_features)
                         .bias(true)) {
  register_module("linear", linear_);
}

torch::Tensor MLPBlockImpl::forward(torch::Tensor x) {
  return torch::relu(linear_(x));
}

MLPOutputBlockImpl::MLPOutputBlockImpl(const int nn_width,
                                       const int policy_linear_out_features)
    : value_linear1_(torch::nn::LinearOptions(
                         /*in_features=*/nn_width,
                         /*out_features=*/nn_width)
                         .bias(true)),
      value_linear2_(torch::nn::LinearOptions(
                         /*in_features=*/nn_width,
                         /*out_features=*/1)
                         .bias(true)),
      policy_linear1_(torch::nn::LinearOptions(
                          /*input_channels=*/nn_width,
                          /*output_channels=*/nn_width)
                          .bias(true)),
      policy_linear2_(torch::nn::LinearOptions(
                          /*in_features=*/nn_width,
                          /*out_features=*/policy_linear_out_features)
                          .bias(true)) {
  register_module("value_linear_1", value_linear1_);
  register_module("value_linear_2", value_linear2_);
  register_module("policy_linear_1", policy_linear1_);
  register_module("policy_linear_2", policy_linear2_);
}

std::vector<torch::Tensor> MLPOutputBlockImpl::forward(torch::Tensor x,
                                                       torch::Tensor mask) {
  torch::Tensor value_output = torch::relu(value_linear1_(x));
  value_output = torch::tanh(value_linear2_(value_output));

  torch::Tensor policy_logits = torch::relu(policy_linear1_(x));
  policy_logits = policy_linear2_(policy_logits);
  policy_logits = torch::where(mask, policy_logits,
                               -(1 << 16) * torch::ones_like(policy_logits));

  return {value_output, policy_logits};
}

std::vector<torch::Tensor> MLPOutputBlockImpl::ValueAndPolicyAt(torch::Tensor x,
                                                                torch::Tensor rows,
                                                                torch::Tensor actions) {
  torch::Tensor value_output = torch::relu(value_linear1_(x));
  value_output = torch::tanh(value_linear2_(value_output));

  torch::Tensor policy_logits = torch::relu(policy_linear1_(x));
  policy_logits = policy_linear2_(policy_logits);
  return {value_output, policy_logits.index({rows, actions})};
}

ModelImpl::ModelImpl(const ModelConfig& config, const std::string& device)
    : device_(device),
      num_torso_blocks_(config.nn_depth),
      weight_decay_(config.weight_decay) {
  // Save config.nn_model to class
  nn_model_ = config.nn_model;

  int input_size = 1;
  for (const auto& num : config.observation_tensor_shape) {
    if (num > 0) {
      input_size *= num;
    }
  }
  // Decide if resnet or MLP. Our change: "resnet_conv_policy" is the residual
  // model with a convolutional policy head (ResConvPolicyOutputBlock).
  if (config.nn_model == "resnet" || config.nn_model == "resnet_conv_policy") {
    int obs_dims = config.observation_tensor_shape.size();
    int channels = config.observation_tensor_shape[0];
    int height = obs_dims > 1 ? config.observation_tensor_shape[1] : 1;
    int width = obs_dims > 2 ? config.observation_tensor_shape[2] : 1;

    ResInputBlockConfig input_config = {/*input_channels=*/channels,
                                        /*input_height=*/height,
                                        /*input_width=*/width,
                                        /*filters=*/config.nn_width,
                                        /*kernel_size=*/3,
                                        /*padding=*/1};

    ResTorsoBlockConfig residual_config = {/*input_channels=*/config.nn_width,
                                           /*filters=*/config.nn_width,
                                           /*kernel_size=*/3,
                                           /*padding=*/1};

    ResOutputBlockConfig output_config = {
        /*input_channels=*/config.nn_width,
        /*value_filters=*/config.value_filters,  // Our change (2026-11-26): 1 by default.
        /*policy_filters=*/2,
        /*kernel_size=*/1,
        /*padding=*/0,
        /*value_linear_in_features=*/config.value_filters * width * height,
        /*value_linear_out_features=*/config.value_units > 0 ? config.value_units
                                                             : config.nn_width,
        /*policy_linear_in_features=*/2 * width * height,
        /*policy_linear_out_features=*/config.number_of_actions,
        /*value_observation_size=*/config.value_filters * width * height,
        /*policy_observation_size=*/2 * width * height};

    layers_->push_back(ResInputBlock(input_config));
    for (int i = 0; i < num_torso_blocks_; i++) {
      layers_->push_back(ResTorsoBlock(residual_config, i));
    }
    if (config.nn_model == "resnet") {
      layers_->push_back(ResOutputBlock(output_config));
    } else {
      layers_->push_back(ResConvPolicyOutputBlock(
          output_config, config.policy_planes, config.policy_map));
    }

    register_module("layers", layers_);

  } else if (config.nn_model == "mlp") {
    layers_->push_back(MLPBlock(input_size, config.nn_width));
    for (int i = 0; i < num_torso_blocks_; i++) {
      layers_->push_back(MLPBlock(config.nn_width, config.nn_width));
    }
    layers_->push_back(
        MLPOutputBlock(config.nn_width, config.number_of_actions));

    register_module("layers", layers_);
  } else {
    throw std::runtime_error("Unknown nn_model: " + config.nn_model);
  }
}

torch::Tensor ResOutputBlockImpl::PolicyPlanes(torch::Tensor x) {
  return torch::relu(Norm(folded_, policy_batch_norm_, policy_conv_(x)));
}

std::vector<torch::Tensor> ResOutputBlockImpl::ReluOutputs(torch::Tensor x) {
  torch::Tensor value_conv =
      torch::relu(Norm(folded_, value_batch_norm_, value_conv_(x)));
  torch::Tensor value_linear =
      torch::relu(value_linear1_(value_conv.reshape({-1, value_observation_size_})));
  return {value_conv, value_linear, PolicyPlanes(x),
          torch::tanh(value_linear2_(value_linear))};
}

std::vector<torch::Tensor> ResConvPolicyOutputBlockImpl::ReluOutputs(torch::Tensor x) {
  torch::Tensor value_conv =
      torch::relu(Norm(folded_, value_batch_norm_, value_conv_(x)));
  torch::Tensor value_linear =
      torch::relu(value_linear1_(value_conv.reshape({-1, value_observation_size_})));
  return {value_conv, value_linear,
          torch::relu(Norm(folded_, policy_batch_norm_, policy_conv1_(x))),
          torch::tanh(value_linear2_(value_linear))};
}

std::vector<std::pair<std::string, torch::Tensor>> ModelImpl::ReluOutputs(torch::Tensor x) {
  if (this->nn_model_ != "resnet" && this->nn_model_ != "resnet_conv_policy") {
    throw std::runtime_error("ReluOutputs: only for nn_model resnet and "
                             "resnet_conv_policy, not " + this->nn_model_);
  }
  std::vector<std::pair<std::string, torch::Tensor>> out;
  x = layers_[0]->as<ResInputBlock>()->forward(x);
  out.push_back({"input", x});
  for (int i = 1; i <= num_torso_blocks_; i++) {
    std::vector<torch::Tensor> block = layers_[i]->as<ResTorsoBlock>()->ReluOutputs(x);
    out.push_back({"torso_" + std::to_string(i) + "_a", block[0]});
    out.push_back({"torso_" + std::to_string(i) + "_b", block[1]});
    x = block[1];
  }
  std::vector<torch::Tensor> head =
      this->nn_model_ == "resnet"
          ? layers_[num_torso_blocks_ + 1]->as<ResOutputBlock>()->ReluOutputs(x)
          : layers_[num_torso_blocks_ + 1]->as<ResConvPolicyOutputBlock>()->ReluOutputs(x);
  out.push_back({"value_conv", head[0]});
  out.push_back({"value_linear", head[1]});
  out.push_back({"policy_conv", head[2]});
  out.push_back({"value", head[3]});
  return out;
}

std::vector<torch::Tensor> ModelImpl::Activations(torch::Tensor x,
                                                  torch::Tensor mask) {
  if (this->nn_model_ != "resnet" && this->nn_model_ != "resnet_conv_policy") {
    throw std::runtime_error("Activations: only for nn_model resnet and resnet_conv_policy, not " +
                             this->nn_model_);
  }
  x = layers_[0]->as<ResInputBlock>()->forward(x);
  for (int i = 1; i <= num_torso_blocks_; i++) {
    x = layers_[i]->as<ResTorsoBlock>()->forward(x);
  }
  // Our change (2026-11-26; the planes' probe on R8): the convolutional head's hidden layer,
  // its rectified first convolution (nn_width channels), in the place of the linear head's two
  // rectified planes.
  if (this->nn_model_ == "resnet_conv_policy") {
    ResConvPolicyOutputBlockImpl* conv_head =
        layers_[num_torso_blocks_ + 1]->as<ResConvPolicyOutputBlock>();
    std::vector<torch::Tensor> output = conv_head->forward(x, mask);
    return {x, conv_head->ReluOutputs(x)[2], output[0], torch::softmax(output[1], 1)};
  }
  ResOutputBlockImpl* head =
      layers_[num_torso_blocks_ + 1]->as<ResOutputBlock>();
  std::vector<torch::Tensor> output = head->forward(x, mask);
  return {x, head->PolicyPlanes(x), output[0], torch::softmax(output[1], 1)};
}

std::vector<torch::Tensor> ModelImpl::forward(torch::Tensor x,
                                              torch::Tensor mask) {
  std::vector<torch::Tensor> output = this->forward_(x, mask);
  return {output[0], torch::softmax(output[1], 1)};
}

std::vector<torch::Tensor> ModelImpl::losses(torch::Tensor inputs,
                                             torch::Tensor masks,
                                             torch::Tensor policy_targets,
                                             torch::Tensor value_targets) {
  std::vector<torch::Tensor> output = this->forward_(inputs, masks);

  torch::Tensor value_predictions = output[0];
  torch::Tensor policy_predictions = output[1];

  // Policy loss (cross-entropy).
  torch::Tensor policy_loss = torch::sum(
      -policy_targets * torch::log_softmax(policy_predictions, 1), -1);
  // Our change: each position's losses, for statistics per side to move
  // (thud/PLAN.md, Instrumentation). Detached: the learning step is unchanged.
  torch::Tensor policy_loss_each = policy_loss.detach();
  torch::Tensor value_loss_each =
      torch::square(value_predictions - value_targets).detach().flatten();
  policy_loss = torch::mean(policy_loss);

  // Value loss (mean-squared error).
  torch::nn::MSELoss mse_loss;
  torch::Tensor value_loss = mse_loss(value_predictions, value_targets);

  // L2 regularization loss (weights only).
  torch::Tensor l2_regularization_loss = torch::full(
      {1, 1}, 0, torch::TensorOptions().dtype(torch::kFloat32).device(device_));
  for (auto& named_parameter : this->named_parameters()) {
    // named_parameter is essentially a key-value pair:
    //   {key, value} == {std::string name, torch::Tensor parameter}
    std::string parameter_name = named_parameter.key();

    // Do not include bias' in the loss.
    if (absl::StrContains(parameter_name, "bias")) {
      continue;
    }

    // Copy TensorFlow's l2_loss function.
    // https://www.tensorflow.org/api_docs/python/tf/nn/l2_loss
    l2_regularization_loss +=
        weight_decay_ * torch::sum(torch::square(named_parameter.value())) / 2;
  }

  return {policy_loss, value_loss, l2_regularization_loss, policy_loss_each,
          value_loss_each};
}

void ModelImpl::SetPrecision(torch::Dtype trunk, torch::Dtype head) {
  if (this->nn_model_ != "resnet" && this->nn_model_ != "resnet_conv_policy") {
    throw std::runtime_error("SetPrecision: only for nn_model resnet and "
                             "resnet_conv_policy, not " + this->nn_model_);
  }
  for (int i = 0; i <= num_torso_blocks_; i++) layers_[i]->to(trunk);
  layers_[num_torso_blocks_ + 1]->to(head);
  trunk_dtype_ = trunk;
  head_dtype_ = head;
}

void ModelImpl::SetInferenceLayout(bool fold_batch_norms, bool channels_last) {
  if (this->nn_model_ != "resnet" && this->nn_model_ != "resnet_conv_policy") {
    throw std::runtime_error("SetInferenceLayout: only for nn_model resnet and "
                             "resnet_conv_policy, not " + this->nn_model_);
  }
  layers_[0]->as<ResInputBlock>()->SetLayout(fold_batch_norms, channels_last);
  for (int i = 1; i <= num_torso_blocks_; i++) {
    layers_[i]->as<ResTorsoBlock>()->SetFolded(fold_batch_norms);
  }
  if (this->nn_model_ == "resnet") {
    layers_[num_torso_blocks_ + 1]->as<ResOutputBlock>()->SetFolded(fold_batch_norms);
  } else {
    layers_[num_torso_blocks_ + 1]->as<ResConvPolicyOutputBlock>()->SetLayout(
        fold_batch_norms, channels_last);
  }
  channels_last_ = channels_last;
  torch::NoGradGuard no_grad;
  for (torch::Tensor& p : parameters()) {  // The convolutions' weights.
    if (p.dim() == 4) {
      p.set_data(p.data().contiguous(channels_last ? torch::MemoryFormat::ChannelsLast
                                                   : torch::MemoryFormat::Contiguous));
    }
  }
}

// ModuleList's ptr(), not its operator[], which is not const.
std::vector<ConvBatchNorm> ModelImpl::ConvBatchNorms() const {
  if (this->nn_model_ != "resnet" && this->nn_model_ != "resnet_conv_policy") {
    throw std::runtime_error("ConvBatchNorms: only for nn_model resnet and "
                             "resnet_conv_policy, not " + this->nn_model_);
  }
  std::vector<ConvBatchNorm> out = layers_->ptr(0)->as<ResInputBlock>()->ConvBatchNorms();
  for (int i = 1; i <= num_torso_blocks_; i++) {
    const std::vector<ConvBatchNorm> block =
        layers_->ptr(i)->as<ResTorsoBlock>()->ConvBatchNorms();
    out.insert(out.end(), block.begin(), block.end());
  }
  const std::vector<ConvBatchNorm> head =
      this->nn_model_ == "resnet"
          ? layers_->ptr(num_torso_blocks_ + 1)->as<ResOutputBlock>()->ConvBatchNorms()
          : layers_->ptr(num_torso_blocks_ + 1)
                ->as<ResConvPolicyOutputBlock>()
                ->ConvBatchNorms();
  out.insert(out.end(), head.begin(), head.end());
  return out;
}

void FoldBatchNorms(const ModelImpl& source, ModelImpl& target) {
  const std::vector<ConvBatchNorm> from = source.ConvBatchNorms();
  const std::vector<ConvBatchNorm> to = target.ConvBatchNorms();
  if (from.size() != to.size()) {
    throw std::runtime_error("FoldBatchNorms: the networks differ in structure");
  }
  torch::NoGradGuard no_grad;
  for (size_t i = 0; i < from.size(); ++i) {
    const torch::nn::Conv2d& conv = from[i].first;
    const torch::nn::BatchNorm2d& norm = from[i].second;
    auto as_double = [](const torch::Tensor& t) { return t.to(torch::kFloat64); };
    const torch::Tensor scale =
        as_double(norm->weight) /
        torch::sqrt(as_double(norm->running_var) + norm->options.eps());
    const torch::Tensor weight = as_double(conv->weight) * scale.view({-1, 1, 1, 1});
    const torch::Tensor bias =
        (as_double(conv->bias) - as_double(norm->running_mean)) * scale +
        as_double(norm->bias);
    to[i].first->weight.copy_(weight);  // Rounded to the copy's type, in its layout.
    to[i].first->bias.copy_(bias);
  }
}

std::vector<torch::Tensor> ModelImpl::ValueAndPolicyAt(torch::Tensor x, torch::Tensor rows,
                                                       torch::Tensor actions) {
  if (this->nn_model_ == "resnet" || this->nn_model_ == "resnet_conv_policy") {
    if (Cast()) x = x.to(trunk_dtype_);  // Our change (SetPrecision).
    x = layers_[0]->as<ResInputBlock>()->forward(x);
    for (int i = 1; i <= num_torso_blocks_; i++) {
      x = layers_[i]->as<ResTorsoBlock>()->forward(x);
    }
    if (Cast()) x = x.to(head_dtype_);
    // Our change (SetInferenceLayout): the linear head reads NCHW.
    if (channels_last_ && this->nn_model_ == "resnet") x = x.contiguous();
    std::vector<torch::Tensor> out =
        this->nn_model_ == "resnet"
            ? layers_[num_torso_blocks_ + 1]->as<ResOutputBlock>()->ValueAndPolicyAt(
                  x, rows, actions)
            : layers_[num_torso_blocks_ + 1]
                  ->as<ResConvPolicyOutputBlock>()
                  ->ValueAndPolicyAt(x, rows, actions);
    if (Cast()) {
      for (torch::Tensor& t : out) t = t.to(torch::kFloat32);
    }
    return out;
  } else if (this->nn_model_ == "mlp") {
    for (int i = 0; i < num_torso_blocks_ + 1; i++) {
      x = layers_[i]->as<MLPBlock>()->forward(x);
    }
    return layers_[num_torso_blocks_ + 1]->as<MLPOutputBlockImpl>()->ValueAndPolicyAt(
        x, rows, actions);
  }
  throw std::runtime_error("Unknown nn_model: " + this->nn_model_);
}

std::vector<torch::Tensor> ModelImpl::forward_(torch::Tensor x,
                                               torch::Tensor mask) {
  std::vector<torch::Tensor> output;
  if (this->nn_model_ == "resnet" ||
      this->nn_model_ == "resnet_conv_policy") {
    if (Cast()) x = x.to(trunk_dtype_);  // Our change (SetPrecision).
    for (int i = 0; i < num_torso_blocks_ + 2; i++) {
      if (i == 0) {
        x = layers_[i]->as<ResInputBlock>()->forward(x);
      } else if (i >= num_torso_blocks_ + 1) {
        if (Cast()) x = x.to(head_dtype_);
        // Our change (SetInferenceLayout): the linear head reads NCHW.
        if (channels_last_ && this->nn_model_ == "resnet") x = x.contiguous();
        output = this->nn_model_ == "resnet"
            ? layers_[i]->as<ResOutputBlock>()->forward(x, mask)
            : layers_[i]->as<ResConvPolicyOutputBlock>()->forward(x, mask);
      } else {
        x = layers_[i]->as<ResTorsoBlock>()->forward(x);
      }
    }
    if (Cast()) {
      for (torch::Tensor& t : output) t = t.to(torch::kFloat32);
    }
  } else if (this->nn_model_ == "mlp") {
    for (int i = 0; i < num_torso_blocks_ + 1; i++) {
      x = layers_[i]->as<MLPBlock>()->forward(x);
    }
    output = layers_[num_torso_blocks_ + 1]->as<MLPOutputBlockImpl>()
        ->forward(x, mask);
  } else {
    throw std::runtime_error("Unknown nn_model: " + this->nn_model_);
  }
  return output;
}

}  // namespace torch_az
}  // namespace thud_az
}  // namespace open_spiel

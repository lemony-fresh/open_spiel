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
// open_spiel/algorithms/alpha_zero_torch/vpevaluator.cc at upstream commit 540bba6e (2026-06-18)
// by thud/az/import_from_upstream.py, which renames the namespace
// open_spiel::algorithms to open_spiel::thud_az, points the includes at
// the copies and renames the header guard. Later changes: git history
// and thud/PLAN.md, Phase 6.

#include "thud/az/vpevaluator.h"

#include <cstdint>
#include <memory>

#include "open_spiel/abseil-cpp/absl/hash/hash.h"
#include "open_spiel/abseil-cpp/absl/time/time.h"
#include "open_spiel/utils/stats.h"

namespace open_spiel {
namespace thud_az {
namespace torch_az {

VPNetEvaluator::VPNetEvaluator(DeviceManager* device_manager, int batch_size,
                               int threads, int cache_size, int cache_shards,
                               int thread_count)
    : device_manager_(*device_manager),
      batch_size_(batch_size),
      queue_(batch_size * threads * 4),
      batch_size_hist_(batch_size + 1),
      thread_count_(thread_count) {
  cache_shards = std::max(1, cache_shards);
  // A cache_size of 0 turns the cache off (LRUCache keeps at least 4 entries).
  if (cache_size > 0) {
    cache_.reserve(cache_shards);
    for (int i = 0; i < cache_shards; ++i) {
      cache_.push_back(
          std::make_unique<LRUCache<uint64_t, VPNetModel::InferenceOutputs>>(
              cache_size / cache_shards));
    }
  }
  if (batch_size_ <= 1) {
    threads = 0;
  }
  inference_threads_.reserve(threads);
  for (int i = 0; i < threads; ++i) {
    inference_threads_.emplace_back([this]() { this->Runner(); });
  }
}

VPNetEvaluator::~VPNetEvaluator() {
  stop_.Stop();
  queue_.BlockNewValues();
  queue_.Clear();
  for (auto& t : inference_threads_) {
    t.join();
  }
}

void VPNetEvaluator::ClearCache() {
  for (auto& c : cache_) {
    c->Clear();
  }
}

VPNetEvaluator::RequestCounts VPNetEvaluator::GetRequestCounts() const {
  RequestCounts counts;
  counts.value_hits = value_hits_;
  counts.value_misses = value_misses_;
  counts.prior_hits = prior_hits_;
  counts.prior_misses = prior_misses_;
  return counts;
}

void VPNetEvaluator::ResetRequestCounts() {
  value_hits_ = 0;
  value_misses_ = 0;
  prior_hits_ = 0;
  prior_misses_ = 0;
}

LRUCacheInfo VPNetEvaluator::CacheInfo() {
  LRUCacheInfo info;
  for (auto& c : cache_) {
    info += c->Info();
  }
  return info;
}

std::vector<double> VPNetEvaluator::Evaluate(const State& state) {
  // TODO(author5): currently assumes zero-sum.
  double p0value = Inference(state, /*for_prior=*/false).value;
  return {p0value, -p0value};
}

open_spiel::ActionsAndProbs VPNetEvaluator::Prior(const State& state) {
  if (state.IsChanceNode()) {
    return state.ChanceOutcomes();
  } else {
    return Inference(state, /*for_prior=*/true).policy;
  }
}

VPNetModel::InferenceOutputs VPNetEvaluator::Inference(const State& state,
                                                       bool for_prior) {
  // Our change (2026-11-26): the observation in the evaluator's counter reading.
  VPNetModel::InferenceInputs inputs = {state.LegalActions(),
                                        NetworkObservation(state, counter_reading_)};

  uint64_t key;
  int cache_shard;
  if (!cache_.empty()) {
    key = absl::Hash<VPNetModel::InferenceInputs>{}(inputs);
    cache_shard = key % cache_.size();
    absl::optional<const VPNetModel::InferenceOutputs> opt_outputs =
        cache_[cache_shard]->Get(key);
    if (opt_outputs) {
      ++(for_prior ? prior_hits_ : value_hits_);
      return *opt_outputs;
    }
  }
  ++(for_prior ? prior_misses_ : value_misses_);
  VPNetModel::InferenceOutputs outputs;
  if (batch_size_ <= 1) {
    outputs = device_manager_.Get(1)->Inference(std::vector{inputs})[0];
  } else {
    std::promise<VPNetModel::InferenceOutputs> prom;
    std::future<VPNetModel::InferenceOutputs> fut = prom.get_future();
    queue_.Push(QueueItem{inputs, &prom});
    outputs = fut.get();
  }
  if (!cache_.empty()) {
    cache_[cache_shard]->Set(key, outputs);
  }
  return outputs;
}

std::vector<int> VPNetEvaluator::InferenceThreadCounts() {
  absl::MutexLock lock(thread_counts_m_);
  return thread_counts_;
}

void VPNetEvaluator::Runner() {
  if (thread_count_ > 0) VPNetModel::SetThreadCount(thread_count_);  // Our change.
  // Our change: the count recorded after the first batch, so that with thread_count_ 0
  // recording it does not initialise it any earlier than upstream's code would.
  bool counted = false;
  std::vector<VPNetModel::InferenceInputs> inputs;
  std::vector<std::promise<VPNetModel::InferenceOutputs>*> promises;
  inputs.reserve(batch_size_);
  promises.reserve(batch_size_);
  while (!stop_.StopRequested()) {
    {
      // Only one thread at a time should be listening to the queue to maximize
      // batch size and minimize latency.
      absl::MutexLock lock(inference_queue_m_);
      absl::Time deadline = absl::InfiniteFuture();
      for (int i = 0; i < batch_size_; ++i) {
        absl::optional<QueueItem> item = queue_.Pop(deadline);
        if (!item) {  // Hit the deadline.
          break;
        }
        if (inputs.empty()) {
          deadline = absl::Now() + absl::Milliseconds(1);
        }
        inputs.push_back(item->inputs);
        promises.push_back(item->prom);
      }
    }

    if (inputs.empty()) {  // Almost certainly StopRequested.
      continue;
    }

    {
      absl::MutexLock lock(stats_m_);
      batch_size_stats_.Add(inputs.size());
      batch_size_hist_.Add(inputs.size());
    }

    std::vector<VPNetModel::InferenceOutputs> outputs =
        device_manager_.Get(inputs.size())->Inference(inputs);
    for (int i = 0; i < promises.size(); ++i) {
      promises[i]->set_value(outputs[i]);
    }
    if (!counted) {
      absl::MutexLock lock(thread_counts_m_);
      thread_counts_.push_back(VPNetModel::ThreadCount());
      counted = true;
    }
    inputs.clear();
    promises.clear();
  }
}

void VPNetEvaluator::ResetBatchSizeStats() {
  absl::MutexLock lock(stats_m_);
  batch_size_stats_.Reset();
  batch_size_hist_.Reset();
}

open_spiel::BasicStats VPNetEvaluator::BatchSizeStats() {
  absl::MutexLock lock(stats_m_);
  return batch_size_stats_;
}

open_spiel::HistogramNumbered VPNetEvaluator::BatchSizeHistogram() {
  absl::MutexLock lock(stats_m_);
  return batch_size_hist_;
}

}  // namespace torch_az
}  // namespace thud_az
}  // namespace open_spiel

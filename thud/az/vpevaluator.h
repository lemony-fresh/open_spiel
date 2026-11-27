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
// open_spiel/algorithms/alpha_zero_torch/vpevaluator.h at upstream commit 540bba6e (2026-06-18)
// by thud/az/import_from_upstream.py, which renames the namespace
// open_spiel::algorithms to open_spiel::thud_az, points the includes at
// the copies and renames the header guard. Later changes: git history
// and thud/PLAN.md, Phase 6.

#ifndef THUD_AZ_VPEVALUATOR_H_
#define THUD_AZ_VPEVALUATOR_H_

#include <atomic>
#include <future>  // NOLINT
#include <vector>

#include "open_spiel/abseil-cpp/absl/hash/hash.h"
#include "thud/az/device_manager.h"
#include "thud/az/vpnet.h"
#include "thud/az/mcts.h"
#include "thud/az/network_observation.h"
#include "open_spiel/spiel.h"
#include "open_spiel/utils/lru_cache.h"
#include "open_spiel/utils/stats.h"
#include "open_spiel/utils/thread.h"
#include "open_spiel/utils/threaded_queue.h"

namespace open_spiel {
namespace thud_az {
namespace torch_az {

class VPNetEvaluator : public Evaluator {
 public:
  // Our change (the learner's speed, 2026-10-19): thread_count > 0 sets each inference
  // thread's LibTorch thread count at its start (VPNetModel::SetThreadCount), so that a
  // count set elsewhere, such as the learner's, cannot reach it; 0 leaves it as upstream
  // does, to LibTorch's shared value (VPNetModel::ThreadCount).
  explicit VPNetEvaluator(DeviceManager* device_manager, int batch_size,
                          int threads, int cache_size, int cache_shards = 1,
                          int thread_count = 0);
  ~VPNetEvaluator() override;

  // Return a value of this state for each player.
  std::vector<double> Evaluate(const State& state) override;

  // Return a policy: the probability of the current player playing each action.
  ActionsAndProbs Prior(const State& state) override;

  void ClearCache();
  LRUCacheInfo CacheInfo();

  // Requests by kind, to measure what the cache saves (thud/PLAN.md Phase 6): a
  // position's value when the search first reaches it (Evaluate), and its move
  // probabilities when the search expands it on a later visit (Prior). The network
  // computes both at once, so the second hits the cache while the first is still in it.
  // Counted with or without a cache (a cache_size of 0 turns it off).
  struct RequestCounts {
    int64_t value_hits = 0, value_misses = 0, prior_hits = 0, prior_misses = 0;
  };
  RequestCounts GetRequestCounts() const;
  void ResetRequestCounts();

  void ResetBatchSizeStats();
  open_spiel::BasicStats BatchSizeStats();
  open_spiel::HistogramNumbered BatchSizeHistogram();

  // Our change: each inference thread's LibTorch thread count, as it reports it after its
  // first batch, in the order of those first batches (threads yet to infer are missing).
  std::vector<int> InferenceThreadCounts();

  // Our change (2026-11-26; thud/PLAN.md #plan-new-planes, the counter): how the network
  // reads the quiet-turn counter (thud/az/network_observation.h). kGameLimit, the default,
  // is the game's own observation, as upstream's; the trainer and az_match set kTurnsLeft.
  // Set before the first evaluation (it is not synchronised).
  void SetCounterReading(CounterReading reading) { counter_reading_ = reading; }
  CounterReading counter_reading() const { return counter_reading_; }

 private:
  VPNetModel::InferenceOutputs Inference(const State& state, bool for_prior);

  void Runner();

  DeviceManager& device_manager_;
  CounterReading counter_reading_ = CounterReading::kGameLimit;  // Our change, 2026-11-26.
  std::vector<std::unique_ptr<LRUCache<uint64_t, VPNetModel::InferenceOutputs>>>
      cache_;
  const int batch_size_;
  std::atomic<int64_t> value_hits_{0}, value_misses_{0}, prior_hits_{0},
      prior_misses_{0};

  struct QueueItem {
    VPNetModel::InferenceInputs inputs;
    std::promise<VPNetModel::InferenceOutputs>* prom;
  };

  ThreadedQueue<QueueItem> queue_;
  StopToken stop_;
  std::vector<Thread> inference_threads_;
  absl::Mutex inference_queue_m_;  // Only one thread at a time should pop.

  absl::Mutex stats_m_;
  open_spiel::BasicStats batch_size_stats_;
  open_spiel::HistogramNumbered batch_size_hist_;

  const int thread_count_;  // Our change: see the constructor.
  absl::Mutex thread_counts_m_;
  std::vector<int> thread_counts_;
};

}  // namespace torch_az
}  // namespace thud_az
}  // namespace open_spiel

#endif  // THUD_AZ_VPEVALUATOR_H_

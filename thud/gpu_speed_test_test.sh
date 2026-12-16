#!/bin/bash
# Copyright 2026 The Thud-on-OpenSpiel authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# The test of thud/gpu_speed_test.sh, on this CPU (thud/PLAN.md, the machine switch, H3): a
# dry run, so that the paid hours on a GPU machine do not debug the script. On a tiny run
# (make_test_network with the 62 input planes, width 8, depth 1; 2 trainer steps, the
# layout folded_channels_last and bfloat16 as R8's):
#   1. SMALL=1 DEVICE=/cpu:0: exits 0, every part passed (OUT/PART.done), the sweep has a
#      point at each precision, the layout part a summary per layout, the trainer benchmark
#      a period per setting, each match count simulations/s, the report every section;
#      with PRECISION_GAMES (a 2-pair match of the tiny run), the precision part too: its
#      searches' lines and the report's;
#      part native with NATIVE_BIN=BIN (the same programs as the generic build's, so no
#      build): a ratio at each thread count, in native.txt and the report;
#      part branches: two trainer benchmarks at once, each with half the bench's fastest
#      setting's actors (its batch at most that) on BENCH_DEVICES, their sum against one and
#      their overlap in branches.txt and the report;
#   2. run again: every part skipped (resumes), exit 0, the report unchanged;
#   3. PARTS=machine with DEVICE=cuda:0 on this machine without a GPU — the control that the
#      machine part's GPU test can fail: exits non-zero, "torch sees no GPU";
#   4. PARTS=native with NATIVE_BIN an empty folder — the control that part native can fail;
#   5. part branches: with one copy's result removed, a rerun measures both copies again,
#      together (a copy alone would not share the machine); without a bench, it fails.
# thud/build_native.sh itself, which part native runs without NATIVE_BIN, is not built here
# (a whole library: ~15 minutes beside a run); it was tested by hand (thud/PLAN.md, Tests).
#
#   thud/gpu_speed_test_test.sh [BIN]   (BIN: default build-tests/bin; KEEP=1 keeps its folder)
set -u
repo=$(cd "$(dirname "$0")/.." && pwd)
bin=${1:-$repo/build-tests/bin}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/gpu_speed_test_test.XXXXXX")
[ -n "${KEEP:-}" ] || trap 'rm -rf "$tmp"' EXIT  # KEEP=1 keeps the folder.
fails=0
check() {
  local what=$1
  shift
  if "$@"; then echo "PASS $what"; else echo "FAIL $what"; fails=$((fails + 1)); fi
}

run=$tmp/run
"$bin/make_test_network" dir="$run" nn_model=resnet_conv_policy input_planes=2 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network"; exit 1; }
OMP_NUM_THREADS=1 "$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" \
  --path="$run" --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
  --devices=/cpu:0,/cpu:0 --actors=3 --evaluators=0 --inference_batch_size=2 \
  --inference_threads=1 --max_simulations=8 --replay_buffer_size=2048 \
  --replay_buffer_reuse=4 --train_batch_size=64 --learner_batches=2 --checkpoint_freq=1 \
  --max_steps=2 --inference_precision=bfloat16 --inference_layout=folded_channels_last \
  > "$tmp/trainer.log" 2>&1 || { tail -5 "$tmp/trainer.log"; echo "FAIL the tiny run"; exit 1; }

OMP_NUM_THREADS=1 "$bin/az_match" a="$run:-1" b="$run:-1" pairs=2 sims=8 threads=2 \
  games="$tmp/games.jsonl" > "$tmp/games_match.jsonl" 2> "$tmp/games.err" || { tail -3 "$tmp/games.err"; echo "FAIL the games"; exit 1; }

# 1. The dry run.
out=$tmp/out
NATIVE_BIN=$bin PRECISION_GAMES=$tmp/games.jsonl SMALL=1 DEVICE=/cpu:0 BIN="$bin" \
  "$repo/thud/gpu_speed_test.sh" "$run" "$out" > "$tmp/first.log" 2>&1
status=$?
check "1. the dry run exits 0" [ "$status" -eq 0 ]
for p in machine cap native sweep layout precision bench branches match report; do
  check "1. part $p passed" [ -e "$out/$p.done" ]
done
check "1. native: a ratio at 1 and at 2 threads" \
  [ "$(grep -cE '^native +[12] threads: .*x \(each the mean of 2' "$out/native.txt")" -eq 2 ]
check "1. the report has native's ratios" grep -q "the CPU's own instructions" "$out/report.txt"
check "1. the precision part's searches" grep -q '"part": "searches"' "$out/precision.jsonl"
check "1. the report has the precision" grep -q '^precision .*bfloat16' "$out/report.txt"
check "1. the sweep has bfloat16 points" grep -q '"precision": "bfloat16"' "$out/sweep.jsonl"
check "1. the sweep has float32 points" \
  python3 -c "import json, sys; sys.exit(not any('simulations_per_s' in d and 'precision' not in d and 'fastest' not in d for d in map(json.loads, open('$out/sweep.jsonl'))))"
check "1. a layout summary for plain" grep -q '"summary": true.*"simulations_per_s"' "$out/layout.jsonl"
check "1. two layout summaries" [ "$(grep -c '"summary": true' "$out/layout.jsonl")" -eq 2 ]
check "1. a benchmark period per setting (3)" \
  [ "$(grep -c '"period"' "$out/bench.jsonl")" -ge 3 ]
check "1. the benchmark ran on BENCH_DEVICES" grep -q '"devices": "/cpu:0,/cpu:0"' "$out/bench/s0/config.json"
fastest_actors=$(python3 -c "import json; print([d for d in map(json.loads, open('$out/bench.jsonl')) if d.get('summary')][0]['setting'].split(',')[0])")
for c in c1 c2; do
  check "1. branches: $c with half the fastest's actors ($((fastest_actors / 2)))" \
    [ "$(python3 -c "import json; print(json.load(open('$out/branches_2/$c/s0/config.json'))['actors'])")" = "$((fastest_actors / 2))" ]
  check "1. branches: $c on BENCH_DEVICES" grep -q '"devices": "/cpu:0,/cpu:0"' "$out/branches_2/$c/s0/config.json"
done
check "1. branches: one trainer's line" grep -q '^branches 1: .* steps an hour' "$out/branches.txt"
check "1. branches: two at once, the sum and the overlap" \
  grep -qE '^branches 2 at once: .*x one; .*x one; the timed steps overlap [0-9]+%' "$out/branches.txt"
check "1. the report has the branches" grep -q 'training branches at once' "$out/report.txt"
for n in 1 2; do
  check "1. $n match(es) at once report simulations/s" grep -q 'simulations/s' "$out/match_${n}_$n.err"
done
for section in "machine:" "cap.jsonl:" "sweep.jsonl:" "layout " "the trainer benchmark" "1 at once:" "2 at once:"; do
  check "1. the report has \"$section\"" grep -q "$section" "$out/report.txt"
done
cp "$out/report.txt" "$tmp/report_first.txt"

# 2. Resumes: every part skipped.
NATIVE_BIN=$bin PRECISION_GAMES=$tmp/games.jsonl SMALL=1 DEVICE=/cpu:0 BIN="$bin" \
  "$repo/thud/gpu_speed_test.sh" "$run" "$out" > "$tmp/second.log" 2>&1
status=$?
check "2. the rerun exits 0" [ "$status" -eq 0 ]
check "2. the rerun skipped every part (10)" [ "$(grep -c 'passed before, skipped' "$tmp/second.log")" -eq 10 ]
check "2. the report unchanged" cmp -s "$out/report.txt" "$tmp/report_first.txt"

# 3. The control: the GPU test fails without a GPU.
PARTS=machine DEVICE=cuda:0 BIN="$bin" "$repo/thud/gpu_speed_test.sh" "$run" "$tmp/out_gpu" \
  > "$tmp/gpu.log" 2>&1
status=$?
check "3. without a GPU, DEVICE=cuda:0 exits non-zero" [ "$status" -ne 0 ]
check "3. it says torch sees no GPU" grep -q 'torch sees no GPU' "$tmp/gpu.log"

# 4. The control: part native fails without its programs.
mkdir -p "$tmp/empty"
PARTS=native NATIVE_BIN=$tmp/empty SMALL=1 DEVICE=/cpu:0 BIN="$bin" \
  "$repo/thud/gpu_speed_test.sh" "$run" "$tmp/out_native" > "$tmp/native.log" 2>&1
status=$?
check "4. native without its programs exits non-zero" [ "$status" -ne 0 ]
check "4. it says native FAILED" grep -q 'native: FAILED' "$tmp/native.log"

# 5. Part branches redoes a count's copies together; without a bench it fails.
rm "$out/branches.done" "$out/branches_2/c2/s0/result.json"
touch "$tmp/before_branches"
sleep 1
PARTS=branches SMALL=1 DEVICE=/cpu:0 BIN="$bin" "$repo/thud/gpu_speed_test.sh" "$run" "$out" \
  > "$tmp/branches.log" 2>&1
status=$?
check "5. the branches rerun exits 0" [ "$status" -eq 0 ]
for c in c1 c2; do
  check "5. $c measured again" [ "$out/branches_2/$c/s0/result.json" -nt "$tmp/before_branches" ]
done
mkdir -p "$tmp/out_nobench"
PARTS=branches SMALL=1 DEVICE=/cpu:0 BIN="$bin" "$repo/thud/gpu_speed_test.sh" "$run" \
  "$tmp/out_nobench" > "$tmp/nobench.log" 2>&1
status=$?
check "5. branches without a bench exits non-zero" [ "$status" -ne 0 ]
check "5. it says branches FAILED" grep -q 'branches: FAILED' "$tmp/nobench.log"

[ "$fails" -eq 0 ] && echo "gpu_speed_test_test: every check passed" ||
  { echo "gpu_speed_test_test: $fails FAILED (logs in $tmp kept)"; trap - EXIT; exit 1; }

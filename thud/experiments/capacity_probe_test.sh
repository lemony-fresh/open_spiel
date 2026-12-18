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

# Tests thud/experiments/capacity_probe.sh (thud/PLAN.md #plan-capacity-probe, part 2) end to
# end at SMOKE size, on a tiny run of its own (a test network, 2 trainer steps):
#
#   1. snapshot: the buffer copied, snapshot.txt the run's last step and the buffer's time; the
#      control: a second snapshot into the same folder is refused.
#   2. run (AFTER before every game, so the positions overlap the buffer — the test only):
#      exits 0; the yardstick; four arms (8 x 1 the base, 12 x 1, 8 x 1 on half the data, the
#      base's second seed), each its size and share in its summary, the half-data arm on half
#      the positions; the measures of the run's network and the four arms, a summary a side
#      each; the matches the rules need — 12 x 1 and the second seed against the base, the base
#      against the run's network — and none for the half-data arm; the report's reading line.
#   3. A rerun exits 0 and trains nothing again (every part kept); the control: run without a
#      snapshot is refused.
#
#   thud/experiments/capacity_probe_test.sh [BIN_DIR]    # default build-tests/bin
#
# KEEP=1 keeps its temporary folder. Exits non-zero on any failure.

set -uo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
bin=${1:-$repo/build-tests/bin}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/capacity_probe_test.XXXXXX")
trap '[ -n "${KEEP:-}" ] || rm -rf "$tmp"' EXIT
run=$tmp/run out=$tmp/out
failures=0
export OMP_NUM_THREADS=2

check() {  # check DESCRIPTION COMMAND...
  local what=$1
  shift
  if "$@"; then echo "PASS $what"; else echo "FAIL $what"; failures=$((failures + 1)); fi
}

"$bin/make_test_network" dir="$run" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network"; exit 1; }
"$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$run" \
  --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
  --devices=/cpu:0 --actors=3 --evaluators=0 --inference_batch_size=2 \
  --inference_threads=1 --max_simulations=8 --player_simulations=8,6 \
  --replay_buffer_size=2048 --replay_buffer_reuse=4 --train_batch_size=64 --learner_batches=2 \
  --checkpoint_freq=1 --max_steps=2 --kickstart_weight=0.3 --player_kickstart_weight=0,0.3 \
  --kickstart_depth=1 --player_policy_epsilon=0.25,0.1 \
  --untried_move_value=sibling_mean_minus_reduction > "$tmp/trainer.log" 2>&1 ||
  { echo "FAIL the test run's trainer"; tail -3 "$tmp/trainer.log"; exit 1; }

# 1. The snapshot.
BIN=$bin "$repo/thud/experiments/capacity_probe.sh" snapshot "$run" "$out" > "$tmp/snap.log" 2>&1
status=$?
check "1. snapshot exits 0: the buffer copied, the run's last step and the buffer's time" \
  python3 - "$status" "$run" "$out" <<'EOF'
import filecmp, json, os, sys
run, out = sys.argv[2], sys.argv[3]
last = json.loads(open(os.path.join(run, "learner.jsonl")).read().strip().splitlines()[-1])["step"]
step, date, time = open(os.path.join(out, "snapshot.txt")).read().split()
ok = sys.argv[1] == "0" and int(step) == last and len(date) == 10 and len(time) == 8
ok &= filecmp.cmp(os.path.join(run, "replay_buffer.data"), os.path.join(out, "buffer.data"),
                  shallow=False)
sys.exit(0 if ok else 1)
EOF
BIN=$bin "$repo/thud/experiments/capacity_probe.sh" snapshot "$run" "$out" > /dev/null 2>&1
check "1. control: a second snapshot into the same folder is refused" [ $? -ne 0 ]

# 2. The run.
probe() {
  SMOKE=1 BIN=$bin INPUT_PLANES=1 AFTER="2000-01-01 00:00:00" \
    ARMS="8x1:1:1 12x1:1:1 8x1:0.5:1 8x1:1:2" \
    "$repo/thud/experiments/capacity_probe.sh" run "$run" "$out" > "$1" 2>&1
}
probe "$tmp/run1.log"
status=$?
check "2. run exits 0 with the yardstick, the arms, the measures, the matches and the reading" \
  python3 - "$status" "$out" <<'EOF'
import json, os, sys
out = sys.argv[2]
def summary(name):
  for line in open(os.path.join(out, name)):
    d = json.loads(line)
    if d.get("summary"):
      return d
ok = sys.argv[1] == "0" and os.path.getsize(os.path.join(out, "yardstick.jsonl")) > 0
arms = {"w8d1_share1_seed1": (8, 1, 1), "w12d1_share1_seed1": (12, 1, 1),
        "w8d1_share0.5_seed1": (8, 1, 0.5), "w8d1_share1_seed2": (8, 1, 1)}
s = {name: summary(name + ".jsonl") for name in arms}
for name, (w, d, share) in arms.items():
  ok &= s[name] is not None and s[name]["nn_width"] == w and s[name]["nn_depth"] == d
  ok &= s[name]["data_share"] == share and s[name]["decays_done"] <= 2
full, half = s["w8d1_share1_seed1"]["train_positions"], s["w8d1_share0.5_seed1"]["train_positions"]
ok &= half == round(0.5 * full)
measures = [json.loads(l) for l in open(os.path.join(out, "measure.jsonl"))]
nets = {d["net"] for d in measures if d.get("summary")}
ok &= len(nets) == 5 and sum(1 for d in measures if d.get("summary")) == 10
for m in ("vs_w12d1_share1_seed1", "vs_w8d1_share1_seed2", "base_vs_run"):
  ok &= summary(m + ".jsonl") is not None
ok &= not os.path.exists(os.path.join(out, "vs_w8d1_share0.5_seed1.jsonl"))
ok &= any(l.startswith("reading: ") for l in open(os.path.join(out, "report.txt")))
sys.exit(0 if ok else 1)
EOF

# 3. A rerun, and the control.
before=$(grep -c ' capacity_probe: 2\. ' "$out/progress.log")
probe "$tmp/run2.log"
status=$?
after=$(grep -c ' capacity_probe: 2\. ' "$out/progress.log")
check "3. a rerun exits 0 and trains nothing again" bash -c "[ $status -eq 0 ] && [ $before -eq $after ]"
SMOKE=1 BIN=$bin "$repo/thud/experiments/capacity_probe.sh" run "$run" "$tmp/none" > /dev/null 2>&1
check "3. control: run without a snapshot is refused" [ $? -ne 0 ]

if [ "$failures" -eq 0 ]; then echo "ALL PASSED"; else echo "$failures FAILED"; fi
[ "$failures" -eq 0 ]

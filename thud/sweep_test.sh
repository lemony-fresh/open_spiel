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
# The test of thud/sweep.py (thud/PLAN.md #plan-gpu-sweeps), on this CPU at a tiny size: a base run
# (make_test_network with the 62 planes, width 8, depth 1, 2 trainer steps), two arms (the control and
# root noise ε 0.4 for the dwarfs) times two seeds, one step a branch, a round robin of 2-pair matches:
#   1. `run`: exits 0; four branches at the base's step + 1, each config.json with the machine's
#      settings, its arm's override (the control's not) and its own path, and the trainer's own record
#      of the settings it trained with (learner.jsonl's config) the same; 10 matches (5 players), each
#      with its summary; the report's spread, the base's gain and the rule;
#   2. `run` again: nothing trained or played again, the report unchanged;
#   3. the reading on stand-in ratings — an arm 3 points up with a small spread between seeds: a
#      candidate (the positive control); an arm level with the control: none; one seed an arm: none;
#   4. the controls: a misspelt override key refused at prepare; a base not at the spec's step refused;
#      a trainer that fails (/bin/false) makes `train` exit non-zero.
#
#   thud/sweep_test.sh [BIN]   (BIN: default build-tests/bin; KEEP=1 keeps its folder)
set -u
repo=$(cd "$(dirname "$0")/.." && pwd)
bin=${1:-$repo/build-tests/bin}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/sweep_test.XXXXXX")
[ -n "${KEEP:-}" ] || trap 'rm -rf "$tmp"' EXIT
fails=0
check() {
  local what=$1
  shift
  if "$@"; then echo "PASS $what"; else echo "FAIL $what"; fails=$((fails + 1)); fi
}

base=$tmp/base
"$bin/make_test_network" dir="$base" nn_model=resnet_conv_policy input_planes=2 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network"; exit 1; }
OMP_NUM_THREADS=1 "$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" \
  --path="$base" --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
  --devices=/cpu:0,/cpu:0 --actors=3 --evaluators=0 --inference_batch_size=2 \
  --inference_threads=1 --max_simulations=8 --replay_buffer_size=2048 \
  --replay_buffer_reuse=4 --train_batch_size=64 --learner_batches=2 --checkpoint_freq=1 \
  --max_steps=2 > "$tmp/base.log" 2>&1 || { tail -5 "$tmp/base.log"; echo "FAIL the base run"; exit 1; }

spec() {  # spec FILE DIR [ARM_OVERRIDES_JSON] [TRAINER_BIN] [STEP]
  python3 - "$@" "$base" "$bin" <<'EOF'
import json, sys
f, d = sys.argv[1], sys.argv[2]
arms = json.loads(sys.argv[3]) if len(sys.argv) > 5 and sys.argv[3] else {"control": {}, "eps0.4": {"player_policy_epsilon": "0.4,0.1"}}
trainer = sys.argv[4] if len(sys.argv) > 6 and sys.argv[4] else sys.argv[-1] + "/az_trainer"
step = int(sys.argv[5]) if len(sys.argv) > 7 and sys.argv[5] else 2
base, bindir = sys.argv[-2], sys.argv[-1]
json.dump({
  "name": "test", "base": base, "step": step, "dir": d, "steps": 1, "seeds": 2, "control": "control",
  "arms": arms,
  "trainer": {"bin": trainer, "env": {"OMP_NUM_THREADS": "1"}, "at_once": 2, "poll_seconds": 1,
              "config": {"actors": 2, "inference_threads": 1}},
  "matches": {"bin": bindir + "/az_match", "pairs": 2, "seed": 1, "at_once": 3, "poll_seconds": 1,
              "env": {"OMP_NUM_THREADS": "1"}, "args": ["sims=8", "threads=2"]},
}, open(f, "w"), indent=2)
EOF
}

# 1.
spec "$tmp/spec.json" "$tmp/sweep"
python3 "$repo/thud/sweep.py" "$tmp/spec.json" run > "$tmp/run1.log" 2>&1
check "1. run exits 0" [ $? -eq 0 ]
for b in control_s1 control_s2 eps0.4_s1 eps0.4_s2; do
  check "1. $b at step 3" [ "$(tail -1 "$tmp/sweep/$b/learner.jsonl" | python3 -c 'import json,sys; print(json.load(sys.stdin)["step"])')" = 3 ]
done
cfg() { python3 -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$tmp/sweep/$1/config.json" "$2"; }
check "1. the eps arm's override" [ "$(cfg eps0.4_s1 player_policy_epsilon)" = "0.4,0.1" ]
check "1. the control's base value" [ "$(cfg control_s2 player_policy_epsilon)" = "$(python3 -c "import json; print(json.load(open('$base/config.json'))['player_policy_epsilon'])")" ]
check "1. the machine's settings (actors 2)" [ "$(cfg control_s1 actors)" = 2 ]
check "1. each branch its own path" [ "$(cfg eps0.4_s2 path)" = "$tmp/sweep/eps0.4_s2" ]
check "1. max_steps 3" [ "$(cfg control_s1 max_steps)" = 3 ]
trained() {  # The settings the trainer itself recorded at its last step (learner.jsonl's config).
  tail -1 "$tmp/sweep/$1/learner.jsonl" | python3 -c "import json,sys; print(json.load(sys.stdin)['config'][sys.argv[1]])" "$2"
}
check "1. the trainer trained the eps arm at 0.4,0.1" [ "$(trained eps0.4_s2 player_policy_epsilon)" = "0.4,0.1" ]
check "1. and the control at the base's value" [ "$(trained control_s1 player_policy_epsilon)" = "$(cfg control_s1 player_policy_epsilon)" ]
check "1. and in the branch's own folder" [ "$(trained control_s2 path)" = "$tmp/sweep/control_s2" ]
check "1. 10 matches, each complete" [ "$(grep -l '"summary": true' "$tmp"/sweep/matches/*__vs__*.jsonl | grep -vc _games)" = 10 ]
check "1. the report's spread" grep -q 'the spread between seeds' "$tmp/sweep/report.txt"
check "1. the report's base gain" grep -q "the base's rating" "$tmp/sweep/report.txt"
check "1. the report's rule" grep -q '^the rule: ' "$tmp/sweep/report.txt"
check "1. the base untouched (still at step 2)" [ "$(tail -1 "$base/learner.jsonl" | python3 -c 'import json,sys; print(json.load(sys.stdin)["step"])')" = 2 ]
cp "$tmp/sweep/report.txt" "$tmp/report1.txt"

# 2.
python3 "$repo/thud/sweep.py" "$tmp/spec.json" run > "$tmp/run2.log" 2>&1
check "2. the rerun exits 0" [ $? -eq 0 ]
check "2. no branch trained again" bash -c "! grep -q 'training from step' '$tmp/run2.log'"
check "2. every branch said done" grep -q 'every branch at step 3' "$tmp/run2.log"
check "2. no match played again" grep -q 'every match of the round robin done' "$tmp/run2.log"
check "2. the report unchanged" cmp -s "$tmp/sweep/report.txt" "$tmp/report1.txt"

# 3.
python3 - "$repo/thud" > "$tmp/reading.log" 2>&1 <<'EOF'
import sys
sys.path.insert(0, sys.argv[1])
import sweep
def games_from(r):  # Exact margins from ratings, 40 pairs each.
  p = list(r)
  return p, [(a, b, r[a] - r[b], 40) for i, a in enumerate(p) for b in p[i + 1:]]
arms = ["control", "up", "level"]
over = {"control": {}, "up": {"x": 1}, "level": {"x": 2}}
r = {"control_s1": 0.1, "control_s2": -0.2, "control_s3": 0.0, "up_s1": 3.1, "up_s2": 2.8,
     "up_s3": 3.2, "level_s1": 0.2, "level_s2": -0.1, "level_s3": -0.3, "base": -4.0}
arm_of = {p: p.rsplit("_", 1)[0] for p in r if p != "base"}
players, games = games_from(r)
text = sweep.reading("t", players, games, arm_of, "control", arms, over, 40)
print(text)
ok = "the rule: up a candidate" in text and "also level" not in text
r1 = {"control_s1": 0.0, "up_s1": 3.0, "level_s1": 0.0, "base": -3.0}
p1, g1 = games_from(r1)
t1 = sweep.reading("t1", p1, g1, {p: p.rsplit("_", 1)[0] for p in r1 if p != "base"}, "control",
                   arms, over, 40)
print(t1)
ok1 = "no candidate" in t1 and "the rule: no arm" in t1
print("READING_OK" if ok and ok1 else "READING_BAD")
EOF
check "3. a clear arm a candidate, a level one not, one seed an arm none" grep -q READING_OK "$tmp/reading.log"

# 4.
spec "$tmp/spec_bad.json" "$tmp/sweep_bad" '{"control": {}, "typo": {"player_policy_epsilonn": "0.4,0.1"}}'
python3 "$repo/thud/sweep.py" "$tmp/spec_bad.json" prepare > "$tmp/bad.log" 2>&1
check "4. a misspelt key: prepare exits non-zero" [ $? -ne 0 ]
check "4. it names the key" grep -q "player_policy_epsilonn" "$tmp/bad.log"
check "4. nothing prepared" bash -c "! ls -d '$tmp'/sweep_bad/typo_s* > /dev/null 2>&1"
spec "$tmp/spec_step.json" "$tmp/sweep_step" "" "" 5
python3 "$repo/thud/sweep.py" "$tmp/spec_step.json" prepare > "$tmp/step.log" 2>&1
check "4. a base not at the step: refused" [ $? -ne 0 ]
check "4. it says the base's step" grep -q "is at step 2, not 5" "$tmp/step.log"
spec "$tmp/spec_false.json" "$tmp/sweep_false" "" /bin/false
python3 "$repo/thud/sweep.py" "$tmp/spec_false.json" run > "$tmp/false.log" 2>&1
check "4. a failing trainer: run exits non-zero" [ $? -ne 0 ]
check "4. it logs the branch FAILED" grep -q 'FAILED' "$tmp/false.log"
check "4. no match played after it" bash -c "! ls '$tmp'/sweep_false/matches/*.jsonl > /dev/null 2>&1"

[ "$fails" -eq 0 ] && echo "sweep_test: every check passed" ||
  { echo "sweep_test: $fails FAILED (logs in $tmp kept)"; trap - EXIT; exit 1; }

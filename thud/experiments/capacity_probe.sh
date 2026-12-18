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

# The capacity probe, part 2 (thud/PLAN.md #plan-capacity-probe; the user, 2026-12-18): fresh
# networks of several sizes trained to convergence on a run's buffer, measured against the run's
# own averaged search targets on games none of them learnt from, and in matches. Two phases:
#
#   thud/experiments/capacity_probe.sh snapshot RUN OUT
#       with the run stopped between steps (or at a stop): its buffer copied to OUT/buffer.data,
#       its last step and the buffer's time (the last game in it) to OUT/snapshot.txt;
#   thud/experiments/capacity_probe.sh run RUN OUT
#       once the run has played on (its games logged after the buffer's time, which no arm
#       learns from): (1) the yardstick — az_absorption's K searches of the run's network at the
#       snapshot's step on those games (targets_out), with that network's own gap; (2) the arms,
#       each a fresh network trained by az_restructure (copy=none, the rate 0.001 after a warm-up,
#       x0.1 at each plateau, twice, the best by the held-out policy loss kept); (3) every arm's
#       and the run's network's CE and value error against the yardstick (az_absorption
#       reference=); (4) matches at the trainer's budgets, uct_c 0.5 — each other size against
#       the base arm (the first in ARMS), the base against the run's network, the base's second
#       seed against it; (5) the reading, by the plan's rules (capacity_probe_report.py).
#
# Settings by environment: BIN (build-shared), DEVICE (/cpu:0; /cuda:0 on a GPU: the training
# and az_match's devices), OMP_TRAIN (8), OMP_PROBE (4), ARMS ("WxD:SHARE:SEED ...", the base
# first), MAX_BATCHES (60000), EVERY (250), PATIENCE (4), BATCH (1024), LR (0.001), WARMUP (200),
# INPUT_PLANES (2: the 62 planes), K (8), POSITIONS (300 a side), PAIRS (80), THREADS (40),
# SIDE_SIMS (400,200), AFTER (the games' time to hold out from; by default the buffer's — only
# the test sets it earlier). SMOKE=1: tiny sizes, for the test. A part already done is kept, so a
# rerun goes on where it stopped. Logs to OUT/progress.log.

set -uo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
MODE=${1:-}
RUN=${2:-}
OUT=${3:-}
[ -n "$MODE" ] && [ -n "$RUN" ] && [ -n "$OUT" ] || {
  echo "Usage: capacity_probe.sh snapshot|run RUN OUT" >&2
  exit 1
}
B=${BIN:-$REPO/build-shared}
DEVICE=${DEVICE:-/cpu:0}
ARMS=${ARMS:-"64x4:1:1 64x6:1:1 96x6:1:1 128x8:1:1 64x4:0.5:1 64x4:0.25:1 128x8:0.5:1 128x8:0.25:1 64x4:1:2"}
OMP_TRAIN=${OMP_TRAIN:-8} OMP_PROBE=${OMP_PROBE:-4}
MAX_BATCHES=${MAX_BATCHES:-60000} EVERY=${EVERY:-250} PATIENCE=${PATIENCE:-4}
BATCH=${BATCH:-1024} LR=${LR:-0.001} WARMUP=${WARMUP:-200} INPUT_PLANES=${INPUT_PLANES:-2}
K=${K:-8} POSITIONS=${POSITIONS:-300} PAIRS=${PAIRS:-80} THREADS=${THREADS:-40}
SIDE_SIMS=${SIDE_SIMS:-400,200}
if [ -n "${SMOKE:-}" ]; then
  MAX_BATCHES=12 EVERY=2 PATIENCE=1 BATCH=32 WARMUP=0 K=2 POSITIONS=3 PAIRS=1 THREADS=2
  SIDE_SIMS=4,4
fi

die() { echo "capacity_probe: $*" >&2; exit 1; }
log() { echo "$(date '+%Y-%m-%d %H:%M:%S') capacity_probe: $*" | tee -a "$OUT/progress.log"; }
last_step() { tail -1 "$1/learner.jsonl" | python3 -c 'import json,sys; print(json.load(sys.stdin)["step"])'; }
done_in() { grep -qs '"summary": true' "$1"; }

if [ "$MODE" = snapshot ]; then
  [ -e "$OUT" ] && die "$OUT exists"
  mkdir -p "$OUT"
  step=$(last_step "$RUN")
  taken=$(date -r "$RUN/replay_buffer.data" '+%Y-%m-%d %H:%M:%S')
  cp "$RUN/replay_buffer.data" "$OUT/buffer.data" || die "copying the buffer failed"
  [ "$(last_step "$RUN")" = "$step" ] &&
    [ "$(date -r "$RUN/replay_buffer.data" '+%Y-%m-%d %H:%M:%S')" = "$taken" ] ||
    die "the run moved on during the copy: stop it between steps first"
  cp "$RUN/config.json" "$OUT/config.json"
  echo "$step $taken" > "$OUT/snapshot.txt"
  log "snapshot of $RUN at step $step, its buffer from $taken"
  exit 0
fi
[ "$MODE" = run ] || die "the mode is snapshot or run"
[ -s "$OUT/snapshot.txt" ] || die "no snapshot in $OUT"
read -r STEP TAKEN_DATE TAKEN_TIME < "$OUT/snapshot.txt"
AFTER=${AFTER:-"$TAKEN_DATE $TAKEN_TIME"}
BUF=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["replay_buffer_size"])' "$OUT/config.json")
NET="$RUN:$STEP"
log "run: $NET's buffer, the games after $AFTER; arms $ARMS; on $DEVICE"

# 1. The yardstick.
if ! done_in "$OUT/yardstick_search.jsonl"; then
  OMP_NUM_THREADS=$OMP_PROBE nice -n 19 "$B/az_absorption" run="$RUN" step="$STEP" after="$AFTER" \
    k="$K" max="$POSITIONS" threads="$THREADS" targets_out="$OUT/yardstick.jsonl" \
    > "$OUT/yardstick_search.jsonl" 2> "$OUT/yardstick_search.err"
  st=$?
  log "1. the yardstick: exit $st, $(wc -l < "$OUT/yardstick.jsonl") positions"
  [ $st -eq 0 ] || die "the yardstick failed (yardstick_search.err)"
fi

# 2. The arms.
arm_dirs=()
for arm in $ARMS; do
  IFS=: read -r size share seed <<< "$arm"
  width=${size%x*} depth=${size#*x}
  name="w${width}d${depth}_share${share}_seed${seed}"
  arm_dirs+=("$OUT/$name")
  done_in "$OUT/$name.jsonl" && continue
  rm -rf "${OUT:?}/$name"
  start=$(date +%s)
  OMP_NUM_THREADS=$OMP_TRAIN nice -n 19 "$B/az_restructure" from="$NET" to="$OUT/$name" \
    buffer="$OUT/buffer.data" buffer_size="$BUF" nn_model=resnet_conv_policy \
    input_planes="$INPUT_PLANES" nn_width="$width" nn_depth="$depth" copy=none freeze=none \
    optimizer=fresh learning_rate="$LR" warmup_batches="$WARMUP" batch_size="$BATCH" \
    eval_every="$EVERY" patience="$PATIENCE" lr_decay=0.1 lr_decays=2 \
    max_batches="$MAX_BATCHES" data_share="$share" seed="$seed" device="$DEVICE" \
    > "$OUT/$name.jsonl" 2> "$OUT/$name.err"
  st=$?
  log "2. $name: exit $st, $(( ($(date +%s) - start) / 60 )) minutes: $(grep '"summary": true' "$OUT/$name.jsonl" | python3 -c 'import json,sys; d=json.loads(sys.stdin.read() or "{}"); print({k: d.get(k) for k in ("best_batches", "decays_done", "train_positions", "held_out")})')"
  [ $st -eq 0 ] || die "$name failed ($name.err)"
done

# 3. The measures against the yardstick: the run's network first, then the arms.
if ! done_in "$OUT/measure.jsonl"; then
  nets="$NET"
  for d in "${arm_dirs[@]}"; do nets="$nets,$d:$STEP"; done
  OMP_NUM_THREADS=$OMP_PROBE nice -n 19 "$B/az_absorption" run="$RUN" nets="$nets" \
    reference="$OUT/yardstick.jsonl" threads="$THREADS" > "$OUT/measure.jsonl" \
    2> "$OUT/measure.err"
  st=$?
  log "3. the measures: exit $st"
  [ $st -eq 0 ] || die "the measures failed (measure.err)"
fi

# 4. The matches.
match() {  # match NAME A B
  done_in "$OUT/$1.jsonl" && return 0
  local devices=()
  [ "$DEVICE" = /cpu:0 ] || devices=(devices="$DEVICE")
  OMP_NUM_THREADS=1 nice -n 19 "$B/az_match" a="$2" b="$3" seed=1 pairs="$PAIRS" \
    threads="$THREADS" batch=16 inference_threads=2 cache=32768 \
    untried=sibling_mean_minus_reduction temperature_a=1,1 temperature_b=1,1 \
    precision_a=bfloat16 precision_b=bfloat16 uct_c=0.5 side_sims="$SIDE_SIMS" "${devices[@]}" \
    games="$OUT/${1}_games.jsonl" > "$OUT/$1.jsonl" 2> "$OUT/$1.err"
  local st=$?
  log "4. $1: exit $st: $(grep '"summary": true' "$OUT/$1.jsonl" | grep -o '"a_mean_pair_margin": [^,]*, "ci95": \[[^]]*\]')"
  [ $st -eq 0 ] || die "the match $1 failed ($1.err)"
}
base=${arm_dirs[0]}
base_size=$(basename "$base" | sed 's/_share.*//')
for d in "${arm_dirs[@]:1}"; do
  n=$(basename "$d")
  case $n in
    *_share1_seed1) [ "${n%%_share*}" != "$base_size" ] && match "vs_$n" "$d:$STEP" "$base:$STEP" ;;
    "${base_size}_share1_seed"*) match "vs_$n" "$d:$STEP" "$base:$STEP" ;;
  esac
done
match "base_vs_run" "$base:$STEP" "$NET"

# 5. The reading.
python3 "$REPO/thud/experiments/capacity_probe_report.py" "$OUT" "$(basename "$base")" \
  > "$OUT/report.txt" 2>&1
st=$?
log "5. the reading: exit $st"
cat "$OUT/report.txt" | tee -a "$OUT/progress.log"
exit $st

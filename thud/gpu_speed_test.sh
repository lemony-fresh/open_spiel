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
# The speed test on a rented GPU machine, in one command (thud/PLAN.md, the machine switch,
# H3): what our training and matches run at there, so that renting on is decided from
# measurements. Run it after thud/setup_machine.sh, on a copy of a run's state
# (thud/transfer_run.sh FROM gpu:DIR --state-only):
#
#   thud/gpu_speed_test.sh RUN OUT 2>&1 | tee -a OUT.log
#
# Its parts, each timed, each skipped on a rerun once it has passed (OUT/PART.done), each
# with a time limit, so that a hung part costs minutes, not hours:
#   machine  the machine: cores, memory, disk, nvidia-smi (driver, CUDA), torch's CUDA;
#   cap      the batching path's cap: az_search_cost part 2 with its tiny network (nearly
#            free) on DEVICE — the most self-play can run, whatever the network;
#   native   the CPU's own instructions (2026-12-16): thud/build_native.sh builds the library
#            and az_search_cost with -mcpu=native into build-native/ (~minutes on many cores),
#            then the search alone (part 1, no network) on 1 to all cores, each build twice,
#            alternating: native.txt's ratios say whether a run should use that build;
#   sweep    the throughput sweep with RUN's network (az_search_cost parts=2 net=RUN:-1):
#            searching threads x batch x inference threads x precision, in the run's layout;
#   layout   the layouts at the sweep's fastest point (bfloat16), rounds=3, paired;
#   precision  only with PRECISION_GAMES (a match's games, az_match games=, e.g. R8's at a stop):
#            az_precision_probe on DEVICE — mixed and bfloat16 against float32 there, the
#            outputs and the searches' moves (the precision on a GPU is the user's choice);
#   bench    the trainer benchmark on RUN's state (thud/experiments/bench_trainer.sh, 2 steps
#            a setting): the sweep's fastest point and half and twice its searching threads,
#            the trainer's --devices DEVICE,DEVICE (the learner on one copy, inference on the
#            other, as R8's /cpu:0,/cpu:0);
#   branches K trainers at once (2026-12-16, for the sweeps, thud/PLAN.md #plan-gpu-sweeps): 2
#            and 4 copies of the bench's fastest setting, each with its share of the actors and
#            inference threads, against that setting alone — branch-steps an hour in all;
#   match    match throughput (az_match, bfloat16, the trainer's budgets 400/200): 1, 3 and 6
#            matches at once, each 5 minutes, simulations/s from its progress lines;
#   report   OUT/report.txt: each part's figures.
# Then the reminder: Lambda bills until the instance is terminated.
#
# DEVICE: default cuda:0. PARTS: the parts to run (default all, in this order; precision
# only with PRECISION_GAMES). SMALL=1:
# small grids and short limits, for a dry run on a CPU (DEVICE=/cpu:0 and a small run: the
# test's, thud/gpu_speed_test_test.sh). BIN: our programs' folder (default build-shared).
# NATIVE_BIN: part native's programs, compared without building them (the test's).
set -u
repo=$(cd "$(dirname "$0")/.." && pwd)
bin=${BIN:-$repo/build-shared}
[ $# -eq 2 ] || { sed -n 15,47p "$0" >&2; exit 2; }
run=$(cd "$1" && pwd) || exit 2
out=$2
mkdir -p "$out" && out=$(cd "$out" && pwd) || exit 2
dev=${DEVICE:-cuda:0}
small=${SMALL:-0}
all_parts="machine cap native sweep layout precision bench branches match report"
parts=${PARTS:-$([ -n "${PRECISION_GAMES:-}" ] && echo "$all_parts" || echo "${all_parts/precision /}")}
layout=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1])).get('inference_layout') or 'plain')" "$run/config.json") || exit 2

if [ "$small" -eq 1 ]; then
  cap_grid="batched_threads=8,16 batch=8 inference_threads=1,2 positions=40 sims=50"
  sweep_grid="batched_threads=8,16 batch=8,16 inference_threads=1,2 positions=40 sims=50"
  sweep_precisions=bfloat16,float32
  layouts=plain,$layout
  limit_short=300 limit_long=900 match_seconds=40 match_counts="1 2"
  native_grid="positions=40 sims=50 max_threads=2"
  branch_counts="2"
else
  cap_grid="batched_threads=64,128,256,512 batch=32,128 inference_threads=2,4,8"
  sweep_grid="batched_threads=64,128,256,512 batch=16,32,64,128,256 inference_threads=1,2,4,8"
  sweep_precisions=bfloat16,float32
  layouts=plain,folded,channels_last,folded_channels_last
  limit_short=1200 limit_long=4500 match_seconds=300 match_counts="1 3 6"
  native_grid="positions=200 sims=200 max_threads=$(nproc)"
  branch_counts="2 4"
fi

log() { echo "$(date '+%F %T') $*" | tee -a "$out/progress.log"; }

# Runs PART's function unless it passed before; records its time and outcome.
part() {
  local name=$1
  [[ " $parts " == *" $name "* ]] || return 0
  if [ -e "$out/$name.done" ]; then log "$name: passed before, skipped"; return 0; fi
  log "$name: start"
  local t0=$SECONDS
  if "part_$name"; then
    touch "$out/$name.done"
    log "$name: passed in $((SECONDS - t0)) s"
  else
    log "$name: FAILED after $((SECONDS - t0)) s (rerun the script to retry it)"
  fi
}

part_machine() {
  {
    echo "date: $(date '+%F %T %Z')"
    echo "machine: $(uname -m), $(nproc) cores, $(awk '/^MemTotal:/ {print int($2/1048576)}' /proc/meminfo) GB"
    echo "disk free: $(df -h "$out" | awk 'NR==2 {print $4}')"
    lscpu | grep -E '^(Model name|Vendor ID|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\))' || true
    if command -v nvidia-smi > /dev/null; then
      nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,clocks.max.sm \
        --format=csv || true
      nvidia-smi | grep -m1 'CUDA Version' || true
    else
      echo "nvidia-smi: none"
    fi
    python3 -c "import torch; print('torch', torch.__version__, 'CUDA build', torch.version.cuda, \
'CUDA available', torch.cuda.is_available())" || true
  } > "$out/machine.txt" 2>&1
  cat "$out/machine.txt"
  if [[ $dev == cuda* ]]; then
    grep -q 'CUDA available True' "$out/machine.txt" ||
      { log "machine: torch sees no GPU — LibTorch without CUDA? (thud/PLAN.md, the machine switch, H1)"; return 1; }
  fi
}

part_cap() {
  OMP_NUM_THREADS=4 timeout "$limit_short" "$bin/az_search_cost" parts=2 devices="$dev" \
    $cap_grid scratch="$out/scratch_cap" > "$out/cap.jsonl" 2> "$out/cap.err" || return 1
  grep -q '"fastest"' "$out/cap.jsonl" || grep -q '"simulations_per_s"' "$out/cap.jsonl"
}

# H11 (2026-12-16): the CPU's own instructions (thud/build_native.sh, -mcpu=native) against
# the generic build — az_search_cost's part 1, the search and the game alone (a network that
# costs nothing), on 1, 2, 4, ... threads up to the cores, each build twice, alternating.
# NATIVE_BIN: a folder of programs to compare instead, without building (the test's).
part_native() {
  local nbin=${NATIVE_BIN:-} round tag b
  if [ -z "$nbin" ]; then
    "$repo/thud/build_native.sh" az_search_cost > "$out/native_build.log" 2>&1 || return 1
    nbin=$repo/build-native
  fi
  for round in 1 2; do
    for tag in generic native; do
      b=$bin
      [ "$tag" = native ] && b=$nbin
      OMP_NUM_THREADS=1 timeout "$limit_short" "$b/az_search_cost" parts=1 $native_grid \
        scratch="$out/scratch_native" > "$out/native_${tag}_$round.jsonl" 2> "$out/native.err" ||
        return 1
    done
  done
  python3 - "$out" > "$out/native.txt" <<'EOF' || return 1
import json, os, statistics, sys
out = sys.argv[1]
rate = {}
for tag in ("generic", "native"):
    for r in (1, 2):
        for line in open(os.path.join(out, f"native_{tag}_{r}.jsonl")):
            d = json.loads(line)
            if d.get("side") == "both":
                rate.setdefault((tag, d["threads"]), []).append(d["simulations_per_s"])
threads = sorted({t for _, t in rate})
if not threads or any(len(rate.get((tag, t), [])) != 2 for tag in ("generic", "native") for t in threads):
    sys.exit("native: not every thread count measured twice by both builds")
for t in threads:
    g, n = statistics.mean(rate[("generic", t)]), statistics.mean(rate[("native", t)])
    print(f"native {t:>3} threads: generic {g:,.0f}, native {n:,.0f} simulations/s: {n / g:.3f}x"
          f" (each the mean of 2: {', '.join(f'{x:,.0f}' for x in rate[('generic', t)])};"
          f" {', '.join(f'{x:,.0f}' for x in rate[('native', t)])})")
EOF
  cat "$out/native.txt"
}

part_sweep() {
  OMP_NUM_THREADS=4 timeout "$limit_long" "$bin/az_search_cost" parts=2 net="$run:-1" \
    devices="$dev" $sweep_grid precision="$sweep_precisions" layout="$layout" \
    scratch="$out/scratch_sweep" > "$out/sweep.jsonl" 2> "$out/sweep.err" || return 1
  grep -q '"simulations_per_s"' "$out/sweep.jsonl"
}

# The sweep's fastest point at PRECISION (default bfloat16): "THREADS BATCH INFERENCE_THREADS".
fastest() {
  python3 - "$out/sweep.jsonl" "${1:-bfloat16}" <<'EOF'
import json, sys
best = None
for line in open(sys.argv[1]):
    d = json.loads(line)
    if "simulations_per_s" not in d or d.get("summary") or "fastest" in d:
        continue
    if d.get("precision", "float32") != sys.argv[2]:
        continue
    if best is None or d["simulations_per_s"] > best["simulations_per_s"]:
        best = d
if best is None:
    sys.exit("no sweep point at " + sys.argv[2])
print(best["threads"], best["batch"], best["inference_threads"])
EOF
}

part_layout() {
  local t b i
  read -r t b i < <(fastest bfloat16) || return 1
  OMP_NUM_THREADS=4 timeout "$limit_short" "$bin/az_search_cost" parts=2 net="$run:-1" \
    devices="$dev" batched_threads="$t" batch="$b" inference_threads="$i" precision=bfloat16 \
    layout="$layouts" rounds=3 $([ "$small" -eq 1 ] && echo positions=40 sims=50) \
    scratch="$out/scratch_layout" > "$out/layout.jsonl" 2> "$out/layout.err" || return 1
  grep -q '"summary"' "$out/layout.jsonl"
}

part_precision() {
  [ -s "${PRECISION_GAMES:-}" ] || { log "precision: PRECISION_GAMES is no file"; return 1; }
  OMP_NUM_THREADS=1 timeout "$limit_short" "$bin/az_precision_probe" net="$run:-1" \
    games="$PRECISION_GAMES" device="$dev" threads=8 \
    $([ "$small" -eq 1 ] && echo positions=20 sims=20) \
    > "$out/precision.jsonl" 2> "$out/precision.err" || return 1
  grep -q '"part": "searches"' "$out/precision.jsonl"
}

part_bench() {
  local t b i
  read -r t b i < <(fastest bfloat16) || return 1
  local half=$((t / 2)) twice=$((t * 2))
  [ "$half" -lt 1 ] && half=1
  BENCH_DEVICES="$dev,$dev" BIN="$bin" timeout "$limit_long" \
    "$repo/thud/experiments/bench_trainer.sh" "$run" "$out/bench" \
    "$t,$b,$i,2,0,bfloat16" "$half,$b,$i,2,0,bfloat16" "$twice,$b,$i,2,0,bfloat16" \
    > "$out/bench.jsonl" 2> "$out/bench.err" || return 1
  grep -q '"period"' "$out/bench.jsonl"
}

# Training branches at once (2026-12-16, thud/PLAN.md #plan-gpu-sweeps): K trainer benchmarks on
# one machine together, each with 1/K of the bench's fastest setting's actors (its batch at most
# that) and inference threads (at least 1), against that setting alone — whether a sweep's branches
# train more in all side by side than one after another. Each copy times its second step, as the
# bench does; branches.txt gives each copy's period and speed, the sum, the branch-steps an hour
# against one trainer's, and how much the copies' timed steps overlapped (a short overlap: the
# copies took turns rather than shared the machine, and the sum overstates). A rerun redoes a
# count whose copies did not all finish, all of them together.
part_branches() {
  local setting t b i omp learner precision k j at bt it pids status
  setting=$(python3 - "$out/bench.jsonl" <<'EOF'
import json, sys
for line in open(sys.argv[1]):
    d = json.loads(line)
    if d.get("summary") and d.get("setting"):
        print(d["setting"]); break
else:
    sys.exit("branches: the bench names no fastest setting")
EOF
  ) || return 1
  IFS=, read -r t b i omp learner precision <<< "$setting"
  for k in $branch_counts; do
    if ls "$out/branches_$k"/c*/s0/result.json > /dev/null 2>&1 &&
       [ "$(ls "$out/branches_$k"/c*/s0/result.json | wc -l)" -eq "$k" ]; then
      continue
    fi
    rm -rf "${out:?}/branches_$k"
    mkdir -p "$out/branches_$k"
    at=$((t / k)); [ "$at" -lt 1 ] && at=1
    bt=$b; [ "$bt" -gt "$at" ] && bt=$at
    it=$((i / k)); [ "$it" -lt 1 ] && it=1
    pids=()
    for j in $(seq 1 "$k"); do
      BENCH_DEVICES="$dev,$dev" BIN="$bin" timeout "$limit_long" \
        "$repo/thud/experiments/bench_trainer.sh" "$run" "$out/branches_$k/c$j" \
        "$at,$bt,$it,$omp,${learner:-0},${precision:-}" \
        > "$out/branches_$k/c$j.jsonl" 2> "$out/branches_$k/c$j.err" &
      pids+=($!)
    done
    status=0
    for j in "${pids[@]}"; do wait "$j" || status=1; done
    [ "$status" -eq 0 ] || { log "branches: a copy of $k at once failed (branches_$k/c*.err)"; return 1; }
  done
  python3 - "$out" "$setting" "$branch_counts" > "$out/branches.txt" <<'EOF' || return 1
import glob, json, os, sys
out, setting, counts = sys.argv[1], sys.argv[2], sys.argv[3].split()
one = [d for d in map(json.loads, open(os.path.join(out, "bench.jsonl")))
       if not d.get("summary") and d.get("setting") == setting and "period" in d]
if not one:
    sys.exit("branches: the bench's fastest setting has no timing")
one = one[0]
print(f"branches 1: {setting}: period {one['period']} s, {one['states_per_s']:,.1f} states/s,"
      f" {3600 / one['period']:.2f} steps an hour (the bench's)")
for k in counts:
    rows = []
    for c in sorted(glob.glob(os.path.join(out, f"branches_{k}", "c*"))):
        if not os.path.isdir(c):
            continue
        r = json.load(open(os.path.join(c, "s0", "result.json")))
        if "period" not in r:
            sys.exit(f"branches: {c} has no timing ({r.get('error')})")
        steps = {d["step"]: d for d in map(json.loads, open(os.path.join(c, "s0", "learner.jsonl")))}
        last = max(steps)
        r["span"] = (steps[last - 1]["time_abs"], steps[last]["time_abs"])
        rows.append(r)
    if len(rows) != int(k):
        sys.exit(f"branches: {len(rows)} of {k} copies measured")
    states = sum(r["states_per_s"] for r in rows)
    steps_h = sum(3600 / r["period"] for r in rows)
    overlap = min(e for _, e in (r["span"] for r in rows)) - max(s for s, _ in (r["span"] for r in rows))
    mean_period = sum(r["period"] for r in rows) / len(rows)
    print(f"branches {k} at once: {rows[0]['setting']} each: periods "
          f"{', '.join(str(r['period']) for r in rows)} s; {states:,.1f} states/s in all, "
          f"{states / one['states_per_s']:.2f}x one; {steps_h:.2f} branch-steps an hour, "
          f"{steps_h / (3600 / one['period']):.2f}x one; the timed steps overlap "
          f"{max(0.0, overlap) / mean_period:.0%} of a period")
EOF
  cat "$out/branches.txt"
}

part_match() {
  local n k pids
  for n in $match_counts; do
    pids=()
    for k in $(seq 1 "$n"); do
      local f=$out/match_${n}_$k
      OMP_NUM_THREADS=1 timeout "$match_seconds" "$bin/az_match" a="$run:-1" b="$run:-1" \
        pairs=40 threads=40 batch=16 inference_threads=2 sims=400 side_sims=400,200 \
        precision_a=bfloat16 precision_b=bfloat16 layout_a="$layout" layout_b="$layout" \
        devices="$dev" seed="$k" progress=$((match_seconds / 4)) > "$f.jsonl" 2> "$f.err" &
      pids+=($!)
    done
    wait "${pids[@]}"  # timeout ends each: its exit status is not a failure here.
  done
  grep -q 'simulations/s' "$out"/match_1_1.err
}

part_report() {
  python3 - "$out" "$match_counts" > "$out/report.txt" <<'EOF' || return 1
import glob, json, os, re, sys
out, counts = sys.argv[1], sys.argv[2].split()
def lines(name):
    p = os.path.join(out, name)
    return [json.loads(l) for l in open(p) if l.startswith("{")] if os.path.exists(p) else []
print(open(os.path.join(out, "machine.txt")).read().rstrip())
for name in ("cap.jsonl", "sweep.jsonl"):
    pts = [d for d in lines(name) if "simulations_per_s" in d and "fastest" not in d]
    print(f"\n{name}: {len(pts)} points")
    for d in sorted(pts, key=lambda d: -d["simulations_per_s"])[:8]:
        print(f"  {d['simulations_per_s']:>9,.0f} sims/s  threads {d['threads']:>4}  batch {d['batch']:>4}"
              f"  inference threads {d['inference_threads']}  {d.get('precision', 'float32')}")
for name, title in (("native.txt", "the CPU's own instructions against the generic build"),
                    ("branches.txt", "training branches at once")):
    p = os.path.join(out, name)
    if os.path.exists(p):
        print(f"\n{title} ({name}):")
        print(open(p).read().rstrip())
layouts_first = "the first layout"
for d in lines("layout.jsonl"):
    if d.get("summary"):
        print(f"layout {d.get('layout', 'plain'):>22}: {d['simulations_per_s']:,.0f} sims/s,"
              f" paired ratio to {layouts_first} {d.get('median_ratio_to_first', '?')}")
for d in lines("precision.jsonl"):
    if d.get("part") == "outputs":
        print(f"precision {d['precision']:>9} ({d['layout']}): values differ by {d['value_diff_mean']:.5f}"
              f" on average, top move the same {d['top_move_same']:.2%}")
    elif d.get("part") == "searches":
        print(f"searches {d['against']}: the same move {d['same_share']:.2%} of {d['positions']},"
              f" near ties {d['near_ties']} of {d['different']} different")
print("\nthe trainer benchmark (bench.jsonl):")
for d in lines("bench.jsonl"):
    if "period" in d:
        print(("  fastest: " if d.get("summary") or "fastest" in d else "  ") + ", ".join(f"{k} {d[k]}" for k in ("setting", "actors", "batch", "inference_threads", "period",
                                                        "learning", "bound", "states_per_s") if k in d))
print("\nmatches (simulations/s from each one's last progress line):")
for n in counts:
    rates = []
    for f in sorted(glob.glob(os.path.join(out, f"match_{n}_*.err"))):
        r = re.findall(r"([0-9.]+) simulations/s", open(f).read())
        if r:
            rates.append(float(r[-1]))
    if rates:
        print(f"  {n} at once: {sum(rates):,.0f} in all ({', '.join(f'{x:,.0f}' for x in rates)})")
EOF
  cat "$out/report.txt"
}

log "the speed test: RUN $run, OUT $out, DEVICE $dev, SMALL $small, parts: $parts"
for p in $all_parts; do part "$p"; done
failed=0
for p in $parts; do [ -e "$out/$p.done" ] || failed=1; done
[ "$failed" -eq 0 ] && log "every part passed" || log "some parts FAILED: rerun to retry them"
if [[ $dev == cuda* ]]; then
  log "*** Copy OUT home (thud/transfer_run.sh or rsync), then TERMINATE the instance:"
  log "*** Lambda bills by the minute until termination; shutting down from inside does not stop it."
fi
exit "$failed"

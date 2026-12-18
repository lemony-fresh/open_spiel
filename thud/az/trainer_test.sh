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

# Tests our trainer and the tools around it end to end (thud/az/; thud/PLAN.md, the GPU
# readiness checklist), on a small network (the convolutional head with the input
# planes, width 8, depth 1, from make_test_network) at 8 simulations, a buffer of 2,048:
#
#   1. A fresh run with every feature of ours on at once — two copies of the network
#      (--devices=/cpu:0,/cpu:0) with upstream's --explicit_learning, batched inference, symmetry augmentation, policy target
#      pruning, two learner batches a step, games against alpha-beta (depth 1 for both
#      sides), kickstarting per player (0.7, 0.3; depth 1; the teacher's ties shared by
#      the search, 2026-10-23), root noise per player (off
#      at the dwarfs' roots), simulations and policy temperatures per player, a
#      learning-rate warm-up and schedule, a value-loss weight of 2, playout caps (half
#      the moves in full), mixed-precision inference (2026-10-19) with the batch norms folded
#      and channels-last (2026-11-11; recorded in config.json and every step of
#      learner.jsonl), the learner's own
#      LibTorch thread count (3, against OMP_NUM_THREADS 2; 2026-10-19) — runs 2
#      steps and exits 0; writes checkpoints 1, 2 and the latest, the buffer, and
#      learner.jsonl with steps 1 and 2 (losses finite, per side); config.json records
#      the settings; the actors log them; every batch norm counted each learning batch in
#      training mode (learner.jsonl's batch_norms; the race's fix, thud/az/vpnet.h); each
#      step's thread counts are the learner's 3 and the inference thread's 2; per side the
#      prior's distance from the teacher (2026-10-27: a finite KL, a mass in [0, 1]); every
#      step records the settings it ran with (2026-11-12: learner.jsonl's config, equal to
#      config.json).
#   2. Resuming (the trainer given the run's config.json, max_steps 3 and uct_c 1.25 — a
#      setting changed between segments, as runs do; part 9 reads the run's uct_c): step 3
#      records the new settings, steps 1 and 2 keep the old (the control); step 3 follows
#      step 2 (not 1 again), the total games only grow, games against alpha-beta (half of
#      them) were played and counted, each step's learning rate is the schedule's (the
#      network's 0.001 x 0.5, 1, 0.5) and its value-loss weight 2, the learner's thread
#      count still 3 (from config.json), the actors' and the learner's logs are appended
#      to, not overwritten.
#   3b. az_grow shrink=0.5 (shrink and perturb, 2026-12-13; thud/PLAN.md #plan-plateau-tests):
#      its own tests (every parameter interpolated, every buffer kept, the outputs moved), the
#      same seed the same network, another seed another (the control), shrink=1 none.
#   3. az_grow (8 x 1 -> 12 x 2, noise 0.01; its own tests of the function, the control
#      and the reload are fatal) on the latest network, then a run folder from it — the
#      config's new size, the buffer, learner.jsonl and the grown checkpoint as the
#      latest — resumed for a step, on one device (the learner sharing the network with
#      inference: the lock alone keeps them apart): the trainer takes the grown network
#      and learns on (step 4, losses finite, every batch norm counting both batches);
#      with learner_threads 0 its learner's thread count is OMP_NUM_THREADS's 2 (the
#      control for part 1's 3).
#   4. az_restructure as it was built for: a new policy head (the linear one, `resnet`)
#      on the run's trunk and value head, copied and frozen (freeze=copied), trained 20
#      batches on the run's buffer: exits 0 (its tests that the copy and the freeze keep
#      the values are fatal), writes the checkpoint and finite held-out losses. Not into
#      another width or depth: its copy test then fails by design, the trunk not copied
#      (2026-10-15; thud/PLAN.md, the checklist) — growth is az_grow's (3).
#      And training on with another value-loss weight (2026-10-17, E1's offline sweep):
#      the run's own network (copy=all, freeze=none; its test that the copy computes the
#      same is fatal) at value-loss weight 4, a warm-up of 20 batches, keep=every, 20
#      batches: checkpoints 0, 10 and 20; the learning rate half at batch 10 and full at
#      20 (the warm-up); the trunk's gradient sizes positive and finite, with
#      weighted_value_to_policy 4 x value / policy (the weight is on the network that
#      learns; that it changes the learning is learning_settings_test's part 4); the
#      summary records the weight, keep=every and the last batch. With optimizer=source
#      (the run's own optimizer) it exits 0: its test that a step with it equals the
#      run's own step, and that a fresh optimizer's differs (the control), is fatal.
#   5. az_fresh_optimizer: the latest network's weights with a fresh optimizer at a new
#      learning rate (a folder from make_test_network, at 0.001, against the run's 0.0001;
#      its own tests of the outputs and the rate are fatal) exits 0.
#
#   6. az_batch_norm_convert (2026-10-17, the race's fix) on the run's network and buffer
#      (3 batches of 200): exits 0 — its tests are fatal: evaluation mode unchanged (1e-4;
#      found ~3e-8), training mode's losses within a fifth of the source's distance from
#      evaluation mode's (found 0.13-0.14 before, under 0.001 after, 3 seeds) — and writes
#      the checkpoint.
#   7. The capacity tests (2026-10-18; thud/DESIGN_dwarf_signal.md §10): az_dormant_probe on
#      the run's network and buffer exits 0 — its tests are fatal: the values after its
#      rectifiers equal Inference's, and a killed channel (the positive control) is found
#      dead — and reports the network and a fresh one; az_plasticity (the run's network,
#      fresh widths 8 and 2, random targets) exits 0 — its test that the wider fresh
#      network fits better is fatal; az_restructure copy=none (a fresh network trained on
#      the buffer) exits 0 and starts from outputs unlike the source's (the control that
#      nothing was copied).
#   8. The trainer benchmark (thud/experiments/bench_trainer.sh, 2026-10-19) on the run (3
#      steps), two settings — 3 actors, batches of 2, 1 inference thread, OMP_NUM_THREADS 1,
#      the learner's threads 3, then 0 (the control: OMP_NUM_THREADS's 1): exits 0, a line
#      per setting with step 5's period, learning, wait, games waiting and taken, the bound,
#      the thread counts as set (3 and 1; 1 and 1) and the probe's samples (a stand-in
#      printing 7: their mean 7); the summary names one of them the
#      fastest; each setting's buffer deleted, its logs kept; run again it reprints the same
#      results without training (resumed from the results).
#   9. az_teacher_vs_search (2026-10-25) on the run: its candidates' measures in range, the
#      uniform spread's agreement and breadth as computed, the visits' gap to themselves 0;
#      the teacher's best-scored moves (2026-11-14): in range, the uniform policy meeting
#      them by their share, the lines per side the positions' means, and (the control that
#      they are the teacher's) their share as az_teacher_stats finds it on the same positions;
#      their moves and the four policies' top moves (2026-11-16): the moves as many as
#      counted, and each policy's top_in recomputed from the moves as printed;
#      mixes= (2026-10-29): at the run's own weights a mix is the target exactly (the control,
#      the other side's weight not, in part 17 since 2026-11-06); gumbel=1: its three candidates in range, its move all
#      on one move; considered=1,4 gumbel_scale=0: the candidates named by the count, each
#      move one-hot (the control: the two counts' measures differ); since 2026-10-30
#      gumbel_sims=0,12 (the names with the budget; the control, the budgets' measures differ)
#      and targetN (the trainer's target at each extra budget of sims) in range; the
#      search's signals per position in range, their effective moves the summary's;
#      uct_cs= (2026-11-12): at the run's own uct_c the candidates are the visits and the
#      target exactly (the control: at 0.25 the visits differ), and ref_uct_c=0.25 changes
#      the references alone (the searches' signals and spread alike, the comparisons not).
#  10. The carry-over and the stop between moves (2026-10-27): a fresh run of one step with a
#      long last learning step (300 batches) and short battles (10 turns without a capture
#      end one), so that games wait in the queue at its end:
#      the learner puts them into the buffer and writes the note (carried_games.txt, "1 STATES
#      GAMES", its log saying so; more than 0 games), and the actors' games in play end at the
#      stop (logged as abandoned). Resumed to step 2: the note read, step 2's record carrying
#      its counts, the buffer grown by exactly the carried states plus the collected ones, the
#      collected ones at least the step's 512 less the carried, the games counted once; the
#      note then the new end's (after step 2). The control: a stale note (for step 5) at the
#      resume to step 3 is ignored and removed — step 3 carries nothing and collects its 512.
#      Without a teacher, no distance from it is logged (the control for part 1's, below).
#  11. The completed-Q policy target (2026-10-29, --policy_target=completed_q; its arithmetic and
#      wiring: completed_q_test): a fresh run of one step with it exits 0 with finite losses,
#      config.json records it and the actors log it; the control, part 1's run (visits, the
#      default) logs no policy target.
#  12. The Gumbel search (2026-10-29, --gumbel_search; its rules and searches: gumbel_search_test):
#      a fresh run of one step with it (4 considered actions, 16 simulations, an evaluator
#      playing on PUCT) exits 0 with finite losses, config.json records it and the actors log
#      it; the control, part 1's run logs none.
#  13. An interrupt while the learner collects (2026-10-30: R7's trainer, interrupted at step
#      462's collection, hung — its actors abandon their games at a stop and push none, and the
#      learner waited on the empty queue for ever): a fresh run whose first step collects for
#      long (long battles, 16,384 positions) is interrupted once the actors have played a
#      game; it must exit by itself within 60 s, with status 0 and "Exiting cleanly". The
#      code before the fix hung here (the test's positive control, run 2026-10-30).
#  14. az_relabel (2026-10-30, the user's test of deeper targets) on part 1's run: the four
#      buffers written and read back with each position's target the one meant (the tool's
#      own check), the picks a share of each side, the surprise picks the most surprised, the
#      deep search changing the targets (the control: all_low and all_deep differ); its probe
#      mode on the held-out games — the same network twice paired to exactly 0, another
#      network not (the control).
#  15. The self-play searches' memory limit (2026-11-01, --max_memory_mb; the bots' counters:
#      search_settings_test 6): part 1's run, at the default 10 MB, records it in config.json
#      and logs every side's trees (a median and a maximum in MB, the share that
#      garbage-collected: 0 there); the control, a fresh one-step run at 1 MB and 200
#      simulations, records 1, and its dwarfs' searches collect, their largest tree at the limit.
#  16. The teacher's finer evaluation (2026-11-04; its parts: threat_search_test, kickstart_test
#      8): a fresh one-step run with the threat term (captures, 0.5,0.25) and positional ties
#      (0.1,-0.2) exits 0, records the three settings in config.json, and its actors log them;
#      the controls: a threat without weights, positional ties without terms and an unknown
#      threat each stop the trainer at its start, before any actor.
#  17. (2026-11-06) The probes that rebuild the trainer's targets, az_teacher_vs_search and
#      az_relabel, on part 1's run copied with the finer settings in its config.json: they exit
#      0 and log the settings; the teacher's policy and the target differ from the plain
#      run's on some position while the search's visits are alike on every one (only the
#      teacher changed); a mix at the run's own weight is the target exactly, at the other
#      side's weight not (part 9's control, moved here); az_relabel's targets differ at the bytes.
#      temperatures= (2026-11-14): at the run's own teacher temperature the teacher and the
#      target exactly, on both runs (ties shared by the search, by the positional terms); the
#      control, at 0.1 the finer run's teacher and target differ on some position.
#  18. (2026-11-07) The training opponent's finer evaluation (--alphabeta_finer; its parts:
#      alphabeta_training_test 10): runs with the teacher opponent finer and plain exit 0,
#      config.json records the setting, the finer run's actors log it (the plain run's not),
#      and both runs' games against the opponent are each followed by its choices' line;
#      controls: with the search mode, or the teacher's finer evaluation off, the setting stops
#      the trainer at its start. az_opponent_probe on the runs' games (also sanitized) exits 0,
#      the plain draw even, the finer one's within its ties and unlike the plain one somewhere;
#      control: with the finer evaluation off both settings choose alike.
#  19. (2026-11-16) az_tree_reuse on part 1's run at uct_c 0.05 and 20: exit 0; every search
#      the side's own simulations (8 and 6); the carried visits in range (none at a game's first
#      search, the shared tree's from the second, the own tree's from the third, each at most
#      the searching side's budget); the summaries the lines' means; the control: at 0.05 both
#      trees carry more after the opening than at 20, on both sides.
#  20. (2026-11-16) Tree reuse in the trainer (--tree_reuse; its search in tree_reuse_test):
#      part 1's run records tree_reuse false and logs no visits given; a one-step run with it
#      exits 0, records it in config.json and every step's config, and both sides' searches
#      are given visits; the control: with --gumbel_search it stops at its start.
#  21. (2026-11-16) az_reuse_targets on part 1's run (root noise 0.25 on both sides, uct_c 0.3
#      so that the visits concentrate): exit 0; every position's eight searches — fresh the
#      budget and nothing given, reuse its inherited visits given and the budget on top, the
#      reset 1 plus the inherited tree's visited moves given (each at most 1), the control the
#      budget plus the inherited visits and nothing given; every noisy variant the same prior
#      per move, every clean one the plain prior; the references their simulations; the
#      summaries' counts; reuse_targets.py reads it. Controls: the reset cuts visits somewhere
#      and the noise moves the fresh target somewhere; with noise 0 (one thread, unbatched, so
#      that the searches repeat) every noisy search is its clean one, move for move.
#
#  22. (2026-11-21) The surprise search in the trainer (--deep_search; its parts in
#      search_continuation_test and deep_search_test): part 1's run records it off and logs no
#      deep_share; a one-step run with it (surprise, a quarter of 40/20 to 60/30, tree reuse, a
#      window of 40) exits 0, records it in config.json and every step's config, both sides log
#      a deep_share in [0, 1], one above 0, the deepened searches more surprised than the
#      others where both are logged, the deepening's movement where searches were deepened
#      (mean_deep_change, deep_top_changed_share), how far its visits carried (2026-11-22:
#      mean_deep_extra above 0, deep_reused_next_share and deep_reused_own_share in [0, 1]), and the reuse's tail (p90_reused_share,
#      over_budget_share); the actor log names it. Controls: with --gumbel_search, with playout
#      caps, or a deep budget not above the side's own, it stops at its start, before any game.
#  23. (2026-11-21) az_relabel's chains (the surprise search's experiments): part 1's run copied
#      with tree reuse on, arms low (8/6), rand and surp (half of each side to 16/12, a window of
#      10), one thread unbatched (so that the searches repeat): exit 0, a buffer an arm read back,
#      six summaries; low deepens nothing, rand and surp some of each side, surp exactly the
#      positions whose surprise reached their threshold, its deepened more surprised than the
#      rest; every target before an arm's first deepening in a game is low's exactly (the arms
#      seeded alike); controls: deepening changes targets after it, low's and surp's buffers
#      differ at the bytes.
#  24. (2026-11-21) az_teacher_vs_search's judge_depths (the stop's judge in the probe's own pass):
#      exit 0; a judge line for every position, its legal moves and the searches' top moves the
#      probe's; at the run's own depths the judge's best moves are the probe's (the plumbing's
#      control); at 2,3 a probe with depths=2,3 alone finds the same best moves, position for
#      position; teacher_absorbed.py judges the pair. Controls: at 2,3 the best moves differ
#      from the run's depths' somewhere; judge_depths without judge_out stops at its start.
#  25. (2026-11-23) Late sampling in the trainer (--late_temperature, --late_temperature_drop; its
#      move choice in late_sampling_test): part 1's run records it off (0); a one-step run with
#      0.5 to ply 40 exits 0, records it in config.json and every step's config, and the actor log
#      names it. Controls: a drop not above temperature_drop, or with --gumbel_search, stops at its
#      start, before any game.
#  26. (2026-11-26) The quiet-turn counter's reading (--counter_game_limit; its values in
#      counter_reading_test, its wiring in counter_wiring_test): part 1's run records false (the
#      turns left) in config.json and in every step's config — false, so that the run scripts
#      read it as off, no recipe change — and its actor log names the turns left; a one-step run
#      with --counter_game_limit=true records true in both and its actor log names the old
#      reading (the control: the flag reaches the actors).
#  27. (2026-11-26) The value head's offline test (az_restructure; thud/PLAN.md
#      #plan-value-head; the head's size in value_head_test) on part 1's run: a new head of 4
#      filters and 32 units on the frozen trunk and policy head (copy=not_value), the run's
#      own head trained on (copy=all freeze=not_value, the control variant) and ReDo
#      (redo=0.9: a test network has few dormant units at 0.1) each exit 0 — their copy, ReDo
#      and freeze tests, on the policies, are fatal — and keep the best by the held-out value
#      loss (no worse than at batch 0; the new head's below its batch-0 loss), the new head's
#      size in its vpnet.pb, each held-out position's value in positions_out; the controls:
#      freeze=not_value without copy=all, and redo= without freeze=not_value, are refused.
#  28. (2026-12-02) The tactical planes' switch (thud/PLAN.md #plan-new-planes), as R8 makes it:
#      the run's checkpoints widened to the 62 planes (az_widen_run, each exact in float32 and
#      bfloat16), the originals moved aside, the run resumed on the 62 planes and learning a
#      step, its new checkpoint loading; az_restructure input_planes=2 optimizer=source on a
#      network with an optimizer state (make_test_network learn=3) passes its learning-step
#      test; the controls: az_widen_run refuses a run already on the 62, and the optimizer's
#      test fails on a source never stepped.
#  29. (2026-12-18) The capacity probe (thud/PLAN.md #plan-capacity-probe) on part 1's run:
#      az_absorption's self test passes; searching (K = 4, targets_out) it exits 0 with a line
#      per position, a summary a side, the measures in range (the gap the CE less the floor,
#      the uncorrected KL at least 0, each target summing to 1); reference= with the same
#      network gives the searching run's CE position by position (to 1e-4) — the control:
#      another network's CE differs; refused: an odd K, targets_out with reference, a time after
#      every game. az_restructure copy=none with lr_decay=0.1 lr_decays=2 data_share=0.5 exits
#      0, trains on half the positions, lowers its rate 0.01 -> 0.001 -> 0.0001 at its plateau
#      lines and records them; refused: lr_decays with keep=every, data_share 0 and 1.5.
#
#   thud/az/trainer_test.sh [BIN_DIR]    # default build-tests/bin
#
# KEEP=1 keeps its temporary folder (the runs and every program's log) for a look.
#
# Exits non-zero on any failure.

set -uo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
bin=${1:-$repo/build-tests/bin}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/trainer_test.XXXXXX")
trap '[ -n "${KEEP:-}" ] || rm -rf "$tmp"' EXIT
run=$tmp/run
failures=0
export OMP_NUM_THREADS=2

check() {  # check DESCRIPTION COMMAND...
  local what=$1
  shift
  if "$@"; then echo "PASS $what"; else echo "FAIL $what"; failures=$((failures + 1)); fi
}
finish() {
  if [ "$failures" -eq 0 ]; then echo "ALL PASSED"; else echo "$failures FAILED"; fi
  [ "$failures" -eq 0 ]
  exit
}
# learner.jsonl's steps, one per line.
steps() { python3 -c "import json,sys; print(' '.join(str(json.loads(l)['step']) for l in open(sys.argv[1]) if l.strip()))" "$1"; }

"$bin/make_test_network" dir="$run" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network"; exit 1; }

# 1. A fresh run.
"$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$run" \
  --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
  --devices=/cpu:0,/cpu:0 --explicit_learning --actors=3 --evaluators=0 --inference_batch_size=2 \
  --inference_threads=1 --max_simulations=8 --player_simulations=8,6 \
  --player_policy_temperature=1.5,1 --replay_buffer_size=2048 --replay_buffer_reuse=4 \
  --train_batch_size=64 --learner_batches=2 --checkpoint_freq=1 --max_steps=2 \
  --symmetry_augmentation --policy_target_pruning --alphabeta_share=0.5 \
  --alphabeta_depth=1,1 --alphabeta_player=search,teacher --kickstart_weight=0.3 --player_kickstart_weight=0.7,0.3 \
  --kickstart_depth=1 --player_kickstart_depth=1,2 --kickstart_ties=search \
  --player_policy_epsilon=0,0.25 --untried_move_value=sibling_mean_minus_reduction \
  --lr_warmup_steps=2 --lr_schedule=3:0.5 --value_loss_weight=2 --inference_precision=mixed \
  --inference_layout=folded_channels_last \
  --playout_cap_full_share=0.5 --playout_cap_fast_simulations=4 --learner_threads=3 \
  > "$tmp/fresh.log" 2>&1
status=$?
check "1. a fresh run with every feature on exits 0" [ "$status" -eq 0 ]
[ "$status" -eq 0 ] || { tail -5 "$tmp/fresh.log"; finish; }
check "1. checkpoints 1, 2 and the latest, with their optimizers, and the buffer written" \
  bash -c "cd '$run' && ls checkpoint-1.pt checkpoint-2.pt checkpoint--1.pt \
    checkpoint-2-optimizer.pt checkpoint--1-optimizer.pt replay_buffer.data > /dev/null"
check "1. learner.jsonl has steps 1 and 2" [ "$(steps "$run/learner.jsonl")" = "1 2" ]
check "1. losses finite, per side" python3 - "$run/learner.jsonl" <<'EOF'
import json, math, sys
ok = True
for line in open(sys.argv[1]):
  d = json.loads(line)
  numbers = [d["loss"][k] for k in ("policy", "value", "l2reg", "sum")]
  for side in d["loss_by_side"].values():
    numbers += [v for v in side.values() if isinstance(v, (int, float))]
  ok &= len(d["loss_by_side"]) == 2 and all(math.isfinite(x) for x in numbers)
sys.exit(0 if ok else 1)
EOF
# Every batch norm counted each of a step's learning batches in training mode (the race's
# fix, thud/az/vpnet.h): learner.jsonl's batch_norms, from step FIRST on.
exact_counts() {
  python3 - "$1" "$2" <<'EOF'
import json, sys
d = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
bad = [(x["step"], x["batch_norms"]) for x in d if x["step"] >= int(sys.argv[2]) and
       not x["batch_norms"]["batches"] == x["batch_norms"]["fewest"] ==
           x["batch_norms"]["most"] == 2]
if bad: print(bad)
sys.exit(1 if bad else 0)
EOF
}
check "1. two copies, explicit learning: each batch norm counted both learning batches a step" \
  exact_counts "$run/learner.jsonl" 1
check "1. learner.jsonl records the inference layout every step" python3 - "$run/learner.jsonl" <<'EOF'
import json, sys
d = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
sys.exit(0 if d and all(x.get("inference_layout") == "folded_channels_last" for x in d) else 1)
EOF
check "1. config.json records the settings" python3 - "$run/config.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
want = {"devices": "/cpu:0,/cpu:0", "explicit_learning": True, "learner_batches": 2,
        "symmetry_augmentation": True,
        "policy_target_pruning": True, "alphabeta_share": 0.5, "alphabeta_depth": "1,1",
        "player_kickstart_weight": "0.7,0.3", "player_policy_epsilon": "0,0.25",
        "player_simulations": "8,6", "nn_width": 8, "nn_depth": 1, "lr_warmup_steps": 2,
        "lr_schedule": "3:0.5", "value_loss_weight": 2, "playout_cap_full_share": 0.5,
        "playout_cap_fast_simulations": 4, "inference_precision": "mixed",
        "inference_layout": "folded_channels_last",
        "learner_threads": 3, "kickstart_ties": "search", "player_kickstart_depth": "1,2",
        "alphabeta_player": "search,teacher"}
bad = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
if bad: print(bad)
sys.exit(1 if bad else 0)
EOF
check "1. every step records the settings it ran with (learner.jsonl's config: config.json)" \
  python3 - "$run/learner.jsonl" "$run/config.json" <<'EOF'
import json, sys
d = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
c = json.load(open(sys.argv[2]))
bad = [(x["step"], {k: (x.get("config", {}).get(k), v) for k, v in c.items()
                    if x.get("config", {}).get(k) != v}) for x in d if x.get("config") != c]
if bad: print(bad)
sys.exit(0 if d and not bad and c["uct_c"] == 2 else 1)
EOF
# Each step's LibTorch thread counts from step FIRST on (learner.jsonl's threads): the
# learner's LEARNER and every inference thread's INFERENCE, at least one reporting.
thread_counts() {
  python3 - "$1" "$2" "$3" "$4" <<'EOF'
import json, sys
d = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
first, learner, inference = map(int, sys.argv[2:])
bad = [(x["step"], x["threads"]) for x in d if x["step"] >= first and not (
       x["threads"]["learner"] == learner and x["threads"]["inference"] and
       all(n == inference for n in x["threads"]["inference"]))]
if bad: print(bad)
sys.exit(1 if bad else 0)
EOF
}
check "1. the learner's thread count 3, the inference thread's OMP_NUM_THREADS 2" \
  thread_counts "$run/learner.jsonl" 1 3 2
check "1. the prior's distance from the teacher logged per side (2026-10-27): a finite KL, a mass in [0, 1]" \
  python3 - "$run/learner.jsonl" <<'EOF'
import json, math, sys
# A side with no self-play positions in a step (all its games against alpha-beta, possible in
# these short steps) has no statistics there: every side present must carry them, and some
# step must have both sides (2026-10-29: the check failed once on a step without one).
ok, both = True, False
# 2026-10-30: it failed a third time, its log then showing why — a step whose side entries both
# held 0 positions (all its games against alpha-beta): "present" means positions to measure.
for d in map(json.loads, open(sys.argv[1])):
  present = [side for side in ("dwarfs", "trolls")
             if d["by_side"].get(side, {}).get("positions", 0) > 0]
  both |= len(present) == 2
  for side in present:
    s = d["by_side"][side]
    kl, mass = s.get("mean_kl_teacher_prior"), s.get("mean_prior_on_teacher_best")
    good = kl is not None and math.isfinite(kl) and kl >= 0 and mass is not None and 0 <= mass <= 1
    if not good:  # Its cause, for the log (2026-10-29: failed twice under load, not reproduced).
      print(f"step {d['step']} {side}: kl {kl!r} mass {mass!r} positions {s.get('positions')}")
    ok &= good
if not both:
  print("no step with both sides' self-play positions:",
        [(d["step"], sorted(d["by_side"])) for d in map(json.loads, open(sys.argv[1]))])
sys.exit(0 if ok and both else 1)
EOF
check "1. the actors log the kickstarting settings" \
  grep -q "Kickstarting: weight 0.3 (per player 0.7, 0.3), depth 1 (per player 1, 2), temperature 1, ties search" "$run/log-actor-0.txt"
check "1. the actors log the training opponent per side, the teacher as the trolls" \
  grep -q "Training against alpha-beta: share 0.5; as the dwarfs the search at depth 1, as the trolls the teacher at depth 1" "$run/log-actor-0.txt"
check "1. the actors log the playout caps" \
  grep -q "Playout caps: a full search on 0.5 of the moves, else 4 simulations" "$run/log-actor-0.txt"

# 2. Resuming.
actor_lines=$(wc -l < "$run/log-actor-0.txt")
actor_first=$(head -1 "$run/log-actor-0.txt")
learner_lines=$(wc -l < "$run/log-learner.txt")
games_before=$(tail -1 "$run/learner.jsonl" | python3 -c "import json,sys; print(json.load(sys.stdin)['total_trajectories'])")
python3 - "$run/config.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); c["max_steps"] = 3; c["uct_c"] = 1.25
json.dump(c, open(sys.argv[1], "w"), indent=2)
EOF
"$bin/az_trainer" "$run/config.json" > "$tmp/resume.log" 2>&1
check "2. resuming exits 0" [ $? -eq 0 ]
check "2. step 3 follows step 2" [ "$(steps "$run/learner.jsonl")" = "1 2 3" ]
check "2. step 3 records the new settings (uct_c 1.25, max_steps 3: config.json), steps 1 and 2 the old (2, 2)" \
  python3 - "$run/learner.jsonl" "$run/config.json" <<'EOF'
import json, sys
d = {x["step"]: x["config"] for x in map(json.loads, open(sys.argv[1]))}
c = json.load(open(sys.argv[2]))
ok = d[3] == c and (c["uct_c"], c["max_steps"]) == (1.25, 3)
ok &= all((d[s]["uct_c"], d[s]["max_steps"]) == (2, 2) for s in (1, 2))
ok &= all({k: v for k, v in d[s].items() if k not in ("uct_c", "max_steps")} ==
          {k: v for k, v in c.items() if k not in ("uct_c", "max_steps")} for s in (1, 2))
if not ok: print({s: (x["uct_c"], x["max_steps"]) for s, x in d.items()})
sys.exit(0 if ok else 1)
EOF
# The network's rate is make_test_network's 0.001: a warm-up of 2 steps, then 0.5 from 3.
check "2. the learning rate by the schedule (5e-4, 1e-3, 5e-4) and the value-loss weight 2" \
  python3 - "$run/learner.jsonl" <<'EOF'
import json, sys
d = [json.loads(l) for l in open(sys.argv[1])]
rates = [x["learning_rate"] for x in d]
ok = all(abs(a - b) < 1e-12 for a, b in zip(rates, [5e-4, 1e-3, 5e-4])) and len(rates) == 3
ok &= all(x["value_loss_weight"] == 2 for x in d)
if not ok: print(rates)
sys.exit(0 if ok else 1)
EOF
games_after=$(tail -1 "$run/learner.jsonl" | python3 -c "import json,sys; print(json.load(sys.stdin)['total_trajectories'])")
check "2. the total games only grow ($games_before -> $games_after)" [ "$games_after" -gt "$games_before" ]
# Each game is against alpha-beta with probability 0.5: none in 11+ games is 1 in 2,000.
check "2. games against alpha-beta played and counted, over the 3 steps" \
  python3 - "$run/learner.jsonl" <<'EOF'
import json, sys
n = sum(d["vs_alphabeta"]["network_as_dwarfs"]["num"] + d["vs_alphabeta"]["network_as_trolls"]["num"]
        for d in map(json.loads, open(sys.argv[1])))
sys.exit(0 if n > 0 else 1)
EOF
appended() {
  [ "$(wc -l < "$run/log-actor-0.txt")" -gt "$actor_lines" ] &&
    [ "$(head -1 "$run/log-actor-0.txt")" = "$actor_first" ] &&
    [ "$(wc -l < "$run/log-learner.txt")" -gt "$learner_lines" ]
}
check "2. the actors' and the learner's logs are appended to" appended
check "2. ... and the resumed step's batch norms counted both its batches" \
  exact_counts "$run/learner.jsonl" 3
check "2. ... and its learner's thread count still 3 (from config.json)" \
  thread_counts "$run/learner.jsonl" 3 3 2

# 3. Growth, and training on from the grown network.
grown=$tmp/grown
"$bin/az_grow" from="$run:-1" to="$grown" nn_width=12 nn_depth=2 noise=0.01 step=3 \
  positions=40 > "$tmp/grow.json" 2> "$tmp/grow.log"
check "3. az_grow 8 x 1 -> 12 x 2 exits 0 (its checks passed)" [ $? -eq 0 ]

# 3b. Shrink and perturb (2026-12-13): az_grow shrink=0.5 at the source's size.
for v in a:1 b:1 c:2; do
  "$bin/az_grow" from="$run:-1" to="$tmp/shrunk_${v%%:*}" shrink=0.5 seed="${v##*:}" step=3 \
    positions=40 > "$tmp/shrunk_${v%%:*}.json" 2> "$tmp/shrunk_${v%%:*}.log"
done
shrunk_diffs() {
  grep -o '"shrink_value_difference": [^,]*, "shrink_policy_difference": [^,]*' "$1"
}
check "3b. az_grow shrink=0.5 exits 0 (its checks passed) and interpolates parameters" \
  grep -q '"shrunk_parameters": [1-9]' "$tmp/shrunk_a.json"
same_shrunk() {  # The two seed-1 networks alike, and a reading at all.
  local a
  a=$(shrunk_diffs "$tmp/shrunk_a.json")
  [ -n "$a" ] && [ "$a" = "$(shrunk_diffs "$tmp/shrunk_b.json")" ]
}
check "3b. ... the same seed gives the same network" same_shrunk
check "3b. ... another seed another (the control)" \
  [ "$(shrunk_diffs "$tmp/shrunk_a.json")" != "$(shrunk_diffs "$tmp/shrunk_c.json")" ]
check "3b. ... shrink=1 (part 3) interpolates nothing" \
  grep -q '"shrink": 1, "shrunk_parameters": 0' "$tmp/grow.json"
if [ -f "$grown/checkpoint-3.pt" ]; then
  cp "$run/learner.jsonl" "$run/replay_buffer.data" "$grown/"
  cp "$grown/checkpoint-3.pt" "$grown/checkpoint--1.pt"
  cp "$grown/checkpoint-3-optimizer.pt" "$grown/checkpoint--1-optimizer.pt"
  python3 - "$run/config.json" "$grown" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.update(path=sys.argv[2], nn_width=12, nn_depth=2, max_steps=4, graph_def="vpnet.pb",
         devices="/cpu:0", explicit_learning=False,  # One device: the lock alone.
         learner_threads=0)  # The control for part 1's thread counts.
json.dump(c, open(sys.argv[2] + "/config.json", "w"), indent=2)
EOF
  "$bin/az_trainer" "$grown/config.json" > "$tmp/grown.log" 2>&1
  check "3. the trainer resumes from the grown network and exits 0" [ $? -eq 0 ]
  check "3. ... on one device, the learner sharing it: its batch norms counted both batches" \
    exact_counts "$grown/learner.jsonl" 4
  check "3. ... with learner_threads 0 the learner's thread count is OMP_NUM_THREADS's 2" \
    thread_counts "$grown/learner.jsonl" 4 2 2
  check "3. ... and learns step 4 with finite losses" python3 - "$grown/learner.jsonl" <<'EOF'
import json, math, sys
d = [json.loads(l) for l in open(sys.argv[1]) if l.strip()][-1]
sys.exit(0 if d["step"] == 4 and all(math.isfinite(d["loss"][k]) for k in ("policy", "value")) else 1)
EOF
fi

# 4. Distillation into a new structure.
"$bin/az_restructure" from="$run:-1" to="$tmp/restructured" buffer="$run/replay_buffer.data" \
  buffer_size=2048 nn_model=resnet input_planes=1 freeze=copied batch_size=64 eval_every=10 \
  max_batches=20 step=3 \
  > "$tmp/restructure.log" 2>&1
check "4. az_restructure, a new head on the frozen trunk, exits 0 (its checks passed)" [ $? -eq 0 ]
check "4. ... writes the checkpoint" [ -f "$tmp/restructured/checkpoint-3.pt" ]
check "4. ... with finite held-out losses" bash -c \
  "grep -qiE 'held' '$tmp/restructure.log' && ! grep -qiE '\bnan\b|\binf\b' '$tmp/restructure.log'"

# 4. ... and training on with another value-loss weight.
"$bin/az_restructure" from="$run:-1" to="$tmp/value_weight" buffer="$run/replay_buffer.data" \
  buffer_size=2048 nn_model=resnet_conv_policy input_planes=1 copy=all freeze=none \
  learning_rate=0.002 batch_size=64 eval_every=10 max_batches=20 value_loss_weight=4 \
  warmup_batches=20 keep=every > "$tmp/value_weight.jsonl" 2> "$tmp/value_weight.err"
check "4. az_restructure at value-loss weight 4, keep=every, exits 0 (its copy test passed)" \
  [ $? -eq 0 ]
check "4. ... keeps checkpoints 0, 10 and 20" bash -c "for b in 0 10 20; do \
  [ -f '$tmp/value_weight/checkpoint-'\$b.pt ] || exit 1; done"
check "4. ... warm-up, gradient sizes, the weight in the reports and the summary" \
  python3 - "$tmp/value_weight.jsonl" <<'EOF'
import json, math, sys
lines = [json.loads(l) for l in open(sys.argv[1]) if l.strip().startswith("{")]
reports = {d["batches"]: d for d in lines if "batches" in d}
summary = [d for d in lines if d.get("summary")][0]
ok = abs(reports[10]["learning_rate"] - 0.001) < 1e-9 and \
     abs(reports[20]["learning_rate"] - 0.002) < 1e-9
for b in (0, 10, 20):
  g = reports[b]["gradients"]
  ok = ok and all(math.isfinite(g[k]) and g[k] > 0 for k in ("policy", "value")) and \
       abs(g["weighted_value_to_policy"] - 4 * g["value"] / g["policy"]) <= \
       1e-3 * g["weighted_value_to_policy"] + 1e-4
ok = ok and summary["value_loss_weight"] == 4 and summary["keep"] == "every" and \
     summary["last_batches"] == 20 and summary["warmup_batches"] == 20
sys.exit(0 if ok else 1)
EOF

check "4. ... with optimizer=source, exits 0 (its test of the optimizer passed)" bash -c \
  "'$bin/az_restructure' from='$run:-1' to='$tmp/value_weight_source' \
  buffer='$run/replay_buffer.data' buffer_size=2048 nn_model=resnet_conv_policy \
  input_planes=1 copy=all freeze=none learning_rate=0.002 batch_size=64 eval_every=10 \
  max_batches=10 value_loss_weight=4 keep=every optimizer=source \
  > '$tmp/value_weight_source.jsonl' 2> '$tmp/value_weight_source.err' && \
  grep -q '\"optimizer\": \"source\"' '$tmp/value_weight_source.jsonl'"

# 5. A fresh optimizer.
mkdir -p "$tmp/fresh_opt"
"$bin/make_test_network" dir="$tmp/fresh_opt/net" nn_model=resnet_conv_policy input_planes=1 \
  nn_width=8 nn_depth=1 checkpoints=1 > /dev/null 2>&1
"$bin/az_fresh_optimizer" from="$run:-1" to="$tmp/fresh_opt/net" step=5 > "$tmp/fresh_opt.log" 2>&1
check "5. az_fresh_optimizer exits 0 (its checks passed)" [ $? -eq 0 ]

# 6. The batch norms converted.
"$bin/az_batch_norm_convert" from="$run:-1" to="$tmp/converted" \
  buffer="$run/replay_buffer.data" buffer_size=2048 batches=3 batch_size=200 \
  > "$tmp/converted.jsonl" 2> "$tmp/converted.err"
check "6. az_batch_norm_convert exits 0 (its tests passed) and writes the checkpoint" \
  bash -c "[ $? -eq 0 ] && [ -f '$tmp/converted/checkpoint--1.pt' ]"

# 7. The capacity tests.
"$bin/az_dormant_probe" nets="run=$run:-1" buffer="$run/replay_buffer.data" buffer_size=2048 \
  positions=256 batch=64 > "$tmp/dormant.jsonl" 2> "$tmp/dormant.err"
check "7. az_dormant_probe exits 0 (its tests passed) and reports the network and a fresh one" \
  bash -c "[ $? -eq 0 ] && [ \$(grep -c '\"summary\": true' '$tmp/dormant.jsonl') -eq 2 ]"
"$bin/az_plasticity" nets="run=$run:-1,f8=fresh:8,f2=fresh:2" buffer="$run/replay_buffer.data" \
  buffer_size=2048 scratch="$tmp/plasticity" positions=64 batch=32 batches=40 report=20 \
  learning_rate=0.01 > "$tmp/plasticity.jsonl" 2> "$tmp/plasticity.err"
check "7. az_plasticity exits 0 (the wider fresh network fits better) and reports all three" \
  bash -c "[ $? -eq 0 ] && [ \$(grep -c '\"summary\": true' '$tmp/plasticity.jsonl') -eq 3 ]"
"$bin/az_restructure" from="$run:-1" to="$tmp/reset" buffer="$run/replay_buffer.data" \
  buffer_size=2048 nn_model=resnet_conv_policy input_planes=1 copy=none freeze=none \
  batch_size=64 eval_every=10 max_batches=10 > "$tmp/reset.jsonl" 2> "$tmp/reset.err"
check "7. az_restructure copy=none exits 0 from outputs unlike the source's" \
  bash -c "[ $? -eq 0 ] && grep -q 'copy=none: a fresh network' '$tmp/reset.err' && \
    python3 -c \"import re,sys; d=float(re.search(r'values differ from the source.s by (\\S+)', open(sys.argv[1]).read()).group(1)); sys.exit(0 if d > 1e-3 else 1)\" '$tmp/reset.err'"

# 8. The trainer benchmark. KEEP= (2026-11-14): this test's own KEEP=1 must not reach
# bench_trainer.sh, whose KEEP keeps the settings' buffers that the checks below forbid.
KEEP= BIN=$bin BENCH_PROBE='echo 7' "$repo/thud/experiments/bench_trainer.sh" "$run" "$tmp/bench" \
  3,2,1,1,3 3,2,1,1,0 > "$tmp/bench.jsonl" 2> "$tmp/bench.err"
check "8. bench_trainer.sh exits 0" [ $? -eq 0 ]
check "8. ... a line per setting, timed, the thread counts as set; the summary names one" \
  python3 - "$tmp/bench.jsonl" <<'EOF'
import json, sys
lines = [json.loads(l) for l in open(sys.argv[1])]
ok = len(lines) == 3
for r, (learner, inference) in zip(lines[:2], ((3, 1), (1, 1))):
  ok &= (r.get("exit") == 0 and r.get("period", 0) > 0 and r.get("learning", 0) > 0 and
         r.get("waited", -1) >= 0 and r.get("games_taken", 0) > 0 and
         r.get("games_waiting", -1) >= 0 and r.get("bound") in ("learner", "self-play") and
         r["threads"]["learner"] == learner and r["threads"]["inference"] and
         all(n == inference for n in r["threads"]["inference"]) and
         abs(r.get("paused_s", 99)) < 5 and r.get("probe", {}).get("mean") == 7)
ok &= lines[2].get("summary") is True and lines[2].get("timed") == 2 and \
      lines[2].get("fastest") in ("s0", "s1")
if not ok: print(lines)
sys.exit(0 if ok else 1)
EOF
check "8. ... each setting's buffer deleted, its logs kept" bash -c \
  "[ ! -e '$tmp/bench/s0/replay_buffer.data' ] && [ -s '$tmp/bench/s1/log-learner.txt' ]"
KEEP= BIN=$bin "$repo/thud/experiments/bench_trainer.sh" "$run" "$tmp/bench" 3,2,1,1,3 3,2,1,1,0 \
  > "$tmp/bench_again.jsonl" 2>&1
check "8. ... run again, the same results, nothing trained" bash -c \
  "cmp -s '$tmp/bench.jsonl' '$tmp/bench_again.jsonl' && [ ! -e '$tmp/bench/s0/replay_buffer.data' ]"

# 9. The teacher against the search (az_teacher_vs_search, 2026-10-24): on the run's own
# games, with its settings (the teacher at depths 1 and 2, weights 0.7 and 0.3), the
# trainer's own budget and 24 simulations against references of 16 and 32.
"$bin/az_teacher_vs_search" run="$run" step=-1 sims=24 refs=16,32 last=2 max=3 threads=2 batch=2 mixes=0.3,0.7 gumbel=1 \
  inference_threads=1 > "$tmp/teacher_vs_search.jsonl" 2> "$tmp/teacher_vs_search.err"
check "9. az_teacher_vs_search exits 0 (its self-test passed), with the run's teacher" \
  bash -c "[ $? -eq 0 ] && grep -q \"the teacher's depths 1, 2, weights 0.7, 0.3\" '$tmp/teacher_vs_search.err'"
check "9. ... every position each candidate against both references, the uniform one agreeing 1/legal (ties shared); the summaries per side, candidate and reference, the uniform one spread over every legal move, and the references' stability" \
  python3 - "$tmp/teacher_vs_search.jsonl" <<'EOF'
import json, sys
lines = [json.loads(l) for l in open(sys.argv[1])]
rows = [d for d in lines if "position" in d]
summaries = [d for d in lines if d.get("summary") and not d.get("stability")]
stability = [d for d in lines if d.get("stability")]
ok = len(rows) >= 4 and {d["side"] for d in rows} == {"dwarfs", "trolls"}
for d in rows:
  for c in ("visits", "visits24", "completed_q", "teacher", "target", "cq_target", "uniform",
            "gumbel", "gumbel_target", "gumbel_move"):
    for r in (16, 32):
      x = d[f"{c}_ref{r}"]
      ok &= all(0 <= x[k] <= 1 + 1e-9 for k in ("agrees", "mass_on_best", "distance"))
    ok &= abs(d[f"uniform_ref16"]["agrees"] - 1 / d["legal"]) < 1e-3
  for r in (16, 32):  # The move: all its probability on one move.
    x = d[f"gumbel_move_ref{r}"]
    ok &= x["agrees"] in (0, 1) and x["mass_on_best"] == x["agrees"]
ok &= len(summaries) == 2 * 13 * 2 and len(stability) == 2
ok &= all(abs(s["effective_moves"][0] - 1) < 1e-9 for s in summaries
          if s["candidate"] == "gumbel_move")
ok &= all(0 <= d[f"target24_ref{r}"]["distance"] <= 1 + 1e-9 for d in rows for r in (16, 32))
# The search's signals (2026-10-30): in range, and their visits' effective moves those the
# summary reports for the visits (the same root, computed apart).
for d in rows:
  s = d["signals"]
  ok &= 0 <= s["top2_gap"] <= 1 and s["unstable"] in (0, 1) and s["surprise"] >= -1e-9
  ok &= 1 - 1e-9 <= s["moves"] <= d["legal"] + 1e-6 and s["teacher_gap"] >= 0
for side in ("dwarfs", "trolls"):
  m = [d["signals"]["moves"] for d in rows if d["side"] == side]
  v = [s for s in summaries if s["side"] == side and s["candidate"] == "visits" and s["ref"] == 16]
  ok &= abs(sum(m) / len(m) - v[0]["effective_moves"][0]) < 2e-3
# mixes= (2026-10-29): at the run's own weights (0.7 for the dwarfs, 0.3 for the trolls) a mix
# is the target exactly. (The control, that at the other side's weight it is not, is in part 17
# since 2026-11-06: with this run's kickstart_ties=search the teacher's ties are shared by the
# visits, so in an all-tied position the teacher is the visits and every mix the same.)
def row(side, c, r):
  return [s for s in summaries if s["side"] == side and s["candidate"] == c and s["ref"] == r][0]
for r in (16, 32):
  ok &= row("dwarfs", "mix0.70", r)["distance"] == row("dwarfs", "target", r)["distance"]
  ok &= row("trolls", "mix0.30", r)["distance"] == row("trolls", "target", r)["distance"]
ok &= all(s["minus_visits"]["distance"][0] == 0 for s in summaries if s["candidate"] == "visits")
ok &= all(s["effective_moves"][0] >= 1 - 1e-9 for s in summaries)
legal = {side: [d["legal"] for d in rows if d["side"] == side] for side in ("dwarfs", "trolls")}
ok &= all(abs(s["effective_moves"][0] - sum(legal[s["side"]]) / len(legal[s["side"]])) < 1e-3
          for s in summaries if s["candidate"] == "uniform")
# The teacher's best-scored moves (2026-11-14): in range; the uniform policy's top move among
# them by their share and its mass their share; the lines per side (no "summary" key) the
# positions' means. (Their control, the groups az_teacher_stats finds, below.)
best_rows = [d for d in lines if d.get("teacher_best") is True]
ok &= len(best_rows) == 2
for d in rows:
  b = d["teacher_best"]
  ok &= 1 <= b["moves"] <= d["legal"] and abs(b["share"] - b["moves"] / d["legal"]) < 1e-4
  ok &= all(-1e-9 <= x <= 1 + 1e-9 for k in ("prior", "visits", "ref", "teacher", "uniform")
            for x in b[k])
  ok &= abs(b["uniform"][0] - b["share"]) < 1e-4
  ok &= abs(b["uniform"][1] - b["share"]) < 1e-4
  # The moves themselves (2026-11-16): as many as counted, distinct and ascending, and each
  # policy's top_in (MeetBest's, computed apart) recomputed from its top moves and the best ones.
  ok &= b["best_actions"] == sorted(set(b["best_actions"])) and len(b["best_actions"]) == b["moves"]
  for k in ("prior", "visits", "ref", "teacher"):
    t = b["tops"][k]
    ok &= len(t) >= 1 and abs(sum(a in b["best_actions"] for a in t) / len(t) - b[k][0]) < 1e-4
for s in best_rows:
  mine = [d["teacher_best"] for d in rows if d["side"] == s["side"]]
  ok &= s["positions"] == len(mine) > 0
  ok &= abs(s["prior_top_in"][0] - sum(m["prior"][0] for m in mine) / len(mine)) < 1e-3
  ok &= abs(s["ref_mass"][0] - sum(m["ref"][1] for m in mine) / len(mine)) < 1e-3
  ok &= abs(s["best_share"][0] - sum(m["share"] for m in mine) / len(mine)) < 1e-3
if not ok: print(lines[:3], summaries[:2])
sys.exit(0 if ok else 1)
EOF
# The control that the best-scored groups are the teacher's (2026-11-14): az_teacher_stats picks
# the same positions (the same logs, last and even sample) and counts the moves tied for the
# best score by its own code; at each side's depth (the run's 1 for the dwarfs, 2 for the
# trolls) the share must be the same.
for depth in 1 2; do
  "$bin/az_teacher_stats" logs="$run" depth=$depth temperatures=0.25 last=2 max=3 \
    > "$tmp/ties_$depth.jsonl" 2> "$tmp/ties_$depth.err"
done
check "9. the teacher's best-scored moves: their share as az_teacher_stats finds it (the dwarfs at depth 1, the trolls at 2)" \
  python3 - "$tmp/teacher_vs_search.jsonl" "$tmp/ties_1.jsonl" "$tmp/ties_2.jsonl" <<'EOF'
import json, sys
mine = {d["side"]: d["best_share"][0] for d in map(json.loads, open(sys.argv[1]))
        if d.get("teacher_best") is True}
stats = {}
for path, side in ((sys.argv[2], "dwarfs"), (sys.argv[3], "trolls")):
  for d in map(json.loads, open(path)):
    if "best_share" in d and d["side"] == side:
      stats[side] = d["best_share"]
ok = set(mine) == set(stats) == {"dwarfs", "trolls"}
ok = ok and all(abs(mine[s] - stats[s]) < 1e-3 for s in mine)
if not ok: print(mine, stats)
sys.exit(0 if ok else 1)
EOF
# max=6 (2026-11-07; 3 before): with 3 positions a side the controls below once found every
# position alike (the run's games are drawn afresh each time since the actors' seeding fix).
"$bin/az_teacher_vs_search" run="$run" step=-1 refs=16 last=2 max=6 threads=2 batch=2 gumbel=1 \
  considered=1,4 gumbel_scale=0 gumbel_sims=0,12 inference_threads=1 > "$tmp/considered.jsonl" \
  2> "$tmp/considered.err"
check "9. considered=1,4 gumbel_scale=0 gumbel_sims=0,12: exits 0, the candidates named by the count and the budget, each move one-hot; the controls: the counts' measures differ, and the budgets'" \
  python3 - "$tmp/considered.jsonl" $? <<'EOF'
import json, sys
lines = [json.loads(l) for l in open(sys.argv[1])]
rows = [d for d in lines if "position" in d]
summaries = [d for d in lines if d.get("summary") and not d.get("stability")]
names = {s["candidate"] for s in summaries}
ok = sys.argv[2] == "0" and len(rows) >= 4 and len(summaries) == 2 * 18
gumbels = [f"gumbel{m}{n}" for m in (1, 4) for n in ("", "_s12")]
ok &= {g + s for g in gumbels for s in ("", "_target", "_move")} <= names
ok &= "gumbel" not in names
for d in rows:
  for g in gumbels:
    x = d[f"{g}_move_ref16"]
    ok &= x["agrees"] in (0, 1) and x["mass_on_best"] == x["agrees"]
ok &= any(d["gumbel1_ref16"] != d["gumbel4_ref16"] for d in rows)
ok &= any(d["gumbel4_ref16"] != d["gumbel4_s12_ref16"] for d in rows)
if not ok: print(sorted(names), rows[:1])
sys.exit(0 if ok else 1)
EOF
# uct_cs= and ref_uct_c= (2026-11-12): the trainer's search at other exploration weights, and
# the references at another.
own_c=$(python3 -c 'import json, sys; print("%g" % json.load(open(sys.argv[1]))["uct_c"])' "$run/config.json")
"$bin/az_teacher_vs_search" run="$run" step=-1 refs=16 last=2 max=6 threads=1 batch=2 \
  inference_threads=1 uct_cs="$own_c",0.25 > "$tmp/uct.jsonl" 2> "$tmp/uct.err"
uct_status=$?
"$bin/az_teacher_vs_search" run="$run" step=-1 refs=16 last=2 max=6 threads=1 batch=2 \
  inference_threads=1 uct_cs=0.25 ref_uct_c=0.25 > "$tmp/uct_ref.jsonl" 2> "$tmp/uct_ref.err"
uct_ref_status=$?
check "9. uct_cs=$own_c,0.25: exits 0, at the run's own weight the visits and the target exactly; the control, at 0.25 the visits differ; ref_uct_c=0.25 the references alone (the searches alike, the comparisons not)" \
  python3 - "$tmp/uct.jsonl" "$tmp/uct_ref.jsonl" "$own_c" $uct_status $uct_ref_status <<'EOF'
import json, sys
def load(p):
  lines = [json.loads(l) for l in open(p)]
  return (sorted((d for d in lines if "position" in d), key=lambda d: d["position"]),
          [d for d in lines if d.get("summary") and not d.get("stability")])
rows, summaries = load(sys.argv[1])
ref_rows, ref_summaries = load(sys.argv[2])
own = sys.argv[3]  # The run's own uct_c, as given in uct_cs.
names = {s["candidate"] for s in summaries}
ok = sys.argv[4] == "0" and sys.argv[5] == "0" and len(rows) >= 4
ok &= {f"{v}_c{c}" for v in ("visits", "target") for c in (own, "0.25")} <= names
ok &= len(summaries) == 2 * 10 and len(ref_summaries) == 2 * 8
# At the run's own weight the candidates are the run's own search and target, exactly; the
# control: at 0.25 the visits differ from them on some position.
ok &= all(d[f"visits_c{own}_ref16"] == d["visits_ref16"] for d in rows)
ok &= all(d[f"target_c{own}_ref16"] == d["target_ref16"] for d in rows)
ok &= any(d["visits_c0.25_ref16"] != d["visits_ref16"] for d in rows)
# ref_uct_c=0.25: the same searches (their signals and the candidates' spread alike), the
# references not (their comparisons differ on some position).
ok &= len(ref_rows) == len(rows)
ok &= all(a["signals"] == b["signals"] for a, b in zip(rows, ref_rows))
spread = lambda ss: {(s["side"], s["candidate"]): s["effective_moves"] for s in ss}
a, b = spread(summaries), spread(ref_summaries)
ok &= all(a[k] == b[k] for k in b)
ok &= any(x["visits_ref16"] != y["visits_ref16"] for x, y in zip(rows, ref_rows))
if not ok: print(sorted(names), rows[:1], ref_rows[:1])
sys.exit(0 if ok else 1)
EOF
check "9. ... the weights logged" bash -c "grep -q \"uct_c $own_c, the references' $own_c\$\" '$tmp/uct.err' && grep -q \"uct_c $own_c, the references' 0.25\$\" '$tmp/uct_ref.err'"

# 10. The carry-over and the stop between moves.
carry=$tmp/carry
"$bin/make_test_network" dir="$carry" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network (10)"; exit 1; }
carry_run() {  # carry_run MAX_STEPS LOG: the run, fresh or resumed
  if [ -f "$carry/config.json" ]; then
    python3 - "$carry/config.json" "$1" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); c["max_steps"] = int(sys.argv[2])
json.dump(c, open(sys.argv[1], "w"), indent=2)
EOF
    "$bin/az_trainer" "$carry/config.json" > "$2" 2>&1
  else
    # Short battles (10 turns without a capture end one), so that the actors finish games
    # while the last step learns (300 batches): with the default game a battle outlasted it.
    "$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$carry" \
      --game="thud(max_turns_without_capture=10)" \
      --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
      --actors=3 --evaluators=0 --inference_batch_size=2 --inference_threads=1 \
      --max_simulations=8 --replay_buffer_size=2048 --replay_buffer_reuse=4 \
      --train_batch_size=64 --learner_batches=300 --checkpoint_freq=1 --max_steps="$1" \
      > "$2" 2>&1
  fi
}
carry_run 1 "$tmp/carry1.log"
check "10. a run of one step with a long learning step exits 0" [ $? -eq 0 ]
note1=$(cat "$carry/carried_games.txt" 2>/dev/null)
check "10. the learner carried the waiting games: the note ($note1) and its log line" \
  python3 - "$carry" "$note1" <<'EOF'
import re, sys
after, states, games = map(int, sys.argv[2].split())
log = open(sys.argv[1] + "/log-learner.txt").read()
ok = after == 1 and games > 0 and states > 0
ok &= f"Carried {games} games ({states} states) into the buffer after step 1" in log
sys.exit(0 if ok else 1)
EOF
check "10. the actors' games in play ended at the stop (logged as abandoned)" \
  bash -c "cat '$carry'/log-actor-*.txt | grep -q 'abandoned at a stop'"
carry_run 2 "$tmp/carry2.log"
check "10. resumed to step 2: exits 0" [ $? -eq 0 ]
check "10. ... step 2 takes the carried games: its record, the buffer, the collection, the count" \
  python3 - "$carry" "$note1" <<'EOF'
import json, re, sys
d = {r["step"]: r for r in map(json.loads, open(sys.argv[1] + "/learner.jsonl"))}
after, states, games = map(int, sys.argv[2].split())
log = open(sys.argv[1] + "/log-learner.txt").read()
collected = [(int(s), int(g)) for s, g in re.findall(r"Collected +(\d+) states from +(\d+) games", log)]
c_states, c_games = collected[1]  # Step 2's, the resumed run's first.
ok = f"The last run carried {games} games ({states} states)" in log
ok &= d[2]["carried_games"] == games and d[2]["carried_states"] == states
ok &= d[1]["carried_games"] == 0 and d[1]["carried_states"] == 0
ok &= d[2]["total_states"] - d[1]["total_states"] == states + c_states
ok &= c_states + states >= 512 and collected[0][0] >= 512
ok &= d[2]["total_trajectories"] - d[1]["total_trajectories"] == games + c_games
if not ok: print(d[1]["total_states"], d[2]["total_states"], states, collected, games)
sys.exit(0 if ok else 1)
EOF
check "10. ... and the note is the new end's (after step 2), if games waited" \
  bash -c "[ ! -f '$carry/carried_games.txt' ] || [ \"\$(cut -d' ' -f1 '$carry/carried_games.txt')\" = 2 ]"
echo "5 100 3" > "$carry/carried_games.txt"  # The control: a stale note.
carry_run 3 "$tmp/carry3.log"
check "10. ... without a teacher, no teacher distance logged (the control for part 1's)" \
  python3 - "$carry/learner.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
sys.exit(0 if all("mean_kl_teacher_prior" not in d["by_side"][s] for d in rows
                  for s in ("dwarfs", "trolls")) and "mean_kl_visits_prior" in rows[0]["by_side"]["dwarfs"] else 1)
EOF
check "10. the control: a stale note is ignored and removed, step 3 collects its 512" \
  python3 - "$carry" <<'EOF'
import json, re, sys
d = {r["step"]: r for r in map(json.loads, open(sys.argv[1] + "/learner.jsonl"))}
log = open(sys.argv[1] + "/log-learner.txt").read()
collected = [int(s) for s in re.findall(r"Collected +(\d+) states", log)]
ok = "is for step 5, not 2: ignored and removed" in log
ok &= d[3]["carried_games"] == 0 and d[3]["carried_states"] == 0 and collected[2] >= 512
sys.exit(0 if ok else 1)
EOF

# 11. The completed-Q policy target.
cq=$tmp/completed_q
"$bin/make_test_network" dir="$cq" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network (11)"; exit 1; }
"$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$cq" \
  --game="thud(max_turns_without_capture=10)" \
  --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
  --actors=2 --evaluators=0 --inference_batch_size=2 --inference_threads=1 \
  --max_simulations=8 --replay_buffer_size=2048 --replay_buffer_reuse=4 \
  --train_batch_size=64 --learner_batches=2 --checkpoint_freq=1 --max_steps=1 \
  --policy_target=completed_q > "$tmp/completed_q.log" 2>&1
check "11. a run with --policy_target=completed_q exits 0" [ $? -eq 0 ]
check "11. ... finite losses, config.json records it, the actors log it" python3 - "$cq" <<'EOF'
import glob, json, math, sys
d = [json.loads(l) for l in open(sys.argv[1] + "/learner.jsonl")]
ok = len(d) == 1 and all(math.isfinite(d[0]["loss"][k]) for k in ("policy", "value"))
ok &= json.load(open(sys.argv[1] + "/config.json"))["policy_target"] == "completed_q"
ok &= all("Policy target: completed_q" in open(f).read() for f in glob.glob(sys.argv[1] + "/log-actor-*.txt"))
sys.exit(0 if ok else 1)
EOF
check "11. control: part 1's run (visits, the default) logs no policy target" \
  bash -c "! grep -q 'Policy target' '$run'/log-actor-*.txt"

# 12. The Gumbel search (2026-10-29, --gumbel_search; its rules and searches: gumbel_search_test).
gs=$tmp/gumbel
"$bin/make_test_network" dir="$gs" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network (12)"; exit 1; }
"$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$gs" \
  --game="thud(max_turns_without_capture=10)" \
  --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
  --actors=2 --evaluators=1 --inference_batch_size=2 --inference_threads=1 \
  --max_simulations=16 --replay_buffer_size=2048 --replay_buffer_reuse=4 \
  --train_batch_size=64 --learner_batches=2 --checkpoint_freq=1 --max_steps=1 \
  --gumbel_search --gumbel_considered=4 > "$tmp/gumbel.log" 2>&1
check "12. a run with --gumbel_search exits 0" [ $? -eq 0 ]
check "12. ... finite losses, config.json records it, the actors log it" python3 - "$gs" <<'EOF'
import glob, json, math, sys
d = [json.loads(l) for l in open(sys.argv[1] + "/learner.jsonl")]
ok = len(d) == 1 and all(math.isfinite(d[0]["loss"][k]) for k in ("policy", "value"))
c = json.load(open(sys.argv[1] + "/config.json"))
ok &= c["gumbel_search"] is True and c["gumbel_considered"] == 4
ok &= all("Gumbel search: 4 considered actions" in open(f).read()
          for f in glob.glob(sys.argv[1] + "/log-actor-*.txt"))
sys.exit(0 if ok else 1)
EOF
check "12. control: part 1's run (PUCT, the default) logs no Gumbel search" \
  bash -c "! grep -q 'Gumbel search' '$run'/log-actor-*.txt"

# 13. An interrupt while the learner collects.
sig=$tmp/sigint
"$bin/make_test_network" dir="$sig" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network (13)"; exit 1; }
"$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$sig" \
  --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
  --actors=3 --evaluators=0 --inference_batch_size=2 --inference_threads=1 \
  --max_simulations=8 --replay_buffer_size=65536 --replay_buffer_reuse=4 \
  --train_batch_size=64 --checkpoint_freq=1 --max_steps=5 > "$tmp/sigint.log" 2>&1 &
sig_pid=$!
for _ in $(seq 120); do  # Until an actor has played a game (at most 60 s).
  grep -qs 'Actions: ' "$sig"/log-actor-*.txt && break
  sleep 0.5
done
kill -INT "$sig_pid"
sig_ended=0
for _ in $(seq 120); do
  kill -0 "$sig_pid" 2> /dev/null || { sig_ended=1; break; }
  sleep 0.5
done
if [ "$sig_ended" = 1 ]; then
  wait "$sig_pid"
  sig_status=$?
else
  kill -9 "$sig_pid" 2> /dev/null
  wait "$sig_pid" 2> /dev/null
  sig_status=hung
fi
check "13. interrupted while collecting, it exits by itself within 60 s, status 0 (it: $sig_status)" \
  bash -c "[ '$sig_status' = 0 ] && grep -q 'Exiting cleanly' '$tmp/sigint.log'"

# 14. az_relabel.
relabel=$tmp/relabel
"$bin/az_relabel" run="$run" step=-1 out="$relabel" games=6 held_out=3 deep=12,8 share=0.5 \
  threads=2 batch=2 inference_threads=1 > "$tmp/relabel.jsonl" 2> "$tmp/relabel.err"
check "14. az_relabel exits 0 (its self-test and its read-back passed), four buffers" \
  bash -c "[ $? -eq 0 ] && for v in all_low all_deep rand_deep surp_deep; do [ -s '$relabel'/\$v.data ] || exit 1; done"
check "14. ... the picks half of each side, the surprise picks the most surprised; the control: the deep search changes targets (all_low and all_deep differ)" \
  python3 - "$relabel" "$tmp/relabel.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1] + "/positions.jsonl")]
summaries = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
ok = len(rows) > 0 and len(summaries) == 2
for side in ("dwarfs", "trolls"):
  r = [x for x in rows if x["side"] == side]
  k = int(0.5 * len(r) + 0.5)  # As llround: halves away from 0 (Python's round goes to even).
  ok &= sum(x["rand"] for x in r) == k and sum(x["surp"] for x in r) == k
  picked = [x["surprise"] for x in r if x["surp"]]
  left = [x["surprise"] for x in r if not x["surp"]]
  ok &= not picked or not left or min(picked) >= max(left)
ok &= any(x["change"] > 0 for x in rows) and all(x["change"] >= 0 for x in rows)
ok &= all(-1 <= x["value"] <= 1 for x in rows)
if not ok: print([(x["side"], x["rand"], x["surp"], round(x["surprise"], 3)) for x in rows][:12])
sys.exit(0 if ok else 1)
EOF
check "14. ... the control at the bytes: all_low and all_deep differ" \
  bash -c "! cmp -s '$relabel/all_low.data' '$relabel/all_deep.data'"
"$bin/az_relabel" probe=1 run="$run" step=-1 out="$relabel" ref=16 max=3 threads=2 batch=2 \
  inference_threads=1 nets="a=$run:-1,a2=$run:-1,other=$carry:-1" > "$tmp/probe.jsonl" \
  2> "$tmp/probe.err"
check "14. the probe: exits 0; the same network twice paired to exactly 0; the control: another network not" \
  python3 - "$tmp/probe.jsonl" $? <<'EOF'
import json, sys
lines = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
s = {(d["side"], d["net"]): d for d in lines if d.get("summary")}
ok = sys.argv[2] == "0" and len(s) == 6
ok &= all(s[(side, "a2")]["minus_first"]["distance"] == [0, 0, 0] for side in ("dwarfs", "trolls"))
ok &= any(s[(side, "other")]["minus_first"]["distance"][0] != 0 for side in ("dwarfs", "trolls"))
sys.exit(0 if ok else 1)
EOF

# 15. The self-play searches' memory limit.
check "15. part 1's run: config.json records max_memory_mb 10, the default" python3 - "$run/config.json" <<'EOF'
import json, sys
sys.exit(0 if json.load(open(sys.argv[1])).get("max_memory_mb") == 10 else 1)
EOF
# Every side named with positions logs its trees: 0 < median <= max, the collected share SHARE
# (or above 0 with "positive"), the largest tree at least AT_LEAST MB.
trees() {
  python3 - "$1" "$2" "$3" "$4" <<'EOF'
import json, sys
path, sides, share, at_least = sys.argv[1], sys.argv[2].split(","), sys.argv[3], float(sys.argv[4])
ok, seen = True, 0
for d in map(json.loads, open(path)):
  for side in sides:
    s = d["by_side"].get(side, {})
    if s.get("positions", 0) == 0: continue
    seen += 1
    m, x, c = s.get("median_tree_mb"), s.get("max_tree_mb"), s.get("collected_share")
    good = m is not None and x is not None and c is not None and 0 < m <= x and 0 <= c <= 1
    good = good and (c > 0 if share == "positive" else c == float(share)) and x >= at_least
    if not good: print(f"step {d['step']} {side}: median {m!r} max {x!r} collected {c!r}")
    ok &= good
sys.exit(0 if ok and seen else 1)
EOF
}
check "15. part 1's run logs the trees per side, none collected at 10 MB" \
  trees "$run/learner.jsonl" dwarfs,trolls 0 0
mem=$tmp/memory
"$bin/make_test_network" dir="$mem" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network (15)"; exit 1; }
"$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$mem" \
  --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
  --actors=2 --evaluators=0 --inference_batch_size=2 --inference_threads=1 \
  --max_simulations=200 --replay_buffer_size=512 --replay_buffer_reuse=4 \
  --train_batch_size=64 --checkpoint_freq=1 --max_steps=1 --max_memory_mb=1 \
  > "$tmp/memory.log" 2>&1
mem_status=$?
memory_recorded() {
  python3 -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["max_memory_mb"] == 1 else 1)' \
    "$mem/config.json"
}
check "15. the control, a run at 1 MB and 200 simulations, exits 0" [ "$mem_status" -eq 0 ]
check "15. ... config.json records max_memory_mb 1" memory_recorded
check "15. ... its dwarfs' searches collect, their largest tree at the 1 MB limit" \
  trees "$mem/learner.jsonl" dwarfs positive 1.0

# 16. The teacher's finer evaluation.
fine=$tmp/finer
"$bin/make_test_network" dir="$fine" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network (16)"; exit 1; }
finer_run() {  # finer_run DIR LOG EXTRA_FLAGS...
  local dir=$1 log=$2
  shift 2
  "$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$dir" \
    --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
    --actors=2 --evaluators=0 --inference_batch_size=2 --inference_threads=1 \
    --max_simulations=8 --replay_buffer_size=512 --replay_buffer_reuse=4 \
    --train_batch_size=64 --checkpoint_freq=1 --max_steps=1 --kickstart_weight=0.5 \
    --kickstart_depth=2 "$@" > "$log" 2>&1
}
finer_run "$fine" "$tmp/finer.log" --teacher_threat=captures --teacher_threat_weights=0.5,0.25 \
  --kickstart_ties=positional --teacher_terms_weights=0.1,-0.2
check "16. a run with the threat term and positional ties exits 0" [ $? -eq 0 ]
check "16. ... config.json records the three settings" python3 - "$fine/config.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
sys.exit(0 if (c["teacher_threat"], c["teacher_threat_weights"], c["teacher_terms_weights"],
               c["kickstart_ties"]) == ("captures", "0.5,0.25", "0.1,-0.2", "positional") else 1)
EOF
check "16. ... its actors log them" grep -q \
  "finer evaluation: threat captures (weights 0.5,0.25), positional terms 0.1,-0.2" \
  "$fine/log-actor-0.txt"
for bad in "--teacher_threat=scan" "--kickstart_ties=positional" \
           "--teacher_threat=deep --teacher_threat_weights=1"; do
  dir=$tmp/finer_bad_$(echo "$bad" | tr -c 'a-z0-9' '_')
  "$bin/make_test_network" dir="$dir" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
    nn_depth=1 checkpoints=1 > /dev/null 2>&1
  # shellcheck disable=SC2086
  finer_run "$dir" "$dir.log" $bad
  status=$?
  check "16. the control: $bad stops the trainer at its start" \
    test "$status" -ne 0 -a ! -e "$dir/log-actor-0.txt"
done

# 17. The probes that rebuild the trainer's targets apply the run's finer evaluation.
finer_copy=$tmp/run_finer
cp -r "$run" "$finer_copy"
python3 - "$finer_copy/config.json" "$finer_copy" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.update(path=sys.argv[2], kickstart_ties="positional", teacher_threat="captures",
         teacher_threat_weights="0.5,0.25", teacher_terms_weights="0.1,-0.2")
json.dump(c, open(sys.argv[1], "w"), indent=2)
EOF
# temperatures= (2026-11-14): the run's own teacher temperature and 0.1.
own_t=$(python3 -c 'import json, sys; print("%.2f" % json.load(open(sys.argv[1]))["kickstart_temperature"])' "$run/config.json")
for which in plain finer; do
  [ "$which" = plain ] && dir=$run || dir=$finer_copy
  "$bin/az_teacher_vs_search" run="$dir" step=-1 refs=16 last=2 max=3 threads=1 batch=2 \
    mixes=0.3,0.7 temperatures="$own_t",0.1 inference_threads=1 > "$tmp/tvs_$which.jsonl" \
    2> "$tmp/tvs_$which.err"
  echo $? > "$tmp/tvs_$which.status"
  "$bin/az_relabel" run="$dir" step=-1 out="$tmp/relabel_$which" games=6 held_out=3 deep=12,8 \
    share=0.5 threads=1 batch=2 inference_threads=1 > "$tmp/relabel_$which.jsonl" \
    2> "$tmp/relabel_$which.err"
  echo $? > "$tmp/relabel_$which.status"
done
finer_logged() {  # Both probes exit 0 on the finer copy and log its settings.
  local f
  for f in tvs relabel; do
    [ "$(cat "$tmp/${f}_finer.status")" = 0 ] || return 1
    grep -q 'ties positional, threat captures (0.5,0.25), positional terms 0.1,-0.2' \
      "$tmp/${f}_finer.err" || return 1
  done
}
check "17. az_teacher_vs_search and az_relabel on the run with the finer settings: exit 0, and log them" \
  finer_logged
check "17. ... the teacher's policy and the target differ from the plain run's on some position, the search's visits alike on every one (only the teacher changed); a mix at the run's own weight the target exactly, at the other side's not (part 9's control)" \
  python3 - "$tmp/tvs_plain.jsonl" "$tmp/tvs_finer.jsonl" <<'EOF'
import json, sys
rows = [[json.loads(l) for l in open(p) if '"position"' in l] for p in sys.argv[1:]]
ok = len(rows[0]) >= 4 and len(rows[0]) == len(rows[1])
ok &= all(a["visits_ref16"] == b["visits_ref16"] for a, b in zip(*rows))
ok &= any(a["teacher_ref16"] != b["teacher_ref16"] for a, b in zip(*rows))
ok &= any(a["target_ref16"] != b["target_ref16"] for a, b in zip(*rows))
# Part 9's control, here (positional ties are never the visits): on the finer run a mix at the
# run's own weight (0.7 dwarfs, 0.3 trolls) is the target exactly, at the other side's not.
s = {(d["side"], d["candidate"]): d for d in map(json.loads, open(sys.argv[2]))
     if d.get("summary") and not d.get("stability") and d.get("ref") == 16}
for side, own, other in (("dwarfs", "mix0.70", "mix0.30"), ("trolls", "mix0.30", "mix0.70")):
  ok &= s[(side, own)]["distance"] == s[(side, "target")]["distance"]
  ok &= s[(side, other)]["distance"] != s[(side, "target")]["distance"]
if not ok: print(rows[0][:1], rows[1][:1])
sys.exit(0 if ok else 1)
EOF
check "17. temperatures=$own_t,0.1 (2026-11-14): at the run's own temperature the teacher and the target exactly, with its ties shared by the search (the plain run) and by the positional terms (the finer one); the control, at 0.1 the finer run's teacher and target differ on some position" \
  python3 - "$tmp/tvs_plain.jsonl" "$tmp/tvs_finer.jsonl" "$own_t" <<'EOF'
import json, sys
own = sys.argv[3]
ok = True
for path in sys.argv[1:3]:
  rows = [json.loads(l) for l in open(path) if '"position"' in l]
  ok &= len(rows) >= 4
  for d in rows:
    ok &= d[f"teacher_t{own}_ref16"] == d["teacher_ref16"]
    ok &= d[f"target_t{own}_ref16"] == d["target_ref16"]
rows = [json.loads(l) for l in open(sys.argv[2]) if '"position"' in l]
ok &= any(d["teacher_t0.10_ref16"] != d["teacher_ref16"] for d in rows)
ok &= any(d["target_t0.10_ref16"] != d["target_ref16"] for d in rows)
if not ok: print(own, rows[:1])
sys.exit(0 if ok else 1)
EOF
check "17. ... az_relabel's targets differ from the plain run's (the control at the bytes)" \
  bash -c "[ -s '$tmp/relabel_finer/all_low.data' ] && ! cmp -s '$tmp/relabel_plain/all_low.data' '$tmp/relabel_finer/all_low.data'"

# 18. The training opponent's finer evaluation (2026-11-07, --alphabeta_finer) and
# az_opponent_probe on a run's games against the opponent.
finer_flags="--teacher_threat=captures --teacher_threat_weights=0.5,0.25 --kickstart_ties=positional --teacher_terms_weights=0.1,-0.2"
opponent_flags="--alphabeta_share=0.5 --alphabeta_depth=2 --alphabeta_player=teacher --max_steps=3"
for which in on off; do
  dir=$tmp/opponent_$which
  "$bin/make_test_network" dir="$dir" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
    nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network (18)"; exit 1; }
  extra=""
  [ "$which" = on ] && extra=--alphabeta_finer
  # shellcheck disable=SC2086
  finer_run "$dir" "$tmp/opponent_$which.log" $finer_flags $opponent_flags $extra
  echo $? > "$tmp/opponent_$which.status"
done
check "18. runs with the teacher opponent finer and plain exit 0" \
  test "$(cat "$tmp/opponent_on.status")$(cat "$tmp/opponent_off.status")" = 00
check "18. ... config.json records alphabeta_finer (true, and false without the flag)" \
  python3 -c '
import json, sys
on, off = (json.load(open(p)).get("alphabeta_finer") for p in sys.argv[1:])
sys.exit(0 if on is True and off is False else 1)' "$tmp/opponent_on/config.json" \
  "$tmp/opponent_off/config.json"
opponent_logged() {  # The finer run's actors report the opponent's finer evaluation; the plain run's not.
  grep -q "The training opponent's finer evaluation: threat captures (weights 0.5,0.25), positional terms 0.1,-0.2" \
    "$tmp/opponent_on/log-actor-0.txt" || return 1
  ! cat "$tmp/opponent_off"/log-actor-*.txt | grep -q "training opponent's finer"
}
check "18. ... the finer run's actors log the opponent's finer evaluation, the plain run's not (the control)" \
  opponent_logged
check "18. ... both runs play games against it, each game followed by its choices' line" \
  python3 -c '
import glob, sys
ok = True
for d in sys.argv[1:]:
  lines = [l for p in glob.glob(d + "/log-actor-*.txt") for l in open(p)]
  games = sum("Opponent: alphabeta:2 as " in l and "Actions: " in l for l in lines)
  choices = sum("the opponent'"'"'s choices: " in l for l in lines)
  ok &= games > 0 and choices == games
sys.exit(0 if ok else 1)' "$tmp/opponent_on" "$tmp/opponent_off"
for bad in "--alphabeta_player=search,teacher" \
           "--teacher_threat=off --teacher_threat_weights= --kickstart_ties=even --teacher_terms_weights="; do
  dir=$tmp/opponent_bad_$(echo "$bad" | tr -c 'a-z0-9' '_' | cut -c1-40)
  "$bin/make_test_network" dir="$dir" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
    nn_depth=1 checkpoints=1 > /dev/null 2>&1
  # shellcheck disable=SC2086
  finer_run "$dir" "$dir.log" $finer_flags $opponent_flags --alphabeta_finer $bad
  status=$?
  check "18. the control: --alphabeta_finer with $bad stops the trainer at its start" \
    test "$status" -ne 0 -a ! -e "$dir/log-actor-0.txt"
done
# The probe on both runs' games (each actor's first opponent game has it as the trolls, so
# pooled for games of both sides).
probe_logs=$tmp/probe_logs
mkdir -p "$probe_logs"
n=0
for f in "$tmp"/opponent_on/log-actor-*.txt "$tmp"/opponent_off/log-actor-*.txt; do
  cp "$f" "$probe_logs/log-actor-$n.txt"
  n=$((n + 1))
done
probe_settings="teacher_threat=captures teacher_threat_weights=0.5,0.25 teacher_terms=0.1,-0.2 teacher_terms_temperature=0.25"
# shellcheck disable=SC2086
"$bin/az_opponent_probe" logs="$probe_logs" last=20 max=40 depths=2,2 $probe_settings \
  > "$tmp/probe.jsonl" 2> "$tmp/probe.err"
echo $? > "$tmp/probe.status"
"$bin/az_opponent_probe" logs="$probe_logs" last=20 max=40 depths=2,2 teacher_threat=off \
  teacher_threat_weights= teacher_terms= > "$tmp/probe_same.jsonl" 2> "$tmp/probe_same.err"
echo $? >> "$tmp/probe.status"
# shellcheck disable=SC2086
"$bin/sanitized/az_opponent_probe" logs="$probe_logs" last=20 max=6 depths=2,2 \
  $probe_settings > /dev/null 2> "$tmp/probe_sanitized.err"
echo $? >> "$tmp/probe.status"
check "18. az_opponent_probe on the runs' games: exit 0 (also sanitized); per side the plain draw even, the finer one's within its ties, and the finer opponent unlike the plain one somewhere" \
  python3 -c '
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
ok = open(sys.argv[2]).read().split() == ["0", "0", "0"] and len(rows) == 6
by = {(d["side"], d.get("setting", "comparison")): d for d in rows}
differs = False
for side in ("dwarfs", "trolls"):
  p, f, c = by[(side, "plain")], by[(side, "finer")], by[(side, "comparison")]
  ok &= p["positions"] > 10 and p["effective_mean"] == p["tied_mean"]
  ok &= f["effective_mean"] <= f["tied_mean"] + 1e-9
  ok &= c["ms_ratio"][0] > 0 and 0 <= c["finer_in_plain_best"] <= 1
  differs |= c["effective_difference"][0] != 0 or f["tied_mean"] != p["tied_mean"]
ok &= differs
if not ok: print(rows)
sys.exit(0 if ok else 1)' "$tmp/probe.jsonl" "$tmp/probe.status"
check "18. ... the control: with the finer evaluation off both settings choose alike (no difference; the finer move always among the plain one's best)" \
  python3 -c '
import json, sys
c = [d for d in map(json.loads, open(sys.argv[1])) if "comparison" in d]
ok = len(c) == 2 and all(d["effective_difference"] == [0, 0, 0] and d["finer_in_plain_best"] == 1
                         for d in c)
sys.exit(0 if ok else 1)' "$tmp/probe_same.jsonl"

# 19. az_tree_reuse (2026-11-16): what tree reuse would carry into the trainer's self-play
#     searches, on part 1's run at two exploration weights.
for u in 0.05 20; do
  "$bin/az_tree_reuse" run="$run" step=-1 games=2 threads=2 batch=2 inference_threads=1 \
    uct_c=$u > "$tmp/reuse_$u.jsonl" 2> "$tmp/reuse_$u.err"
  echo $? >> "$tmp/reuse.status"
done
check "19. az_tree_reuse: exit 0 at both weights; every search the side's own simulations (8 and 6: the per-side budgets reach it); the carried visits in range — none at a game's first search, the shared tree's from the second on, at most the other side's search, the own tree's from the third on, at most this side's; the summaries the lines' means" \
  python3 - "$tmp/reuse_0.05.jsonl" "$tmp/reuse_20.jsonl" "$tmp/reuse.status" <<'EOF'
import json, sys
ok = open(sys.argv[3]).read().split() == ["0", "0"]
for path in sys.argv[1:3]:
  lines = [json.loads(l) for l in open(path)]
  rows = [d for d in lines if "summary" not in d]
  sums = {d["side"]: d for d in lines if d.get("summary")}
  budget = {"dwarfs": 8, "trolls": 6}
  ok &= len(rows) > 40 and set(sums) == {"dwarfs", "trolls"}
  for d in rows:
    other = "trolls" if d["side"] == "dwarfs" else "dwarfs"
    ok &= d["budget"] == budget[d["side"]] and d["visits"] in (d["budget"], d["budget"] + 1)
    if d["move"] == 0:
      ok &= d["shared"] == -1 and d["own"] == -1
    elif d["move"] == 1:
      ok &= 0 <= d["shared"] <= budget[other] + 1 and d["own"] == -1
    else:
      ok &= 0 <= d["shared"] <= budget[other] + 1 and 0 <= d["own"] <= budget[d["side"]] + 1
  for side, s in sums.items():
    shares = [d["shared"] / d["budget"] for d in rows if d["side"] == side and d["shared"] >= 0]
    ok &= s["searches"] == sum(d["side"] == side for d in rows)
    ok &= abs(s["shared"]["mean"] - sum(shares) / len(shares)) < 1e-3
if not ok: print(lines[:4])
sys.exit(0 if ok else 1)
EOF
check "19. ... the control: at uct_c 0.05 the search concentrates its visits, so both trees carry more after the opening than at 20, on both sides" \
  python3 - "$tmp/reuse_0.05.jsonl" "$tmp/reuse_20.jsonl" <<'EOF'
import json, sys
s = [{d["side"]: d for d in map(json.loads, open(p)) if d.get("summary")} for p in sys.argv[1:]]
ok = all(s[0][side][tree]["after_opening_mean"] > s[1][side][tree]["after_opening_mean"]
         for side in ("dwarfs", "trolls") for tree in ("shared", "own"))
if not ok: print(s)
sys.exit(0 if ok else 1)
EOF

# 20. Tree reuse in the trainer (2026-11-16, --tree_reuse).
# Every side named with positions logs mean_reused_share; WANT "zero" or "positive".
reused() {
  python3 - "$1" "$2" <<'EOF'
import json, sys
ok, seen = True, 0
for d in map(json.loads, open(sys.argv[1])):
  for side in ("dwarfs", "trolls"):
    s = d["by_side"].get(side, {})
    if s.get("positions", 0) == 0: continue
    seen += 1
    m = s.get("mean_reused_share")
    good = m is not None and (m == 0 if sys.argv[2] == "zero" else m > 0)
    if not good: print(f"step {d['step']} {side}: mean_reused_share {m!r}")
    ok &= good
sys.exit(0 if ok and seen else 1)
EOF
}
reuse_off() {
  python3 -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["tree_reuse"] is False else 1)' \
    "$run/config.json" && reused "$run/learner.jsonl" zero
}
check "20. part 1's run: config.json records tree_reuse false, the default; every side logs no visits given" \
  reuse_off
tr=$tmp/tree_reuse
"$bin/make_test_network" dir="$tr" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network (20)"; exit 1; }
"$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$tr" \
  --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
  --actors=2 --evaluators=0 --inference_batch_size=2 --inference_threads=1 \
  --max_simulations=40 --player_simulations=40,20 --replay_buffer_size=512 \
  --replay_buffer_reuse=4 --train_batch_size=64 --checkpoint_freq=1 --max_steps=1 \
  --tree_reuse=true > "$tmp/tree_reuse.log" 2>&1
tr_status=$?
check "20. a run with --tree_reuse exits 0; config.json and every step's config record it" \
  python3 - "$tr_status" "$tr/config.json" "$tr/learner.jsonl" <<'EOF'
import json, sys
ok = sys.argv[1] == "0" and json.load(open(sys.argv[2]))["tree_reuse"] is True
steps = [json.loads(l) for l in open(sys.argv[3])]
ok &= len(steps) >= 1 and all(d["config"]["tree_reuse"] is True for d in steps)
sys.exit(0 if ok else 1)
EOF
check "20. ... both sides' searches given visits from the tree before (mean_reused_share above 0)" \
  reused "$tr/learner.jsonl" positive
"$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$tmp/tree_gumbel" \
  --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
  --actors=2 --evaluators=0 --max_steps=1 --tree_reuse=true --gumbel_search=true \
  > "$tmp/tree_gumbel.log" 2>&1
tg_status=$?
check "20. the control: --tree_reuse with --gumbel_search stops the trainer at its start, before any game" \
  bash -c "[ $tg_status -ne 0 ] && grep -q 'tree_reuse' '$tmp/tree_gumbel.log' && ! grep -q 'Game ' '$tmp/tree_gumbel.log'"

# 21. az_reuse_targets (2026-11-16): tree reuse's targets with and without the reset.
"$bin/az_reuse_targets" run="$run" step=-1 games=3 threads=2 batch=2 inference_threads=1 \
  positions=12 rate=0.5 epsilon=0.25,0.25 uct_c=0.3 refs=30,60 ref_threads=2 \
  > "$tmp/reuse_targets.jsonl" 2> "$tmp/reuse_targets.err"
rt_status=$?
"$bin/az_reuse_targets" run="$run" step=-1 games=2 threads=1 batch=1 inference_threads=1 \
  positions=8 rate=0.5 epsilon=0,0 uct_c=0.3 refs=30 ref_threads=1 \
  > "$tmp/reuse_targets_quiet.jsonl" 2> "$tmp/reuse_targets_quiet.err"
rq_status=$?
check "21. az_reuse_targets: exit 0; every position's eight searches as specified (budgets, visits given, the reset's at most 1 a move), the noise paired by move, the clean priors plain, the references their simulations, the summaries' counts" \
  python3 - "$rt_status" "$tmp/reuse_targets.jsonl" <<'EOF'
import json, sys
ok = sys.argv[1] == "0"
lines = [json.loads(l) for l in open(sys.argv[2])]
rows = [d for d in lines if not d.get("summary")]
sums = {d["side"]: d for d in lines if d.get("summary")}
ok &= len(rows) >= 8 and set(sums) == {"dwarfs", "trolls"}
bad = []
for d in rows:
  b, inh = d["budget"], d["inherited"]["visits"]
  for n in ("noisy", "clean"):
    f, r, z, c = (d[n][k] for k in ("fresh", "reuse", "reset", "control"))
    visited = sum(ch["in"] > 0 for ch in r["children"])
    good = (f["visits"] == b and f["given"] == 0 and r["given"] == inh and
            r["visits"] == inh + b and z["given"] == 1 + visited and z["visits"] == z["given"] + b and
            all(ch["in"] <= 1 for ch in z["children"]) and c["given"] == 0 and c["visits"] == b + inh and
            sum(ch["in"] for ch in r["children"]) == inh - 1)
    for k in ("fresh", "reuse", "reset", "control"):
      kids = d[n][k]["children"]
      good &= sum(ch["n"] for ch in kids) == d[n][k]["visits"] - 1
      good &= d[n][k]["top"] in [ch["a"] for ch in kids if ch["n"] == max(x["n"] for x in kids)]
    if n == "clean":
      good &= all(abs(ch["p"] - ch["p0"]) < 1e-6 for k in d["clean"] for ch in d["clean"][k]["children"])
    else:
      by_move = {}
      for k in d["noisy"]:
        for ch in d["noisy"][k]["children"]:
          by_move.setdefault(ch["a"], set()).add(round(ch["p"], 9))
      good &= all(len(v) == 1 for v in by_move.values())
    if not good: bad.append((d["game"], d["move"], n))
  for ref, x in d["refs"].items():
    if sum(v for _, v in x["visits"]) != int(ref) - 1: bad.append((d["game"], d["move"], ref))
for side, s in sums.items():
  ok &= s["positions"] == sum(d["side"] == side for d in rows) and s["reused_searches"] >= s["positions"]
ok &= not bad
if bad: print(bad[:5])
sys.exit(0 if ok else 1)
EOF
check "21. ... the controls: the reset cuts the inherited visits somewhere, and the noise moves the fresh search's target somewhere" \
  python3 - "$tmp/reuse_targets.jsonl" <<'EOF'
import json, sys
rows = [d for d in map(json.loads, open(sys.argv[1])) if not d.get("summary")]
cut = any(d["noisy"]["reset"]["given"] < d["noisy"]["reuse"]["given"] for d in rows)
target = lambda r: {ch["a"]: ch["n"] for ch in r["children"] if ch["n"] > 0}
moved = any(target(d["noisy"]["fresh"]) != target(d["clean"]["fresh"]) for d in rows)
sys.exit(0 if cut and moved else 1)
EOF
check "21. ... with noise 0 every noisy search is its clean one, move for move (the variants differ by the noise alone)" \
  python3 - "$rq_status" "$tmp/reuse_targets_quiet.jsonl" <<'EOF'
import json, sys
rows = [d for d in map(json.loads, open(sys.argv[2])) if not d.get("summary")]
ok = sys.argv[1] == "0" and len(rows) >= 4
for d in rows:
  for k in ("fresh", "reuse", "reset", "control"):
    a = sorted((ch["a"], ch["n"], ch["p"]) for ch in d["noisy"][k]["children"])
    b = sorted((ch["a"], ch["n"], ch["p"]) for ch in d["clean"][k]["children"])
    ok &= a == b
sys.exit(0 if ok else 1)
EOF
check "21. ... reuse_targets.py reads it: a reading per side and a verdict" \
  bash -c "python3 '$repo/thud/experiments/reuse_targets.py' '$tmp/reuse_targets.jsonl' --boot 100 > '$tmp/reuse_targets.txt' && grep -q '\"readings\"' '$tmp/reuse_targets.txt' && tail -1 '$tmp/reuse_targets.txt' | grep -q '\"verdict\"'"


# 22. The surprise search in the trainer (2026-11-21, --deep_search).
check "22. part 1's run: config.json records deep_search off, the default; no side logs a deep_share" \
  python3 - "$run/config.json" "$run/learner.jsonl" <<'EOF'
import json, sys
ok = json.load(open(sys.argv[1]))["deep_search"] == "off"
for d in map(json.loads, open(sys.argv[2])):
  ok &= all("deep_share" not in s for s in d["by_side"].values())
sys.exit(0 if ok else 1)
EOF
ds=$tmp/deep_search
"$bin/make_test_network" dir="$ds" nn_model=resnet_conv_policy input_planes=1 nn_width=8 \
  nn_depth=1 checkpoints=1 > /dev/null 2>&1 || { echo "FAIL make_test_network (22)"; exit 1; }
deep_run() {  # deep_run DIR LOG EXTRA_FLAGS...
  local dir=$1 log=$2
  shift 2
  "$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$dir" \
    --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
    --actors=2 --evaluators=0 --inference_batch_size=2 --inference_threads=1 \
    --max_simulations=40 --player_simulations=40,20 --replay_buffer_size=512 \
    --replay_buffer_reuse=4 --train_batch_size=64 --checkpoint_freq=1 --max_steps=1 \
    --tree_reuse=true --deep_search=surprise --deep_search_share=0.25 \
    --deep_search_simulations=60,30 --deep_search_window=40 "$@" > "$log" 2>&1
}
deep_run "$ds" "$tmp/deep_search.log"
ds_status=$?
check "22. a run with --deep_search=surprise exits 0; config.json and every step's config record it; the actor log names it" \
  python3 - "$ds_status" "$ds/config.json" "$ds/learner.jsonl" "$ds/log-actor-0.txt" <<'EOF'
import json, sys
c = json.load(open(sys.argv[2]))
ok = sys.argv[1] == "0" and (c["deep_search"], c["deep_search_share"], c["deep_search_simulations"],
                             c["deep_search_window"]) == ("surprise", "0.25", "60,30", 40)
steps = [json.loads(l) for l in open(sys.argv[3])]
ok &= len(steps) >= 1 and all(d["config"]["deep_search"] == "surprise" for d in steps)
ok &= "Deep search: surprise" in open(sys.argv[4]).read()
sys.exit(0 if ok else 1)
EOF
check "22. ... both sides log a deep_share in [0, 1], one above 0; the deepened searches more surprised than the others; the deepening's movement and how far its visits carried where deepened; the reuse's tail logged" \
  python3 - "$ds/learner.jsonl" <<'EOF'
import json, sys
ok, above = True, False
for d in map(json.loads, open(sys.argv[1])):
  for side in ("dwarfs", "trolls"):
    s = d["by_side"][side]
    if s.get("positions", 0) == 0: continue
    share = s.get("deep_share")
    ok &= share is not None and 0 <= share <= 1
    above |= share is not None and share > 0
    if "mean_surprise_deepened" in s and "mean_surprise_other" in s:
      ok &= s["mean_surprise_deepened"] > s["mean_surprise_other"]
    if share:  # The deepening's movement (2026-11-21), logged where searches were deepened.
      ok &= 0 <= s.get("mean_deep_change", -1) <= 1 and 0 <= s.get("deep_top_changed_share", -1) <= 1
      # How far its visits carried with reuse (2026-11-22).
      nxt, own = s.get("deep_reused_next_share", -1), s.get("deep_reused_own_share", -1)
      # (Not ordered here: with alpha-beta games the two shares cover different positions;
      # deep_search_test 5b orders them position by position.)
      ok &= s.get("mean_deep_extra", 0) > 0 and 0 <= own <= 1 and 0 <= nxt <= 1
    else:
      ok &= "mean_deep_change" not in s and "deep_reused_next_share" not in s
    ok &= "p90_reused_share" in s and 0 <= s.get("over_budget_share", -1) <= 1
    if not ok: print(side, s)
sys.exit(0 if ok and above else 1)
EOF
deep_run "$tmp/deep_gumbel" "$tmp/deep_gumbel.log" --tree_reuse=false --gumbel_search=true
dg=$?
deep_run "$tmp/deep_caps" "$tmp/deep_caps.log" --playout_cap_full_share=0.5 \
  --playout_cap_fast_simulations=10
dc=$?
deep_run "$tmp/deep_budget" "$tmp/deep_budget.log" --deep_search_simulations=40,30
db=$?
check "22. the controls: with --gumbel_search, with playout caps, or a deep budget not above the side's own, it stops at its start, before any game" \
  bash -c "[ $dg -ne 0 ] && [ $dc -ne 0 ] && [ $db -ne 0 ] &&
    grep -q 'deep_search: not with gumbel_search' '$tmp/deep_gumbel.log' &&
    grep -q 'deep_search: not with playout caps' '$tmp/deep_caps.log' &&
    grep -q \"deep budget 40 not above its own 40\" '$tmp/deep_budget.log' &&
    ! grep -q 'Game ' '$tmp/deep_gumbel.log' '$tmp/deep_caps.log' '$tmp/deep_budget.log'"

# 23. az_relabel's chains (2026-11-21, the surprise search's experiments E1 and E2).
chain_copy=$tmp/run_chains
cp -r "$run" "$chain_copy"
python3 - "$chain_copy/config.json" "$chain_copy" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
c.update(path=sys.argv[2], tree_reuse=True)
json.dump(c, open(sys.argv[1], "w"), indent=2)
EOF
chains=$tmp/chains
"$bin/az_relabel" run="$chain_copy" step=-1 out="$chains" games=6 held_out=3 window=10 \
  threads=1 batch=1 inference_threads=1 arm1=low:8/6:off arm2=rand:8/6:random:0.5:16/12 \
  arm3=surp:8/6:surprise:0.5:16/12 > "$tmp/chains.jsonl" 2> "$tmp/chains.err"
ch_status=$?
check "23. az_relabel's chains: exit 0 (the read-back passed), a buffer an arm, six summaries, tree reuse logged on" \
  bash -c "[ $ch_status -eq 0 ] && for v in low rand surp; do [ -s '$chains'/\$v.data ] || exit 1; done &&
    [ \$(grep -c '\"summary\": true' '$tmp/chains.jsonl') = 6 ] && [ -s '$chains/held_out.txt' ] &&
    grep -q 'tree reuse on' '$tmp/chains.err'"
check "23. ... low deepens nothing, rand and surp some of each side's searches; surp each position with a threshold exactly when its surprise reached it, the deepened more surprised" \
  python3 - "$chains/positions.jsonl" "$tmp/chains.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
s = {(d["arm"], d["side"]): d for d in map(json.loads, open(sys.argv[2])) if d.get("summary")}
ok = len(rows) > 20
for side in ("dwarfs", "trolls"):
  ok &= s[("low", side)]["deep_share"] == 0
  ok &= all(0 < s[(a, side)]["deep_share"] < 1 for a in ("rand", "surp"))
  d, o = s[("surp", side)]["mean_surprise_deepened"], s[("surp", side)]["mean_surprise_other"]
  ok &= d is not None and o is not None and d > o
ok &= all(r["low"]["d"] == 0 and r["low"]["s"] is None for r in rows)
thresholded = [r["surp"] for r in rows if r["surp"]["t"] is not None]
ok &= len(thresholded) > 10 and all(x["d"] == (x["s"] >= x["t"]) for x in thresholded)
if not ok: print(s)
sys.exit(0 if ok else 1)
EOF
check "23. ... the arms seeded alike: in each game every target before the arm's first deepening is low's exactly; the control: deepening changes targets after it" \
  python3 - "$chains/positions.jsonl" <<'EOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
ok, changed, before = True, False, 0
for arm in ("rand", "surp"):
  deepened = set()
  for r in rows:
    if r["game"] in deepened or r[arm]["d"]:
      deepened.add(r["game"])
      changed |= r[arm]["from_first"] > 0
    else:
      ok &= r[arm]["from_first"] == 0
      before += 1
sys.exit(0 if ok and changed and before > 2 else 1)
EOF
check "23. ... the control at the bytes: low's and surp's buffers differ" \
  bash -c "! cmp -s '$chains/low.data' '$chains/surp.data'"

# 24. The judge in the probe's own pass (2026-11-21, judge_depths= judge_out=).
tvs_judge() {  # tvs_judge NAME EXTRA...
  local name=$1
  shift
  "$bin/az_teacher_vs_search" run="$run" step=-1 refs=16 last=2 max=6 threads=1 batch=2 \
    inference_threads=1 "$@" > "$tmp/tvs_$name.jsonl" 2> "$tmp/tvs_$name.err"
}
tvs_judge judge_same judge_depths=1,2 judge_out="$tmp/judge_same.jsonl"
js=$?
tvs_judge judge_deep judge_depths=2,3 judge_out="$tmp/judge_deep.jsonl"
jd=$?
tvs_judge depths23 depths=2,3
j3=$?
tvs_judge judge_half judge_depths=2,3
jh=$?
check "24. judge_depths: exit 0; a judge line for every position of the probe, its legal moves and its searches' top moves the probe's" \
  python3 - "$js$jd$j3" "$tmp/tvs_judge_deep.jsonl" "$tmp/judge_deep.jsonl" <<'EOF'
import json, sys
rows = lambda p: {(d["side"], d["position"]): d for d in map(json.loads, open(p))
                  if "position" in d and isinstance(d.get("teacher_best"), dict)}
main, judge = rows(sys.argv[2]), rows(sys.argv[3])
ok = sys.argv[1] == "000" and len(main) >= 8 and set(main) == set(judge)
for k in main:
  a, b = main[k]["teacher_best"]["tops"], judge[k]["teacher_best"]["tops"]
  ok &= main[k]["legal"] == judge[k]["legal"] and all(a[f] == b[f] for f in ("prior", "visits", "ref"))
sys.exit(0 if ok else 1)
EOF
check "24. ... at the run's own depths the judge's best moves are the probe's (the plumbing's control); at 2,3 a probe at depths=2,3 alone finds the same best moves, position for position" \
  python3 - "$tmp/tvs_judge_same.jsonl" "$tmp/judge_same.jsonl" "$tmp/judge_deep.jsonl" "$tmp/tvs_depths23.jsonl" <<'EOF'
import json, sys
rows = lambda p: {(d["side"], d["position"]): d["teacher_best"]["best_actions"] for d in map(json.loads, open(p))
                  if "position" in d and isinstance(d.get("teacher_best"), dict)}
same_main, same_judge, deep, alone = map(rows, sys.argv[1:5])
ok = same_main == same_judge and deep == alone and len(deep) >= 8
sys.exit(0 if ok else 1)
EOF
check "24. ... the control: at 2,3 the best moves differ from the run's depths' somewhere" \
  python3 - "$tmp/judge_same.jsonl" "$tmp/judge_deep.jsonl" <<'EOF'
import json, sys
rows = lambda p: {(d["side"], d["position"]): d["teacher_best"]["best_actions"] for d in map(json.loads, open(p))}
a, b = rows(sys.argv[1]), rows(sys.argv[2])
sys.exit(0 if any(a[k] != b[k] for k in a) else 1)
EOF
check "24. ... teacher_absorbed.py judges the probe against its judge file" \
  bash -c "python3 '$repo/thud/experiments/teacher_absorbed.py' judge '$tmp/tvs_judge_deep.jsonl' '$tmp/judge_deep.jsonl' > '$tmp/judge_verdict.txt' 2>&1 && grep -q 'the deeper teacher as the judge' '$tmp/judge_verdict.txt'"
check "24. ... the control: judge_depths without judge_out stops at its start" \
  bash -c "[ $jh -ne 0 ] && grep -q 'judge_depths=D,T and judge_out=FILE go together' '$tmp/tvs_judge_half.err'"


# 25. Late sampling in the trainer (2026-11-23, --late_temperature, --late_temperature_drop).
check "25. part 1's run: config.json records late_temperature 0, the default" \
  python3 -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))["late_temperature"] == 0 else 1)' \
  "$run/config.json"
late_run() {  # late_run DIR LOG EXTRA_FLAGS...
  local dir=$1 log=$2
  shift 2
  "$bin/make_test_network" dir="$dir" nn_model=resnet_conv_policy input_planes=1 \
    nn_width=8 nn_depth=1 checkpoints=1 > /dev/null 2>&1 || return 9
  "$bin/az_trainer" --flagfile="$repo/thud/experiments/az_thud.flags" --path="$dir" \
    --graph_def=vpnet.pb --nn_model=resnet_conv_policy --nn_width=8 --nn_depth=1 \
    --actors=2 --evaluators=0 --inference_batch_size=2 --inference_threads=1 \
    --max_simulations=20 --player_simulations=20,10 --replay_buffer_size=512 \
    --replay_buffer_reuse=4 --train_batch_size=64 --checkpoint_freq=1 --max_steps=1 \
    --late_temperature=0.5 --late_temperature_drop=40 "$@" > "$log" 2>&1
}
late_run "$tmp/late" "$tmp/late.log"
ls_status=$?
check "25. a run with --late_temperature=0.5 --late_temperature_drop=40 exits 0; config.json and every step's config record it; the actor log names it" \
  python3 - "$ls_status" "$tmp/late/config.json" "$tmp/late/learner.jsonl" "$tmp/late/log-actor-0.txt" <<'EOF'
import json, sys
c = json.load(open(sys.argv[2]))
ok = sys.argv[1] == "0" and (c["late_temperature"], c["late_temperature_drop"]) == (0.5, 40)
steps = [json.loads(l) for l in open(sys.argv[3])]
ok &= len(steps) >= 1 and all(d["config"]["late_temperature"] == 0.5 for d in steps)
ok &= "Late sampling: the move drawn from the visits at temperature 0.5 from ply 10 to ply 40" in open(sys.argv[4]).read()
sys.exit(0 if ok else 1)
EOF
late_run "$tmp/late_drop" "$tmp/late_drop.log" --late_temperature_drop=10
ld=$?
late_run "$tmp/late_gumbel" "$tmp/late_gumbel.log" --gumbel_search=true
lg=$?
check "25. the controls: a drop not above temperature_drop, or with --gumbel_search, stops at its start, before any game" \
  bash -c "[ $ld -ne 0 ] && [ $ld -ne 9 ] && [ $lg -ne 0 ] && [ $lg -ne 9 ] &&
    grep -q 'late_temperature_drop' '$tmp/late_drop.log' && grep -q 'gumbel_search' '$tmp/late_gumbel.log' &&
    ! grep -q 'Game ' '$tmp/late_drop.log' '$tmp/late_gumbel.log'"

# 26. The quiet-turn counter's reading (2026-11-26, --counter_game_limit).
counter_recorded() {  # counter_recorded RUN_DIR VALUE PHRASE
  python3 - "$1/config.json" "$1/learner.jsonl" "$1/log-actor-0.txt" "$2" "$3" <<'EOF'
import json, sys
want = sys.argv[4] == "true"
ok = json.load(open(sys.argv[1]))["counter_game_limit"] is want
steps = [json.loads(l) for l in open(sys.argv[2])]
ok &= len(steps) >= 1 and all(d["config"]["counter_game_limit"] is want for d in steps)
ok &= ("The quiet-turn counter read " + sys.argv[5]) in open(sys.argv[3]).read()
sys.exit(0 if ok else 1)
EOF
}
check "26. part 1's run: false (the turns left) in config.json and every step's config; the actor log names it" \
  counter_recorded "$run" false "as the turns left, capped at 100"
late_run "$tmp/counter_old" "$tmp/counter_old.log" --late_temperature=0 \
  --late_temperature_drop=0 --counter_game_limit=true
co=$?
counter_old_ok() {
  [ "$co" -eq 0 ] && counter_recorded "$tmp/counter_old" true "over the game's limit (the old reading)"
}
check "26. control: a run with --counter_game_limit=true exits 0, records true and its actor log names the old reading" \
  counter_old_ok

# 27. The value head's offline test (2026-11-26, az_restructure copy=not_value, freeze=not_value, redo=).
value_head() {  # value_head NAME ARGS...
  local name=$1
  shift
  "$bin/az_restructure" from="$run:-1" to="$tmp/$name" buffer="$run/replay_buffer.data" \
    buffer_size=2048 nn_model=resnet_conv_policy input_planes=1 batch_size=64 eval_every=10 \
    max_batches=30 patience=10 positions_out="$tmp/$name.positions" "$@" \
    > "$tmp/$name.jsonl" 2> "$tmp/$name.err"
}
value_kept() {  # value_kept NAME STRICT: the best by the value loss, the positions written
  python3 - "$tmp/$1.jsonl" "$tmp/$1.positions" "$2" <<'EOF'
import json, math, sys
lines = [json.loads(l) for l in open(sys.argv[1]) if l.strip().startswith("{")]
reports = [d for d in lines if "batches" in d and not d.get("summary")]
summary = [d for d in lines if d.get("summary")][0]
first = reports[0]["held_out"]["value"]
best = min(r["held_out"]["value"] for r in reports)
ok = abs(summary["held_out"]["value"] - best) < 1e-4 and best <= first
ok &= best < first if sys.argv[3] == "1" else True
positions = [json.loads(l) for l in open(sys.argv[2])]
ok &= len(positions) > 0 and all(math.isfinite(p["value"]) and p["side"] in (0, 1) for p in positions)
ok &= all(math.isfinite(summary["held_out"][k]) for k in ("value_dwarfs", "value_trolls"))
sys.exit(0 if ok else 1)
EOF
}
# At 0.0005, as the others (2026-11-27: at the default 0.001 this fresh head failed to improve
# once in four runs — a fresh head can collapse there, as variant C did at the 1045 stop).
value_head vh_new copy=not_value freeze=copied value_filters=4 value_units=32 learning_rate=0.0005
check "27. a new head of 4 x 32 on the frozen trunk and policy head exits 0 (its copy and freeze tests on the policies passed)" \
  [ $? -eq 0 ]
check "27. ... keeps the best by the held-out value loss, below its batch-0 loss; positions_out written" \
  value_kept vh_new 1
check "27. ... its vpnet.pb carries the head's size" grep -q ' value_head 4 32$' "$tmp/vh_new/vpnet.pb"
value_head vh_on copy=all freeze=not_value learning_rate=0.0005
von=$?
vh_on_ok() { [ "$von" -eq 0 ] && value_kept vh_on 0; }
check "27. the run's own head trained on (freeze=not_value) exits 0 and keeps the best by the value loss" \
  vh_on_ok
value_head vh_redo copy=all freeze=not_value redo=0.9 learning_rate=0.0005
vredo=$?
vh_redo_ok() {
  [ "$vredo" -eq 0 ] &&
    grep -q 'redo at tau 0.9: [1-9][0-9]* of 8 hidden units re-initialised' "$tmp/vh_redo.err" &&
    value_kept vh_redo 0
}
check "27. ReDo (redo=0.9) exits 0: its tests passed (only the dormant units changed, the outputs the source's with their outgoing weights zeroed)" \
  vh_redo_ok
value_head vh_bad1 copy=not_value freeze=not_value
b1=$?
value_head vh_bad2 copy=all freeze=copied redo=0.1
b2=$?
check "27. the controls: freeze=not_value without copy=all, and redo= without freeze=not_value, are refused" \
  bash -c "[ $b1 -ne 0 ] && [ $b2 -ne 0 ] && grep -q 'freeze=not_value needs copy=all' '$tmp/vh_bad1.err' && \
    grep -q 'redo= needs' '$tmp/vh_bad2.err'"

# 28. The tactical planes' switch (2026-12-02; thud/PLAN.md #plan-new-planes), as R8 will make
# it: the run's checkpoints widened to the 62 planes by az_widen_run (its tests: each exact in
# float32 and at bfloat16, read back), the originals moved aside, the widened ones and their
# vpnet.pb put in, and the run resumed from its latest checkpoint on the 62 planes; then
# az_restructure input_planes=2 optimizer=source on a network with an optimizer state (its tests:
# one learning step as the source's own, the new channels moving, a fresh optimizer differing).
# The controls: az_widen_run refuses a network without the 50 planes; the optimizer's test fails
# on a source never stepped (its fresh-optimizer control then the same).
tsrc=$tmp/tact_run twide=$tmp/tact_wide told=$tmp/tact_56
cp -r "$run" "$tsrc"
tlast=$(steps "$tsrc/learner.jsonl" | tr ' ' '\n' | tail -1)
"$bin/az_widen_run" from="$tsrc" to="$twide" > "$tmp/widen.out" 2> "$tmp/widen.err"
check "28. az_widen_run widens the run's checkpoints, each exact in float32 and bfloat16 (its tests passed)" \
  [ $? -eq 0 ]
check "28. ... every one, the latest (-1) included" python3 - "$tmp/widen.out" "$tsrc" <<'PY'
import glob, json, sys
d = json.loads(open(sys.argv[1]).read().strip().splitlines()[-1])
n = len([f for f in glob.glob(sys.argv[2] + "/checkpoint-*.pt") if not f.endswith("-optimizer.pt")])
sys.exit(0 if d["checkpoints"] == n and d["first"] == -1 and d["largest_difference"] == 0 and
         d["largest_difference_bfloat16"] == 0 else 1)
PY
mkdir -p "$told"
mv "$tsrc"/checkpoint-* "$told/" && cp "$tsrc/vpnet.pb" "$told/" &&
  mv "$twide"/checkpoint-* "$tsrc/" && cp "$twide/vpnet.pb" "$tsrc/vpnet.pb"
python3 - "$tsrc/config.json" "$tsrc" "$((tlast + 1))" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
c.update(path=sys.argv[2], max_steps=int(sys.argv[3]))
json.dump(c, open(sys.argv[1], "w"), indent=2)
PY
"$bin/az_trainer" "$tsrc/config.json" > "$tmp/tact.log" 2>&1
check "28. the trainer resumes on the 62 planes and exits 0" [ $? -eq 0 ]
check "28. ... and learns step $((tlast + 1)) with finite losses" \
  python3 - "$tsrc/learner.jsonl" "$((tlast + 1))" <<'PY'
import json, math, sys
d = [json.loads(l) for l in open(sys.argv[1]) if l.strip()][-1]
sys.exit(0 if d["step"] == int(sys.argv[2]) and
         all(math.isfinite(d["loss"][k]) for k in ("policy", "value")) else 1)
PY
"$bin/az_restructure" from="$tsrc:$((tlast + 1))" to="$tmp/tact_reload" input_planes=2 copy=all \
  freeze=none max_batches=0 > /dev/null 2> "$tmp/tact_reload.err"
check "28. ... its new checkpoint loads as a network of the 62 planes" [ $? -eq 0 ]
"$bin/az_widen_run" from="$tsrc" to="$tmp/tact_again" > /dev/null 2> "$tmp/tact_again.err"
status=$?
check "28. control: az_widen_run refuses a run already on the 62 planes (not the 50)" \
  bash -c "[ $status -ne 0 ] && grep -q 'does not take the 50 planes' '$tmp/tact_again.err'"
"$bin/make_test_network" dir="$tmp/tact_learnt" nn_model=resnet_conv_policy input_planes=1 \
  nn_width=8 nn_depth=1 checkpoints=1 learn=3 > /dev/null 2>&1
"$bin/az_restructure" from="$tmp/tact_learnt:0" to="$tmp/tact_learnt_62" input_planes=2 \
  copy=all freeze=none max_batches=0 optimizer=source > /dev/null 2> "$tmp/tact_opt.err"
status=$?
check "28. az_restructure input_planes=2 optimizer=source: one step as the source's own, the new channels moving, the control differing" \
  bash -c "[ $status -eq 0 ] && grep -q 'its new channels moved' '$tmp/tact_opt.err'"
"$bin/make_test_network" dir="$tmp/tact_unlearnt" nn_model=resnet_conv_policy input_planes=1 \
  nn_width=8 nn_depth=1 checkpoints=1 > /dev/null 2>&1
"$bin/az_restructure" from="$tmp/tact_unlearnt:0" to="$tmp/tact_unlearnt_62" input_planes=2 \
  copy=all freeze=none max_batches=0 optimizer=source > /dev/null 2> "$tmp/tact_noopt.err"
status=$?
check "28. control: with a source never stepped (no optimizer state) the optimizer's test fails" \
  bash -c "[ $status -ne 0 ] && grep -q 'was not taken over' '$tmp/tact_noopt.err'"

# 29. The capacity probe.
"$bin/az_absorption" self_test=1 > /dev/null 2> "$tmp/abs_self.err"
status=$?
check "29. az_absorption's self test passes" \
  bash -c "[ $status -eq 0 ] && grep -q 'self test: q = t' '$tmp/abs_self.err'"
"$bin/az_absorption" run="$run" step=-1 last=2 max=5 k=4 threads=2 batch=1 inference_threads=1 \
  targets_out="$tmp/abs_targets.jsonl" > "$tmp/abs.jsonl" 2> "$tmp/abs.err"
status=$?
check "29. az_absorption searching exits 0: a line per position, a summary a side, the measures in range" \
  python3 - "$status" "$tmp/abs.jsonl" "$tmp/abs_targets.jsonl" <<'EOF'
import json, math, sys
lines = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
targets = [json.loads(l) for l in open(sys.argv[3]) if l.strip()]
rows = [d for d in lines if not d.get("summary")]
summaries = [d for d in lines if d.get("summary")]
ok = sys.argv[1] == "0" and len(rows) == len(targets) > 4
ok &= sorted(d["side"] for d in summaries) == ["dwarfs", "trolls"]
for d in rows:
  ok &= all(math.isfinite(d[k]) for k in ("gap", "floor", "ce", "plain_kl", "uniform_gap"))
  ok &= abs(d["gap"] - (d["ce"] - d["floor"])) < 1e-4 and d["plain_kl"] > -1e-6
  ok &= d["top"] in (0, 1) and d["value_error"] >= 0 and d["ce"] >= 0
for t in targets:
  ok &= abs(sum(p for _, p in t["target"]) - 1) < 1e-4 and len(t["moves"]) >= 0
sys.exit(0 if ok else 1)
EOF
"$bin/az_absorption" run="$run" step=-1 reference="$tmp/abs_targets.jsonl" threads=2 batch=1 \
  inference_threads=1 > "$tmp/abs_ref.jsonl" 2> "$tmp/abs_ref.err"
status=$?
"$bin/make_test_network" dir="$tmp/abs_other" nn_model=resnet_conv_policy input_planes=1 \
  nn_width=8 nn_depth=1 checkpoints=1 seed=5 > /dev/null 2>&1
"$bin/az_absorption" run="$run" nets="$tmp/abs_other:0" reference="$tmp/abs_targets.jsonl" \
  threads=2 batch=1 inference_threads=1 > "$tmp/abs_other.jsonl" 2> "$tmp/abs_other.err"
other_status=$?
check "29. ... reference= with the same network gives the searching run's CE per position; another network's differs (the control)" \
  python3 - "$status" "$other_status" "$tmp/abs.jsonl" "$tmp/abs_ref.jsonl" "$tmp/abs_other.jsonl" <<'EOF'
import json, sys
def ce(path):
  return {d["i"]: d["ce"] for d in map(json.loads, open(path)) if not d.get("summary")}
search, same, other = ce(sys.argv[3]), ce(sys.argv[4]), ce(sys.argv[5])
ok = sys.argv[1] == "0" and sys.argv[2] == "0" and set(search) == set(same) == set(other)
ok &= max(abs(search[i] - same[i]) for i in search) < 1e-4
ok &= sum(abs(search[i] - other[i]) for i in search) / len(search) > 1e-3
sys.exit(0 if ok else 1)
EOF
"$bin/az_absorption" run="$run" step=-1 k=3 > /dev/null 2>&1
s1=$?
"$bin/az_absorption" run="$run" step=-1 targets_out="$tmp/x.jsonl" reference="$tmp/abs_targets.jsonl" \
  > /dev/null 2>&1
s2=$?
"$bin/az_absorption" run="$run" step=-1 after="2999-01-01 00:00:00" > /dev/null 2> "$tmp/abs_after.err"
s3=$?
check "29. control: refused — an odd K, targets_out with reference, a time after every game" \
  bash -c "[ $s1 -ne 0 ] && [ $s2 -ne 0 ] && [ $s3 -ne 0 ] && grep -q 'No positions' '$tmp/abs_after.err'"
"$bin/az_restructure" from="$run:-1" to="$tmp/converge" buffer="$run/replay_buffer.data" \
  buffer_size=2048 nn_model=resnet_conv_policy input_planes=1 copy=none freeze=none \
  batch_size=32 eval_every=2 patience=1 max_batches=300 learning_rate=0.01 lr_decay=0.1 \
  lr_decays=2 data_share=0.5 > "$tmp/converge.jsonl" 2> "$tmp/converge.err"
status=$?
check "29. az_restructure lr_decay=0.1 lr_decays=2 data_share=0.5: half the positions, the rate lowered twice at its plateaus" \
  python3 - "$status" "$tmp/converge.jsonl" "$tmp/converge.err" <<'EOF'
import json, re, sys
lines = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
m = re.search(r"(\d+) to train on \(data_share 0.5 of (\d+)\)", open(sys.argv[3]).read())
summary = [d for d in lines if d.get("summary")][-1]
ok = sys.argv[1] == "0" and m is not None
# Halves rounded up, as llround does (Python's round() rounds them to even: 296.5 -> 296).
ok &= m and int(m.group(1)) == int(0.5 * int(m.group(2)) + 0.5) == summary["train_positions"]
ok &= summary["data_share"] == 0.5 and summary["decays_done"] == 2
ok &= abs(summary["final_learning_rate"] - 0.0001) < 1e-9
rate, plateaus = 0.01, 0
for d in lines:
  if d.get("plateau"):
    rate /= 10
    plateaus += 1
    ok &= abs(d["learning_rate"] - rate) < 1e-12
  elif "learning_rate" in d and d.get("batches", 0) > 0:
    ok &= abs(d["learning_rate"] - rate) < 1e-12
ok &= plateaus == 2
sys.exit(0 if ok else 1)
EOF
"$bin/az_restructure" from="$run:-1" to="$tmp/converge_x1" buffer="$run/replay_buffer.data" \
  buffer_size=2048 input_planes=1 copy=none freeze=none batch_size=32 eval_every=2 \
  max_batches=4 keep=every lr_decay=0.1 lr_decays=1 > /dev/null 2>&1
s1=$?
"$bin/az_restructure" from="$run:-1" to="$tmp/converge_x2" buffer="$run/replay_buffer.data" \
  buffer_size=2048 input_planes=1 copy=none freeze=none batch_size=32 eval_every=2 \
  max_batches=4 data_share=0 > /dev/null 2>&1
s2=$?
"$bin/az_restructure" from="$run:-1" to="$tmp/converge_x3" buffer="$run/replay_buffer.data" \
  buffer_size=2048 input_planes=1 copy=none freeze=none batch_size=32 eval_every=2 \
  max_batches=4 data_share=1.5 > /dev/null 2>&1
s3=$?
check "29. control: refused — lr_decays with keep=every, data_share 0 and 1.5" \
  bash -c "[ $s1 -ne 0 ] && [ $s2 -ne 0 ] && [ $s3 -ne 0 ]"

finish

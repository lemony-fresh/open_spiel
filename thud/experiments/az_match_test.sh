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

# Tests az_match end to end (thud/experiments/az_match.cc; thud/PLAN.md, the GPU readiness
# checklist), on two small untrained networks (make_test_network: the convolutional head
# with the input planes, width 8, depth 1, a peaked prior), 2 pairs at 4 simulations:
#
#   1. Reproducible: the same match twice plays the same battles (the games files equal).
#   2. The record: each pair's two battles start from the same opening, network A on each
#      side once; the summary's mean pair margin, pairs won / drawn / lost and per-side
#      means are those of the pair lines, and each pair's margin is its battles' sum.
#   3. Self-play's conditions, as documented, "the same battles whichever thread plays
#      them": noise=1,1 and sample_plies=6, each with 1 and 2 threads, play the same
#      battles. Controls: each differs from the match without it, and noise with seed 2
#      from seed 1.
#   4. devices=/cpu:0,/cpu:0 (two copies of each network) plays the default's battles;
#      the control that the option was taken: the summary records the two copies.
#   5. The teacher in A's prior (teacher_mix_a=0,0.5): reproducible, and (the control)
#      different from the match without it. Its arithmetic: teacher_mix_test.
#   6. Players without a network, as documented, the same battles whichever thread:
#      b=alphabeta:1, b=mcts:20 and b=teacher:2 (2026-10-25) with 1 and 2 threads;
#      b=hexparrot:1 too if hexparrot is set up (thud/experiments/perft_reference.py) —
#      skipped, and said so, if not. The control for the teacher's tie-break: another seed
#      plays other battles.
#   7. Simulations by side (side_sims=D,T, 2026-10-27): 4,4 plays the battles of sims=4, in
#      both paths (plain, and self-play's conditions with noise=1,1); the control: 6,2
#      plays other battles, and the summary records it. Per network (side_sims_a=D,T,
#      side_sims_b=D,T, 2026-10-30): 4,4 for both plays the battles of sims=4; the controls:
#      A alone at 6,2 plays other battles than sims=4 and than both at 6,2 (side_sims=6,2),
#      and the summary records it.
#   8. Gumbel searches (gumbel_a=M, gumbel_b=M, 2026-10-29): gumbel_a=4 plays the same battles
#      with 1 and 2 threads, in both paths (plain, and with noise=1,1); the controls: it
#      differs from the match without it, the summary records it, gumbel_scale_a=0 plays
#      other battles than scale 1, and gumbel_b=4 others than gumbel_a=4. That A searches the
#      Gumbel way: with one action considered and no noise every simulation goes to the
#      prior's best, which it then plays whatever the budget, so sims_a=4 and sims_a=12 play
#      the same battles (PUCT's would differ); the control: with 4 considered they differ.
#      Not distinguished here: the halving's winner (GumbelAction, tested in
#      gumbel_search_test) from the most visited child, which A would play otherwise.
#      gumbel_b against a player without a network is refused.
#   9. The teacher's finer evaluation (b=teacher:2 with teacher_threat=captures,
#      teacher_threat_weights=0.5 and teacher_terms=0.1,-0.2; 2026-11-04): the same battles
#      with 1 and 2 threads; the controls: each setting alone plays other battles than the
#      plain teacher:2, and a threat without weights is refused.
#  10. Each network's exploration weight and untried-move reduction (uct_c_a, uct_c_b,
#      reduction_a, reduction_b, uct_c, reduction; 2026-11-11): the defaults given
#      explicitly (2 and 0.2) play the default's battles, in both paths (plain, and with
#      noise=1,1); the controls: uct_c_a=0.5 and reduction_a=0.6 each play other battles
#      (in both paths), the summary records them, and uct_c=0.5 (both networks) plays
#      other battles than A alone.
#  11. Each network's inference layout (layout_a, layout_b; 2026-11-11): channels_last for
#      both plays the default's battles (the same function, bit for bit in float32:
#      layout_test) and the summary records it; folded_channels_last with noise=1,1 runs and
#      is recorded; the control that the option reaches the network: an unknown layout is
#      refused.
#  12. The teacher's depth a side (b=teacher:D,T, the dwarfs' first; 2026-11-14):
#      teacher:2,2 plays teacher:2's battles; teacher:2,3 plays teacher:2's battles where
#      the teacher has the dwarfs, and (the control that the trolls' depth was taken, and
#      for the right side) other battles where it has the trolls; teacher:3,2 the reverse.
#      Malformed specs are refused with the usage (std::stoi had read teacher:5,6 as 5).
#  13. Root noise's ε per player and late sampling (2026-11-24; thud/PLAN.md
#      #plan-dwarf-noise): noise_epsilon=0.25,0.25 plays the battles of one value (0.25);
#      0.25,0 those of noise=1,0 and 0,0.25 those of noise=0,1 (the first value the dwarfs',
#      the second the trolls'; ε 0 no noise); the control: 0.25,0.1 plays other battles than
#      0.25,0.25 (the trolls' value reaches their searches, the same noise drawn). Late
#      sampling: late_temperature=1 to ply 200 plays the battles of sample_plies=200 (the
#      visits at temperature 1, the same random numbers); with 1 and 2 threads the same
#      battles; each battle's first 6 plies those of sample_plies=6 alone (nothing drawn
#      before it); the controls: it plays other battles than sample_plies=6 alone, and 0.25
#      other battles than 1 (the temperature applied); the summary records it; late_plies not
#      above sample_plies, and late sampling with a Gumbel search, are refused.
#  14. The quiet-turn counter's reading (2026-11-26; thud/PLAN.md #plan-new-planes, the
#      counter): counter=turns_left plays the default's battles, unrecorded; at the game's
#      limit of 200 the controls — counter=game_limit plays other battles (the old reading
#      reaches the networks), counter_a=game_limit alone other battles than both (each
#      network's own), the summary recording both readings; at a limit of 100
#      (self-play's) counter=game_limit plays turns_left's battles (the two the same there,
#      bit for bit); an unknown reading is refused.
#
#   thud/experiments/az_match_test.sh [BIN_DIR]    # default build-tests/bin
#
# Exits non-zero on any failure.

set -uo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
bin=${1:-$repo/build-tests/bin}
tmp=$(mktemp -d "${TMPDIR:-/tmp}/az_match_test.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
failures=0

check() {  # check DESCRIPTION COMMAND...
  local what=$1
  shift
  if "$@"; then echo "PASS $what"; else echo "FAIL $what"; failures=$((failures + 1)); fi
}
# Battles are written as they finish, in another order with more threads: compared sorted.
same() { cmp -s <(sort "$tmp/$1.games") <(sort "$tmp/$2.games"); }
differ() { ! same "$@"; }

for net in a:1 b:5; do
  "$bin/make_test_network" dir="$tmp/${net%%:*}" nn_model=resnet_conv_policy input_planes=1 \
    nn_width=8 nn_depth=1 checkpoints=1 seed="${net##*:}" policy_scale=5 > /dev/null 2>&1 ||
    { echo "FAIL make_test_network"; exit 1; }
done

match() {  # match NAME ARGS...: A against B unless ARGS give b=
  local name=$1
  shift
  local b="b=$tmp/b:0"
  for arg in "$@"; do [[ $arg == b=* ]] && b=$arg; done
  OMP_NUM_THREADS=1 "$bin/az_match" a="$tmp/a:0" "$b" sims=4 pairs=2 opening=4 threads=1 \
    hexparrot_player="$repo/thud/experiments/hexparrot_player.py" \
    batch=1 untried=sibling_mean_minus_reduction "$@" games="$tmp/$name.games" \
    > "$tmp/$name.jsonl" 2> "$tmp/$name.err" || {
    echo "FAIL az_match $name exited non-zero:"; tail -3 "$tmp/$name.err"
    failures=$((failures + 1)); return 1
  }
  [ -s "$tmp/$name.games" ] ||
    { echo "FAIL az_match $name wrote no games"; failures=$((failures + 1)); return 1; }
}

match base && match base_again || exit 1
check "1. the same match twice plays the same battles" same base base_again

check "2. the record: openings shared within a pair, A on each side once, the summary's \
numbers those of the pair lines" python3 - "$tmp/base.jsonl" "$tmp/base.games" <<'EOF'
import json, sys
lines = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
pairs = [l for l in lines if not l.get("summary")]
summary = [l for l in lines if l.get("summary")][0]
games = [json.loads(l) for l in open(sys.argv[2]) if l.strip()]
ok = len(pairs) == summary["pairs"] == 2 and len(games) == 4
by_pair = {}
for g in games:
  by_pair.setdefault(g["pair"], []).append(g)
for p, (x, y) in by_pair.items():
  ok &= x["actions"][:4] == y["actions"][:4] and {x["a_player"], y["a_player"]} == {0, 1}
margins = {p["pair"]: p["a_pair_margin"] for p in pairs}
for p, battles in by_pair.items():
  ok &= abs(sum(b["a_margin"] for b in battles) - margins[p]) < 1e-9
mean = sum(margins.values()) / len(margins)
ok &= abs(summary["a_mean_pair_margin"] - mean) < 0.006
ok &= summary["a_pairs_won"] == sum(m > 0 for m in margins.values())
ok &= summary["drawn"] == sum(m == 0 for m in margins.values())
ok &= summary["lost"] == sum(m < 0 for m in margins.values())
for side, player in (("dwarfs", 0), ("trolls", 1)):
  m = [g["a_margin"] for g in games if g["a_player"] == player]
  ok &= abs(summary[f"a_mean_as_{side}"] - sum(m) / len(m)) < 0.006
sys.exit(0 if ok else 1)
EOF

for opt in noise=1,1 sample_plies=6; do
  n=${opt%%=*}
  match "${n}_1" "$opt" && match "${n}_2" "$opt" threads=2 || continue
  check "3. $opt: 1 and 2 threads play the same battles" same "${n}_1" "${n}_2"
  check "3. control: $opt differs from the match without it" differ "${n}_1" base
done
match noise_seed2 noise=1,1 seed=2 &&
  check "3. control: noise with seed 2 differs from seed 1" differ noise_seed2 noise_1

match devices devices=/cpu:0,/cpu:0 && {
  check "4. devices=/cpu:0,/cpu:0 plays the default's battles" same devices base
  check "4. control: the summary records the two copies" \
    grep -q '"devices": "/cpu:0,/cpu:0"' "$tmp/devices.jsonl"
}

match teacher teacher_mix_a=0,0.5 && match teacher_again teacher_mix_a=0,0.5 && {
  check "5. teacher_mix_a=0,0.5: reproducible" same teacher teacher_again
  check "5. control: teacher_mix_a=0,0.5 differs from the match without it" differ teacher base
}

opponents="alphabeta:1 mcts:20 teacher:2"
if python3 -c "import sys; sys.path.insert(0, '$repo/thud/experiments'); import perft_reference as r; r.load_hexparrot(r.DEFAULT_HEXPARROT)" \
    > /dev/null 2>&1; then
  opponents="$opponents hexparrot:1"
else
  echo "SKIP 6. b=hexparrot:1 — hexparrot is not set up here (perft_reference.py)"
fi
for o in $opponents; do
  n=${o%%:*}
  match "${n}_1" "b=$o" && match "${n}_2" "b=$o" threads=2 &&
    check "6. b=$o: 1 and 2 threads play the same battles" same "${n}_1" "${n}_2"
done

match teacher_seed2 b=teacher:2 seed=2 &&
  check "6. control: b=teacher:2 with seed 2 plays other battles (its ties drawn by the seed)" \
    differ teacher_1 teacher_seed2

fine="teacher_threat=captures teacher_threat_weights=0.5 teacher_terms=0.1,-0.2"
# shellcheck disable=SC2086
match finer_1 b=teacher:2 $fine && match finer_2 b=teacher:2 $fine threads=2 &&
  check "9. the finer teacher: 1 and 2 threads play the same battles" same finer_1 finer_2
match finer_threat b=teacher:2 teacher_threat=captures teacher_threat_weights=0.5 &&
  check "9. control: the threat term alone plays other battles than teacher:2" \
    differ finer_threat teacher_1
match finer_terms b=teacher:2 teacher_terms=0.1,-0.2 &&
  check "9. control: the positional terms alone play other battles than teacher:2" \
    differ finer_terms teacher_1
check "9. control: a threat without weights is refused" \
  bash -c "! '$bin/az_match' a='$tmp/a:0' b=teacher:2 teacher_threat=scan sims=4 pairs=1 > /dev/null 2>&1"

match side44 side_sims=4,4 && check "7. side_sims=4,4 plays the battles of sims=4" same side44 base
match side44_noise side_sims=4,4 noise=1,1 &&
  check "7. ... and with noise=1,1 (self-play's conditions) those of noise=1,1" \
    same side44_noise noise_1
match side62 side_sims=6,2 && {
  check "7. control: side_sims=6,2 plays other battles" differ side62 base
  check "7. control: the summary records side_sims [6, 2]" \
    grep -q '"side_sims": \[6, 2\]' "$tmp/side62.jsonl"
}
match side44_ab side_sims_a=4,4 side_sims_b=4,4 &&
  check "7. side_sims_a=4,4 side_sims_b=4,4 plays the battles of sims=4" same side44_ab base
match side62_a side_sims_a=6,2 && {
  check "7. control: A alone at side_sims_a=6,2 plays other battles than sims=4" differ side62_a base
  check "7. control: ... and than both networks at side_sims=6,2" differ side62_a side62
  check "7. control: the summary records side_sims_a [6, 2]" \
    grep -q '"side_sims_a": \[6, 2\]' "$tmp/side62_a.jsonl"
}

match gumbel_1 gumbel_a=4 && match gumbel_2 gumbel_a=4 threads=2 && {
  check "8. gumbel_a=4: 1 and 2 threads play the same battles" same gumbel_1 gumbel_2
  check "8. control: gumbel_a=4 differs from the match without it" differ gumbel_1 base
  check "8. control: the summary records gumbel_a [4, 1]" \
    grep -q '"gumbel_a": \[4, 1\]' "$tmp/gumbel_1.jsonl"
}
match gumbel_noise_1 gumbel_a=4 noise=1,1 && match gumbel_noise_2 gumbel_a=4 noise=1,1 threads=2 &&
  check "8. gumbel_a=4 with noise=1,1: 1 and 2 threads play the same battles" \
    same gumbel_noise_1 gumbel_noise_2
match gumbel_scale0 gumbel_a=4 gumbel_scale_a=0 &&
  check "8. control: gumbel_scale_a=0 plays other battles than scale 1" differ gumbel_scale0 gumbel_1
match gumbel_b gumbel_b=4 &&
  check "8. control: gumbel_b=4 plays other battles than gumbel_a=4" differ gumbel_b gumbel_1
match gumbel_m1_s4 gumbel_a=1 gumbel_scale_a=0 sims_a=4 sims_b=4 &&
  match gumbel_m1_s12 gumbel_a=1 gumbel_scale_a=0 sims_a=12 sims_b=4 &&
  check "8. one action considered, no noise: A plays the prior's best at 4 and 12 simulations" \
    same gumbel_m1_s4 gumbel_m1_s12
match gumbel_m4_s4 gumbel_a=4 gumbel_scale_a=0 sims_a=4 sims_b=4 &&
  match gumbel_m4_s12 gumbel_a=4 gumbel_scale_a=0 sims_a=12 sims_b=4 &&
  check "8. control: with 4 considered, 4 and 12 simulations play other battles" \
    differ gumbel_m4_s4 gumbel_m4_s12
check "8. gumbel_b against b=alphabeta:1 is refused" bash -c "! OMP_NUM_THREADS=1 \
  '$bin/az_match' a='$tmp/a:0' b=alphabeta:1 sims=4 pairs=1 gumbel_b=4 > /dev/null 2>&1"

match search_defaults uct_c_a=2 uct_c_b=2 reduction_a=0.2 reduction_b=0.2 && {
  check "10. uct_c and reduction at their defaults, given: the default's battles" \
    same search_defaults base
  check "10. ... and the summary records nothing for them" \
    bash -c "! grep -q '\"uct_c_a\"' '$tmp/search_defaults.jsonl'"
}
match search_defaults_noise uct_c=2 reduction=0.2 noise=1,1 &&
  check "10. ... and with noise=1,1 those of noise=1,1" same search_defaults_noise noise_1
match uct_a uct_c_a=0.5 && {
  check "10. control: uct_c_a=0.5 plays other battles" differ uct_a base
  check "10. control: the summary records uct_c_a 0.5" \
    grep -q '"uct_c_a": 0.5, "uct_c_b": 2, "reduction_a": 0.2, "reduction_b": 0.2' \
    "$tmp/uct_a.jsonl"
}
match uct_a_noise uct_c_a=0.5 noise=1,1 &&
  check "10. control: uct_c_a=0.5 with noise=1,1 plays other battles than noise=1,1" \
    differ uct_a_noise noise_1
match uct_both uct_c=0.5 &&
  check "10. control: uct_c=0.5 (both networks) plays other battles than A alone" \
    differ uct_both uct_a
match reduction_a reduction_a=0.6 && {
  check "10. control: reduction_a=0.6 plays other battles" differ reduction_a base
  check "10. control: the summary records reduction_a 0.6" \
    grep -q '"reduction_a": 0.6, "reduction_b": 0.2' "$tmp/reduction_a.jsonl"
}
match reduction_a_noise reduction_a=0.6 noise=1,1 &&
  check "10. control: reduction_a=0.6 with noise=1,1 plays other battles than noise=1,1" \
    differ reduction_a_noise noise_1

match layout_cl layout_a=channels_last layout_b=channels_last && {
  check "11. channels_last for both: the default's battles" same layout_cl base
  check "11. ... and the summary records it" \
    grep -q '"layout_a": "channels_last", "layout_b": "channels_last"' "$tmp/layout_cl.jsonl"
}
match layout_both layout_a=folded_channels_last layout_b=folded_channels_last noise=1,1 &&
  check "11. folded_channels_last with noise=1,1 runs, and the summary records it" \
    grep -q '"layout_a": "folded_channels_last", "layout_b": "folded_channels_last"' \
    "$tmp/layout_both.jsonl"
check "11. control: an unknown layout is refused" bash -c "! OMP_NUM_THREADS=1 \
  '$bin/az_match' a='$tmp/a:0' b='$tmp/b:0' sims=4 pairs=1 layout_a=bogus > /dev/null 2>&1"

# The battles where network A has the side A_PLAYER (0 the dwarfs), so the teacher the other.
side_battles() { grep "\"a_player\": $2," "$tmp/$1.games" | sort; }  # NAME A_PLAYER
same_side() {  # NAME NAME A_PLAYER: equal, and not empty
  [ -n "$(side_battles "$1" "$3")" ] && cmp -s <(side_battles "$1" "$3") <(side_battles "$2" "$3")
}
differ_side() { [ -n "$(side_battles "$1" "$3")" ] && ! same_side "$@"; }
match teacher22 b=teacher:2,2 &&
  check "12. b=teacher:2,2 plays teacher:2's battles" same teacher22 teacher_1
match teacher23 b=teacher:2,3 && {
  check "12. b=teacher:2,3: the teacher's dwarfs play teacher:2's battles" \
    same_side teacher23 teacher_1 1
  check "12. control: b=teacher:2,3: the teacher's trolls play other battles" \
    differ_side teacher23 teacher_1 0
}
match teacher32 b=teacher:3,2 && {
  check "12. b=teacher:3,2: the teacher's trolls play teacher:2's battles" \
    same_side teacher32 teacher_1 0
  check "12. control: b=teacher:3,2: the teacher's dwarfs play other battles" \
    differ_side teacher32 teacher_1 1
}
for spec in teacher:2,3,4 teacher:2, teacher:2x alphabeta:2,3; do
  check "12. b=$spec is refused with the usage" bash -c "OMP_NUM_THREADS=1 '$bin/az_match' \
    a='$tmp/a:0' b='$spec' sims=4 pairs=1 2>&1 > /dev/null | grep -q 'KIND:N'"
done

match eps_both noise=1,1 noise_epsilon=0.25,0.25 &&
  check "13. noise_epsilon=0.25,0.25 plays the battles of one value, 0.25" same eps_both noise_1
match eps_dwarfs noise=1,1 noise_epsilon=0.25,0 && match noise_10 noise=1,0 &&
  check "13. noise_epsilon=0.25,0 plays the battles of noise=1,0 (the second value the trolls')" \
    same eps_dwarfs noise_10
match eps_trolls noise=1,1 noise_epsilon=0,0.25 && match noise_01 noise=0,1 &&
  check "13. noise_epsilon=0,0.25 plays the battles of noise=0,1 (the first value the dwarfs')" \
    same eps_trolls noise_01
match eps_mixed noise=1,1 noise_epsilon=0.25,0.1 &&
  check "13. control: noise_epsilon=0.25,0.1 plays other battles than 0.25,0.25" \
    differ eps_mixed eps_both
first_plies() {  # first_plies GAMES N: each battle's first N plies, by pair and side
  python3 -c '
import json, sys
for g in sorted(map(json.loads, open(sys.argv[1])), key=lambda g: (g["pair"], g["a_player"])):
  print(g["pair"], g["a_player"], g["actions"][:int(sys.argv[2])])' "$1" "$2"
}
match late_1 sample_plies=6 late_temperature=1 late_plies=200 &&
  match late_2 sample_plies=6 late_temperature=1 late_plies=200 threads=2 &&
  match sample_200 sample_plies=200 && {
  check "13. late_temperature=1 to ply 200 plays the battles of sample_plies=200" \
    same late_1 sample_200
  check "13. late sampling: 1 and 2 threads play the same battles" same late_1 late_2
  check "13. control: late sampling plays other battles than sample_plies=6 alone" \
    differ late_1 sample_plies_1
  first_plies "$tmp/late_1.games" 6 > "$tmp/late_1.first"
  first_plies "$tmp/sample_plies_1.games" 6 > "$tmp/sample_plies_1.first"
  check "13. late sampling: each battle's first 6 plies those of sample_plies=6 alone" \
    bash -c '[ "$(wc -l < "$1")" = 4 ] && cmp -s "$1" "$2"' _ \
    "$tmp/late_1.first" "$tmp/sample_plies_1.first"
  check "13. the summary records late sampling" \
    grep -q '"late_temperature": 1, "late_plies": 200' "$tmp/late_1.jsonl"
}
match late_cold sample_plies=6 late_temperature=0.25 late_plies=200 &&
  check "13. control: late_temperature=0.25 plays other battles than 1" differ late_cold late_1
check "13. late_plies not above sample_plies is refused" bash -c "! OMP_NUM_THREADS=1 \
  '$bin/az_match' a='$tmp/a:0' b='$tmp/b:0' sims=4 pairs=1 sample_plies=6 late_temperature=1 \
  late_plies=6 > /dev/null 2>&1"
check "13. late sampling with a Gumbel search is refused" bash -c "! OMP_NUM_THREADS=1 \
  '$bin/az_match' a='$tmp/a:0' b='$tmp/b:0' sims=4 pairs=1 gumbel_a=4 late_temperature=1 \
  late_plies=20 > /dev/null 2>&1"

match counter_tl counter=turns_left && {
  check "14. counter=turns_left plays the default's battles" same counter_tl base
  check "14. counter=turns_left, the default, is not recorded" \
    bash -c '! grep -q counter_a "$1"' _ "$tmp/counter_tl.jsonl"
}
match counter_old counter=game_limit && {
  check "14. control: counter=game_limit plays other battles at the limit of 200" \
    differ counter_old base
  check "14. the summary records counter=game_limit" \
    grep -q '"counter_a": "game_limit", "counter_b": "game_limit"' "$tmp/counter_old.jsonl"
}
match counter_a_old counter_a=game_limit && {
  check "14. control: counter_a=game_limit alone plays other battles than turns_left for both" \
    differ counter_a_old base
  check "14. control: counter_a=game_limit alone plays other battles than game_limit for both" \
    differ counter_a_old counter_old
  check "14. the summary records each network's reading" \
    grep -q '"counter_a": "game_limit", "counter_b": "turns_left"' "$tmp/counter_a_old.jsonl"
}
match counter_100_new 'game=thud(max_turns_without_capture=100)' &&
  match counter_100_old 'game=thud(max_turns_without_capture=100)' counter=game_limit &&
  check "14. at the limit of 100 counter=game_limit plays turns_left's battles" \
    same counter_100_old counter_100_new
check "14. an unknown reading is refused" bash -c "! OMP_NUM_THREADS=1 '$bin/az_match' \
  a='$tmp/a:0' b='$tmp/b:0' sims=4 pairs=1 counter=turns > /dev/null 2>&1"

if [ "$failures" -eq 0 ]; then echo "ALL PASSED"; else echo "$failures FAILED"; fi
[ "$failures" -eq 0 ]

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
# The test of thud/pull_results.sh (thud/PLAN.md #plan-machine-switch, H6), between local
# folders (rsync treats a local SOURCE as it does HOST:FOLDER, but for the transport):
#   1. --once: the named paths copied with their structure; the buffer, *.tmp and an unnamed
#      folder left out;
#   2. the source grows (a longer learner.jsonl, a new checkpoint): the next pass copies only
#      that; a file only here stays (nothing deleted);
#   3. a file changed at the same size and time: a plain pass misses it (the control that the
#      next check needs --final's checksums), --final copies it and verifies (exit 0);
#   4. --final with an unreadable file at the source: exits non-zero (the control that the
#      verification can fail);
#   5. --with-buffer copies the buffer;
#   6. the loop (--every 1): a new file arrives within seconds; DEST/pull.stop ends it.
#
#   thud/pull_results_test.sh   (KEEP=1 keeps its folder)
set -u
repo=$(cd "$(dirname "$0")/.." && pwd)
pull=$repo/thud/pull_results.sh
tmp=$(mktemp -d "${TMPDIR:-/tmp}/pull_results_test.XXXXXX")
[ -n "${KEEP:-}" ] || trap 'chmod -R u+rw "$tmp"; rm -rf "$tmp"' EXIT
fails=0
check() {
  local what=$1
  shift
  if "$@"; then echo "PASS $what"; else echo "FAIL $what"; fails=$((fails + 1)); fi
}

src=$tmp/remote dest=$tmp/home
mkdir -p "$src/runX" "$src/runX_eval/sub" "$src/other" "$src/stage1_matches"
echo '{"step": 1}' > "$src/runX/learner.jsonl"
head -c 5000 /dev/urandom > "$src/runX/checkpoint-1.pt"
head -c 20000 /dev/urandom > "$src/runX/replay_buffer.data"
echo partial > "$src/runX/checkpoint-2.pt.tmp"
echo '{"pairs": 40}' > "$src/runX_eval/sub/m.jsonl"
echo "line 1" > "$src/stage1_matches/progress.log"
echo nope > "$src/other/x.txt"

# 1.
"$pull" "$src" "$dest" runX runX_eval stage1_matches --once > "$tmp/1.log" 2>&1
check "1. --once exits 0" [ $? -eq 0 ]
check "1. learner.jsonl copied" cmp -s "$src/runX/learner.jsonl" "$dest/runX/learner.jsonl"
check "1. the checkpoint copied" cmp -s "$src/runX/checkpoint-1.pt" "$dest/runX/checkpoint-1.pt"
check "1. the nested evaluation copied" cmp -s "$src/runX_eval/sub/m.jsonl" "$dest/runX_eval/sub/m.jsonl"
check "1. the progress log copied" cmp -s "$src/stage1_matches/progress.log" "$dest/stage1_matches/progress.log"
check "1. the buffer left out" [ ! -e "$dest/runX/replay_buffer.data" ]
check "1. *.tmp left out" [ ! -e "$dest/runX/checkpoint-2.pt.tmp" ]
check "1. an unnamed folder left out" [ ! -e "$dest/other" ]
check "1. the log counts 4 files" grep -q 'a pass: 4 files' "$dest/pull.log"

# 2.
echo '{"step": 2}' >> "$src/runX/learner.jsonl"
head -c 5000 /dev/urandom > "$src/runX/checkpoint-2.pt"
echo "mine" > "$dest/runX/local_note.txt"
"$pull" "$src" "$dest" runX runX_eval stage1_matches --once > "$tmp/2.log" 2>&1
check "2. --once exits 0" [ $? -eq 0 ]
check "2. the grown learner.jsonl copied" cmp -s "$src/runX/learner.jsonl" "$dest/runX/learner.jsonl"
check "2. the new checkpoint copied" cmp -s "$src/runX/checkpoint-2.pt" "$dest/runX/checkpoint-2.pt"
check "2. only those 2 files" grep -q 'a pass: 2 files' "$tmp/2.log"
check "2. a file only here stays" [ -e "$dest/runX/local_note.txt" ]

# 3.
f=$src/runX/checkpoint-1.pt
stamp=$(stat -c %Y "$f")
printf 'X' | dd of="$f" bs=1 seek=100 conv=notrunc status=none
touch -d "@$stamp" "$f"
"$pull" "$src" "$dest" runX runX_eval stage1_matches --once > "$tmp/3a.log" 2>&1
check "3. control: a plain pass misses the same-size, same-time change" \
  bash -c "! cmp -s '$f' '$dest/runX/checkpoint-1.pt'"
"$pull" "$src" "$dest" runX runX_eval stage1_matches --final > "$tmp/3b.log" 2>&1
check "3. --final exits 0" [ $? -eq 0 ]
check "3. --final copied the change" cmp -s "$f" "$dest/runX/checkpoint-1.pt"
check "3. --final says verified" grep -q 'final: verified' "$tmp/3b.log"

# 4.
echo secret > "$src/runX/unreadable.txt"
chmod 000 "$src/runX/unreadable.txt"
"$pull" "$src" "$dest" runX runX_eval stage1_matches --final > "$tmp/4.log" 2>&1
check "4. --final with an unreadable file exits non-zero" [ $? -ne 0 ]
check "4. it says FAILED or NOT verified" grep -qE 'FAILED|NOT verified' "$tmp/4.log"
chmod 644 "$src/runX/unreadable.txt"

# 5.
"$pull" "$src" "$dest" runX --once --with-buffer > "$tmp/5.log" 2>&1
check "5. --with-buffer copies the buffer" cmp -s "$src/runX/replay_buffer.data" "$dest/runX/replay_buffer.data"

# 6.
"$pull" "$src" "$dest" runX runX_eval stage1_matches --every 1 > "$tmp/6.log" 2>&1 &
pid=$!
echo "line 2" >> "$src/stage1_matches/progress.log"
for ((i = 0; i < 30; i++)); do
  cmp -s "$src/stage1_matches/progress.log" "$dest/stage1_matches/progress.log" && break
  sleep 0.5
done
check "6. the loop copied the new line within 15 s" \
  cmp -s "$src/stage1_matches/progress.log" "$dest/stage1_matches/progress.log"
touch "$dest/pull.stop"
for ((i = 0; i < 20; i++)); do kill -0 "$pid" 2> /dev/null || break; sleep 0.5; done
check "6. pull.stop ended the loop within 10 s" bash -c "! kill -0 $pid 2> /dev/null"
kill "$pid" 2> /dev/null
check "6. the log says stopped" grep -q 'stopped (pull.stop)' "$dest/pull.log"

[ "$fails" -eq 0 ] && echo "pull_results_test: every check passed" ||
  { echo "pull_results_test: $fails FAILED (logs in $tmp kept)"; trap - EXIT; exit 1; }

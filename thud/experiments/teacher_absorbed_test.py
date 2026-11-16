#!/usr/bin/env python3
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

"""Tests thud/experiments/teacher_absorbed.py on lines made here in az_teacher_vs_search's
format (no run folder).

  1. absorbed, the null: the prior's top moves the reference's — every difference exactly 0,
     no position either way, "as the long search".
  2. absorbed, the controls: the prior's top move among the best in every position and the
     reference's in half — +0.5, its interval above 0, "beyond"; the other way round —
     "below"; ties shared (a top move tied across the edge counts half).
  3. judge, by hand: the shallow best {0..4} of 20 legal moves, the deep best {0..4, 10, 11};
     the prior's top move 10 (outside the shallow best, inside the deep), the long search's 15
     (outside both), the search's 2 (inside both): cleared 1, 0 and none outside; the control
     2/15 for every position; kept 1 against the shallow best's own 1.
  4. judge, the pairing: a deep file with another legal count in one position, one with another
     prior top move, and one missing a position — each refused, exit 1 from the command line;
     the searches' signals and top moves may differ (they do not repeat exactly from run to
     run), and the judge then uses the shallow file's.
"""

import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import teacher_absorbed as ta  # pylint: disable=g-import-not-at-top

failures = []


def check(name, ok):
  print(("ok    " if ok else "FAIL  ") + name)
  if not ok:
    failures.append(name)


def top_in(tops, best):
  return sum(a in best for a in tops) / len(tops)


def line(side, pos, legal, best, tops, surprise=0.1, teacher_gap=0.5):
  b = {"moves": len(best), "share": len(best) / legal, "best_actions": sorted(best),
       "tops": dict(tops, teacher=sorted(best)[:1]), "uniform": [len(best) / legal] * 2}
  for k in ("prior", "visits", "ref", "teacher"):
    t = b["tops"][k]
    b[k] = [top_in(t, best), 0.5 * top_in(t, best)]  # The mass: half the top_in, for the test.
  return {"position": pos, "side": side, "legal": legal,
          "signals": {"top2_gap": 0.1, "unstable": 0, "surprise": surprise, "moves": 5.0,
                      "teacher_gap": teacher_gap}, "teacher_best": b}


def rows_of(lines):
  return {(d["side"], d["position"]): d for d in lines}


best = set(range(5))
# 1. The null.
null = [line(side, i, 20, best, {"prior": [i % 7], "visits": [i % 7], "ref": [i % 7]})
        for side in ta.SIDES for i in range(40)]
r = ta.absorbed(rows_of(null))
check("1. absorbed, the null: every difference 0, none either way, as the long search",
      all(r[s]["top"] == (0, 0, 0) and r[s]["mass"] == (0, 0, 0) and r[s]["with"] == 0 and
          r[s]["against"] == 0 and r[s]["verdict"].startswith("as the long search")
          for s in ta.SIDES))

# 2. The controls.
beyond = [line("dwarfs", i, 20, best, {"prior": [1], "visits": [1], "ref": [1 if i % 2 else 9]})
          for i in range(40)]
r = ta.absorbed(rows_of(beyond))["dwarfs"]
check("2. absorbed, the network beyond the long search: +0.5, above 0, 20 with and 0 against",
      abs(r["top"][0] - 0.5) < 1e-12 and r["top"][1] > 0 and r["with"] == 20 and
      r["against"] == 0 and r["verdict"].startswith("beyond"))
below = [line("trolls", i, 20, best, {"prior": [1 if i % 2 else 9], "visits": [1], "ref": [1]})
         for i in range(40)]
r = ta.absorbed(rows_of(below))["trolls"]
check("2. absorbed, the network below the long search: -0.5, below 0, below",
      abs(r["top"][0] + 0.5) < 1e-12 and r["top"][2] < 0 and r["against"] == 20 and
      r["verdict"].startswith("below"))
tied = [line("dwarfs", 0, 20, best, {"prior": [3, 10], "visits": [3], "ref": [3]})]
r = ta.absorbed(rows_of(tied))["dwarfs"]
check("2. absorbed, ties shared: a top move tied across the edge counts half",
      abs(r["prior_top_in"] - 0.5) < 1e-12 and abs(r["top"][0] + 0.5) < 1e-12)

# 3. The judge by hand.
deep_best = best | {10, 11}
tops = {"prior": [10], "visits": [2], "ref": [15]}
shallow = [line(side, i, 20, best, tops) for side in ta.SIDES for i in range(30)]
deep = [line(side, i, 20, deep_best, tops, teacher_gap=0.9) for side in ta.SIDES for i in range(30)]
r = ta.judge(rows_of(shallow), rows_of(deep))
ok = True
for s in ta.SIDES:
  x = r[s]
  ok &= x["positions"] == 30 and x["same_best"] == 0
  ok &= x["prior"]["outside"] == 30 and x["prior"]["cleared"] == 1
  ok &= abs(x["prior"]["control"] - 2 / 15) < 1e-12
  ok &= abs(x["prior"]["cleared_minus_control"][0] - 13 / 15) < 1e-12
  ok &= x["prior"]["cleared_minus_control"][1] > 0
  ok &= x["ref"]["cleared"] == 0 and abs(x["ref"]["cleared_minus_control"][0] + 2 / 15) < 1e-12
  ok &= x["visits"]["outside"] == 0 and x["visits"]["cleared"] != x["visits"]["cleared"]  # nan
  ok &= x["visits"]["inside"] == 30 and x["visits"]["kept"] == 1 and x["visits"]["kept_control"] == 1
check("3. judge by hand: cleared 1 and 0 against the control 2/15, kept 1", ok)
same = ta.judge(rows_of(shallow), rows_of(shallow))
check("3. judge, a file against itself: the best the same everywhere, cleared none",
      all(same[s]["same_best"] == 1 and same[s]["prior"]["cleared"] == 0 and
          same[s]["prior"]["control"] == 0 for s in ta.SIDES))

# 4. The pairing.
def refused(deep_lines):
  with tempfile.TemporaryDirectory() as tmp:
    paths = []
    for name, lines in (("shallow", shallow), ("deep", deep_lines)):
      paths.append(os.path.join(tmp, name + ".jsonl"))
      with open(paths[-1], "w") as f:
        for d in lines:
          f.write(json.dumps(d) + "\n")
        f.write(json.dumps({"summary": True, "side": "dwarfs"}) + "\n")
    p = subprocess.run([sys.executable, os.path.abspath(ta.__file__), "judge"] + paths,
                       capture_output=True, text=True)
    return p.returncode
searched = json.loads(json.dumps(deep))
searched[3]["signals"]["surprise"] = 0.2
searched[5]["teacher_best"]["tops"]["ref"] = [10]  # Inside the deep best: if used, cleared.
other_legal = json.loads(json.dumps(deep))
other_legal[4]["legal"] = 21
other_prior = json.loads(json.dumps(deep))
other_prior[5]["teacher_best"]["tops"]["prior"] = [11]
check("4. the pairing: the deep file itself accepted (exit 0, its teacher's gap differs)",
      refused(deep) == 0)
check("4. the pairing: the searches' signals and top moves changed, accepted (exit 0)",
      refused(searched) == 0)
r = ta.judge(rows_of(shallow), rows_of(searched))
check("4. the pairing: the shallow file's top moves used (the long search's still 15 everywhere)",
      all(r[s]["ref"]["cleared"] == 0 and r[s]["ref"]["outside"] == 30 for s in ta.SIDES))
check("4. the pairing: another legal count, refused (exit 1)", refused(other_legal) == 1)
check("4. the pairing: another prior top move, refused (exit 1)", refused(other_prior) == 1)
check("4. the pairing: a position missing, refused (exit 1)", refused(deep[1:]) == 1)

print("teacher_absorbed_test: " + ("all passed" if not failures else f"{len(failures)} failed"))
sys.exit(1 if failures else 0)

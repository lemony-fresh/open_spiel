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

"""Tests elo_ratings.py's joint fit at uct_c 2 and 0.75 (2026-11-21) and 0.5 (2026-12-02) on hand-made
match files.

  1. A network at 0.75 is a player of its own (NAME@0.75, its row's uct_c 0.75), a network at 2
     keeps its name, a teacher is one player at both weights.
  2. Matches at another uct_c, or with another untried-move reduction, are left out and counted;
     so is one where a network reads the quiet-turn counter the old way (counter_a, 2026-11-26).
  3. The numbers: a lone link of 28-4-8 (a network at 0.75 against itself at 2) gives +190.5 —
     the hand value of 2026-11-13 (+190.8 without the prior).
  4. The control: without the links (the bridge and the teacher's matches at both weights) the
     players at 0.75 are not joined to the anchor at 2 — the links are what joins the scales.
  5. An experiment's arm (runR8_eval/e2_R8_1045/train_double, 2026-11-27) is a side network,
     E2_double_1045, one step past 1045; another folder's network keeps its path ("early").
  6. A network at 0.5 is a player of its own (NAME@0.5, its row's uct_c 0.5), joined through its
     match against itself at 0.75 (the stops' bridge from 1165); the control: a match at 0.35,
     not a stops' weight, left out and counted, and without the bridge the players at 0.5 are
     not joined.
"""

import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
failures = 0


def check(ok, what):
  global failures
  print(("PASS " if ok else "FAIL ") + what)
  failures += not ok


def write(root, name, a, b, won, drawn, lost, **settings):
  """A match file as az_match writes it: a line a pair, then the summary."""
  folder = os.path.join(root, "eval")
  os.makedirs(folder, exist_ok=True)
  with open(os.path.join(folder, name + ".jsonl"), "w") as f:
    for i in range(won + drawn + lost):
      margin = 1 if i < won else 0 if i < won + drawn else -1
      f.write(json.dumps({"pair": i, "a_pair_margin": margin}) + "\n")
    f.write(json.dumps(dict({"summary": True, "a": a, "b": b, "sims_a": 100, "sims_b": 100,
                             "a_pairs_won": won, "drawn": drawn, "lost": lost}, **settings)) + "\n")


def fit(root, anchor):
  out = os.path.join(root, "out.json")
  subprocess.run([sys.executable, os.path.join(HERE, "elo_ratings.py"), root, out,
                  "--anchor", anchor], check=True, capture_output=True)
  return json.load(open(out))


def main():
  at = lambda w: {"uct_c_a": w, "uct_c_b": w, "reduction_a": 0.2, "reduction_b": 0.2}
  with tempfile.TemporaryDirectory() as root:
    net = lambda s: f"{root}/runR8:{s}"
    write(root, "R8_100_vs_R8_90", net(100), net(90), 30, 2, 8)  # At 2, as recorded before.
    write(root, "R8_100_vs_R8_90_uct0.75", net(100), net(90), 26, 4, 10, **at(0.75))
    write(root, "R8_100_uct0.75_vs_R8_100", net(100), net(100), 28, 4, 8,
          uct_c_a=0.75, uct_c_b=2, reduction_a=0.2, reduction_b=0.2)
    write(root, "R8_100_vs_teacher5_uct0.75", net(100), "teacher:5", 36, 0, 4,
          uct_c_a=0.75, uct_c_b=2, reduction_a=0.2, reduction_b=0.2)
    write(root, "R8_90_vs_teacher5", net(90), "teacher:5", 34, 0, 6)
    write(root, "R8_100_vs_R8_90_uct1.25", net(100), net(90), 20, 0, 20, **at(1.25))
    write(root, "R8_100_vs_R8_90_red", net(100), net(90), 20, 0, 20, uct_c_a=0.75, uct_c_b=0.75,
          reduction_a=0.05, reduction_b=0.2)
    write(root, "R8_100_vs_R8_90_counter", net(100), net(90), 20, 0, 20, **at(0.75),
          counter_a="game_limit", counter_b="turns_left")
    d = fit(root, "R8_90")
    p = {x["name"]: x for x in d["players"]}
    check(set(p) == {"R8_100", "R8_90", "R8_100@0.75", "R8_90@0.75", "teacher:5"} and
          p["R8_100@0.75"]["uct_c"] == 0.75 and p["R8_100"]["uct_c"] == 2.0 and
          p["teacher:5"]["uct_c"] == 2.0,
          "1. a network at 0.75 a player of its own (NAME@0.75), at 2 its name; a teacher one player")
    check(d["skipped"].get("another uct_c") == 1 and d["skipped"].get("another reduction") == 1,
          "2. the match at uct_c 1.25 and the one with another reduction left out and counted")
    check(d["skipped"].get("other settings") == 1 and d["matches_used"] == 5,
          "2. the match with the old counter reading left out as other settings")
    check(p["R8_90"]["elo"] == 0 and p["R8_100"]["elo"] > 0 and
          p["R8_100@0.75"]["elo"] > p["R8_100"]["elo"] and not d["left_out_unjoined"],
          "1. ... every player joined; R8_100 above R8_90, and at 0.75 above itself at 2")
  with tempfile.TemporaryDirectory() as root:
    write(root, "R8_100_uct0.75_vs_R8_100", f"{root}/runR8:100", f"{root}/runR8:100", 28, 4, 8,
          uct_c_a=0.75, uct_c_b=2, reduction_a=0.2, reduction_b=0.2)
    d = fit(root, "R8_100")
    elo = {x["name"]: x["elo"] for x in d["players"]}
    check(abs(elo["R8_100@0.75"] - 190.5) < 0.6,
          f"3. a lone link of 28-4-8: +{elo['R8_100@0.75']:.1f} (the hand value +190.5)")
  with tempfile.TemporaryDirectory() as root:
    net = lambda s: f"{root}/runR8:{s}"
    write(root, "R8_100_vs_R8_90", net(100), net(90), 30, 2, 8)
    write(root, "R8_100_vs_R8_90_uct0.75", net(100), net(90), 26, 4, 10, **at(0.75))
    d = fit(root, "R8_90")
    check(sorted(d["left_out_unjoined"]) == ["R8_100@0.75", "R8_90@0.75"],
          "4. the control: without the links the players at 0.75 are not joined to the anchor")
  with tempfile.TemporaryDirectory() as root:
    arm = f"{root}/runR8_eval/e2_R8_1045/train_double:128"
    other = f"{root}/elsewhere/train_double:128"
    write(root, "E2_double_1045_vs_R8_1045_uct0.75", arm, f"{root}/runR8:1045", 24, 2, 14, **at(0.75))
    write(root, "other_vs_R8_1045_uct0.75", other, f"{root}/runR8:1045", 20, 0, 20, **at(0.75))
    d = fit(root, "R8_1045@0.75")
    p = {x["name"]: x for x in d["players"]}
    e2 = p.get("E2_double_1045@0.75", {})
    check(e2.get("kind") == "branch" and e2.get("step") == 1046 and e2.get("elo", 0) > 0,
          "5. the arm E2_double_1045@0.75: a side network at step 1046, above R8_1045 (24-2-14)")
    check(p.get("elsewhere/train_double:128@0.75", {}).get("kind") == "early",
          "5. the control: another folder's train_double keeps its path, kind early")
  for bridged in (True, False):
    with tempfile.TemporaryDirectory() as root:
      net = lambda s: f"{root}/runR8:{s}"
      write(root, "R8_1165_vs_R8_1145_uct0.75", net(1165), net(1145), 22, 2, 16, **at(0.75))
      write(root, "R8_1165_vs_R8_1145_uct0.5", net(1165), net(1145), 26, 2, 12, **at(0.5))
      write(root, "R8_1165_vs_R8_1145_uct0.35", net(1165), net(1145), 20, 0, 20, **at(0.35))
      if bridged:
        write(root, "R8_1165_uct0.5_vs_uct0.75", net(1165), net(1165), 24, 2, 14,
              uct_c_a=0.5, uct_c_b=0.75, reduction_a=0.2, reduction_b=0.2)
      d = fit(root, "R8_1145@0.75")
      p = {x["name"]: x for x in d["players"]}
      if bridged:
        check(set(p) == {"R8_1165@0.75", "R8_1145@0.75", "R8_1165@0.5", "R8_1145@0.5"} and
              p["R8_1165@0.5"]["uct_c"] == 0.5 and not d["left_out_unjoined"] and
              p["R8_1165@0.5"]["elo"] > p["R8_1165@0.75"]["elo"] > 0 and
              p["R8_1165@0.5"]["elo"] > p["R8_1145@0.5"]["elo"],
              "6. a network at 0.5 a player of its own (NAME@0.5), joined through its bridge to 0.75")
        check(d["skipped"].get("another uct_c") == 1 and d["matches_used"] == 3,
              "6. the control: the match at uct_c 0.35 left out and counted")
      else:
        check(sorted(d["left_out_unjoined"]) == ["R8_1145@0.5", "R8_1165@0.5"],
              "6. the control: without the bridge the players at 0.5 are not joined to the anchor")
  print("FAILED" if failures else "ALL PASSED")
  return 1 if failures else 0


if __name__ == "__main__":
  sys.exit(main())

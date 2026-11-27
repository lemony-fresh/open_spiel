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

"""Tests value_head_report.py (2026-11-26; thud/PLAN.md #plan-value-head) on made-up files.

  1. A variant whose every error is the control's less 0.1 on the dwarfs' positions alone: its
     dwarfs' difference -(the mean of 2 x 0.1 x |error| - 0.01) exactly, its interval below 0 —
     "clearly better" — and its trolls' difference 0 with an interval of width 0.
  2. The control: a variant equal to the control has differences 0 on both sides and is not
     "clearly better" (so 1 can fail).
  3. A variant with noise added (seeded, mean 0) is worse on both sides — the noise's square —
     and not clearly better.
  4. Files whose positions differ (another held-out set) are refused.
"""

import json
import os
import random
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
failures = 0


def check(ok, what):
  global failures
  print(("PASS " if ok else "FAIL ") + what)
  failures += not ok


def write(path, rows):
  with open(path, "w") as f:
    for r in rows:
      f.write(json.dumps(r) + "\n")


def main():
  rng = random.Random(3)
  n = 4096
  control = []
  for i in range(n):
    side = (i // 7) % 2
    target = rng.uniform(-1, 1)
    control.append({"i": i, "side": side, "target": target,
                    "value": target + rng.choice([-1, 1]) * rng.uniform(0.2, 0.5)})
  # 1. Better on the dwarfs: each dwarfs' error 0.1 smaller in size.
  better, same, noisy = [], [], []
  expected = []
  for r in control:
    err = r["value"] - r["target"]
    if r["side"] == 0:
      shrunk = err - 0.1 if err > 0 else err + 0.1
      expected.append(shrunk ** 2 - err ** 2)
    else:
      shrunk = err
    better.append(dict(r, value=r["target"] + shrunk))
    same.append(dict(r))
    noisy.append(dict(r, value=r["value"] + rng.gauss(0, 0.05)))
  with tempfile.TemporaryDirectory() as d:
    paths = {}
    for name, rows in (("A", control), ("B", better), ("C", same), ("D", noisy)):
      paths[name] = os.path.join(d, name + ".jsonl")
      write(paths[name], rows)
    out = subprocess.run([sys.executable, os.path.join(HERE, "value_head_report.py"),
                          f"A={paths['A']}", f"B={paths['B']}", f"C={paths['C']}",
                          f"D={paths['D']}", "--json"],
                         capture_output=True, text=True)
    rows = {r["variant"]: r for r in (json.loads(l) for l in out.stdout.splitlines() if l.strip())} \
        if out.returncode == 0 else {}
    if out.returncode != 0:
      print(out.stderr)
    b = rows.get("B", {})
    want = sum(expected) / len(expected)
    check(b and abs(b["dwarfs"]["mean"] - want) < 1e-9 and b["dwarfs"]["high"] < 0 and
          b["clearly_better"],
          f"1. 0.1 off each dwarfs' error: their difference {b.get('dwarfs', {}).get('mean')} "
          f"(by hand {want:.6f}), its interval below 0, clearly better")
    check(b and b["trolls"]["mean"] == 0 and b["trolls"]["low"] == 0 == b["trolls"]["high"],
          "1. ... the trolls' difference 0, its interval of width 0")
    c = rows.get("C", {})
    check(c and c["dwarfs"]["mean"] == 0 == c["trolls"]["mean"] and not c["clearly_better"],
          "2. control: a variant equal to the control: differences 0, not clearly better")
    e = rows.get("D", {})
    check(e and not e["clearly_better"] and all(e[s]["mean"] > 0 for s in ("dwarfs", "trolls")),
          "3. noise added to the control's values: worse on both sides (the noise's square), "
          "not clearly better")
    write(paths["D"], noisy[:-5])
    out = subprocess.run([sys.executable, os.path.join(HERE, "value_head_report.py"),
                          f"A={paths['A']}", f"D={paths['D']}"], capture_output=True, text=True)
    check(out.returncode != 0 and "positions" in out.stderr,
          "4. files with other positions are refused")
  print("FAILED" if failures else "ALL PASSED")
  return 1 if failures else 0


if __name__ == "__main__":
  sys.exit(main())

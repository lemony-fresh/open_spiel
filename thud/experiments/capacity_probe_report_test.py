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

"""Tests capacity_probe_report.py's reading on made-up measures and matches: each verdict when
its condition holds, and its controls — the same CE gap without the match won is not capacity,
a gap within the threshold is nothing, a gap on one side alone counts, nothing at all reads
quality."""

import json
import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capacity_probe_report as report  # pylint: disable=g-import-not-at-top

BASE = "w64d4_share1_seed1"
NETS = ["runR8", BASE, "w128d8_share1_seed1", "w64d4_share0.5_seed1", "w64d4_share1_seed2"]


def make(folder, shifts, matches):
  """measure.jsonl with each net's CE = 2 + its shift per side + noise; the matches' files."""
  rng = random.Random(1)
  with open(os.path.join(folder, "measure.jsonl"), "w") as f:
    for i in range(200):
      side = i % 2
      noise = rng.gauss(0, 0.05)
      for net in NETS:
        ce = 2 + shifts.get(net, (0, 0))[side] + noise + rng.gauss(0, 0.005)
        f.write(json.dumps({"net": "/x/%s:1505" % net, "i": i, "side": side, "ce": ce,
                            "kl": 0.1, "top": 1, "value_error": 0.001}) + "\n")
      f.write("")
  for name, (m, lo, hi) in matches.items():
    with open(os.path.join(folder, name + ".jsonl"), "w") as f:
      f.write(json.dumps({"summary": True, "a_mean_pair_margin": m, "ci95": [lo, hi]}) + "\n")


def verdicts(shifts, matches):
  with tempfile.TemporaryDirectory() as folder:
    make(folder, shifts, matches)
    return report.reading(folder, BASE)[1]


def main():
  failures = 0

  def check(what, got, want):
    nonlocal failures
    ok = sorted(got) == sorted(want)
    print("%s %s: %s" % ("PASS" if ok else "FAIL", what, got))
    failures += not ok

  lost = {"vs_w128d8_share1_seed1": (-1, -3, 1), "base_vs_run": (-5, -7, -3)}
  won = dict(lost, vs_w128d8_share1_seed1=(3, 1, 5))
  # The base 0.05 above the run's network: the run's is better, no plasticity.
  plain = {"runR8": (-0.05, -0.05)}
  check("nothing: quality", verdicts(plain, lost), ["quality"])
  check("capacity: the bigger arm 0.05 lower on the dwarfs and its match won",
        verdicts(dict(plain, w128d8_share1_seed1=(-0.05, 0)), won),
        ["capacity (w128d8_share1_seed1)"])
  check("control: the same gap, the match not won, is not capacity",
        verdicts(dict(plain, w128d8_share1_seed1=(-0.05, 0)), lost), ["quality"])
  check("control: a gap within the threshold (0.005) is not capacity",
        verdicts(dict(plain, w128d8_share1_seed1=(-0.005, -0.005)), won), ["quality"])
  check("plasticity: the base 0.05 below the run's network on the trolls",
        verdicts({"runR8": (0, 0.05)}, lost), ["plasticity"])
  check("plasticity: the base beat the run's network",
        verdicts(plain, dict(lost, base_vs_run=(2, 0.5, 3.5))), ["plasticity"])
  check("amount: the half-data arm 0.05 above the base",
        verdicts(dict(plain, **{"w64d4_share0.5_seed1": (0.05, 0.05)}), lost), ["amount"])
  check("control: the base's second seed 0.05 lower changes no verdict",
        verdicts(dict(plain, w64d4_share1_seed2=(-0.05, -0.05)), lost), ["quality"])
  print("ALL PASSED" if failures == 0 else "%d FAILED" % failures)
  sys.exit(failures != 0)


if __name__ == "__main__":
  main()

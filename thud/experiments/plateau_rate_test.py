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

"""Tests thud/experiments/plateau_rate.py (a run's gain rate over its last stops) on matches
made here between networks of known strengths, in the stops' design: each stop's network
against the previous one and two fixed rungs from before the window, 40 pairs a match.

  1. Without noise the fit recovers the rate exactly (within 1e-9), the rungs' ratings too.
  2. With the stops' noise (SE 1.4 a match) the 95% interval covers the true rate in 90-99%
     of 400 fits, at rate 1.
  3. The verdicts: at rate 0, "climbing" in at most 6% of fits (2.5% nominal); at rate 2,
     "climbing" in at least 80%; at rate 1, "flat" in none; at rate 0 with SE 0.1 a match,
     "flat" in at least 95% — the equivalence side can be reached. Reported, not asserted:
     how often rate 0 reads "flat" at the stops' noise (the design's power).
  4. The scatter scaling: with one network's matches all 5 points better than the line, the
     chi^2/dof rises above 1 and the SE above the unscaled one (control: none added, the
     scale 1 or below without noise).
  5. load() reads az_match's summary lines: the SE from the interval over Student's t
     (39 df), the seed suffix kept, another uct_c, another run, a self-match's absence, and a
     file without a summary left out.
  Control: a rung matched against a single network adds nothing (its own free rating takes
  it): the rate with and without it identical.

  python3 thud/experiments/plateau_rate_test.py
"""

import importlib.util
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("plateau_rate", os.path.join(HERE, "plateau_rate.py"))
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)

failures = 0


def check(ok, what):
  global failures
  print(("ok    " if ok else "FAIL  ") + what)
  if not ok:
    failures += 1


def design(end=1265, rate=1.0, rungs=(1045, 1065), se=1.4, rng=None, bonus=None):
  """The stops' matches to END: each network from END - 100 against the previous one and the
  rungs; the true strength rate x (step - END) / 20, the rungs' own -7 and -5."""
  truth = {s: rate * (s - end) / pr.SEGMENT for s in range(end - 120, end + 1, 20)}
  truth.update({1045: -7.0, 1065: -5.0})
  if bonus:
    truth[bonus[0]] += bonus[1]
  out = []
  for s in range(end - 100, end + 1, 20):
    for b in (s - 20,) + tuple(rungs):
      m = truth[s] - truth[b] + (rng.normal(0, se) if rng is not None else 0.0)
      out.append((s, b, m, se, f"R8_{s}_vs_R8_{b}"))
  return out


def main():
  # 1. Exact.
  r = pr.fit(design(rate=1.3), 1265)
  check(abs(r["rate"] - 1.3) < 1e-9, f"no noise: the rate {r['rate']:.12f}, 1.3")
  check(abs(r["rung_ratings"]["1045"] + 7) < 1e-9 and abs(r["rung_ratings"]["1065"] + 5) < 1e-9,
        f"no noise: the rungs {r['rung_ratings']}")
  # Control: an extra rung that meets one network only changes nothing.
  extra = design(rate=1.3) + [(1265, 905, 33.0, 1.4, "x")]
  check(abs(pr.fit(extra, 1265)["rate"] - 1.3) < 1e-9, "a rung meeting one network adds nothing")

  # 2. Coverage, and 3. verdicts.
  rng = np.random.default_rng(1)
  def runs(rate, se, n=400):
    return [pr.fit(design(rate=rate, se=se, rng=rng), 1265) for _ in range(n)]
  fits = runs(1.0, 1.4)
  cover = np.mean([f["ci95"][0] <= 1.0 <= f["ci95"][1] for f in fits])
  check(0.90 <= cover <= 0.99, f"rate 1, SE 1.4: the interval covers in {cover:.3f}")
  check(np.mean([f["verdict"] == "flat" for f in fits]) == 0,
        "rate 1: never flat")
  zero = runs(0.0, 1.4)
  climb0 = np.mean([f["verdict"] == "climbing" for f in zero])
  check(climb0 <= 0.06, f"rate 0, SE 1.4: climbing in {climb0:.3f}")
  climb2 = np.mean([f["verdict"] == "climbing" for f in runs(2.0, 1.4)])
  check(climb2 >= 0.80, f"rate 2, SE 1.4: climbing in {climb2:.3f}")
  flat_tight = np.mean([f["verdict"] == "flat" for f in runs(0.0, 0.1)])
  check(flat_tight >= 0.95, f"rate 0, SE 0.1: flat in {flat_tight:.3f}")
  flat0 = np.mean([f["verdict"] == "flat" for f in zero])
  print(f"info  rate 0 at the stops' SE 1.4: flat in {flat0:.3f} of fits, unclear in "
        f"{np.mean([f['verdict'] == 'unclear' for f in zero]):.3f} (the design's power), "
        f"median SE {np.median([f['se'] for f in zero]):.2f}")

  # 4. The scatter scaling.
  base = pr.fit(design(rate=1.0), 1265)
  check(base["chi2_per_dof"] < 1e-12, f"no noise, nothing added: chi2/dof {base['chi2_per_dof']:.2g}")
  odd = pr.fit(design(rate=1.0, bonus=(1205, 5.0)), 1265)
  check(odd["chi2_per_dof"] > 1, f"one network 5 points off its line: chi2/dof "
        f"{odd['chi2_per_dof']:.2f}")
  raw_se = base["se"]  # Unscaled: the scale is 1 when chi2/dof is below 1.
  check(odd["se"] > raw_se * 1.5, f"... its SE {odd['se']:.3f} against {raw_se:.3f} unscaled")

  # 5. load().
  with tempfile.TemporaryDirectory() as d:
    def write(name, margin, ci, pairs=40, summary=True):
      with open(os.path.join(d, name), "w") as f:
        f.write(json.dumps({"pair": 1}) + "\n")
        if summary:
          f.write(json.dumps({"summary": True, "pairs": pairs, "a_mean_pair_margin": margin,
                              "ci95": ci}) + "\n")
    write("R8_1265_vs_R8_1245_uct0.5.jsonl", -0.28, [-3.44, 2.89])
    write("R8_1265_vs_R8_1245_uct0.5_s21.jsonl", 1.0, [-1.0, 3.0])
    write("R8_1265_vs_R8_1245_uct0.75.jsonl", 9.0, [8.0, 10.0])
    write("R7_565_vs_R7_545_uct0.5.jsonl", 9.0, [8.0, 10.0])
    write("R8_1265_vs_R8_1225_uct0.5.jsonl", 9.0, [8.0, 10.0], summary=False)
    write("R8_1265_vs_hexparrot3_uct0.5.jsonl", 40.0, [38.0, 42.0])
    got = pr.load(d, "R8", "0.5")
    check(len(got) == 2 and {g[4] for g in got} == {"R8_1265_vs_R8_1245_uct0.5.jsonl",
                                                    "R8_1265_vs_R8_1245_uct0.5_s21.jsonl"},
          f"load: {[g[4] for g in got]}")
    se = [g[3] for g in got if g[4].endswith("uct0.5.jsonl")][0]
    check(abs(se - 3.165 / 2.0227) < 1e-3, f"load: the SE {se:.4f} (half-width over t(39))")
  print("all passed" if failures == 0 else f"{failures} FAILED")
  return 1 if failures else 0


if __name__ == "__main__":
  sys.exit(main())

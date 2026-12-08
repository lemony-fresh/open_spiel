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
"""A run's gain rate over its last stops, with its interval: has it plateaued? (thud/PLAN.md,
the plateau rule, #plan-plateau-rate; the user, 2026-12-07.)

The stops' plateau rule asks whether one 40-pair match against the previous network shows a
clear gain. Its 95% interval is ~±3 points a pair, so a gain of ~1 a segment never shows, and
"no clear gain" is not "clearly no gain": from 1085 to 1265 the rule read no clear gain at
nearly every stop while R8 gained +12 over R8_1065. This pools every match between two of the
run's networks at one uct_c (the previous network's and the ladder's rungs') in one weighted
least-squares fit, x = (step - END) / 20 the network's place in segments:

  margin(a, b) = rate (x_a - x_b)     both in the window [END - WINDOW, END]
  margin(a, b) = rate x_a - r_b       b outside it: a rung, its own free rating (and alike for a)

each match weighted by 1 / SE^2, the SE its 95% half-width over Student's t for pairs - 1
degrees of freedom (as az_match computes the interval); the rate in points a pair a segment.
Matches with both sides outside the window are left out. The SE is scaled up by
sqrt(chi^2 / dof) when the matches scatter more than their SEs say (never down), and the
interval is Student's t on the fit's degrees of freedom. The verdict:

  climbing   the interval's low end above 0;
  flat       its high end below THRESHOLD (default 0.5 a segment, a gain worth having): an
             equivalence test, "clearly no gain worth having";
  unclear    neither.

Caveat: the stops' matches share their openings (seed 1), so their errors are not quite
independent; the chi^2 scaling catches extra scatter, not a shared bias.

  python3 thud/experiments/plateau_rate.py --end 1265 [--uct 0.5] [--window 100]
      [--threshold 0.5] [--eval ~/thud-runs/runR8_eval] [--run R8] [--history 1105,1125,...]
      [--json OUT]
"""

import argparse
import json
import os
import re
import sys

import numpy as np
from scipy import stats

SEGMENT = 20


def match_se(ci95, pairs):
  """The match's standard error from az_match's interval (Student's t, pairs - 1 df)."""
  half = (ci95[1] - ci95[0]) / 2
  return half / stats.t.ppf(0.975, pairs - 1) if pairs > 1 else float("nan")


def load(eval_dir, run, uct):
  """Every match between two of RUN's networks at UCT: (step_a, step_b, margin, se, file)."""
  pat = re.compile(rf"^{re.escape(run)}_(\d+)_vs_{re.escape(run)}_(\d+)_uct([0-9.]+)"
                   rf"(?:_s\d+)?\.jsonl$")
  out = []
  for name in sorted(os.listdir(eval_dir)):
    m = pat.match(name)
    if not m or float(m.group(3)) != float(uct):
      continue
    summary = None
    try:
      for line in open(os.path.join(eval_dir, name)):
        if '"summary": true' in line:
          summary = json.loads(line)
    except (OSError, ValueError):
      continue
    if summary is None or summary.get("pairs", 0) < 2:
      continue
    se = match_se(summary["ci95"], summary["pairs"])
    if not se > 0:
      continue
    out.append((int(m.group(1)), int(m.group(2)), summary["a_mean_pair_margin"], se, name))
  return out


def fit(matches, end, window=100, threshold=0.5):
  """The rate's fit over the window ending at END; None if the rate cannot be identified."""
  lo_step = end - window
  inside = lambda s: lo_step <= s <= end
  used = [m for m in matches if (inside(m[0]) or inside(m[1])) and max(m[0], m[1]) <= end
          and m[0] != m[1]]
  rungs = sorted({s for m in used for s in m[:2] if not inside(s)})
  col = {s: 1 + i for i, s in enumerate(rungs)}
  rows, y, w = [], [], []
  for a, b, margin, se, _ in used:
    row = np.zeros(1 + len(rungs))
    for s, sign in ((a, 1.0), (b, -1.0)):
      if inside(s):
        row[0] += sign * (s - end) / SEGMENT
      else:
        row[col[s]] += sign
    rows.append(row)
    y.append(margin)
    w.append(1.0 / se**2)
  if not rows:
    return None
  x, y, w = np.array(rows), np.array(y), np.array(w)
  xtwx = x.T @ (w[:, None] * x)
  if np.linalg.matrix_rank(xtwx) < xtwx.shape[0] or not x[:, 0].any():
    return None
  cov = np.linalg.inv(xtwx)
  beta = cov @ (x.T @ (w * y))
  resid = y - x @ beta
  chi2 = float(np.sum(w * resid**2))
  dof = len(y) - len(beta)
  scale = max(1.0, chi2 / dof) if dof > 0 else float("nan")
  se = float(np.sqrt(cov[0, 0] * scale))
  q = stats.t.ppf(0.975, dof) if dof > 0 else float("nan")
  rate = float(beta[0])
  low, high = rate - q * se, rate + q * se
  verdict = ("climbing" if low > 0 else "flat" if high < threshold else "unclear")
  nets = sorted({s for m in used for s in m[:2] if inside(s)})
  return {"end": end, "window": window, "threshold": threshold, "rate": rate, "se": se,
          "ci95": [low, high], "verdict": verdict, "matches": len(y), "dof": dof,
          "chi2_per_dof": chi2 / dof if dof > 0 else None, "networks": nets, "rungs": rungs,
          "rung_ratings": {str(s): float(beta[col[s]]) for s in rungs}}


def describe(r, run, uct):
  if r is None:
    return "no rate: the window's matches cannot identify it"
  chi = "n/a" if r["chi2_per_dof"] is None else f"{r['chi2_per_dof']:.2f}"
  return (f"{run} to {r['end']} at uct_c {uct}, the last {r['window']} steps: "
          f"{r['rate']:+.2f} a segment (95% {r['ci95'][0]:+.2f} to {r['ci95'][1]:+.2f}, "
          f"SE {r['se']:.2f}) — {r['verdict'].upper()} (flat: below {r['threshold']:g}); "
          f"{r['matches']} matches, networks {','.join(map(str, r['networks']))}, rungs "
          f"{','.join(map(str, r['rungs'])) or 'none'}, chi2/dof {chi}")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--end", type=int, required=True)
  ap.add_argument("--uct", default="0.5")
  ap.add_argument("--window", type=int, default=100)
  ap.add_argument("--threshold", type=float, default=0.5)
  ap.add_argument("--eval", default=os.path.expanduser("~/thud-runs/runR8_eval"))
  ap.add_argument("--run", default="R8")
  ap.add_argument("--history", default="", help="earlier ENDs to show too, comma-separated")
  ap.add_argument("--json", default="")
  args = ap.parse_args()
  matches = load(args.eval, args.run, args.uct)
  ends = [int(e) for e in args.history.split(",") if e] + [args.end]
  results = []
  for end in ends:
    r = fit(matches, end, args.window, args.threshold)
    print(describe(r, args.run, args.uct))
    results.append(r)
  if args.json:
    with open(args.json, "w") as f:
      json.dump({"run": args.run, "uct": args.uct, "results": results}, f, indent=1)
  return 0 if results[-1] is not None else 2


if __name__ == "__main__":
  sys.exit(main())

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

"""Tree reuse's targets, read (thud/PLAN.md, tree reuse, test 6): az_reuse_targets' lines.

Per side and variant (fresh, reuse, reset, control; with root noise and without), on the
recorded policy target — the root's visits, normalised, as the trainer records them:
  distance      the total variation distance from each reference (the same network's longer
                search without noise), and paired, minus the fresh search's;
  agrees        the chance that the target's most likely move is the reference's most visited
                (ties shared); mass_on_best its probability there;
  noise_effect  the distance between the variant's targets with and without the noise — how far
                the noise moves the target; ratio, the variant's mean over the fresh search's;
  top_changed   how often the noise changes the most visited move (the move played after the
                opening);
  boost         the target's share on the move the noise favoured most, with the noise minus
                without;
  explore       the target's mass outside the plain prior's three highest moves.
And the references' own stability (the first against the deeper ones: agreement on the most
visited move, distance). Intervals: 95%, resampling whole games.

The rule (fixed 2026-11-16, before the probe ran; the user: the noise threshold 1/2 — the noise's
strength can be tuned later, on the GPU): per side, a variant is "closer" when its distance minus
the fresh search's lies below 0 under every reference, "worse" when above 0 under any; it keeps
the noise when the ratio's interval lies at or above the threshold, blunts it when below, else
unclear (n/a for a side without noise). Full reuse if, on both sides, it is not worse and keeps
the noise, and closer on at least one; else the reset on the same terms; "hold" when an unclear
noise reading decides it; else no reuse. The control first: the fresh search with the inherited
visits added must come out closer on some side, or the probe cannot see a gain of this size and
decides nothing.

  python3 thud/experiments/reuse_targets.py FILE [--threshold 0.5] [--boot 2000] [--seed 1]
"""

import argparse
import json
import random
import sys

VARIANTS = ("fresh", "reuse", "reset", "control")
NOISE = ("noisy", "clean")


def read(path):
  rows, summaries = [], {}
  for line in open(path):
    line = line.strip()
    if not line:
      continue
    d = json.loads(line)
    if d.get("summary"):
      summaries[d["side"]] = d
    else:
      rows.append(d)
  return rows, summaries


def target(record):
  total = sum(c["n"] for c in record["children"])
  return {c["a"]: c["n"] / total for c in record["children"] if c["n"] > 0} if total else {}


def reference(ref):
  total = sum(n for _, n in ref["visits"])
  return {a: n / total for a, n in ref["visits"]} if total else {}


def tv(p, q):
  return sum(abs(p.get(a, 0) - q.get(a, 0)) for a in set(p) | set(q)) / 2


def agrees(p, best):
  if not p:
    return 0.0
  m = max(p.values())
  tops = [a for a, x in p.items() if x == m]
  return 1 / len(tops) if best in tops else 0.0


def explore(record):
  order = sorted(record["children"], key=lambda c: -(c["p0"] or 0))
  top3 = {c["a"] for c in order[:3]}
  return sum(x for a, x in target(record).items() if a not in top3)


def position_values(d):
  """Every per-position number the summary needs, by name."""
  v = {}
  refs = sorted(d["refs"], key=int)
  ref_pol = {r: reference(d["refs"][r]) for r in refs}
  t = {(n, k): target(d[n][k]) for n in NOISE for k in VARIANTS}
  for n in NOISE:
    for k in VARIANTS:
      for r in refs:
        best = d["refs"][r]["top"]
        v[f"{n}.{k}.distance.{r}"] = tv(t[n, k], ref_pol[r])
        v[f"{n}.{k}.agrees.{r}"] = agrees(t[n, k], best)
        v[f"{n}.{k}.mass_on_best.{r}"] = t[n, k].get(best, 0.0)
      v[f"{n}.{k}.explore"] = explore(d[n][k])
  for k in VARIANTS:
    v[f"{k}.noise_effect"] = tv(t["noisy", k], t["clean", k])
    v[f"{k}.top_changed"] = float(d["noisy"][k]["top"] != d["clean"][k]["top"])
    m = d["noise"]["top"]
    v[f"{k}.boost"] = t["noisy", k].get(m, 0.0) - t["clean", k].get(m, 0.0)
  for r in refs[1:]:
    v[f"ref.agrees.{r}"] = float(d["refs"][refs[0]]["top"] == d["refs"][r]["top"])
    v[f"ref.distance.{r}"] = tv(ref_pol[refs[0]], ref_pol[r])
  return v


def interval(games, stat, boot, rng):
  """stat(list of per-position value dicts) over the positions, and its 95% interval over
  `boot` resamplings of whole games."""
  flat = [p for g in games for p in g]
  point = stat(flat)
  draws = []
  for _ in range(boot):
    sample = [p for g in (rng.choice(games) for _ in games) for p in g]
    draws.append(stat(sample))
  draws.sort()
  return point, draws[int(0.025 * boot)], draws[min(boot - 1, int(0.975 * boot))]


def mean_of(key):
  return lambda ps: sum(p[key] for p in ps) / len(ps)


def diff_of(a, b):
  return lambda ps: sum(p[a] - p[b] for p in ps) / len(ps)


def ratio_of(a, b):
  def f(ps):
    den = sum(p[b] for p in ps)
    return sum(p[a] for p in ps) / den if den > 0 else float("nan")
  return f


def side_report(rows, threshold, boot, rng):
  refs = sorted(rows[0]["refs"], key=int)
  by_game = {}
  for d in rows:
    by_game.setdefault(d["game"], []).append(position_values(d))
  games = list(by_game.values())
  has_noise = any(d["noise"]["epsilon"] > 0 for d in rows)
  out = {"positions": len(rows), "games": len(games), "refs": refs, "noise": has_noise}
  iv = lambda f: [round(x, 4) for x in interval(games, f, boot, rng)]
  for n in NOISE:
    for k in VARIANTS:
      e = out.setdefault(n, {}).setdefault(k, {})
      for r in refs:
        e[f"distance_{r}"] = iv(mean_of(f"{n}.{k}.distance.{r}"))
        e[f"agrees_{r}"] = iv(mean_of(f"{n}.{k}.agrees.{r}"))
        e[f"mass_on_best_{r}"] = iv(mean_of(f"{n}.{k}.mass_on_best.{r}"))
        if k != "fresh":
          e[f"minus_fresh_{r}"] = iv(diff_of(f"{n}.{k}.distance.{r}", f"{n}.fresh.distance.{r}"))
      e["explore"] = iv(mean_of(f"{n}.{k}.explore"))
  out["noise_effect"] = {}
  for k in VARIANTS:
    e = {"mean": iv(mean_of(f"{k}.noise_effect")), "top_changed": iv(mean_of(f"{k}.top_changed")),
         "boost": iv(mean_of(f"{k}.boost"))}
    if k != "fresh":
      e["ratio"] = iv(ratio_of(f"{k}.noise_effect", "fresh.noise_effect"))
    out["noise_effect"][k] = e
  for r in refs[1:]:
    out.setdefault("reference_stability", {})[r] = {
        "agrees": iv(mean_of(f"ref.agrees.{r}")), "distance": iv(mean_of(f"ref.distance.{r}"))}
  # The rule's readings.
  readings = {}
  noise_measurable = out["noise_effect"]["fresh"]["mean"][1] > 0
  for k in ("reuse", "reset", "control"):
    lows = [out["noisy"][k][f"minus_fresh_{r}"][1] for r in refs]
    highs = [out["noisy"][k][f"minus_fresh_{r}"][2] for r in refs]
    gain = "closer" if all(h < 0 for h in highs) else "worse" if any(l > 0 for l in lows) else "level"
    if not has_noise:
      noise = "n/a"
    elif not noise_measurable:
      noise = "unmeasured"
    else:
      _, lo, hi = out["noise_effect"][k]["ratio"]
      noise = "kept" if lo >= threshold else "blunted" if hi < threshold else "unclear"
    readings[k] = {"gain": gain, "noise": noise}
  out["readings"] = readings
  return out


def verdict(reports):
  if not any(r["readings"]["control"]["gain"] == "closer" for r in reports.values()):
    return "no decision: the control (the fresh search with the inherited visits added) is not closer on either side"
  if any(r["noise"] and r["readings"]["reuse"]["noise"] == "unmeasured" for r in reports.values()):
    return "no decision: the noise's effect is not measurable on a side with noise"
  def judge(k):
    rs = [r["readings"][k] for r in reports.values()]
    if any(x["gain"] == "worse" for x in rs) or not any(x["gain"] == "closer" for x in rs):
      return "no"
    if all(x["noise"] in ("kept", "n/a") for x in rs):
      return "yes"
    return "unclear" if any(x["noise"] == "unclear" for x in rs) else "no"
  for k, name in (("reuse", "full reuse"), ("reset", "the reset")):
    j = judge(k)
    if j == "yes":
      return name
    if j == "unclear":
      return f"hold: {name}'s noise reading is unclear; the user decides"
  return "no reuse"


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("file")
  ap.add_argument("--threshold", type=float, default=0.5)
  ap.add_argument("--boot", type=int, default=2000)
  ap.add_argument("--seed", type=int, default=1)
  args = ap.parse_args()
  rows, summaries = read(args.file)
  if not rows:
    sys.exit("no positions")
  rng = random.Random(args.seed)
  reports = {}
  for side in ("dwarfs", "trolls"):
    side_rows = [d for d in rows if d["side"] == side]
    if side_rows:
      reports[side] = side_report(side_rows, args.threshold, args.boot, rng)
      reports[side]["inherited_share"] = summaries.get(side, {}).get("inherited_share")
      print(json.dumps({"side": side, **reports[side]}))
  print(json.dumps({"verdict": verdict(reports), "threshold": args.threshold}))


if __name__ == "__main__":
  main()

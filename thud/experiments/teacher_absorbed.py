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

"""The teacher's taper, its first signal (the user, 2026-11-16; thud/PLAN.md, *Then taper the
teacher*): has the network absorbed the teacher? Read from az_teacher_vs_search's lines per
position (their `teacher_best`, with the moves since 2026-11-16).

  python3 thud/experiments/teacher_absorbed.py absorbed FILE
  python3 thud/experiments/teacher_absorbed.py judge SHALLOW DEEP

`absorbed`: per side, is the network's top move among the teacher's best-scored moves (those
tied for its best score) more or less often than its own long search's (the probe's first
reference)? Paired per position, with 95% intervals that resample positions: the prior's top_in
minus the reference's (ties shared), and the same for their mass on those moves; the positions
where the prior's top move is more among them than the reference's ("with the teacher, the
search not") and less. The reading, on the top move (what is played; the mass also reflects how
sharp each policy is, and a prior is broader than a long search's visits): below the long
search beyond the noise — the teacher still has something the search backs, keep it; as the
long search — absorbed; beyond it — the network copies the teacher where its search does not
follow (the teacher's biases learnt). The long search is the network's own: it shares the
network's blind spots and leans its way, so the games stay the final judge (each taper step
gated by the match against the previous network). This replaces the trend of the trainer's
`mean_prior_on_teacher_best`, which the mixture's pull raises whether the teacher is right or
not, and which measures the teacher policy's single favourite (the positional terms' choice
among the best-scored moves since step 606), not its best-scored moves.

`judge`: an outside judge — the same positions with the teacher at the run's depths (SHALLOW)
and deeper (DEEP: az_teacher_vs_search's `depths=`, the same run, step, logs, `last`, `max`
and seed). Where a top move (the prior's, the search's visits', the long search's) lies
outside the shallow teacher's best-scored moves: the share of it inside the deep teacher's
("cleared": the shallow objection a horizon effect), against the control — a random legal move
outside the shallow best, on the same positions (the share of those moves inside the deep
best). And where it lies inside: the share still inside the deep best ("kept"), against the
shallow best's own share inside it. Both teachers count material alone (with the run's finer
evaluation), so the judge sees tactics, not positional value. The top moves are the shallow
file's: the searches do not repeat exactly from run to run (batched inference; the stop's two
probes of R8_825, 2026-11-16: the trainer's search differed in 71 of 200 positions, the prior in
none), so the two files are paired by what does — each position's legal moves and the prior's
top moves. Exits 1 if they differ (not the same positions).
"""

import json
import random
import sys

SIDES = ("dwarfs", "trolls")
POLICIES = ("prior", "visits", "ref")
NAMES = {"prior": "the network's", "visits": "the search's", "ref": "the long search's"}


def read_rows(path):
  """The lines per position with the teacher's best-scored moves, by (side, position)."""
  rows = {}
  with open(path) as f:
    for line in f:
      d = json.loads(line)
      if "position" in d and isinstance(d.get("teacher_best"), dict):
        rows[(d["side"], d["position"])] = d
  return rows


def mean(xs):
  return sum(xs) / len(xs)


def ratio(pairs):
  den = sum(p[1] for p in pairs)
  return sum(p[0] for p in pairs) / den if den > 0 else float("nan")


def interval(items, stat, n=2000, seed=1):
  """stat(items) and its 95% interval, resampling items (positions) with replacement."""
  rng = random.Random(seed)
  values = sorted(stat([rng.choice(items) for _ in items]) for _ in range(n))
  values = [v for v in values if v == v]  # A resample without any weight gives nan: dropped.
  if not values:
    return stat(items), float("nan"), float("nan")
  return stat(items), values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def absorbed(rows):
  """Per side: the network against its long search on the teacher's best-scored moves."""
  out = {}
  for side in SIDES:
    bs = [d["teacher_best"] for (s, _), d in sorted(rows.items()) if s == side]
    if not bs:
      continue
    top = [b["prior"][0] - b["ref"][0] for b in bs]
    mass = [b["prior"][1] - b["ref"][1] for b in bs]
    t, t_lo, t_hi = interval(top, mean)
    m, m_lo, m_hi = interval(mass, mean)
    verdict = ("below the long search: still learning from the teacher" if t_hi < 0 else
               "beyond the long search: copying the teacher" if t_lo > 0 else
               "as the long search: absorbed")
    out[side] = {
        "positions": len(bs), "prior_top_in": mean([b["prior"][0] for b in bs]),
        "ref_top_in": mean([b["ref"][0] for b in bs]), "top": (t, t_lo, t_hi),
        "prior_mass": mean([b["prior"][1] for b in bs]),
        "ref_mass": mean([b["ref"][1] for b in bs]), "mass": (m, m_lo, m_hi),
        "teacher_mass": mean([b["teacher"][1] for b in bs]),
        "with": sum(1 for x in top if x > 1e-9), "against": sum(1 for x in top if x < -1e-9),
        "verdict": verdict}
  return out


def same_position(a, b):
  """Whether two lines are one position: their legal moves and the prior's top moves alike
  (the searches' may differ: they do not repeat exactly from run to run)."""
  return (a["legal"] == b["legal"] and
          a["teacher_best"]["tops"]["prior"] == b["teacher_best"]["tops"]["prior"])


def judge(shallow, deep):
  """Per side and policy: its top moves outside (inside) the shallow best, inside the deep."""
  if set(shallow) != set(deep):
    raise ValueError(f"the files hold other positions: {len(shallow)} and {len(deep)} lines, "
                     f"{len(set(shallow) & set(deep))} in common")
  for key in shallow:
    if not same_position(shallow[key], deep[key]):
      raise ValueError(f"position {key} differs between the files (its legal moves or the "
                       "prior's top moves)")
  out = {}
  for side in SIDES:
    keys = sorted(k for k in shallow if k[0] == side)
    if not keys:
      continue
    same = 0
    per = {k: [] for k in POLICIES}  # Per position: (cleared, outside, control x outside,
    for key in keys:                  #   kept, inside, control x inside).
      s, d = shallow[key]["teacher_best"], deep[key]["teacher_best"]
      b5, b6, legal = set(s["best_actions"]), set(d["best_actions"]), shallow[key]["legal"]
      same += b5 == b6
      outside_rate = len(b6 - b5) / (legal - len(b5)) if legal > len(b5) else 0.0
      kept_rate = len(b5 & b6) / len(b5)
      for k in POLICIES:
        tops = s["tops"][k]
        w = 1 / len(tops)
        out_w = sum(w for a in tops if a not in b5)
        in_w = sum(w for a in tops if a in b5)
        per[k].append((sum(w for a in tops if a not in b5 and a in b6), out_w,
                       outside_rate * out_w, sum(w for a in tops if a in b5 and a in b6), in_w,
                       kept_rate * in_w))
    res = {"positions": len(keys), "same_best": same / len(keys)}
    for k in POLICIES:
      p = per[k]
      cleared = lambda xs: ratio([(x[0], x[1]) for x in xs])
      control = lambda xs: ratio([(x[2], x[1]) for x in xs])
      kept = lambda xs: ratio([(x[3], x[4]) for x in xs])
      kept_control = lambda xs: ratio([(x[5], x[4]) for x in xs])
      res[k] = {
          "outside": sum(x[1] for x in p), "cleared": cleared(p), "control": control(p),
          "cleared_minus_control": interval(p, lambda xs: cleared(xs) - control(xs)),
          "inside": sum(x[4] for x in p), "kept": kept(p), "kept_control": kept_control(p)}
    out[side] = res
  return out


def f3(x):
  return "n/a" if x != x else f"{x:.3f}"


def signed(t):
  v, lo, hi = t
  if v != v:
    return "n/a"
  if lo != lo:
    return f"{v:+.3f}"
  return f"{v:+.3f} ({lo:+.3f} to {hi:+.3f})"


def main(argv):
  if len(argv) == 3 and argv[1] == "absorbed":
    for side, r in absorbed(read_rows(argv[2])).items():
      print(f"{side}, the teacher's best-scored moves ({r['positions']} positions): the "
            f"network's top move among them {r['prior_top_in']:.3f}, the long search's "
            f"{r['ref_top_in']:.3f}, the network minus the long search {signed(r['top'])}; "
            f"their mass {r['prior_mass']:.3f} and {r['ref_mass']:.3f}, {signed(r['mass'])} "
            f"(the teacher's own {r['teacher_mass']:.3f}); the network with the teacher and "
            f"the long search not {r['with']}, the other way {r['against']}: {r['verdict']}")
    return 0
  if len(argv) == 4 and argv[1] == "judge":
    try:
      result = judge(read_rows(argv[2]), read_rows(argv[3]))
    except ValueError as e:
      print(f"teacher_absorbed: {e}", file=sys.stderr)
      return 1
    for side, r in result.items():
      print(f"{side}, the deeper teacher as the judge ({r['positions']} positions, its best "
            f"the shallow one's in {r['same_best']:.0%}):")
      for k in POLICIES:
        x = r[k]
        print(f"  {NAMES[k]} top move outside the shallow best ({x['outside']:.1f} positions): "
              f"inside the deep best {f3(x['cleared'])}, a random move outside "
              f"{f3(x['control'])}, minus it {signed(x['cleared_minus_control'])}; inside the "
              f"shallow best ({x['inside']:.1f}): kept {f3(x['kept'])}, the shallow best's own "
              f"{f3(x['kept_control'])}")
    return 0
  print(__doc__.split("\n\n")[1], file=sys.stderr)
  return 2


if __name__ == "__main__":
  sys.exit(main(sys.argv))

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

"""Elo ratings of our networks from every recorded match's pair results.

A match (az_match's summary line: a, b, a_pairs_won, drawn, lost) is a set of pairs: two games on
one opening, each player once as each side, won by the larger total. Only matches at the stops'
protocol count: 100 simulations a side, no budgets by side, the untried-move reduction its default
0.2, and each network's search at uct_c 2 (the default: no uct_c_a or uct_c_b in the summary) or
0.75 (the main line's own weight from step 746; since 2026-11-21 the stops' only one) or 0.5 (the
main line's from step 1146, 2026-12-02; the stops at both 0.75 and 0.5 from 1165). A network at
0.75 is a player of its own, NAME@0.75, and at 0.5 NAME@0.5 — its strength differs from its own at 2, and by
different amounts for different networks (2026-11-13's bridges: R8_765 +6.97 a pair, R261 +1.02)
— joined to the rest through matches at 0.75 between networks and each landmark's match at 0.75
against itself at 2 (the bridges); a player without a network (a teacher, hexparrot) is the same
player at both, its play not depending on uct_c. Other weights are left out. A Bradley-Terry model on the Elo scale —
P(A wins a pair) = 1 / (1 + 10^(-(rA - rB) / 400)), a drawn pair half a win for each — is
fitted by Newton's method, with a weak Gaussian prior (sd 1,000 Elo about 0) that keeps a player
with only wins or only losses finite. Ratings are given relative to an anchor, with 95%
intervals from the posterior's curvature (the anchor's own uncertainty taken out).

These are pair Elo, not chess Elo: +191 means winning 75% of the pairs (R8_765 against R8_745,
28 won, 4 drawn, 8 lost), +400 91%, and a 40-0 sweep only says the gap is large.

Usage: elo_ratings.py RUNS_DIR OUT.json [--anchor R6_366]
"""

import argparse
import collections
import json
import math
import os
import re

import numpy as np

PRIOR_SD = 1000.0
SCALE = math.log(10) / 400  # Elo to natural log-odds.

# Run folders whose networks are named after the run (the main line and its arms).
NAMES = {
    "runR": "R{s}", "runR2": "R{s}", "runR4": "R4_{s}", "runR5": "R5_{s}", "runR6": "R6_{s}",
    "runR7": "R7_{s}", "runR8": "R8_{s}", "runR9": "R9_{s}", "runN_d1_cont": "N{s}",
    "runNp_fixed": "Np{s}", "runRL": "RL{s}", "runRA": "RA{s}", "runRLT": "RLT{s}",
    "armD3": "D3_{s}", "armD4": "D4_{s}", "armD5": "D5_{s}", "armDS": "DS_{s}",
    "armD54": "D54_{s}", "armP": "P{s}", "armT": "T{s}",
}
# The same network under two specs: a fresh network is also its run's first checkpoint.
SAME = {"runR8:565": "F565", "runR9:805": "F805"}
SAME_FOLDERS = {"fresh_2026-11-03/fresh2": "F565", "fresh_2026-11-13/fresh2": "F805"}
# The surprise search's experiments' arms (thud/PLAN.md #plan-surprise-search, 2026-11-27: E2 on the
# chart): R8_END trained once on an arm's targets, EN_ARM_END, a side network one step past END.
EXPERIMENT_ARM = re.compile(r"(?:.*/)?runR8_eval/e([12])_R8_(\d+)/train_(\w+)$")
# The main line, run by run (each went on from the one before; joined by a line in the chart).
MAIN = ("runR", "runR2", "runR4", "runR5", "runR6", "runR7", "runR8", "runR9")
EXTERNAL = ("teacher:", "hexparrot:", "alphabeta:", "mcts:")
WEIGHTS = (2.0, 0.75, 0.5)  # The uct_c a network may search at (the stops' protocol; 0.5 since 2026-12-02).
DEFAULT_REDUCTION = 0.2


def player(spec, path, side, runs):
  """A player's (name, kind, step, run). Kinds: "main" (the main line's runs), "fresh" (a fresh
  network the main line went on from), "branch" (an arm or a run beside the main line),
  "early" (the experiments before run N, on their own step counts) and "reference" (a player
  without a network)."""
  if spec.startswith(EXTERNAL):
    # The summary does not record the teacher's settings: the stops' files name the finer one.
    if spec.startswith("teacher:") and side == "b" and "finer" in os.path.basename(path):
      return (spec + " finer", "reference", None, None)
    return (spec, "reference", None, None)
  rel = spec[len(runs):] if spec.startswith(runs) else spec
  folder, _, step = rel.rpartition(":")
  if rel in SAME:
    return (SAME[rel], "fresh", int(SAME[rel][1:]), None)
  if folder in SAME_FOLDERS:
    return (SAME_FOLDERS[folder], "fresh", int(SAME_FOLDERS[folder][1:]), None)
  arm = EXPERIMENT_ARM.match(folder)
  if arm:
    return (f"E{arm[1]}_{arm[3]}_{arm[2]}", "branch", int(arm[2]) + 1, None)
  if folder in NAMES and step.isdigit():
    if folder in MAIN:
      return (NAMES[folder].format(s=step), "main", int(step), folder[3:])
    return (NAMES[folder].format(s=step), "branch", int(step), None)
  return (rel, "early", int(step) if step.isdigit() else None, None)


def at_weight(p, spec, weight):
  """The player at its search's weight: a network at a weight other than 2 a player of its own,
  NAME@WEIGHT; a player without a network the same at every weight."""
  if spec.startswith(EXTERNAL) or weight == 2.0:
    return p
  return (f"{p[0]}@{weight:g}",) + tuple(p[1:])


def matches(root):
  """Every match at the stops' protocol: (a, b, won, drawn, lost, path), deduplicated."""
  seen, out, skipped = set(), [], collections.Counter()
  for folder, _, files in os.walk(root):
    for f in files:
      if "_vs_" not in f or not f.endswith(".jsonl") or f.endswith("_games.jsonl"):
        continue
      path = os.path.join(folder, f)
      if os.path.getsize(path) > 5e6:
        continue
      summary, pairs = None, []
      for line in open(path, errors="replace"):
        try:
          d = json.loads(line)
        except ValueError:
          continue
        if d.get("summary"):
          summary = d
        elif "pair" in d:
          pairs.append(d.get("a_pair_margin"))
      if not summary or "a" not in summary or "a_pairs_won" not in summary:
        continue
      if (summary.get("sims_a"), summary.get("sims_b")) != (100, 100):
        skipped["simulations"] += 1
        continue
      # counter_a, counter_b (2026-11-26): recorded when a network reads the quiet-turn counter
      # the old way, over the game's limit — since then the stops' reading is the turns left.
      if any(k in summary for k in ("side_sims", "side_sims_a", "side_sims_b", "gumbel_a",
                                    "gumbel_b", "teacher_mix_a", "counter_a", "counter_b")):
        skipped["other settings"] += 1
        continue
      # Each side's weight (2026-11-21; 2 when not recorded) and the untried-move reduction.
      weight = {s: float(summary.get(f"uct_c_{s}", 2)) for s in ("a", "b")}
      if any(float(summary.get(f"reduction_{s}", DEFAULT_REDUCTION)) != DEFAULT_REDUCTION
             for s in ("a", "b")):
        skipped["another reduction"] += 1
        continue
      if any(weight[s] not in WEIGHTS and not summary[s].startswith(EXTERNAL) for s in ("a", "b")):
        skipped["another uct_c"] += 1
        continue
      key = (summary["a"], summary["b"], tuple(pairs))
      if key in seen:
        skipped["duplicates"] += 1
        continue
      seen.add(key)
      runs = os.path.abspath(root) + "/"
      a, b = player(summary["a"], path, "a", runs), player(summary["b"], path, "b", runs)
      a, b = at_weight(a, summary["a"], weight["a"]), at_weight(b, summary["b"], weight["b"])
      if a[0] == b[0]:
        skipped["a network against itself"] += 1
        continue
      out.append((a, b, summary["a_pairs_won"], summary["drawn"], summary["lost"], path))
  return out, skipped


def fit(games, names):
  """Ratings (Elo) maximizing the pairs' likelihood times the prior; their covariance."""
  index = {n: i for i, n in enumerate(names)}
  n = len(names)
  r = np.zeros(n)
  for _ in range(100):
    grad = -r / PRIOR_SD ** 2
    hess = -np.eye(n) / PRIOR_SD ** 2
    for a, b, won, drawn, lost in games:
      i, j = index[a], index[b]
      total = won + drawn + lost
      score = won + drawn / 2
      p = 1 / (1 + math.exp(-SCALE * (r[i] - r[j])))
      g = SCALE * (score - total * p)
      h = SCALE ** 2 * total * p * (1 - p)
      grad[i] += g
      grad[j] -= g
      hess[i, i] -= h
      hess[j, j] -= h
      hess[i, j] += h
      hess[j, i] += h
    step = np.linalg.solve(hess, grad)
    r -= step
    if np.max(np.abs(step)) < 1e-6:
      break
  return r, np.linalg.inv(-hess)


def main():
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("runs")
  parser.add_argument("out")
  parser.add_argument("--anchor", default="R6_366")
  parser.add_argument("--dash", help="also write the chart's rows here: {rows, meta}, the "
                      "players with this script's own text and its input described")
  args = parser.parse_args()
  found, skipped = matches(args.runs)
  info, games = {}, collections.defaultdict(lambda: [0, 0, 0])
  count, files = collections.Counter(), collections.defaultdict(list)
  for a, b, won, drawn, lost, path in found:
    for name, kind, step, run in (a, b):
      info[name] = (kind, step, run)
      count[name] += won + drawn + lost
      files[name].append(os.path.relpath(path, args.runs))
    g = games[(a[0], b[0])]
    g[0] += won
    g[1] += drawn
    g[2] += lost
  # Only the players joined to the anchor by matches.
  links = collections.defaultdict(set)
  for a, b in games:
    links[a].add(b)
    links[b].add(a)
  joined, todo = {args.anchor}, [args.anchor]
  while todo:
    for m in links[todo.pop()] - joined:
      joined.add(m)
      todo.append(m)
  names = sorted(joined)
  pairs = [(a, b, *g) for (a, b), g in games.items() if a in joined]
  r, cov = fit(pairs, names)
  k = names.index(args.anchor)
  out = []
  for i, name in enumerate(names):
    var = cov[i, i] + cov[k, k] - 2 * cov[i, k]
    kind, step, run = info[name]
    out.append({"name": name, "kind": kind, "run": run, "step": step,
                "uct_c": float(name.rpartition("@")[2]) if "@" in name else 2.0,
                "elo": round(float(r[i] - r[k]), 1),
                "ci95": round(1.96 * math.sqrt(max(var, 0.0)), 1), "pairs": count[name],
                "matches": len(files[name])})
  record = {"anchor": args.anchor, "prior_sd": PRIOR_SD, "players": out,
            "matches_used": len(pairs), "match_files": len(found),
            "left_out_unjoined": sorted(set(info) - joined), "skipped": dict(skipped),
            "head_to_head": [{"a": a, "b": b, "won": w, "drawn": d, "lost": l}
                             for a, b, w, d, l in pairs]}
  with open(args.out, "w") as f:
    json.dump(record, f, indent=1)
  if args.dash:
    meta = [{"label": "elo_ratings.py", "value": open(os.path.abspath(__file__)).read(),
             "type": "code", "lang": "python"},
            {"label": "Input", "value": f"{len(found)} recorded matches at the stops' protocol "
             f"(100 simulations a side; a network at uct_c 2, or at 0.75 or 0.5 as NAME@0.75, NAME@0.5), "
             f"{sum(won + d + l for _, _, won, d, l in pairs)} pairs; left out: {dict(skipped)}"},
            {"label": "Anchor", "value": f"{args.anchor} = 0"}]
    with open(args.dash, "w") as f:
      json.dump({"rows": out, "meta": meta}, f, indent=1)
  print(f"{len(names)} players from {len(found)} match files ({dict(skipped)} skipped); "
        f"{len(set(info) - joined)} not joined to {args.anchor}")


if __name__ == "__main__":
  main()

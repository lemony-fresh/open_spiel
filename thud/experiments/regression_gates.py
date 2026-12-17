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

"""The regression gates (thud/DESIGN_dwarf_signal.md, section 7; thud/PLAN.md, the GPU
readiness checklist): did a candidate network lose a skill against the anchor (M102)?
Each gate compares the two on the same openings or positions, paired, one-sided at 2
standard errors (the blunders at 4 percentage points):

  alpha-beta, dwarfs   our dwarfs' margin against alpha-beta depth 1     fails if lower by > 2 SE
  alpha-beta, trolls   our trolls' margin against depth 2's dwarfs       fails if lower by > 2 SE
  teacher:5, dwarfs    our dwarfs' margin against the finer teacher:5's  fails if lower by > 2 SE
                       trolls (az_match b=teacher:5 with the finer
                       evaluation, as every R8 stop plays it; 2026-11-09:
                       depth 2's dwarfs no longer test our trolls — R8_665
                       +30.30 of the 32 possible against them)
  teacher:5, trolls    our trolls' margin against its dwarfs             fails if lower by > 2 SE
  blunders             the share of our dwarf moves against hexparrot   fails if >= 4 points higher
                       that blunder a dwarf (az_blunder_probe's rule: a
                       move capturing nothing, ending next to a troll,
                       whose dwarf the reply takes; after the 4 opening
                       plies), the SE clustered by battle (a bootstrap
                       over the pairs)
  troll kills          trolls our dwarfs kill a battle, against          fails if lower by > 2 SE
                       hexparrot and against alpha-beta depth 1
  short hurls          the long-capture probe's built hurls of 2-3       fails if lower by > 2 SE
                       squares: the capture the prior's top move
  trolls' captures     troll positions of self-play with a capture       fails if lower by > 2 SE
                       (az_capture_targets on the same logs): the
                       prior's top move a capture
  long hurls           built hurls of 4+ squares                         never fails: monitored
  dead channels        az_dormant_probe: channels never above 0, in the  never fails: monitored
                       trunk and in the heads, and τ-dormant ones (the
                       largest τ measured), beside the anchor's and a
                       fresh network's (2026-10-18, the capacity tests)
  plasticity           az_plasticity: how far random targets are fitted  never fails: monitored
                       (policy + value loss at the end), beside the
                       anchor's and a fresh network's of the same width
                       (from the candidate's file first), and the
                       weights' norm (2026-10-18)
  trunk gradients      az_restructure's report before its first batch:   never fails: monitored
                       the value loss's pull on the shared layers against
                       the policy loss's (the ratio of the gradients'
                       sizes, weighted) and the cosine between the two —
                       +1 the same direction, 0 unrelated, -1 opposed
                       (2026-10-19)
  late captures        captures our network makes against hexparrot      never fails: monitored
                       after more than --late_after (100) turns without
                       one, a battle, as trolls and as dwarfs, beside the
                       anchor's — the indicator for self-play's
                       no-capture limit of 100 (2026-10-19): does a
                       network trained at it still grind out late
                       captures in games at the limit 200?
  inference precision  az_precision_probe on the network: how often its   never fails: monitored
                       search chooses float32's move in each lower
                       precision, the near ties among the differences,
                       and float32 with another seed (the control) —
                       whether bfloat16 inference drifts as networks
                       train (2026-10-19)

Inputs: az_match games files (games=PATH) of both networks against alpha-beta 1, alpha-beta
2, the finer teacher:5 (t5) and hexparrot on the same openings (the same seed); az_long_capture_probe output holding
both networks (net = their names); and az_capture_targets output of each on the same logs
(the same positions in the same order, checked by their legal moves and captures);
az_dormant_probe and az_plasticity output holding the candidate (and the anchor, if
measured); az_restructure output per network for the trunk's gradients (NAME=FILE);
az_precision_probe output per network (NAME=FILE). A gate whose files are not given is skipped,
and said so. A failed gate means "look into it" (a rerun with more battles first), not an
automatic verdict: seven measures at 2 standard errors trip ~15% of the time on an
unchanged network (section 7; nine with the two teacher:5 gates, ~19% if independent).

--unpaired t5 (2026-12-17): the two teacher:5 gates unpaired — each network's mean margin over
all its games on that side, the standard error from both sides' variances — so that a file
name may join several files with '+', the anchor's games on several seeds pooled. For an
anchor whose reading on the stops' openings was lucky and is reused at every stop: R8_665's
dwarfs scored -2.20 on the stops' 40 openings (seed 1) and -4.49 on 80 fresh ones (seed 2),
and the paired gate failed at five stops of fourteen, each passing on the fresh openings. The
pairing bought little there: over 14 networks the pairs' dwarfs margins correlated +0.16 with
R8_665's, the paired standard error 0.92 against 0.99 unpaired. Several files under a key are
refused without --unpaired for that key (the paired gates would pair the wrong battles).

  python3 thud/experiments/regression_gates.py --candidate N121 --anchor M102 \\
    --games N121:ab1=FILE,ab2=FILE,t5=FILE,hexparrot=FILE --games M102:ab1=FILE,... \\
    --probe FILE [--probe FILE ...] --captures N121=FILE --captures M102=FILE \\
    [--dormant FILE ...] [--plasticity FILE ...] [--gradients NAME=FILE ...] \\
    [--precision NAME=FILE ...] [--unpaired t5] [--json]
"""

import argparse
import json
import math
import os
import random
import re
import sys

OPENING = 4  # az_match's default opening plies, which az_blunder_probe skips.
DESTINATION = re.compile(r"\(\d+,\d+\)-\((\d+),(\d+)\)")


def battles(path):
  """The battles of a games file, or of several joined with '+' (their pairs then (file, pair))."""
  paths = path.split("+")
  out = []
  for i, p in enumerate(paths):
    for line in open(p):
      if line.strip():
        b = json.loads(line)
        if len(paths) > 1:
          b["pair"] = (i, b["pair"])
        out.append(b)
  return out


def by_pair(path, player):
  """{pair: battle} for the battles in which our network played `player`."""
  return {b["pair"]: b for b in battles(path) if b["a_player"] == player}


def paired(a, b, f):
  """Mean and standard error of f(a) - f(b) over the pairs both have."""
  d = [f(a[p]) - f(b[p]) for p in a if p in b]
  n = len(d)
  m = sum(d) / n
  se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n) if n > 1 else float("inf")
  return m, se, n


def unpaired(a, b, f):
  """Mean and standard error of mean f(a) - mean f(b), each over all its battles; their counts."""
  x, y = [f(v) for v in a.values()], [f(v) for v in b.values()]
  if len(x) < 2 or len(y) < 2:
    return 0.0, float("inf"), (len(x), len(y))
  mx, my = sum(x) / len(x), sum(y) / len(y)
  vx = sum((v - mx) ** 2 for v in x) / (len(x) - 1)
  vy = sum((v - my) ** 2 for v in y) / (len(y) - 1)
  return mx - my, math.sqrt(vx / len(x) + vy / len(y)), (len(x), len(y))


def board_cells(state):
  return str(state).split("\n")[:15]


def next_to_troll(rows, r, c):
  for dr in (-1, 0, 1):
    for dc in (-1, 0, 1):
      if (dr or dc) and 0 <= r + dr < 15 and 0 <= c + dc < 15 and rows[r + dr][c + dc] == "T":
        return True
  return False


def blunders(battle, game):
  """(our dwarf moves, blunders) in one battle our network played as the dwarfs."""
  state = game.new_initial_state()
  moves = battle["actions"]
  ours = count = 0
  for i in range(len(moves) - 1):
    action = state.string_to_action(moves[i])
    if i >= OPENING and state.current_player() == 0:
      ours += 1
      if not moves[i].endswith("x"):
        r, c = map(int, DESTINATION.search(moves[i]).groups())
        after = state.child(action)
        if next_to_troll(board_cells(after), r, c):
          replied = after.child(after.string_to_action(moves[i + 1]))
          if board_cells(replied)[r][c] != "d":
            count += 1
    state.apply_action(action)
  return ours, count


def kills(battle):
  """Trolls our dwarfs killed: their captures (each a hurl taking one troll)."""
  state_player = 0  # The dwarfs move first; plies alternate.
  n = 0
  for i, move in enumerate(battle["actions"]):
    if i % 2 == state_player and i >= OPENING and move.endswith("x"):
      n += 1
  return n


def probe_cases(paths, net, keep):
  """{(position key): top} for the probe's per-case lines of `net` that `keep` accepts.

  The probe writes each network's cases in the same order, so the case's index among
  the lines of its (source, kind, k) is its key."""
  out, seen = {}, {}
  for path in paths:
    for line in open(path):
      d = json.loads(line)
      if d.get("summary") or d.get("net") != net or not keep(d):
        continue
      group = (d["source"], d["kind"], d["k"], d["direction"])
      i = seen.get(group, 0)
      seen[group] = i + 1
      out[group + (i,)] = 1.0 if d["rank"] == 1 else 0.0
  return out


def dormant_nets(paths):
  """{net: dead and dormant channels} from az_dormant_probe outputs; a later file's
  measurement of a network replaces an earlier one's."""
  out = {}
  for path in paths:
    nets = {}
    for line in open(path):
      if not line.strip():
        continue
      d = json.loads(line)
      if d.get("summary"):
        continue
      tau = max(d["dormant"], key=float)
      n = nets.setdefault(d["net"], {"channels": 0, "dead": 0, "trunk_dead": 0,
                                     "head_dead": 0, "dormant": 0, "tau": tau})
      n["channels"] += d["channels"]
      n["dead"] += d["dead"]
      n["dormant"] += d["dormant"][tau]
      trunk = d["layer"] == "input" or d["layer"].startswith("torso_")
      n["trunk_dead" if trunk else "head_dead"] += d["dead"]
    out.update(nets)
  return out


def plasticity_nets(paths):
  """{net: az_plasticity's summary, with the batches learnt and the file's index}."""
  out = {}
  for i, path in enumerate(paths):
    batches = {}
    for line in open(path):
      if not line.strip():
        continue
      d = json.loads(line)
      if d.get("summary"):
        out[d["net"]] = dict(d, batches=batches.get(d["net"], 0), file=i)
      else:
        batches[d["net"]] = max(batches.get(d["net"], 0), d["batches"])
  return out


QUIET = re.compile(r"turns_without_capture=(\d+)")


def late_captures(battle, game, after):
  """Captures our network (a_player) makes after more than `after` turns without one."""
  state = game.new_initial_state()
  quiet = ours = 0
  for action in battle["actions"]:
    if state.is_terminal():
      break
    mover = state.current_player()
    state.apply_action(state.string_to_action(action))
    turns = int(QUIET.search(str(state)).group(1))
    if turns == 0 and quiet > after and mover == battle["a_player"]:
      ours += 1
    quiet = turns
  return ours


def proportion_gate(name, cand, anchor, threshold_se=2.0, monitored=False):
  keys = [k for k in cand if k in anchor]
  if not keys:
    return {"gate": name, "skipped": "no positions of both networks"}
  d = [cand[k] - anchor[k] for k in keys]
  n = len(d)
  m = sum(d) / n
  se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n) if n > 1 else float("inf")
  return {"gate": name, "candidate": sum(cand[k] for k in keys) / n,
          "anchor": sum(anchor[k] for k in keys) / n, "difference": m, "se": se,
          "positions": n, "fails": (not monitored) and m < -threshold_se * se,
          "monitored": monitored}


def main():
  parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
  parser.add_argument("--candidate", required=True)
  parser.add_argument("--anchor", required=True)
  parser.add_argument("--games", action="append", default=[],
                      help="NAME:ab1=FILE,ab2=FILE,t5=FILE,hexparrot=FILE (any of them)")
  parser.add_argument("--probe", action="append", default=[])
  parser.add_argument("--captures", action="append", default=[],
                      help="NAME=FILE: az_capture_targets output, one per network")
  parser.add_argument("--dormant", action="append", default=[],
                      help="az_dormant_probe output (monitored)")
  parser.add_argument("--plasticity", action="append", default=[],
                      help="az_plasticity output (monitored)")
  parser.add_argument("--gradients", action="append", default=[],
                      help="NAME=FILE: az_restructure output, its report before the first "
                           "batch (monitored)")
  parser.add_argument("--precision", action="append", default=[],
                      help="NAME=FILE: az_precision_probe output (monitored)")
  parser.add_argument("--late_after", type=int, default=100,
                      help="late captures: after more than this many turns without one")
  parser.add_argument("--bootstrap", type=int, default=2000)
  parser.add_argument("--unpaired", action="append", default=[], choices=["t5"],
                      help="the teacher:5 gates unpaired, each network's games pooled ('+')")
  parser.add_argument("--json", action="store_true", help="one JSON line per gate")
  args = parser.parse_args()

  files = {}
  for spec in args.games:
    name, rest = spec.split(":", 1)
    files[name] = dict(kv.split("=", 1) for kv in rest.split(","))
    for key, path in files[name].items():
      if "+" in path and key not in args.unpaired:
        parser.error(f"{name}:{key} joins several files: only with --unpaired {key}")
  cand, anch = files.get(args.candidate, {}), files.get(args.anchor, {})
  results = []

  def margin_gate(name, key, player):
    if key not in cand or key not in anch:
      return {"gate": name, "skipped": f"no {key} games of both networks"}
    if key in args.unpaired:
      m, se, games = unpaired(by_pair(cand[key], player), by_pair(anch[key], player),
                              lambda b: b["a_margin"])
      return {"gate": name, "difference": m, "se": se, "unpaired": True, "games": list(games),
              "fails": m < -2 * se}
    m, se, n = paired(by_pair(cand[key], player), by_pair(anch[key], player),
                      lambda b: b["a_margin"])
    return {"gate": name, "difference": m, "se": se, "pairs": n, "fails": m < -2 * se}

  results.append(margin_gate("alpha-beta, dwarfs (depth 1)", "ab1", 0))
  results.append(margin_gate("alpha-beta, trolls (depth 2's dwarfs)", "ab2", 1))
  results.append(margin_gate("teacher:5, dwarfs (its trolls)", "t5", 0))
  results.append(margin_gate("teacher:5, trolls (its dwarfs)", "t5", 1))

  if "hexparrot" in cand and "hexparrot" in anch:
    import pyspiel  # Only the blunder gate needs the game.
    game = pyspiel.load_game("thud")
    a = {p: blunders(b, game) for p, b in by_pair(cand["hexparrot"], 0).items()}
    b = {p: blunders(x, game) for p, x in by_pair(anch["hexparrot"], 0).items()}
    pairs = [p for p in a if p in b]
    rate = lambda d, ps: sum(d[p][1] for p in ps) / sum(d[p][0] for p in ps)
    diff = rate(a, pairs) - rate(b, pairs)
    rng = random.Random(1)
    boots = []
    for _ in range(args.bootstrap):
      ps = [rng.choice(pairs) for _ in pairs]
      boots.append(rate(a, ps) - rate(b, ps))
    mb = sum(boots) / len(boots)
    se = math.sqrt(sum((x - mb) ** 2 for x in boots) / (len(boots) - 1))
    results.append({"gate": "blunders (against hexparrot)", "candidate": rate(a, pairs),
                    "anchor": rate(b, pairs), "difference": diff, "se": se,
                    "candidate_counts": [sum(a[p][1] for p in pairs), sum(a[p][0] for p in pairs)],
                    "anchor_counts": [sum(b[p][1] for p in pairs), sum(b[p][0] for p in pairs)],
                    "battles": len(pairs), "fails": diff >= 0.04})
  else:
    results.append({"gate": "blunders (against hexparrot)", "skipped": "no hexparrot games of both"})

  for key, opponent in (("hexparrot", "hexparrot"), ("ab1", "alpha-beta depth 1")):
    if key in cand and key in anch:
      m, se, n = paired(by_pair(cand[key], 0), by_pair(anch[key], 0), kills)
      results.append({"gate": f"troll kills (against {opponent})", "difference": m, "se": se,
                      "pairs": n, "fails": m < -2 * se})
    else:
      results.append({"gate": f"troll kills (against {opponent})", "skipped": f"no {key} games"})

  if args.probe:
    short = lambda d: d["source"] == "built" and d["kind"] == "hurl" and d["k"] in (2, 3)
    longer = lambda d: d["source"] == "built" and d["kind"] == "hurl" and d["k"] >= 4
    for name, keep, monitored in (("short hurls (2-3 squares)", short, False),
                                  ("long hurls (4+ squares)", longer, True)):
      results.append(proportion_gate(name, probe_cases(args.probe, args.candidate, keep),
                                     probe_cases(args.probe, args.anchor, keep),
                                     monitored=monitored))
  else:
    for name in ("short hurls (2-3 squares)", "long hurls (4+ squares)"):
      results.append({"gate": name, "skipped": "no probe file"})

  captures = dict(spec.split("=", 1) for spec in args.captures)
  gate = "trolls' captures (the prior's top move a capture)"
  if args.candidate in captures and args.anchor in captures:
    lines = {n: [json.loads(l) for l in open(captures[n]) if l.strip() and "summary" not in l]
             for n in (args.candidate, args.anchor)}
    a, b = lines[args.candidate], lines[args.anchor]
    if len(a) != len(b) or any((x["legal"], x["captures"]) != (y["legal"], y["captures"])
                               for x, y in zip(a, b)):
      results.append({"gate": gate, "skipped": "the two files are not the same positions"})
    else:
      results.append(proportion_gate(
          gate, {i: float(x["prior_top_captures"]) for i, x in enumerate(a)},
          {i: float(y["prior_top_captures"]) for i, y in enumerate(b)}))
  else:
    results.append({"gate": gate, "skipped": "no az_capture_targets files of both"})

  # Monitored, never failing (2026-10-18): the capacity tests.
  gate = "dead channels (trunk, heads)"
  dormant = dormant_nets(args.dormant)
  if args.candidate in dormant:
    def says(n):
      return (f"{n['trunk_dead']} in the trunk, {n['head_dead']} in the heads of "
              f"{n['channels']} (dormant at τ {n['tau']}: {n['dormant']})")
    c = dormant[args.candidate]
    text = f"{args.candidate} {says(c)}"
    if args.anchor in dormant:
      text += f"; {args.anchor} {says(dormant[args.anchor])}"
    if "fresh" in dormant:
      text += f"; a fresh network {says(dormant['fresh'])}"
    results.append({"gate": gate, "monitored": True, "fails": False, "text": text,
                    "candidate": c, "anchor": dormant.get(args.anchor),
                    "fresh": dormant.get("fresh")})
  else:
    results.append({"gate": gate, "skipped": f"no az_dormant_probe file with {args.candidate}"})
  gate = "plasticity (random targets: policy + value loss at the end)"
  plastic = plasticity_nets(args.plasticity)
  if args.candidate in plastic:
    c = plastic[args.candidate]
    fit = lambda n: n["last_policy"] + n["last_value"]
    # Files written before az_plasticity marked its fresh networks: named f<width>.
    is_fresh = lambda n: n.get("fresh", n["net"] == f"f{n['width']}")
    # The fresh network of the candidate's width and batches (2026-10-28: the control is
    # trained only every 4th time, so it may come from an earlier stop's file — named then;
    # one learnt for another number of batches is no control).
    fresh = sorted((n for n in plastic.values() if is_fresh(n) and n["width"] == c["width"]
                    and n["batches"] == c["batches"]),
                   key=lambda n: n["file"] != c["file"])
    text = (f"{args.candidate} {fit(c):.3f} after {c['batches']} batches (weights' norm "
            f"{c['weight_norm']:.1f})")
    if args.anchor in plastic:
      a = plastic[args.anchor]
      text += f"; {args.anchor} {fit(a):.3f} (norm {a['weight_norm']:.1f})"
    if fresh:
      text += f"; a fresh network of width {c['width']} {fit(fresh[0]):.3f}"
      if fresh[0]["file"] != c["file"]:
        text += f" (from {os.path.basename(args.plasticity[fresh[0]['file']])})"
    else:
      text += f"; no fresh network at {c['batches']} batches"
    results.append({"gate": gate, "monitored": True, "fails": False, "text": text,
                    "candidate": fit(c), "candidate_norm": c["weight_norm"],
                    "anchor": fit(plastic[args.anchor]) if args.anchor in plastic else None,
                    "fresh": fit(fresh[0]) if fresh else None, "batches": c["batches"],
                    "fresh_file": args.plasticity[fresh[0]["file"]] if fresh else None})
  else:
    results.append({"gate": gate, "skipped": f"no az_plasticity file with {args.candidate}"})

  gate = "trunk gradients (the value's pull against the policy's, their cosine)"
  pulls = {}
  for spec in args.gradients:
    name, path = spec.split("=", 1)
    for line in open(path):
      if line.strip() and json.loads(line).get("batches") == 0:
        pulls[name] = json.loads(line)["gradients"]
        break
  if args.candidate in pulls:
    says = lambda g: f"{g['weighted_value_to_policy']:.2f}x, cosine {g['cosine']:+.2f}"
    text = f"{args.candidate} {says(pulls[args.candidate])}"
    if args.anchor in pulls:
      text += f"; {args.anchor} {says(pulls[args.anchor])}"
    results.append({"gate": gate, "monitored": True, "fails": False, "text": text,
                    "candidate": pulls[args.candidate], "anchor": pulls.get(args.anchor)})
  else:
    results.append({"gate": gate, "skipped": f"no az_restructure report for {args.candidate}"})

  gate = f"late captures (after {args.late_after}+ quiet turns, against hexparrot, a battle)"
  if "hexparrot" in cand:
    import pyspiel
    game = pyspiel.load_game("thud")
    def per_side(path):
      out = {}
      for side, player in (("trolls", 1), ("dwarfs", 0)):
        battles = list(by_pair(path, player).values())
        out[side] = sum(late_captures(b, game, args.late_after) for b in battles) / max(len(battles), 1)
      return out
    c = per_side(cand["hexparrot"])
    text = f"{args.candidate} as trolls {c['trolls']:.2f}, as dwarfs {c['dwarfs']:.2f}"
    a = per_side(anch["hexparrot"]) if "hexparrot" in anch else None
    if a:
      text += f"; {args.anchor} as trolls {a['trolls']:.2f}, as dwarfs {a['dwarfs']:.2f}"
    results.append({"gate": gate, "monitored": True, "fails": False, "text": text,
                    "candidate": c, "anchor": a})
  else:
    results.append({"gate": gate, "skipped": f"no hexparrot games of {args.candidate}"})

  gate = "inference precision (the search's move as float32's)"
  probes = {}
  for spec in args.precision:
    name, path = spec.split("=", 1)
    rows = [json.loads(l) for l in open(path) if l.strip()]
    # Keyed by the precision, and the layout if not plain (az_precision_probe layouts=,
    # 2026-11-11): "bfloat16", "bfloat16 folded_channels_last".
    probes[name] = {r["against"] + ("" if r.get("layout", "plain") == "plain"
                                    else " " + r["layout"]): r
                    for r in rows if r.get("part") == "searches"}
  if args.candidate in probes:
    def says(name):
      parts = []
      for against, r in probes[name].items():
        label = "float32 again" if against.startswith("float32") else against
        parts.append(f"{label} {100 * r['same_share']:.1f}% ({r['near_ties']} near ties of "
                     f"{r['different']})")
      return ", ".join(parts)
    text = f"{args.candidate} {says(args.candidate)}"
    if args.anchor in probes:
      text += f"; {args.anchor} {says(args.anchor)}"
    results.append({"gate": gate, "monitored": True, "fails": False, "text": text,
                    "candidate": probes[args.candidate], "anchor": probes.get(args.anchor)})
  else:
    results.append({"gate": gate, "skipped": f"no az_precision_probe file for {args.candidate}"})

  failed = [r["gate"] for r in results if r.get("fails")]
  if args.json:
    for r in results:
      print(json.dumps(r))
    print(json.dumps({"summary": True, "candidate": args.candidate, "anchor": args.anchor,
                      "failed": failed}))
  else:
    print(f"Regression gates: {args.candidate} against the anchor {args.anchor}")
    for r in results:
      if "skipped" in r:
        print(f"  SKIP  {r['gate']}: {r['skipped']}")
        continue
      verdict = "MONITOR" if r.get("monitored") else ("FAIL" if r["fails"] else "pass")
      if "text" in r:
        print(f"  {verdict:7} {r['gate']}: {r['text']}")
        continue
      extra = ""
      if "candidate" in r:
        extra = f" ({r['candidate']:.3f} against {r['anchor']:.3f})"
      elif r.get("unpaired"):
        extra = f" (unpaired, {r['games'][0]} games against {r['games'][1]})"
      print(f"  {verdict:7} {r['gate']}: {r['difference']:+.3f} ± {r['se']:.3f}{extra}")
    print("  " + ("failed: " + ", ".join(failed) + " — look into it (a rerun with more battles "
                  "first)" if failed else "all gates pass"))
  return 1 if failed else 0


if __name__ == "__main__":
  sys.exit(main())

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

"""Tests reuse_targets.py on lines made by hand (az_reuse_targets' format):

  1. The measures by hand: the distance, agreement with ties shared, the mass outside the plain
     prior's top three, the noise's effect, the boost, the top move changed.
  2. The null — every variant the fresh search: no decision, the control not closer (the
     control gate: a probe that sees nothing decides nothing).
  3. Full reuse: reuse and the control closer, reuse's noise effect the fresh search's.
  4. The reset: reuse closer but its noise effect gone, the reset closer with it kept.
  5. No reuse: reuse and the reset both closer but without the noise's effect.
  6. Worse: reuse farther from the references on one side — not full reuse.
  7. Unclear: reuse's noise effect about half the fresh search's, its interval across the
     threshold — hold for the user; the same lines at threshold 0.25 give full reuse.
  8. A side without noise: n/a, which does not block.

  thud/run_tests.sh reuse_targets_test
"""

import json
import os
import random
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reuse_targets as rt  # pylint: disable=g-import-not-at-top

failures = 0


def check(ok, what):
  global failures
  print(("PASS " if ok else "FAIL ") + what)
  failures += not ok


def record(visits, top=None, priors=None):
  """A root record from {action: visits}."""
  priors = priors or {}
  children = [{"a": a, "p0": priors.get(a, 0.1), "p": priors.get(a, 0.1), "in": 0, "n": n,
               "q": 0.0, "u": 0.0, "s": 0.0} for a, n in visits.items()]
  if top is None:
    top = max(visits, key=lambda a: visits[a])
  return {"visits": sum(visits.values()) + 1, "given": 0, "collections": 0, "top": top,
          "untried": 0.0, "children": children}


BEST, OTHER, NOISED = 1, 2, 3  # The references' move, another, the move the noise favours.


def line(game, side, variants, epsilon=0.1):
  """variants: {(noise, variant): {action: visits}}; the references put 90% on BEST."""
  d = {"game": game, "move": 20, "side": side, "opening": False, "legal": 3, "budget": 100,
       "inherited": {"visits": 50, "top": 40, "second": 5},
       "noise": {"epsilon": epsilon, "alpha": 0.1, "top": NOISED, "max": 0.9}}
  for n in rt.NOISE:
    d[n] = {k: record(variants[n, k]) for k in rt.VARIANTS}
  d["refs"] = {"4000": {"top": BEST, "visits": [[BEST, 3600], [OTHER, 300], [NOISED, 99]]},
               "8000": {"top": BEST, "visits": [[BEST, 7300], [OTHER, 600], [NOISED, 99]]}}
  return d


def scenario(far, near, noise_shift, wiggle_seed=0, games=30, sides=("dwarfs", "trolls"),
             epsilon=None):
  """Lines where each variant's clean target is `far` or `near` the references and the noise
  moves `noise_shift[variant]` visits onto NOISED. A little noise per game keeps the intervals
  honest."""
  rng = random.Random(wiggle_seed)
  rows = []
  for g in range(games):
    for side in sides:
      for _ in range(3):
        w = rng.randint(-3, 3)
        variants = {}
        for k in rt.VARIANTS:
          base = near if k in noise_shift.get("near", ()) else far
          clean = {BEST: base + w, OTHER: 100 - base - w, NOISED: 1}
          s = noise_shift.get(k, 0)
          if callable(s):
            s = s(rng)
          noisy = {BEST: clean[BEST] - s, OTHER: clean[OTHER], NOISED: 1 + s}
          variants["clean", k] = clean
          variants["noisy", k] = noisy
        eps = epsilon.get(side, 0.1) if epsilon else 0.1
        rows.append(line(g, side, variants, eps))
  return rows


def run(rows, threshold=0.5):
  with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
    for d in rows:
      f.write(json.dumps(d) + "\n")
    path = f.name
  out = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                     "reuse_targets.py"), path, "--boot", "400",
                        "--threshold", str(threshold)], capture_output=True, text=True)
  os.unlink(path)
  if out.returncode != 0:
    print(out.stderr)
    return None, {}
  lines = [json.loads(l) for l in out.stdout.splitlines()]
  return lines[-1]["verdict"], {d["side"]: d for d in lines[:-1]}


def main():
  # 1. The measures by hand.
  p = {1: 0.6, 2: 0.3, 3: 0.1}
  q = {1: 0.5, 2: 0.5}
  check(abs(rt.tv(p, q) - 0.2) < 1e-12, "1. the distance: (0.1 + 0.2 + 0.1) / 2 = 0.2")
  check(rt.agrees({1: 0.4, 2: 0.4, 3: 0.2}, 2) == 0.5 and rt.agrees(p, 2) == 0,
        "1. agreement: ties shared (1/2), another top 0")
  rec = record({1: 50, 2: 30, 3: 10, 4: 10}, priors={1: 0.5, 2: 0.2, 3: 0.2, 4: 0.1})
  check(abs(rt.explore(rec) - 0.1) < 1e-12, "1. explore: the mass outside the plain prior's top three")
  d = line(0, "trolls", {(n, k): ({1: 60, 2: 30, 3: 10} if n == "noisy" else {1: 70, 2: 30})
                         for n in rt.NOISE for k in rt.VARIANTS})
  d["noisy"]["fresh"]["top"] = 2
  v = rt.position_values(d)
  check(abs(v["fresh.noise_effect"] - 0.1) < 1e-12 and abs(v["fresh.boost"] - 0.1) < 1e-12 and
        v["fresh.top_changed"] == 1 and v["reuse.top_changed"] == 0,
        "1. the noise's effect 0.1, the boost on the favoured move 0.1, the top changed where it did")

  # 2. The null.
  verdict, _ = run(scenario(60, 60, {k: 10 for k in rt.VARIANTS}))
  check(verdict is not None and verdict.startswith("no decision: the control"),
        f"2. the null: no decision, the control not closer ({verdict})")

  # 3. Full reuse.
  verdict, sides = run(scenario(60, 85, {"near": ("reuse", "control"), "fresh": 10, "reuse": 10,
                                         "reset": 10, "control": 10}))
  check(verdict == "full reuse", f"3. reuse closer, its noise effect kept: full reuse ({verdict})")
  ok = sides and all(s["readings"]["reuse"] == {"gain": "closer", "noise": "kept"} for s in sides.values())
  check(bool(ok), "3. ... both sides read closer and kept")

  # 4. The reset.
  verdict, _ = run(scenario(60, 85, {"near": ("reuse", "reset", "control"), "fresh": 10,
                                     "reuse": 0, "reset": 10, "control": 10}))
  check(verdict == "the reset", f"4. reuse blunts the noise, the reset keeps it: the reset ({verdict})")

  # 5. No reuse.
  verdict, _ = run(scenario(60, 85, {"near": ("reuse", "reset", "control"), "fresh": 10,
                                     "reuse": 0, "reset": 0, "control": 10}))
  check(verdict == "no reuse", f"5. both blunt the noise: no reuse ({verdict})")

  # 6. Worse on one side: the dwarfs' reuse farther.
  rows = scenario(60, 85, {"near": ("reuse", "control"), "fresh": 10, "reuse": 10, "reset": 0,
                           "control": 10}, sides=("trolls",))
  rows += scenario(60, 40, {"near": ("reuse",), "fresh": 10, "reuse": 10, "reset": 0,
                            "control": 10}, sides=("dwarfs",), wiggle_seed=1)
  verdict, sides = run(rows)
  check(verdict != "full reuse" and sides["dwarfs"]["readings"]["reuse"]["gain"] == "worse",
        f"6. reuse worse on one side: not full reuse ({verdict})")

  # 7. Unclear: reuse's shift 2 or 8 visits against the fresh search's 10 (ratio ~0.5).
  shaky = {"near": ("reuse", "control"), "fresh": 10, "reuse": lambda r: r.choice((2, 8)),
           "reset": 0, "control": 10}
  verdict, _ = run(scenario(60, 85, shaky, games=8))
  check(verdict is not None and verdict.startswith("hold: full reuse"),
        f"7. a noise ratio across the threshold: hold ({verdict})")
  verdict, _ = run(scenario(60, 85, shaky, games=8), threshold=0.25)
  check(verdict == "full reuse", f"7. ... the same lines at threshold 0.25: full reuse ({verdict})")

  # 8. A side without noise.
  quiet = scenario(60, 85, {"near": ("reuse", "control"), "fresh": 10, "reuse": 10, "reset": 10,
                            "control": 10}, epsilon={"dwarfs": 0})
  for d in quiet:  # Without noise the noisy targets are the clean ones.
    if d["side"] == "dwarfs":
      d["noisy"] = json.loads(json.dumps(d["clean"]))
  verdict, sides = run(quiet)
  check(verdict == "full reuse" and sides["dwarfs"]["readings"]["reuse"]["noise"] == "n/a",
        f"8. a side without noise reads n/a and does not block ({verdict})")

  print("FAILED" if failures else "ALL PASSED")
  return 1 if failures else 0


if __name__ == "__main__":
  sys.exit(main())

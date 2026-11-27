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

"""The value head's offline test read (2026-11-26; thud/PLAN.md #plan-value-head).

Each variant's held-out value error against the control's, paired by position: per side, the
mean of (v - t)^2 - (v_control - t)^2 over the held-out positions (az_restructure's
positions_out: index, side, target t, value v), with a 95% interval that resamples chunks of
256 consecutive positions (a buffer holds whole games in order, so neighbours are not
independent; ~a game a chunk), 2,000 times, seeded. A variant fits "clearly better" if its
interval lies below 0 on either side (the plan's reading). The first file is the control.

  python3 value_head_report.py A=CONTROL.jsonl B=FILE C=FILE ... [--json]
"""

import json
import random
import sys

CHUNK = 256
RESAMPLES = 2000


def load(path):
  rows = [json.loads(l) for l in open(path) if l.strip()]
  return {r["i"]: r for r in rows}


def interval(diffs_by_chunk, rng):
  """The mean and its 95% percentile interval over chunk resamples."""
  chunks = [c for c in diffs_by_chunk if c]
  total = sum(sum(c) for c in chunks)
  count = sum(len(c) for c in chunks)
  sums = [(sum(c), len(c)) for c in chunks]
  means = []
  for _ in range(RESAMPLES):
    s = n = 0
    for _ in range(len(sums)):
      a, b = sums[rng.randrange(len(sums))]
      s += a
      n += b
    means.append(s / n)
  means.sort()
  return {"mean": total / count, "low": means[int(0.025 * RESAMPLES)],
          "high": means[int(0.975 * RESAMPLES) - 1], "positions": count}


def main(argv):
  as_json = "--json" in argv
  specs = [a.split("=", 1) for a in argv if not a.startswith("--")]
  if len(specs) < 2:
    sys.exit(__doc__)
  control_name, control = specs[0][0], load(specs[0][1])
  for name, path in specs[1:]:
    variant = load(path)
    if set(variant) != set(control) or any(
        variant[i]["side"] != control[i]["side"] or variant[i]["target"] != control[i]["target"]
        for i in control):
      sys.exit(f"{name}: not the control's held-out positions ({path})")
    rng = random.Random(1)
    out = {"variant": name, "control": control_name}
    for side, label in ((0, "dwarfs"), (1, "trolls")):
      chunks = {}
      sq = sq_control = 0.0
      for i, r in control.items():
        if r["side"] != side:
          continue
        v = variant[i]
        d = (v["value"] - v["target"]) ** 2 - (r["value"] - r["target"]) ** 2
        chunks.setdefault(i // CHUNK, []).append(d)
        sq += (v["value"] - v["target"]) ** 2
        sq_control += (r["value"] - r["target"]) ** 2
      res = interval([chunks[k] for k in sorted(chunks)], rng)
      res["mse"] = sq / res["positions"]
      res["mse_control"] = sq_control / res["positions"]
      out[label] = res
    out["clearly_better"] = out["dwarfs"]["high"] < 0 or out["trolls"]["high"] < 0
    if as_json:
      print(json.dumps(out))
    else:
      parts = [f"{s} {out[s]['mean']:+.5f} ({out[s]['low']:+.5f} to {out[s]['high']:+.5f}; "
               f"{out[s]['mse']:.5f} against {out[s]['mse_control']:.5f})"
               for s in ("dwarfs", "trolls")]
      print(f"{name} against {control_name}: " + ", ".join(parts) +
            (" — clearly better" if out["clearly_better"] else ""))


if __name__ == "__main__":
  main(sys.argv[1:])

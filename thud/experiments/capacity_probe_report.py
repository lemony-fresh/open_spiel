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

"""The capacity probe's reading, part 2 (thud/PLAN.md #plan-capacity-probe).

From capacity_probe.sh's folder: measure.jsonl (az_absorption reference=: each network's CE
against the yardstick per position, the run's own network first) and the matches' summaries
(vs_ARM.jsonl: an arm against the base; base_vs_run.jsonl). Arms are named wWdD_shareS_seedN.
The rules, fixed before the run (more than one can hold):

  capacity    a bigger arm (another size, all the data, seed 1) has a CE below the base's by
              more than 0.01 nats on either side, the paired 95% interval below 0, and won its
              match against the base (the interval above 0);
  plasticity  the base's CE is below the run's network's by more than 0.01 on either side (the
              interval below 0), or the base beat the run's network (the interval above 0);
  amount      the base's CE is below the same size's at half the data by more than 0.01 on
              either side (the interval below 0): more games would help;
  quality     none of these: the targets are the limit.

Beside them, the base's second seed against the base (the seeds' spread).

Usage: capacity_probe_report.py OUT BASE_ARM_NAME
"""

import collections
import json
import math
import os
import re
import sys

THRESHOLD = 0.01
SIDES = ((0, "dwarfs"), (1, "trolls"))


def read_measures(path):
  """{net name: {position: (side, ce, value_error)}} and the names in order."""
  rows, order = collections.defaultdict(dict), []
  for line in open(path):
    d = json.loads(line)
    if d.get("summary"):
      continue
    name = os.path.basename(d["net"].rsplit(":", 1)[0].rstrip("/"))
    if name not in rows:
      order.append(name)
    rows[name][d["i"]] = (d["side"], d["ce"], d["value_error"])
  return rows, order


def paired(rows, a, b, side):
  """a's CE less b's over side's positions: (mean, low, high, positions)."""
  xs = [rows[a][i][1] - rows[b][i][1] for i in rows[a] if rows[a][i][0] == side and i in rows[b]]
  n = len(xs)
  if n == 0:
    return (math.nan, math.nan, math.nan, 0)
  m = sum(xs) / n
  half = 1.96 * math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n) if n > 1 else math.inf
  return (m, m - half, m + half, n)


def lower(rows, a, b):
  """Per side: (mean, low, high, n, a's CE below b's by more than the threshold)."""
  out = {}
  for side, label in SIDES:
    m, lo, hi, n = paired(rows, a, b, side)
    out[label] = (m, lo, hi, n, n > 0 and m < -THRESHOLD and hi < 0)
  return out


def match(path):
  """The match's (margin, low, high), or None if it is missing."""
  if not os.path.exists(path):
    return None
  for line in open(path):
    d = json.loads(line)
    if d.get("summary"):
      return (d["a_mean_pair_margin"], d["ci95"][0], d["ci95"][1])
  return None


def won(result):
  return result is not None and result[1] > 0


def describe(result):
  if result is None:
    return "no match"
  return "%+.2f (%+.2f to %+.2f)" % result


def describe_lower(res):
  return "; ".join("%s %+.4f (%+.4f to %+.4f, %d)%s" % (label, m, lo, hi, n, " LOWER" if flag else "")
                   for label, (m, lo, hi, n, flag) in res.items())


def reading(out, base):
  """The report's lines and the verdicts' names."""
  rows, order = read_measures(os.path.join(out, "measure.jsonl"))
  run = order[0]
  lines = ["the networks' CE against the yardstick (mean per side):"]
  for name in order:
    means = []
    for side, label in SIDES:
      v = [ce for s, ce, _ in rows[name].values() if s == side]
      means.append("%s %.4f" % (label, sum(v) / len(v) if v else math.nan))
    lines.append("  %s: %s" % (name, ", ".join(means)))
  size = re.sub(r"_share.*", "", base)
  verdicts = []
  # Capacity.
  for name in order[1:]:
    if name == base or not name.endswith("_share1_seed1") or name.startswith(size + "_"):
      continue
    res = lower(rows, name, base)
    m = match(os.path.join(out, "vs_%s.jsonl" % name))
    lines.append("capacity: %s against %s: CE %s; the match %s" % (name, base, describe_lower(res), describe(m)))
    if any(flag for *_, flag in res.values()) and won(m):
      verdicts.append("capacity (%s)" % name)
  # Plasticity.
  res = lower(rows, base, run)
  m = match(os.path.join(out, "base_vs_run.jsonl"))
  lines.append("plasticity: %s against %s: CE %s; the match %s" % (base, run, describe_lower(res), describe(m)))
  if any(flag for *_, flag in res.values()) or won(m):
    verdicts.append("plasticity")
  # The amount of data.
  half = "%s_share0.5_seed1" % size
  if half in rows:
    res = lower(rows, base, half)
    lines.append("amount: %s against %s: CE %s" % (base, half, describe_lower(res)))
    if any(flag for *_, flag in res.values()):
      verdicts.append("amount")
  # The seeds' spread.
  for name in order[1:]:
    if name.startswith(size + "_share1_seed") and name != base:
      res = lower(rows, name, base)
      m = match(os.path.join(out, "vs_%s.jsonl" % name))
      lines.append("seeds: %s against %s: CE %s; the match %s" % (name, base, describe_lower(res), describe(m)))
  if not verdicts:
    verdicts.append("quality")
  lines.append("reading: " + ", ".join(verdicts))
  return lines, verdicts


def main():
  if len(sys.argv) != 3:
    print(__doc__.strip().splitlines()[-1], file=sys.stderr)
    sys.exit(1)
  lines, _ = reading(sys.argv[1], sys.argv[2])
  print("\n".join(lines))


if __name__ == "__main__":
  main()

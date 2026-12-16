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
"""A training sweep: branches from one base, a round robin, the reading fixed beforehand.

thud/PLAN.md #plan-gpu-sweeps (the detailed plan). For a setting that acts only in self-play (root
noise, the temperature and its drop, late sampling), every arm — the control and the values tried —
is trained S times (seeds) for L steps from the same base, each branch with the base's recipe but its
arm's overrides; then every branch's final network plays every other's and the base network's; then
the ratings, each arm's effect against the control and its 95% interval from the branches' own
spread (so that the training noise between seeds counts). An arm is a candidate if that interval lies
above 0.

  python3 thud/sweep.py SPEC prepare|train|evaluate|report|run

SPEC, a JSON file:
  name       the sweep's name (its report's title)
  base       a run folder at rest at `step` (a snapshot: learner.jsonl's last step is `step`; its
             checkpoint--1, optimizer, replay_buffer.data, vpnet.pb, config.json)
  step       the base's step
  dir        the sweep's folder: a branch ARM_sN a branch, matches/, sweep.log, report.txt
  steps      L, the steps each branch trains
  seeds      S, the branches per arm
  control    the control arm's name (its overrides usually none)
  arms       {ARM: {CONFIG_KEY: VALUE, ...}}: each arm's changes to the base's config.json; every
             key must be in the base's config (a misspelt key would change nothing)
  trainer    {"bin": PATH, "env": {...}, "config": {...} (the machine's settings for every branch:
             actors, devices, ...), "at_once": K, "seconds_a_step": T (the time limit), "nice": N}
  matches    {"bin": PATH, "pairs": P, "seed": SEED, "at_once": K, "env": {...}, "args": [ARG=V,...]
             (az_match's, e.g. the stops' settings), "timeout": SECONDS, "nice": N}
Relative paths are the repository's. Every stage is resumable: a branch that reached its last step,
or a match with its summary, is skipped; `run` is the four in order. Exits non-zero if a stage did
not complete (the log says which).
"""

import filecmp
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Student's t at 97.5% by degrees of freedom (scipy.stats.t.ppf(0.975, df)); beyond 30, 1.96.
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110,
        18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def t975(df):
  return T975.get(df, 1.96)


class Sweep:

  def __init__(self, spec_path):
    self.spec = json.load(open(spec_path))
    s = self.spec
    for key in ("name", "base", "step", "dir", "steps", "seeds", "control", "arms", "trainer",
                "matches"):
      if key not in s:
        sys.exit(f"the spec has no {key}")
    if s["control"] not in s["arms"]:
      sys.exit(f"the control arm {s['control']} is not among the arms")
    self.dir = s["dir"]
    self.base = s["base"]
    self.step = int(s["step"])
    self.last = self.step + int(s["steps"])
    os.makedirs(os.path.join(self.dir, "matches"), exist_ok=True)

  def log(self, text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} sweep {self.spec['name']}: {text}"
    print(line, flush=True)
    with open(os.path.join(self.dir, "sweep.log"), "a") as f:
      f.write(line + "\n")

  def branches(self):  # [(arm, name, folder)], the arms in the spec's order.
    return [(arm, f"{arm}_s{k}", os.path.join(self.dir, f"{arm}_s{k}"))
            for arm in self.spec["arms"] for k in range(1, int(self.spec["seeds"]) + 1)]

  @staticmethod
  def last_step(folder):
    path = os.path.join(folder, "learner.jsonl")
    if not os.path.exists(path):
      return None
    last = None
    for line in open(path):
      try:
        last = json.loads(line)["step"]
      except (ValueError, KeyError):
        pass  # A truncated last line (a killed run), as the trainer skips it.
    return last

  # --- prepare -------------------------------------------------------------------------------
  def prepare(self):
    base_last = self.last_step(self.base)
    if base_last != self.step:
      self.log(f"the base {self.base} is at step {base_last}, not {self.step}: snapshot it at "
               f"{self.step} (thud/transfer_run.sh --state-only) and name the snapshot")
      return False
    config = json.load(open(os.path.join(self.base, "config.json")))
    for arm, overrides in self.spec["arms"].items():
      unknown = [k for k in overrides if k not in config]
      if unknown:
        self.log(f"arm {arm}: {unknown} not in the base's config.json (misspelt?): nothing prepared")
        return False
    unknown = [k for k in self.spec["trainer"].get("config", {}) if k not in config]
    if unknown:
      self.log(f"the trainer's settings {unknown} are not in the base's config.json: nothing prepared")
      return False
    files = ["learner.jsonl", "replay_buffer.data", "vpnet.pb", "checkpoint--1.pt",
             "checkpoint--1-optimizer.pt"]
    optional = [f"checkpoint-{self.step}.pt", f"checkpoint-{self.step}-optimizer.pt",
                "carried_games.txt"]
    for f in files:
      if not os.path.exists(os.path.join(self.base, f)):
        self.log(f"the base has no {f}: nothing prepared")
        return False
    for arm, name, folder in self.branches():
      if os.path.exists(os.path.join(folder, "config.json")):
        continue
      tmp = folder + ".preparing"
      shutil.rmtree(tmp, ignore_errors=True)
      os.makedirs(tmp)
      for f in files + [f for f in optional if os.path.exists(os.path.join(self.base, f))]:
        shutil.copyfile(os.path.join(self.base, f), os.path.join(tmp, f))
        if not filecmp_same(os.path.join(self.base, f), os.path.join(tmp, f)):
          self.log(f"{name}: the copy of {f} differs: stopped")
          return False
      c = dict(config)
      c.update(self.spec["trainer"].get("config", {}))
      c.update(self.spec["arms"][arm])
      c.update(path=folder, max_steps=self.last)
      json.dump(c, open(os.path.join(tmp, "config.json"), "w"), indent=2)
      json.dump({"arm": arm, "overrides": self.spec["arms"][arm], "base": self.base,
                 "step": self.step, "steps": int(self.spec["steps"])},
                open(os.path.join(tmp, "branch.json"), "w"), indent=2)
      os.rename(tmp, folder)  # Complete or absent: a stopped prepare leaves no half branch.
      self.log(f"{name} prepared: {self.spec['arms'][arm] or 'the control'}, to step {self.last}")
    return True

  # --- train ---------------------------------------------------------------------------------
  def train(self):
    t = self.spec["trainer"]
    todo = [(arm, name, folder) for arm, name, folder in self.branches()
            if (self.last_step(folder) or 0) < self.last]
    if not todo:
      self.log(f"every branch at step {self.last}")
      return True
    missing = [name for _, name, folder in todo if not os.path.exists(os.path.join(folder, "config.json"))]
    if missing:
      self.log(f"not prepared: {missing}")
      return False
    env = dict(os.environ, **{k: str(v) for k, v in t.get("env", {}).items()})
    limit = int(t.get("seconds_a_step", 7200))
    running, ok = [], True
    queue = list(todo)
    while queue or running:
      while queue and len(running) < int(t.get("at_once", 1)):
        arm, name, folder = queue.pop(0)
        steps_left = self.last - (self.last_step(folder) or self.step)
        cmd = ["timeout", str(steps_left * limit), "nice", "-n", str(t.get("nice", 19)),
               resolve(t["bin"]), os.path.join(folder, "config.json")]
        with open(os.path.join(folder, "command.txt"), "a") as f:
          f.write(" ".join(f"{k}={v}" for k, v in t.get("env", {}).items()) + " " + " ".join(cmd) + "\n")
        log = open(os.path.join(folder, "trainer.log"), "a")
        running.append((name, folder, subprocess.Popen(cmd, env=env, stdout=log, stderr=log), log))
        self.log(f"{name}: training from step {self.last_step(folder)} to {self.last}")
      time.sleep(float(t.get("poll_seconds", 10)))
      for item in list(running):
        name, folder, p, log = item
        if p.poll() is None:
          continue
        log.close()
        running.remove(item)
        reached = self.last_step(folder)
        if reached is not None and reached >= self.last:
          self.log(f"{name}: done, exit {p.returncode}, step {reached}")
        else:
          ok = False
          self.log(f"*** {name}: FAILED, exit {p.returncode}, step {reached} (its trainer.log) ***")
    return ok

  # --- evaluate ------------------------------------------------------------------------------
  def players(self):  # {player: "DIR:STEP"}: the branches' final networks and the base.
    p = {name: f"{folder}:{self.last}" for _, name, folder in self.branches()}
    p["base"] = f"{self.base}:{self.step}"
    return p

  def match_path(self, a, b):
    return os.path.join(self.dir, "matches", f"{a}__vs__{b}")

  @staticmethod
  def complete(path):
    if not os.path.exists(path + ".jsonl"):
      return False
    for line in open(path + ".jsonl"):
      try:
        if json.loads(line).get("summary"):
          return True
      except ValueError:
        pass
    return False

  def evaluate(self):
    m = self.spec["matches"]
    for _, name, folder in self.branches():
      if (self.last_step(folder) or 0) < self.last:
        self.log(f"{name} is not trained to {self.last}: train first")
        return False
    players = self.players()
    pairs = [(a, b) for a, b in itertools.combinations(players, 2)
             if not self.complete(self.match_path(a, b))]
    if not pairs:
      self.log(f"every match of the round robin done ({len(players)} players)")
      return True
    env = dict(os.environ, **{k: str(v) for k, v in m.get("env", {}).items()})
    running, ok = [], True
    queue = list(pairs)
    self.log(f"the round robin: {len(pairs)} matches to play, {m.get('at_once', 1)} at once")
    while queue or running:
      while queue and len(running) < int(m.get("at_once", 1)):
        a, b = queue.pop(0)
        path = self.match_path(a, b)
        cmd = (["timeout", str(m.get("timeout", 14400)), "nice", "-n", str(m.get("nice", 19)),
                resolve(m["bin"]), f"a={players[a]}", f"b={players[b]}",
                f"pairs={m.get('pairs', 40)}", f"seed={m.get('seed', 1)}",
                f"games={path}_games.jsonl"] + list(m.get("args", [])))
        out, err = open(path + ".jsonl.part", "w"), open(path + ".err", "w")
        running.append((a, b, path, subprocess.Popen(cmd, env=env, stdout=out, stderr=err), out, err))
      time.sleep(float(m.get("poll_seconds", 10)))
      for item in list(running):
        a, b, path, p, out, err = item
        if p.poll() is None:
          continue
        out.close()
        err.close()
        running.remove(item)
        os.replace(path + ".jsonl.part", path + ".jsonl")
        if self.complete(path):
          self.log(f"{a} against {b}: {summary_text(path + '.jsonl')}")
        else:
          ok = False
          self.log(f"*** {a} against {b}: FAILED, exit {p.returncode} (its .err) ***")
    return ok

  # --- report --------------------------------------------------------------------------------
  def margins(self):  # [(a, b, mean pair margin of a, pairs)] for the complete matches.
    out = []
    players = list(self.players())
    for a, b in itertools.combinations(players, 2):
      path = self.match_path(a, b) + ".jsonl"
      if not self.complete(path[:-len(".jsonl")]):
        continue
      x = [d["a_as_dwarfs"] + d["a_as_trolls"] for d in map(json.loads, open(path))
           if "pair" in d]
      out.append((a, b, sum(x) / len(x), len(x)))
    return out

  def report(self):
    players = list(self.players())
    games = self.margins()
    want = len(players) * (len(players) - 1) // 2
    if len(games) < want:
      self.log(f"the round robin has {len(games)} of {want} matches: no report")
      return False
    arm_of = {name: arm for arm, name, _ in self.branches()}
    text = reading(self.spec["name"], players, games, arm_of, self.spec["control"],
                   list(self.spec["arms"]), self.spec["arms"], int(self.spec["steps"]))
    with open(os.path.join(self.dir, "report.txt"), "w") as f:
      f.write(text)
    for line in text.rstrip().split("\n"):
      self.log(line)
    return True


def resolve(path):
  return path if os.path.isabs(path) else os.path.join(REPO, path)


def filecmp_same(a, b):
  return filecmp.cmp(a, b, shallow=False)


def summary_text(path):
  for line in open(path):
    d = json.loads(line)
    if d.get("summary"):
      m = d.get("a_mean_pair_margin")
      ci = d.get("ci95") or ["?", "?"]
      return f"{m:+.2f} ({ci[0]} to {ci[1]})" if isinstance(m, (int, float)) else "done"
  return "?"


def ratings(players, games):
  """Least squares: margin(a, b) ≈ r_a − r_b, each match weighted by its pairs; Σ r = 0."""
  n = len(players)
  index = {p: i for i, p in enumerate(players)}
  # Normal equations with the constraint Σ r = 0 as one more row (a bordered system).
  size = n + 1
  m = [[0.0] * (size + 1) for _ in range(size)]
  for a, b, margin, pairs in games:
    i, j, w = index[a], index[b], float(pairs)
    m[i][i] += w
    m[j][j] += w
    m[i][j] -= w
    m[j][i] -= w
    m[i][size] += w * margin
    m[j][size] -= w * margin
  for i in range(n):
    m[i][n] = m[n][i] = 1.0
  # Gaussian elimination with partial pivoting.
  for c in range(size):
    pivot = max(range(c, size), key=lambda r: abs(m[r][c]))
    if abs(m[pivot][c]) < 1e-12:
      raise ValueError("the round robin does not connect every player")
    m[c], m[pivot] = m[pivot], m[c]
    for r in range(size):
      if r != c and m[r][c]:
        f = m[r][c] / m[c][c]
        for k in range(c, size + 1):
          m[r][k] -= f * m[c][k]
  return {p: m[index[p]][size] / m[index[p]][index[p]] for p in players}


def reading(name, players, games, arm_of, control, arms, overrides, steps):
  """The rule fixed beforehand (thud/PLAN.md #plan-gpu-sweeps), as a report's text."""
  r = ratings(players, games)
  by_arm = {a: [r[p] for p in players if arm_of.get(p) == a] for a in arms}
  mean = {a: sum(v) / len(v) for a, v in by_arm.items()}
  residuals = [x - mean[a] for a, v in by_arm.items() for x in v]
  df = len(residuals) - len(arms)
  lines = [f"the sweep {name}: {len(players)} players, {len(games)} matches, {steps} steps a branch"]
  if df < 1:
    lines.append("one branch an arm: no spread between seeds to judge by — no candidate")
    s2 = None
  else:
    s2 = sum(e * e for e in residuals) / df
    lines.append(f"the spread between seeds (a branch's rating about its arm's mean): "
                 f"{math.sqrt(s2):.2f} points, {df} degrees of freedom")
  lines.append(f"the base's rating {r['base']:+.2f} against the control's {mean[control]:+.2f}: "
               f"{mean[control] - r['base']:+.2f} gained in {steps} steps")
  candidates = []
  for a in arms:
    branch_text = ", ".join(f"{x:+.2f}" for x in by_arm[a])
    if a == control:
      lines.append(f"  {a} (control): {mean[a]:+.2f} (branches {branch_text})")
      continue
    effect = mean[a] - mean[control]
    if s2 is None:
      lines.append(f"  {a} {overrides[a]}: {effect:+.2f} against the control (branches {branch_text})")
      continue
    se = math.sqrt(s2 * (1 / len(by_arm[a]) + 1 / len(by_arm[control])))
    lo, hi = effect - t975(df) * se, effect + t975(df) * se
    if lo > 0:
      candidates.append((effect, a))
    lines.append(f"  {a} {overrides[a]}: {effect:+.2f} ({lo:+.2f} to {hi:+.2f}) against the control"
                 f" (branches {branch_text})")
  if candidates:
    best = max(candidates)[1]
    lines.append(f"the rule: {best} a candidate {overrides[best]}"
                 + (f" (also {', '.join(a for _, a in sorted(candidates, reverse=True)[1:])})"
                    if len(candidates) > 1 else "")
                 + " — the user decides on the change")
  else:
    lines.append(f"the rule: no arm's interval above 0 — the control stays")
  return "\n".join(lines) + "\n"


def main(argv):
  if len(argv) != 3 or argv[2] not in ("prepare", "train", "evaluate", "report", "run"):
    sys.exit(__doc__)
  sweep = Sweep(argv[1])
  stages = ["prepare", "train", "evaluate", "report"] if argv[2] == "run" else [argv[2]]
  for stage in stages:
    if not getattr(sweep, stage)():
      sweep.log(f"{stage}: not complete — the run stops here (rerun to resume)")
      return 1
  return 0


if __name__ == "__main__":
  sys.exit(main(sys.argv))

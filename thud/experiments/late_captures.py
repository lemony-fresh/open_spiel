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

"""Would longer games let the dwarfs capture more? (the user, 2026-11-23)

Self-play ends a game after 100 turns without a capture (since 2026-10-19), every match
after 200. This replays games and reads two things off them:

  the hazard   the captures by each side per 1,000 turns, by the turns since the last
               capture when they came (0-24, 25-49, ... 175-199): a side that builds up an
               attack over a long quiet stretch shows a hazard rising with it, one that
               cannot shows it falling to nothing
  the stall    the last stretch without a capture (the game's end), and along it the
               finer evaluation's positional terms (teacher_terms.py) by the turns into it:
               the dwarfs' hurl reach and the trolls a hurl could take now — rising toward
               the end if the dwarfs were building a threat the limit cut off

  python3 thud/experiments/late_captures.py [--side dwarfs|trolls|both] [--max N] SOURCE...

A SOURCE is an az_match games file (one JSON line a game; --side picks a's side, the other
side then being the opponent's) or a folder of trainer actor logs (self-play: both sides the
network; games against the training opponent left out). One JSON line per source.
"""

import argparse
import glob
import json
import os
import re
import sys

import pyspiel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import teacher_terms  # pylint: disable=g-import-not-at-top

BUCKET = 25  # Turns since the last capture, in buckets of 25.
NUM_BUCKETS = 8  # Up to 200.
LOG_LINE = re.compile(r"^\[[^\]]+\] Game \d+: Returns: \S+ \S+;(?: Ending: [^;]+;)? "
                      r"(?:Opponent: ([^;]+); )?Actions: ?(.*)$")
STEPS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))


def trolls_in_reach(board):
  """The trolls a dwarf line could land on now (a hurl of any length: the line behind the
  front dwarf at least that long, the squares between empty)."""
  hit = set()
  at = teacher_terms._at  # pylint: disable=protected-access
  for r in range(teacher_terms.SIZE):
    for c in range(teacher_terms.SIZE):
      if board[r][c] != "d":
        continue
      for dr, dc in STEPS:
        n = teacher_terms._line_behind(board, r, c, dr, dc, "d")  # pylint: disable=protected-access
        for k in range(1, n + 1):
          square = at(board, r + k * dr, c + k * dc)
          if square == "T":
            hit.add((r + k * dr, c + k * dc))
          if square != ".":
            break
  return len(hit)


def replay(game, actions, with_terms):
  """Per turn: (mover, dwarfs lost, trolls lost, turns since the last capture before it) and,
  with_terms, the terms after it."""
  state = game.new_initial_state()
  dwarfs, trolls = 32, 8
  quiet = 0
  turns, terms = [], []
  for move in actions:
    if state.is_terminal():
      break
    mover = state.current_player()
    state.apply_action(state.string_to_action(move))
    board = teacher_terms.parse(str(state))
    d = sum(row.count("d") for row in board)
    t = sum(row.count("T") for row in board)
    turns.append((mover, dwarfs - d, trolls - t, quiet))
    quiet = 0 if (d, t) != (dwarfs, trolls) else quiet + 1
    dwarfs, trolls = d, t
    if with_terms:
      x = teacher_terms.terms(board)
      terms.append((x["dwarf_hurl_reach"], trolls_in_reach(board), x["troll_cohesion"],
                    x["distance"]))
  return turns, terms


def sources(path, side):
  """(actions, the side whose captures count as 'ours': 0 dwarfs, 1 trolls, None both)."""
  if os.path.isdir(path):
    for log in sorted(glob.glob(os.path.join(path, "log-actor-*.txt"))):
      for line in open(log):
        m = LOG_LINE.match(line)
        if m and not m.group(1):
          yield m.group(2).split(), None
    return
  want = {"dwarfs": 0, "trolls": 1, "both": None}[side]
  for d in map(json.loads, open(path)):
    if "actions" in d and (want is None or d["a_player"] == want):
      yield d["actions"], d["a_player"]


def summarise(path, game, side, max_games):
  at_risk = [0] * NUM_BUCKETS  # Turns played with the quiet count in each bucket.
  hurls = [0] * NUM_BUCKETS  # The dwarfs' captures in each.
  troll_caps = [0] * NUM_BUCKETS
  stall_terms = [[0.0, 0.0, 0.0, 0.0, 0] for _ in range(NUM_BUCKETS)]
  end_terms = {"first25": [0.0, 0.0, 0.0, 0.0, 0], "last25": [0.0, 0.0, 0.0, 0.0, 0]}
  stall_lengths, ends_at_limit, games, last_capture_turn = [], 0, 0, []
  late_points = {"dwarfs": 0, "trolls": 0}  # Points from captures after 100 quiet turns.
  all_points = {"dwarfs": 0, "trolls": 0}
  for actions, a_player in sources(path, side):
    if games >= max_games:
      break
    games += 1
    turns, terms = replay(game, actions, True)
    for mover, dl, tl, quiet in turns:
      b = min(quiet // BUCKET, NUM_BUCKETS - 1)
      at_risk[b] += 1
      if mover == 0 and tl:
        hurls[b] += 1
        all_points["dwarfs"] += 4 * tl
        late_points["dwarfs"] += 4 * tl if quiet >= 100 else 0
      if mover == 1 and dl:
        troll_caps[b] += 1
        all_points["trolls"] += dl
        late_points["trolls"] += dl if quiet >= 100 else 0
    # The final stall: the turns after the last capture.
    last = max((i for i, (_, dl, tl, _) in enumerate(turns) if dl or tl), default=-1)
    stall = terms[last + 1:]
    stall_lengths.append(len(stall))
    last_capture_turn.append(last + 1)
    ends_at_limit += len(stall) >= 100
    for i, x in enumerate(stall):
      cell = stall_terms[min(i // BUCKET, NUM_BUCKETS - 1)]
      for k in range(4):
        cell[k] += x[k]
      cell[4] += 1
    if len(stall) >= 50:
      for key, part in (("first25", stall[:25]), ("last25", stall[-25:])):
        for x in part:
          for k in range(4):
            end_terms[key][k] += x[k]
          end_terms[key][4] += 1
  if not games:
    return None
  per_k = lambda counts: [round(1000 * c / max(n, 1), 2) for c, n in zip(counts, at_risk)]
  mean_terms = lambda cell: ({"hurl_reach": round(cell[0] / cell[4], 2),
                              "trolls_in_reach": round(cell[1] / cell[4], 3),
                              "troll_cohesion": round(cell[2] / cell[4], 2),
                              "distance": round(cell[3] / cell[4], 2), "turns": cell[4]}
                             if cell[4] else None)
  stall_lengths.sort()
  return {
      "source": path, "side": side, "games": games,
      "buckets": [f"{BUCKET * i}-{BUCKET * (i + 1) - 1}" for i in range(NUM_BUCKETS)],
      "turns_at_risk": at_risk,
      "dwarf_hurls_per_1000": per_k(hurls),
      "troll_captures_per_1000": per_k(troll_caps),
      "points": all_points, "points_after_100_quiet": late_points,
      "last_capture_turn_mean": round(sum(last_capture_turn) / games, 1),
      "stall_median": stall_lengths[games // 2], "stall_at_least_100": round(ends_at_limit / games, 3),
      "stall_terms": [mean_terms(c) for c in stall_terms],
      "stall_first25_vs_last25": {k: mean_terms(v) for k, v in end_terms.items()},
  }


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("sources", nargs="+")
  parser.add_argument("--side", choices=("dwarfs", "trolls", "both"), default="both")
  parser.add_argument("--max", type=int, default=10**9, help="games a source at most")
  args = parser.parse_args()
  game = pyspiel.load_game("thud")  # 200 and 800: every recorded game replays whole.
  for path in args.sources:
    s = summarise(path, game, args.side, args.max)
    print(json.dumps(s) if s else json.dumps({"source": path, "games": 0}), flush=True)


if __name__ == "__main__":
  main()

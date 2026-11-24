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

"""Where do a network's points go as the dwarfs? (the user, 2026-11-23)

Reads az_match games files (games=PATH: one JSON line a game, "a_player" 0 when network a
played the dwarfs, "a_margin" its points, "actions" the moves) and replays each game in
which `side` (a's dwarfs by default) played. A game's margin for the dwarfs is the
material left, the dwarfs less 4 a troll — 4 x the trolls captured - the dwarfs lost, both
counted from the start's 32 and 8 — so the points split into those two counts, and each
into when it happened (turns since the start, in phases) and how:

  dwarfs lost  per troll capture: how many dwarfs it took (1, 2, 3+); whether the dwarf
               moved on the move before was among them (it moved next to the trolls and
               was taken at once — the blunder probe's kind of loss) or only others
  trolls taken the dwarfs' hurls
  the ending   the turns, and whether the game ended by the turns without a capture
               (the rules' 200), the turn limit or otherwise
  chances      the dwarfs' turns with a hurl among their legal moves and the share they
               took; the trolls' turns with a capture among theirs (a dwarf left en
               prise by the dwarfs' move before, or still) and how many they declined

  python3 thud/experiments/dwarf_losses.py FILE... [--side dwarfs|trolls] [--json]

`--side trolls`: network a's trolls instead (the dwarfs counted are then the opponent's).
One line per file; --json one JSON object per file.
"""

import argparse
import json
import re
import sys

import pyspiel

PHASES = (0, 40, 80, 120, 160, 10**9)  # Turns: [0, 40), [40, 80), ... [160, inf).
SQUARE = re.compile(r"\((\d+),(\d+)\)")


def board(state):
  rows = str(state).split("\n")
  return [r for r in rows if not r.startswith("to_move")]


def count(rows, piece):
  return sum(r.count(piece) for r in rows)


def at(rows, square):
  r, c = square
  return rows[r][c]


def squares(move):
  return [(int(a), int(b)) for a, b in SQUARE.findall(move)]


def phase(turn):
  for i in range(len(PHASES) - 1):
    if PHASES[i] <= turn < PHASES[i + 1]:
      return i
  return len(PHASES) - 2


def replay(game, actions):
  """Per-move facts of one game, for the dwarfs' side of it."""
  state = game.new_initial_state()
  rows = board(state)
  out = {"lost": [0] * (len(PHASES) - 1), "taken": [0] * (len(PHASES) - 1),
         "by_capture": {1: 0, 2: 0, 3: 0}, "moved_taken": 0, "others_taken": 0,
         "troll_captures": 0, "hurls": 0, "first_loss": None,
         "dwarf_turns": 0, "hurl_available": 0, "troll_turns": 0, "capture_available": 0,
         "capture_declined": 0}
  last_dwarf_to = None  # Where the dwarfs' last non-capturing move ended.
  turn = 0
  for move in actions:
    if state.is_terminal():
      break
    mover = state.current_player()
    can_capture = any(state.action_to_string(a).endswith("x") for a in state.legal_actions())
    if mover == 0:
      out["dwarf_turns"] += 1
      out["hurl_available"] += can_capture
    else:  # The dwarfs' move before left the trolls a capture.
      out["troll_turns"] += 1
      out["capture_available"] += can_capture
      out["capture_declined"] += can_capture and not move.endswith("x")
    state.apply_action(state.string_to_action(move))
    after = board(state)
    d_before, d_after = count(rows, "d"), count(after, "d")
    t_before, t_after = count(rows, "T"), count(after, "T")
    p = phase(turn)
    if mover == 1 and d_after < d_before:  # The trolls captured.
      n = d_before - d_after
      out["lost"][p] += n
      out["troll_captures"] += 1
      out["by_capture"][min(n, 3)] += n
      if out["first_loss"] is None:
        out["first_loss"] = turn
      if last_dwarf_to is not None and at(after, last_dwarf_to) != "d":
        out["moved_taken"] += 1
        out["others_taken"] += n - 1
      else:
        out["others_taken"] += n
    if mover == 0:
      if t_after < t_before:
        out["taken"][p] += t_before - t_after
        out["hurls"] += 1
        last_dwarf_to = None
      else:
        last_dwarf_to = squares(move)[-1]
        # The square the dwarf moved to holds it now (coordinates are (row, column)).
        assert at(after, last_dwarf_to) == "d", (move, last_dwarf_to)
    rows = after
    turn += 1
  out["turns"] = turn
  text = str(state)
  m = re.search(r"turns_without_capture=(\d+)", text)
  out["no_capture_end"] = int(m.group(1)) >= 200 if m else False
  out["turn_limit_end"] = turn >= 800
  out["dwarfs_left"], out["trolls_left"] = count(board(state), "d"), count(board(state), "T")
  return out


def summarise(path, game, side):
  want = 0 if side == "dwarfs" else 1
  games = [d for d in map(json.loads, open(path)) if "actions" in d and d["a_player"] == want]
  rows = []
  for d in games:
    r = replay(game, d["actions"])
    margin = 4 * (8 - r["trolls_left"]) - (32 - r["dwarfs_left"])
    # a's margin is its own side's: the dwarfs' when it played them, the trolls' otherwise.
    assert margin == (d["a_margin"] if want == 0 else -d["a_margin"]), (path, d["pair"], margin)
    rows.append(r)
  n = len(rows)
  if not n:
    return None
  mean = lambda f: sum(f(r) for r in rows) / n
  out = {"file": path, "side": side, "games": n,
         "dwarfs_margin": mean(lambda r: 4 * (8 - r["trolls_left"]) - (32 - r["dwarfs_left"])),
         "trolls_taken": mean(lambda r: 8 - r["trolls_left"]),
         "dwarfs_lost": mean(lambda r: 32 - r["dwarfs_left"]),
         "lost_by_phase": [mean(lambda r, i=i: r["lost"][i]) for i in range(len(PHASES) - 1)],
         "taken_by_phase": [mean(lambda r, i=i: r["taken"][i]) for i in range(len(PHASES) - 1)],
         "lost_in_captures_of": {k: mean(lambda r, k=k: r["by_capture"][k]) for k in (1, 2, 3)},
         "moved_taken": mean(lambda r: r["moved_taken"]),
         "others_taken": mean(lambda r: r["others_taken"]),
         "troll_captures": mean(lambda r: r["troll_captures"]),
         "hurls": mean(lambda r: r["hurls"]),
         "first_loss": mean(lambda r: r["first_loss"] if r["first_loss"] is not None else r["turns"]),
         "turns": mean(lambda r: r["turns"]),
         "no_capture_end": mean(lambda r: r["no_capture_end"]),
         "turn_limit_end": mean(lambda r: r["turn_limit_end"]),
         # Per game: the dwarfs' turns with a hurl available, and the hurls made.
         "hurl_turns": mean(lambda r: r["hurl_available"]),
         "hurl_taken_share": sum(r["hurls"] for r in rows) / max(1, sum(r["hurl_available"] for r in rows)),
         # The trolls' turns with a capture available (a dwarf left en prise), and declined.
         "exposed_turns": mean(lambda r: r["capture_available"]),
         "exposed_share": sum(r["capture_available"] for r in rows) / max(1, sum(r["troll_turns"] for r in rows)),
         "declined": mean(lambda r: r["capture_declined"])}
  return out


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("files", nargs="+")
  parser.add_argument("--side", choices=("dwarfs", "trolls"), default="dwarfs")
  parser.add_argument("--json", action="store_true")
  args = parser.parse_args()
  game = pyspiel.load_game("thud")
  for path in args.files:
    s = summarise(path, game, args.side)
    if s is None:
      print(f"{path}: no games of a's {args.side}", file=sys.stderr)
      continue
    if args.json:
      print(json.dumps(s))
      continue
    ph = lambda xs: "/".join(f"{x:.1f}" for x in xs)
    print(f"{path.split('/')[-1]}: {s['games']} games, the dwarfs' margin {s['dwarfs_margin']:+.2f} = "
          f"4 x {s['trolls_taken']:.2f} trolls - {s['dwarfs_lost']:.2f} dwarfs; lost by phase "
          f"{ph(s['lost_by_phase'])}, trolls taken {ph(s['taken_by_phase'])}; the moved dwarf taken "
          f"{s['moved_taken']:.2f}, others {s['others_taken']:.2f}; in captures of 1/2/3+ "
          f"{ph(s['lost_in_captures_of'].values())}; first loss turn {s['first_loss']:.0f}, "
          f"{s['turns']:.0f} turns, no-capture end {s['no_capture_end']:.2f}; hurls available on "
          f"{s['hurl_turns']:.1f} turns, taken on {100 * s['hurl_taken_share']:.0f}%; the trolls "
          f"could capture on {s['exposed_turns']:.1f} turns ({100 * s['exposed_share']:.1f}% of theirs), "
          f"declined {s['declined']:.1f}")


if __name__ == "__main__":
  main()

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

"""Which facts would have flagged the dwarfs' losses? (thud/PLAN.md #plan-new-planes, step a)

Replays az_match games in which network a plays the dwarfs and reads, for every troll capture of
dwarfs (a loss) and the dwarfs' move just before it:

  exchange     could a dwarf hurl the capturing troll on the dwarfs' next move (candidate plane 1:
               the attack costly or safe for the troll), and did they take it
  threat age   was the same capture (the troll, its landing square) on offer before the dwarfs'
               move — a threat left standing — or opened by it; the moved dwarf among the taken
  forks        before the dwarfs' move: the troll captures on offer, the dwarfs they threaten
               together, the most one takes — a threat left standing while two or more were on
               offer could not all be parried by one move
  long moves   the moved dwarf taken at once: its move's distance, against all the dwarfs' moves'
               (candidate plane 4: a long move's landing safety)
  traps        with --traps N, in the first N plies: positions where the dwarfs had a quiet move
               after which every troll reply leaves them a hurl capture (candidate planes 2 and 3),
               and whether they played one (slow: every dwarf move against every troll reply)

The trolls' captures in positions with the dwarfs to move come from this file's own generator (the
rules' steps and shoves, THUD_RULES.md 5a-5b); --check compares it with the game's own legal
captures wherever the trolls are to move, and exits non-zero on any difference.

  python3 thud/experiments/dwarf_loss_facts.py [--check] [--traps N] [--max G] [--json] GAMES...
"""

import argparse
import collections
import json
import re
import sys

import pyspiel

SIZE = 15
SQUARE = re.compile(r"\((\d+),(\d+)\)")
DIRECTIONS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
PHASES = (0, 40, 80, 10**9)


def board_of(state):
  rows = [r for r in str(state).split("\n") if not r.startswith("to_move")][:SIZE]
  assert len(rows) == SIZE and all(len(r) == SIZE for r in rows), str(state)
  return rows


def at(board, r, c):
  return board[r][c] if 0 <= r < SIZE and 0 <= c < SIZE else "-"


def adjacent_dwarfs(board, r, c, gone=None):
  """The dwarfs next to (r, c) (the square `gone` treated as empty: the moving troll's origin)."""
  out = []
  for dr, dc in DIRECTIONS:
    rr, cc = r + dr, c + dc
    if (rr, cc) != gone and at(board, rr, cc) == "d":
      out.append((rr, cc))
  return out


def line_behind(board, r, c, dr, dc, piece):
  n = 0
  while at(board, r, c) == piece:
    n += 1
    r, c = r - dr, c - dc
  return n


def troll_captures(board):
  """Every capturing troll move as if the trolls were to move: (from, landing, dwarfs taken)."""
  out = []
  for r in range(SIZE):
    for c in range(SIZE):
      if board[r][c] != "T":
        continue
      for dr, dc in DIRECTIONS:
        # A step (5a): one square to an empty one; captures all the adjacent dwarfs.
        lr, lc = r + dr, c + dc
        if at(board, lr, lc) == ".":
          taken = adjacent_dwarfs(board, lr, lc)
          if taken:
            out.append(((r, c), (lr, lc), tuple(sorted(taken))))
        # A shove (5b, 9.3): 2 to N squares, N the line of trolls behind it, an empty path, a
        # dwarf next to the landing square.
        n = line_behind(board, r, c, dr, dc, "T")
        for k in range(2, n + 1):
          path_clear = all(at(board, r + i * dr, c + i * dc) == "." for i in range(1, k))
          lr, lc = r + k * dr, c + k * dc
          if not path_clear or at(board, lr, lc) != ".":
            break
          taken = adjacent_dwarfs(board, lr, lc)
          if taken:
            out.append(((r, c), (lr, lc), tuple(sorted(taken))))
  return out


def hurl_targets(board):
  """The trolls a hurl could capture now (as if the dwarfs were to move): a hurl of k squares needs
  a line of at least k dwarfs behind the front one (it counting), k - 1 empty squares and the
  troll on the k-th (THUD_RULES.md 4b)."""
  out = set()
  for r in range(SIZE):
    for c in range(SIZE):
      if board[r][c] != "d":
        continue
      for dr, dc in DIRECTIONS:
        n = line_behind(board, r, c, dr, dc, "d")
        for k in range(1, n + 1):
          sq = at(board, r + k * dr, c + k * dc)
          if sq == "T":
            out.add((r + k * dr, c + k * dc))
          if sq != ".":
            break
  return out


def squares(move):
  (r1, c1), (r2, c2) = [(int(a), int(b)) for a, b in SQUARE.findall(move)][:2]
  return (r1, c1), (r2, c2)


def legal_captures(state):
  """The mover's legal capturing moves, (from, to) — the game's own."""
  out = set()
  for a in state.legal_actions():
    s = state.action_to_string(state.current_player(), a)
    if s.endswith("x"):
      out.add(squares(s))
  return out


def hurl_on(state, square):
  """With the dwarfs to move: whether a hurl captures the troll on `square`."""
  return any(to == square for _, to in legal_captures(state))


def forced_troll_win(state):
  """With the dwarfs to move and no hurl on offer now: the quiet dwarf moves after which every troll
  reply leaves them a hurl capture (a troll that cannot escape, or two threatened at once)."""
  winning = []
  for a in state.legal_actions():
    child = state.clone()
    child.apply_action(a)
    if child.is_terminal():
      continue
    replies = child.legal_actions()
    ok = bool(replies)
    for b in replies:
      g = child.clone()
      g.apply_action(b)
      if g.is_terminal() or not hurl_targets(board_of(g)):
        ok = False
        break
    if ok:
      winning.append(a)
  return winning


def check(game, games):
  """The generators against the game's legal captures: the trolls' wherever they are to move, the
  hurls' targets wherever the dwarfs are."""
  positions = bad = 0
  for g in games:
    state = game.new_initial_state()
    for move in g["actions"]:
      if state.is_terminal():
        break
      board = board_of(state)
      if state.current_player() == 1:
        mine, theirs = {(f, l) for f, l, _ in troll_captures(board)}, legal_captures(state)
      else:
        mine, theirs = hurl_targets(board), {to for _, to in legal_captures(state)}
      positions += 1
      if mine != theirs:
        bad += 1
        if bad <= 3:
          print("difference:", sorted(mine ^ theirs), file=sys.stderr)
      state.apply_action(state.string_to_action(move))
  return positions, bad


def phase(ply):
  return next(i for i in range(len(PHASES) - 1) if PHASES[i] <= ply < PHASES[i + 1])


def summarise(game, path, games, traps_plies):
  s = collections.Counter()
  dist_all, dist_blunder = collections.Counter(), collections.Counter()
  for g in games:
    s["games"] += 1
    state = game.new_initial_state()
    prev = None  # The state before the dwarfs' last move, and that move.
    for ply, move in enumerate(g["actions"]):
      if state.is_terminal():
        break
      mover = state.current_player()
      if mover == 0:
        frm, to = squares(move)
        if not move.endswith("x"):
          dist_all[max(abs(frm[0] - to[0]), abs(frm[1] - to[1]))] += 1
        if traps_plies and ply < traps_plies and not legal_captures(state):
          s["trap_positions"] += 1
          winning = forced_troll_win(state)
          if winning:
            s["trap_available"] += 1
            s["trap_taken"] += state.string_to_action(move) in winning
        prev = (state.clone(), move)
        state.apply_action(state.string_to_action(move))
        continue
      board = board_of(state)
      before = sum(r.count("d") for r in board)
      after_state = state.clone()
      after_state.apply_action(after_state.string_to_action(move))
      lost = before - sum(r.count("d") for r in board_of(after_state))
      if lost > 0 and prev is not None:
        frm, landing = squares(move)
        p = phase(ply)
        s["captures"] += 1
        s["lost"] += lost
        s[f"lost_phase{p}"] += lost
        # Exchange: a hurl onto the capturing troll at once, and whether the dwarfs took it.
        costly = not after_state.is_terminal() and hurl_on(after_state, landing)
        s["lost_costly" if costly else "lost_safe"] += lost
        if costly:
          nxt = g["actions"][ply + 1] if ply + 1 < len(g["actions"]) else ""
          s["costly_captures"] += 1
          s["recaptured"] += bool(nxt) and nxt.endswith("x") and squares(nxt)[1] == landing
        # Threat age and forks: the trolls' captures before the dwarfs' last move.
        prev_state, dwarf_move = prev
        offers = troll_captures(board_of(prev_state))
        threatened = {d for _, _, taken in offers for d in taken}
        standing = any(f == frm and l == landing for f, l, _ in offers)
        moved_to = squares(dwarf_move)[1]
        taken_now = set(adjacent_dwarfs(board, *landing))
        moved_taken = moved_to in taken_now
        s["lost_standing" if standing else "lost_opened"] += lost
        if moved_taken:
          s["moved_taken"] += 1
          s["moved_taken_costly"] += costly
          fr, tt = squares(dwarf_move)
          dist_blunder[max(abs(fr[0] - tt[0]), abs(fr[1] - tt[1]))] += 1
        if standing:
          distinct = {l for _, l, _ in offers}
          s["standing_fork" if len(distinct) >= 2 else "standing_single"] += lost
          s["standing_events"] += 1
          s["standing_offers"] += len(offers)
          s["standing_threatened"] += len(threatened)
      state = after_state
  return s, dist_all, dist_blunder


def report(path, s, dist_all, dist_blunder, traps_plies):
  g = max(s["games"], 1)
  lost = max(s["lost"], 1)
  out = {
      "source": path, "games": s["games"], "captures": s["captures"],
      "lost_per_game": round(s["lost"] / g, 2),
      "lost_by_phase_per_game": [round(s[f"lost_phase{i}"] / g, 2) for i in range(len(PHASES) - 1)],
      "share_safe": round(s["lost_safe"] / lost, 3),
      "share_costly": round(s["lost_costly"] / lost, 3),
      "costly_recaptured": round(s["recaptured"] / max(s["costly_captures"], 1), 3),
      "share_standing": round(s["lost_standing"] / lost, 3),
      "share_opened": round(s["lost_opened"] / lost, 3),
      "standing_with_fork": round(s["standing_fork"] / max(s["lost_standing"], 1), 3),
      "moved_taken_per_game": round(s["moved_taken"] / g, 2),
      "moved_taken_costly": round(s["moved_taken_costly"] / max(s["moved_taken"], 1), 3),
      "standing_threatened_mean": round(s["standing_threatened"] / max(s["standing_events"], 1), 2),
      "standing_offers_mean": round(s["standing_offers"] / max(s["standing_events"], 1), 2),
  }
  n_all, n_bl = sum(dist_all.values()), sum(dist_blunder.values())
  out["moves_long_share"] = round(sum(v for k, v in dist_all.items() if k >= 5) / max(n_all, 1), 3)
  out["moved_taken_long_share"] = round(sum(v for k, v in dist_blunder.items() if k >= 5) / max(n_bl, 1), 3)
  out["moved_taken_distances"] = dict(sorted(dist_blunder.items()))
  if traps_plies:
    out["traps"] = {"plies": traps_plies, "positions": s["trap_positions"],
                    "available": s["trap_available"], "taken": s["trap_taken"]}
  return out


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("games", nargs="+")
  parser.add_argument("--check", action="store_true", help="the generator against the game's moves")
  parser.add_argument("--traps", type=int, default=0, help="look for forced troll wins in N plies")
  parser.add_argument("--max", type=int, default=10**9, help="games a file at most")
  parser.add_argument("--json", action="store_true")
  args = parser.parse_args()
  game = pyspiel.load_game("thud")  # 200 and 800: every recorded game replays whole.
  failed = False
  for path in args.games:
    games = [g for g in map(json.loads, open(path)) if g.get("a_player") == 0][:args.max]
    if args.check:
      positions, bad = check(game, games)
      print(json.dumps({"source": path, "check_positions": positions, "differences": bad}))
      failed |= bad > 0
      continue
    s, da, db = summarise(game, path, games, args.traps)
    r = report(path, s, da, db, args.traps)
    print(json.dumps(r) if args.json else "\n".join(f"{k}: {v}" for k, v in r.items()) + "\n",
          flush=True)
  sys.exit(1 if failed else 0)


if __name__ == "__main__":
  main()

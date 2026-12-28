# Thud on OpenSpiel — Roadmap

The roadmap and the reasoning behind it. Changes when scope changes — not a session log
(that is `PROGRESS.md`).

## Goal

Implement **Thud** (Discworld board game by Trevor Truran: 32 dwarfs vs 8 trolls on an
octagonal board) as a C++ game in OpenSpiel, then build an AI for it.

## Two framing decisions

1. **C++, not Python.** Move generation is expected to be the training bottleneck, and Thud
   has a large branching factor (32 dwarfs each moving like a chess queen) and long games.
   A Python game implementation would cap throughput early.
2. **A correct game first; the AI approach is deliberately deferred.** Classical MCTS versus
   AlphaZero-style learning is not decidable until we can measure real throughput on this
   hardware. See *Deferred decisions*. **Decided 2026-09-25, after Phase 5: AlphaZero-style
   learning, with OpenSpiel's C++ AlphaZero** (Phase 6).

---

## Phases

### Phase 0 — Environment — **done** 2026-09-22

- [x] Fork `google-deepmind/open_spiel` (via GitHub web UI)
- [x] Clone to `~/thud-openspiel` on the **WSL native filesystem**; create branch `thud`
- [x] Place `CLAUDE.md` (root) and `thud/` files; commit and push from Linux
- [x] `./install.sh`, venv, `pip install -r requirements.txt`
- [x] CMake build with clang, `make -j10` (4m41s, 0 warnings, native ARM64 — no fallback needed)
- [x] Gate: `ctest -j10` passes (284/284) and `./examples/example --game=tic_tac_toe` runs

**Risk:** OpenSpiel's ARM64 Linux source build is far less exercised than x86_64. If abseil
or another dependency fails, fall back to the `manylinux aarch64` wheel to keep Python-side
work unblocked while debugging the C++ build separately. Keep
`OPEN_SPIEL_BUILD_WITH_LIBTORCH=OFF`.

### Phase 1 — Ruleset spec, before any code — **done** 2026-09-22

`thud/THUD_RULES.md` is the specification: board, setup, every move type as explicit
allowed / not-allowed lists, end conditions, scoring and the action encoding (§8), with the
reasoning in §9.

- [x] Draft the spec from the published rules as reproduced on BoardGameGeek and in the
  Tabletop Simulator edition, cross-checked against three implementations: `dstu/thud`,
  `THFlowers/Thud-CLI`, `hexparrot/thudgame` (session 1).
- [x] Find the primary source: the official website's rules text, archived on the Wayback
  Machine (session 2). It settles the lone-dwarf hurl outright.
- [x] Re-verify the implementation evidence by reading every hurl and shove code path and
  running hexparrot's engine (session 2). Session 1 had misread two of the three engines,
  and two of its decisions rested on that; `PROGRESS.md`, session 2, has the corrected
  evidence with line citations.
- [x] Settle every open rule with the user (session 2) — list below.
- [x] Rewrite the spec to be sharp and concise; verify the board indexing, the action ranges
  and the starting position by script (the setup matches hexparrot's square for square).
- [x] Choose the end-of-battle limits by measurement, on 1,000 random and 3,000 AI games.

Settled:

- **Lone dwarf hurl — allowed**, as the official rules state explicitly.
- **Troll captures — all or none, declining allowed.** No separate removal phase.
- **Shoves travel 2..N squares and must capture** (official); a one-square shove equals a
  capturing step, so it is dropped.
- **End of battle** — no legal move, 200 turns without a capture, or 800 turns. The official
  end by agreement does not survive self-play. The limits are to be re-evaluated once our
  engine is strong (*Deferred decisions*).
- **One battle per OpenSpiel game**, returns `±m / 32`.

Where a rule ever becomes contested again, prefer an **OpenSpiel game parameter** over a
hard-coded choice, so it becomes an experiment rather than an argument.

### Phase 2 — Board and action encoding — **done** 2026-09-22 (design; built in Phase 3)

- **Actions — decided with the user, specified in `THUD_RULES.md` §8:** one action per
  turn, numbered from-square × direction × distance as in OpenSpiel's `chess` (18,480 IDs),
  plus 1,320 "troll step capturing all" IDs, for 19,800 in total. Every turn is exactly one
  action, so no multi-phase turn state machine is needed.
- **Alternatives considered and rejected** (reasoning in `PROGRESS.md`, session 2):
  - *Amazons-style "pick the piece, then the destination"* (~166 actions): a tiny policy
    output, but an extra tree level every turn and mid-turn states that the observation
    would have to represent. Session 1 had leaned this way.
  - *A follow-up capture/decline decision after a troll step* (THFlowers' style): the same
    outcomes, but it groups a strong capture with a usually-bad decline under one tree edge,
    and it adds mid-turn states.
  - *Raw from×to pairs* (27,225 IDs, 23% ever usable): the same moves as the chosen layout,
    in more IDs; the only in-tree precedent is `nine_mens_morris`.
  - No move-type component is needed in any of these: a one-square shove equals a capturing
    step, so an adjacent destination is a step and 2+ squares is a shove.
- **Board:** a 15x15 grid with 165 playable squares, one of them the Thudstone. Store it as
  a flat 15x15 array with a sentinel value on the cut corners. `chess` also uses a flat
  array (`std::array<Piece, k2dMaxBoardSize> board_`, 8×8, in `chess_board.h`), but bounds-checks with
  `InBoardArea()` instead of a sentinel. Padding the array so that rays never need bounds
  checks is a Phase 3 performance choice. The action index uses the packed 165-square
  numbering (§8), so the two need a precomputed mapping.
- **Utility:** dwarf = 1 point, troll = 4 points, giving 32 vs 32 — a naturally balanced
  game. Score-difference utility normalised to [-1, 1] gives a richer learning signal than
  win/loss. Settled: one battle per game, returns `±m / 32` (`THUD_RULES.md` §7, §9.5).

### Phase 3 — Implement test-first: `thud.h`, `thud.cc`, `thud_test.cc` — **done** 2026-09-25

All 46 test functions pass, with no change to any test; a planted wrap-around bug (a
15-wide row stride) is caught by 21 of them, including all four wrap-around tests.

**Work test-first (proposed by the user, 2026-09-22).** `THUD_RULES.md` is already written as
allowed / not-allowed lists, so turn it into tests *before* the code that satisfies them —
tests written from the spec cannot inherit the implementation's misunderstandings. Order:

1. **Foundation:** board, setup, and constructing a position from an ASCII board diagram (as
   the dstu and hexparrot tests do); the action encoding and `ActionToString`, with an
   encoding round-trip test. Tests need these to set up positions and name moves.
2. **Per move type, in the order hurl, dwarf move, shove, troll step:** write its tests from
   the unit-test table and corner cases below, see them fail, implement, see them pass —
   then move on. Writing all four generators and debugging them together is the obvious
   trap here.
3. **End conditions and scoring**, the same way.

The user reviewed the tests before any implementation (sessions 3–4), so the implementation
works through all move types in one go, without pausing for review (user, 2026-09-25).
**A test that fails and seems to need changing is never just edited to pass:** record each
such change with its reason, and go over every one with the user afterwards, to make sure
the changed test is truly correct rather than bent to match a broken implementation.

**After the test review, revisit the design decisions — before implementing anything (user,
2026-09-23).** All tests were written first and reviewed with the user chunk by chunk
(session 3, finished 2026-09-24). Now go back over the decisions the tests and `thud.h` lock
in, since changing them after the implementation exists means rewriting both. **Status
2026-09-24: all six are decided; implementation is next.**

- the position text format — `-` `.` `d` `T` `O` rows plus the status line
  `to_move=… turns=… turns_without_capture=…` — used by `ToString()` and for reading
  positions. Every test position is written in it; `TestDiagramRoundTrip` pins the details.
  **Decided 2026-09-24: kept**, one format both ways like chess's FEN, counters included.
  The cut-off corners were `#` until the `thud.h` API review the same day (below) changed
  them to `-`: OpenSpiel's saved-game files drop every line starting with `#` as a comment
  (`DeserializeGameAndState`, `spiel.cc`), and 10 of the 15 rows started with `#`.
  Reading must also reject malformed text and impossible positions (listed in `thud.h`).
  Following chess's `BoardFromFEN`, `PositionFromText()` returns nullopt for them and
  `NewInitialState()` turns that into the usual fatal error; `TestRejectedPositions` checks
  the function directly. Not a throwing error handler: OpenSpiel's C++ never throws
  (`pyspiel.cc:829`), and Google style bans exceptions;
- the `ActionToString` notation. The tests name every move in it; `TestActionToString` pins
  it. **Decided 2026-09-24:** `(r,c)-(r,c)` for a move that captures nothing and
  `(r,c)-(r,c)x` for every capture — hurl, capturing step or shove — as hexparrot marks
  every capture after the move. So a one-square capture is a hurl or a capturing step
  depending on the piece; the tests' parser looks it up in the position;
- the observation tensor, proposed as 7 planes of 15x15 (dwarfs, trolls, empty, Thudstone,
  trolls-to-move, turns-without-capture fraction, turns fraction), the same for both
  players. `TestObservation` pins all of it. **Decided 2026-09-24: 6 planes, the Thudstone
  plane dropped.** By the rules the stone is just a hole, like a cut-off corner, and holes
  are 0 in every board plane, as Havannah and Y leave their off-board cells. The empty
  plane stays: it is what tells an empty square from a hole. AlphaGo Zero and AlphaZero
  drop it only because Go and chess boards have no holes. The rest is as in chess (and
  AlphaZero): a side-to-move plane and counters scaled into 0-1, planes first;
- `InformationStateString`: `thud.cc` declares it provided, but it is only a stub and no test
  covers it. Upstream perfect-information games either return the move history,
  `HistoryString()` (`tic_tac_toe.cc:232`, `amazons.cc:359`, `chess.cc:397`,
  `checkers.cc:499`, `go.cc:129`), or do not provide it (`breakthrough.cc:52`).
  **Decided 2026-09-24:** the move history, like those five; `TestInformationState`
  covers it;
- the board storage, proposed as a 165-square array numbered like the actions, with move
  paths precomputed from `(row, col)`. It is internal, so no test depends on it.
  **Decided 2026-09-24: a padded grid** — the 15x15 grid inside a one-cell border, 17x17
  cells, with the border and the cut-off corners holding a "not a square" value. A line is
  walked by adding a fixed offset per direction (±1, ±16, ±17, ±18), and one condition —
  "is the next cell empty?" — stops every walk, whatever is in the way: a piece, the
  Thudstone, a cut-off corner or the edge. OpenSpiel's Go pads its board the same way
  (`go_board.h:50`); hexparrot does too. Chosen for readability and safety, not speed: a
  precomputed neighbour table (dstu's design, 165 cells) costs a dependent lookup per
  step, and an unpadded grid needs a row/column bounds check per step (as chess's
  `InBoardArea` does), whose omission is exactly the wrap-around bug; the speed and
  memory differences are a cycle or so per step and ~100 bytes per state (a state's move
  history alone is 16 bytes per turn). Translating between the actions' 165 numbers and
  grid cells happens once per piece or applied move, never per step. How `thud.h`'s
  private board member and the "not a square" value are declared is part of the API
  item below;
- the public API of `thud.h`: names, and what it exposes for tests and tools (`CellAt`,
  `TurnsPlayed`, `TurnsWithoutCapture`, the encoding helpers, and `Position` with
  `PositionFromText()`, added 2026-09-24). **Decided 2026-09-24:**
  - **The grid's "not a square" value is `Cell::kOffBoard`** in the public `Cell` type,
    documented as never returned by `CellAt()` nor found in a `Position` — as OpenSpiel's
    Go keeps `GoColor::kGuard` for its padding (`go_board.h:30`).
  - **A state is built from a `Position`**, not from text: `NewInitialState(text)` reads
    the text with `PositionFromText()`, stops with a fatal error on nullopt, and builds the
    state. The state remembers a starting `Position` other than the opening.
  - **Saving a game started from a diagram**, as chess saves its starting FEN
    (`ChessState::Serialize`, `ChessGame::DeserializeState`): `Serialize()` writes that
    position in the text format, then the actions one per line; a game from the opening
    keeps OpenSpiel's default of actions only; `DeserializeState()` tells them apart by the
    first character. That needed the `#` → `-` change above. OpenSpiel's own mechanism
    (`starting_state_str_`, written as `starting_state=…`) was rejected: it stores one line,
    and `State::StartingState()`, exposed to Python as `starting_state()`, always parses
    it as JSON (`spiel.h:1257`), so a Thud position there would make that call fail.
    `TestSerialize` pins the saved text and restores both kinds of game, directly and
    through `SerializeGameAndState` / `DeserializeGameAndState`.
  - Not added: a way to read out the whole `Position` (tools can use `CellAt` until
    something needs more) and `UndoAction` (a Phase 5 candidate).

**Performance and readability are both requirements.** Move generation is expected to be
the training bottleneck, so the implementation must be **very fast** — but it must stay
**readable**, because the rules are fiddly and correctness comes first. In practice: fast,
simple data layouts (the padded grid decided above, no allocation in the hot path) rather
than clever tricks that obscure the rules; one small, clearly named function per move type
that reads like its section of `THUD_RULES.md`; and optimise from Phase 5 measurements, not
guesses. A speed-up that makes a rule hard to check against the spec is not worth it.
**Step by fixed offsets only on the padded grid, whose border stops every line — never on
an unpadded flat array**, where a line can wrap from one row or column into the next (see
the wrap-around corner case below). **`IsTerminal` needs
no move generation:** the dwarfs have a legal move exactly while a dwarf is left, and the
trolls exactly while some troll has an empty square next to it (proof in the comment above
`TestEndNoLegalMove`; `TestRandomPlay` checks the same condition in every position).

**Template: `tic_tac_toe/` for the boilerplate, `chess/` for the action encoding.** With one
action per turn (decided in Phase 2), Thud no longer needs Amazons' multi-phase turn state
machine; `current_player_` simply flips after every action. `chess` is the in-tree example
of a from-square × direction × distance action layout.

- `ThudGame`: `NumDistinctActions`, `NumPlayers`, `Min/MaxUtility`, `ObservationTensorShape`,
  `MaxGameLength`; game parameters `max_turns_without_capture` (default 200) and
  `max_turns` (default 800) in `parameter_specification`
- `ThudState`: `CurrentPlayer`, `LegalActions`, `DoApplyAction`, `IsTerminal`, `Returns`,
  `ObservationTensor`, `ObservationString`, `InformationStateString`, `ToString`, `Clone`,
  `ActionToString`
- **The observation must be Markov, including the end-of-battle limits:** besides the pieces
  and the side to move, `ObservationTensor` must carry the no-capture counter and the turn
  count (each scaled by its limit), because both limits change the outcome. OpenSpiel's
  `chess` does the same for its 50-move counter (`AddScalarPlane(IrreversibleMoveCounter(),
  0, 101, ...)`, `chess.cc`). Without them, a position looks identical one turn before and one
  turn after the cap ends the game.

**Unit tests — written before the code they test** (`thud_test.cc`):

- **Test every move type both ways: positive and negative.** For each of the five
  move types, assert that every *allowed* move is generated, and — equally important —
  that every *forbidden* move is absent from `LegalActions()`. A move generator that is
  merely permissive passes any positive-only test suite, so the negative cases are what
  actually pin the rules down. Derive them clause by clause from `THUD_RULES.md`:

  | Move type | Positive | Negative — must NOT be legal |
  |---|---|---|
  | Dwarf move | 1..k squares, all 8 directions, to empty squares | through or onto any piece; through or onto the Thudstone; onto a troll (a dwarf never captures by moving) |
  | Dwarf hurl | line of `N >= 1`, distance `1..N`, landing on a troll — including a **lone dwarf onto an adjacent troll**, and **one dwarf heading several lines, hurling along each** | lone dwarf at distance 2; distance `> N`; blocked path; landing on an empty square, a dwarf or the Thudstone; hurling the *rear* dwarf; a distance that only a longer line in **another direction** would allow (`N` is counted per direction) |
  | Troll step, captures none | exactly 1 square, all 8 directions, to an empty square | more than 1 square; onto any piece; onto the Thudstone |
  | Troll step, captures all | 1 square to an empty square with ≥ 1 adjacent dwarf; **every** adjacent dwarf removed | landing where no dwarf is adjacent; any dwarf left adjacent afterwards |
  | Troll shove | line of `N >= 2`, distance `2..N`, lands empty, ≥ 1 adjacent dwarf, **all** adjacent dwarfs removed — including **one troll ending several lines, shoved along each** | distance 1 (that is a step); lone troll; distance `> N`; blocked path; landing on a piece; **landing where no dwarf is adjacent**; a distance that only a longer line in **another direction** would allow (`N` is counted per direction) |

- **Corner cases — cover each explicitly:**
  - **No wrap-around between rows or columns** (raised by the user). A board stored as a flat
    array can let a long move run off the end of one row and continue on the next: east from
    `(5,14)` is index +1, which is `(6,0)`; north-east from `(6,14)` is index −14, also
    `(6,0)`; in a column-major layout, south from `(14,5)` continues at `(0,6)`. In rows 5–9
    and columns 5–9 both ends are playable squares, so a mask of off-board squares does
    **not** catch it. Test long horizontal, vertical and diagonal moves, hurls and shoves
    that end on, or would continue past, the last square of a full-length row or column, in
    both directions, and assert that no legal move crosses from one row or column into
    another.
  - **Borders of all three kinds:** horizontal, vertical, and the diagonal edges of the cut
    corners. For every move type, test moves along a border and next to it; for hurls and
    shoves, test moving **away from** a border, **towards** it (e.g. hurling onto a troll on
    an edge square) and **across** it — always illegal. The octagon is convex along all 8
    directions (checked by script), so a path that leaves the board never re-enters: "across"
    simply means the path leaves the board, and such action IDs are never legal.
  - **Lines that end at a border:** `N` counts pieces only up to the edge.
  - **Captures around a landing square on a border**, which has fewer than 8 neighbours.
  - **The Thudstone:** it blocks paths, breaks a line, cannot be landed on or captured.
  - **Maximum lengths:** 14-square moves along a full row or column, and 9-square moves along
    the longest diagonals (the cut corners shorten every diagonal; checked by script). Hurls
    and shoves: 7 squares along a full row or column, the longest possible — perft cannot
    cover these, because its reference engine stops at 6.
  - **Exact boundaries of the end conditions** (§6): the battle ends after exactly 200 turns
    without a capture, not 199; after exactly 800 turns; when the player to move has no
    legal move, including when a side has no pieces left — and so at once when a capture
    takes the last opposing piece. However it ends, a finished battle has no player to move
    and no legal action.
- Test the action encoding round trip (`THUD_RULES.md` §8) directly.
- **Whole positions** (added during the user's test review, 2026-09-23):
  - the opening's **complete** legal set, every action of every kind, with both sides to
    move;
  - **perft** — the number of move sequences of 1-3 turns — on five positions (opening,
    a constructed tangled position, a midgame from a real game), against reference counts
    from hexparrot/thudgame's independent engine, as OpenSpiel's `chess` test does with
    published counts;
  - the board's **8 symmetries**: in fixed and random-play positions, the legal moves of a
    rotated or mirrored position are the rotated or mirrored legal moves, and applying a
    move commutes with the symmetry;
  - after **every move of random games**: the turn count rises by one, plain moves and
    steps capture nothing and add one turn without a capture, a hurl removes exactly one
    troll and a capturing step or shove exactly the dwarfs next to its landing square,
    each resetting that count. In **every position** of those games, the players take turns
    and the battle is over exactly when an ending of §6 holds, with the returns of the
    pieces left; and both players' observation (every plane) and strings match the
    position — also after the battle has ended, as OpenSpiel's generic tests require. The
    games must play all five kinds of move, or the test fails.
- **Every hand-written move expectation is cross-checked** against hexparrot's independent
  engine by `thud/experiments/crosscheck_tests.py` (added 2026-09-24): exact move sets,
  legal and illegal moves, reach tables and the position after a move, plus a test that
  every test diagram is a position the reader accepts. **Re-run it after changing any
  test.** Its first run found two diagrams with 12 trolls, which the reading rules decided
  that day reject.

### Phase 4 — Integration tests and baselines — **done** 2026-09-25

The full OpenSpiel suite passes 285 of 285.

- The playthrough baseline, `open_spiel/integration_tests/playthroughs/thud.txt` (890 KB),
  from `./open_spiel/scripts/generate_new_playthrough.sh thud`: one seeded random game of
  308 turns, which the trolls win by taking the last dwarf (returns -0.75 / +0.75).
  **Replay it after any change to the rules, the encoding, the text formats or the
  observation** (`thud/run_tests.sh playthrough`: its recorded moves replayed, every line
  compared, as upstream's `playthrough_test.py` does); a difference means behaviour
  changed. Generating a new one is not the test: it plays new random moves (corrected
  2026-10-15; CLAUDE.md has the update command for an intended change).
- `TestOpenSpielGenericTests` in `thud_test.cc`: `LoadGameTest`, `NoChanceOutcomesTest`,
  and `RandomSimTest` with 10 games from the opening and 10 from a position read from text
  (`RandomSimTestWithSpecificInitialState`), as chess's test runs them. Not
  `RandomSimTestWithUndo`: Thud has no `UndoAction` (a Phase 5 candidate).
- The short name in `open_spiel/python/tests/pyspiel_test.py` — done in Phase 3.
- Cross-checks against an existing implementation — done in Phase 3 against
  hexparrot/thudgame: perft counts on five positions (`perft_reference.py`) and every
  hand-written move expectation (`crosscheck_tests.py`).

### Phase 5 — Benchmark, then decide — **done** 2026-09-25

Measure legal-move generations/sec, random rollouts/sec, and MCTS simulations/sec. Record the
numbers in `PROGRESS.md`. These unblock both deferred decisions below. Also record how long
random rollouts run and how they end under the 200/800 limits, and compare with the
hexparrot-based measurements in `PROGRESS.md`, session 2, to confirm that proxy held.

**First measurements, 2026-09-25** (details and commands in `PROGRESS.md`, session 5), one
core, Release build (`build-release/`, `BUILD_TYPE=Release`):

- Random games with OpenSpiel's `benchmark_game` (every move: observation, legal actions,
  apply): **905,000 moves/s, 2,640 games/s** — chess 235,000 moves/s and 690 games/s at
  the same game length (341 moves), Go 479,000 moves/s.
- MCTS with random rollouts (`mcts_example`, 1,000 simulations per move): **about 3,500
  simulations/s** — chess about 760.
- **MCTS against MCTS** (OpenSpiel's `MCTSBot` with random rollouts, which `mcts_example`
  plays; summarised by `thud/experiments/mcts_games.py`). Plain MCTS needs nothing new;
  only "MCTS with an evaluation function" would need a Thud heuristic of our own. Random
  against random, the trolls win every game (mean dwarf margin -26.6). With MCTS:

  | Simulations per move | Games (seeds) | Dwarfs win (95% interval) | Mean dwarf margin | Turns, median (range) | Time on 10 cores |
  |---|---|---|---|---|---|
  | 1,000 | 10 (1-10) | 7 (40-89%) | +4.2 | 246 (137-336) | 53 s |
  | 5,000 | 20 (1-20) | **19** (76-99%) | **+17.7** | **91** (47-248) | 400 s, 1.4 s a move |

  Every game ends in a rout; neither limit comes into play. At 5,000 simulations 19 games
  end with no troll left, the dwarfs keeping a median 19.5 of their 32.
- **Why more search helps the dwarfs so much** (measured by replaying those games): the
  dwarfs have a median 330-470 legal moves a turn, the trolls 26-39, and OpenSpiel's MCTS
  tries every move once before any move twice (an unvisited move's UCT value is infinite,
  `mcts.cc:95`). At 1,000 simulations the dwarfs' search gives each move about 3 visits and
  took an available hurl 14% of the time; at 5,000, about 11 visits and 57%. The trolls'
  search has a blind spot that more simulations barely reach: when a hurl is on the board,
  hurls are about 0.2-0.4% of the dwarfs' moves, so a random rollout almost never plays it,
  while a troll capture is about 20% of the trolls' moves. Rollouts therefore punish a
  dwarf left open to trolls but hardly ever a troll left in a line of dwarfs; the trolls'
  search sees that threat only where its tree reaches the dwarfs' ~450 replies.
- **So these runs measure the searcher, not the balance of Thud** — the result follows
  the search budget: the trolls win every random game, the dwarfs 7 of 10 at 1,000
  simulations and 19 of 20 at 5,000. The official match (two battles, sides swapped, combined margin;
  `THUD_RULES.md` §9.5) does not need a balanced battle anyway.
- Random games' endings (`thud/experiments/random_endings.py`, our implementation): 98.6%
  routs, 1.4% the no-capture limit, none the turn limit; median 330 turns, mean 343 —
  matching hexparrot's 1.5% and 334 / 343, so the proxy held.
- The Release build is no faster than the Testing build for Thud (chess and Go gain about
  15%), which hints that the hot path is not compute-bound — for example the fresh
  `std::vector` each `LegalActions()` returns. Only a profiler can tell; see the
  optimisation candidates below.
- **Why Thud is about 4 times faster than chess per move** (the user expected them to be
  similar): chess must discard every pseudo-legal move that leaves its king in check, and
  handles castling, en passant, promotion and repeated positions; Thud's moves are plain
  walks along lines with nothing to discard afterwards. The observations are of similar
  size (chess 1,280 numbers, Thud 1,350), so they do not explain the difference.

**What the numbers mean for the deferred decisions** (the input for deciding them with
the user; decided 2026-09-25, see Phase 6):

- **Classical MCTS is cheap here:** a 10,000-simulation search per move takes about 3 s on
  one core, about 0.3 s spread over the 10 cores — before any optimisation.
- **But width, not only speed, limits it** (MCTS against MCTS above): at a dwarf node,
  plain UCT spends its first ~450 simulations trying every move once, and random rollouts
  hardly ever find a hurl. An evaluation function would replace the rollouts, not the
  width; that also needs move priors or pruning. AlphaZero's search has priors built in:
  under PUCT an unvisited move is worth its policy prior, not infinity (`mcts.cc:103-111`),
  and OpenSpiel's Python AlphaZero uses PUCT (`alpha_zero.py:201`).
- **Read AlphaZero's evaluation per side.** OpenSpiel's Python AlphaZero measures progress
  against exactly this searcher — plain UCT with random rollouts, alternating sides, at
  growing simulation counts (`alpha_zero.py:338-360`). Since that opponent's strength
  differs so much between dwarfs and trolls, an average over both sides would hide which
  side the network has learned.
- **For AlphaZero-style learning the move generator is not the bottleneck** — checked after
  the user asked whether thousands of simulations per move would make it one. Each
  simulation costs one network evaluation, one legal-move list and a few moves on a copied
  state, whatever the number of simulations, so the comparison is per simulation:
  - Our C++ does a whole move, observation included, in about 1 µs. A network evaluation
    on a 15x15 board costs about 0.2 GFLOP for a small net (6 residual blocks of 64
    channels) and about 10 GFLOP at AlphaZero's size (20 blocks of 256): milliseconds on a
    CPU core. AlphaZero itself spent its compute on self-play, not on training: "5,000
    first-generation TPUs to generate self-play games and 64 second-generation TPUs to
    train the neural networks" (arXiv 1712.01815).
  - Only a small net on a fast GPU, evaluating big batches, gets near microseconds per
    position. Then the next bottleneck is the Python side, still not our move generator:
    measured through pyspiel, fetching one observation into numpy takes about 50 µs, and a
    legal-move list about 11 µs in the opening, against about 1 µs for the move in C++ —
    and OpenSpiel's Python AlphaZero fetches observations that way
    (`state.observation_tensor()`, `alpha_zero.py:246`). The remedies there are a C++
    search (OpenSpiel's C++ AlphaZero, which needs LibTorch) or filling numpy buffers
    directly, not a faster move generator.
  - So the decision that matters is where the network runs; this machine has no CUDA GPU
    (`CLAUDE.md`). For classical MCTS with random rollouts, by contrast, the game's speed
    is the cost: each simulation plays a whole random game.

**Instrumentation, if we ever need it** (agreed with the user, 2026-09-25): these
measurements need none, since OpenSpiel's tools time the game through its public API.
Counters inside the code, if a question needs them, go under a compile-time switch that is
off by default — `if constexpr (kInstrumentation)`, with `kInstrumentation` set from
`-DTHUD_INSTRUMENTATION` in a separate build folder — as OpenSpiel's `SPIEL_DCHECK` checks
are compiled out of Release builds. `if constexpr` keeps the code compiled and type-checked
while it is off, so it cannot rot. A template parameter would be awkward: OpenSpiel creates
every Thud state through one registered factory. For "where does the time go", a sampling
profiler needs no code at all; `perf` and `valgrind` are not installed in this WSL (the user
can install them), `gprof` is but needs a `-pg` build.

**Status 2026-09-25: no further optimisation of the game logic for now** (the user's
conclusion from the measurements above). For AlphaZero-style learning the move generator
is not the bottleneck — the network is, and with a small network on a GPU, the Python side
— so a faster generator would not show in training time. Revisit only if we choose
classical MCTS with random rollouts, where each simulation plays a whole random game, and
its ~3,500 simulations/s per core prove too slow; then profile first.

**Optimisation candidates — only where the measurements point, never before** (user,
2026-09-24). Each is checked against the simple Phase 3 implementation, which stays as the
reference: the same perft counts, and identical legal moves in every position of many random
games. **Any faster move generator must still return the legal actions in ascending order**
(`spiel.h`: "The actions should be returned in ascending order"; checked in every state by
`RandomSimTest`'s `CheckLegalActionsAreSorted` and by the tests' `LegalMoves` helper).
Since the order is defined by the action numbers, every correct generator returns the same
list, however it finds the moves — so the tests' random games and the playthrough, which
pick from that list, stay the same. The current generator produces that order by
construction; a generator that finds moves in another order must sort them.

- **Track lines of dwarfs and trolls incrementally** instead of recounting a line behind a
  piece whenever moves are generated. Postponed as premature: lines are short, hurls and
  shoves are a small share of all moves (most work is walking empty squares for plain
  moves), and every move and capture would have to update lines along up to four axes —
  error-prone, and extra state to copy with every simulation.
- **`UndoAction`**, only if we search with OpenSpiel's alpha-beta: it can undo moves
  instead of copying the state at every node (`use_undo` in `algorithms/minimax.cc`).
  **Not for MCTS** (checked 2026-09-25): OpenSpiel's MCTS, in C++ and in Python (which its
  AlphaZero builds on), never replays a game from scratch — it copies the root state once
  per simulation and plays forward on the copy (`mcts.cc:182`, `mcts.py:329`). Undo would
  replace that one copy by undoing every move of the simulation, rollouts included, which
  is more work, not less. Undoing a capture means restoring up to 8 dwarfs, so each move
  would have to remember what it captured.

### Phase 6 — AlphaZero-style learning — **in progress** (from 2026-09-25)

**Decided with the user, 2026-09-25:** AlphaZero-style learning, not classical MCTS with an
evaluation function (Phase 5: the dwarfs' ~450 moves a turn limit plain UCT more than speed
does, and AlphaZero's policy priors address that); on this machine's CPU until everything
works, then a cloud GPU; and **OpenSpiel's C++ AlphaZero** (`open_spiel/algorithms/alpha_zero_torch/`,
built on LibTorch), not its Python one. Details and commands: `PROGRESS.md`, session 5.

#### Phase 6 roadmap and decision log

**This is the one place to look first**: the order of the work, what each stage must show
before the next begins, what is decided, and what waits for later. The details and the
evidence are in the sections below; update this list whenever a decision is made.

**The rule for the order** (user, 2026-09-26): see learning work on unmodified OpenSpiel
first; then change one thing at a time, each behind a switch whose default is upstream's
behaviour, each with its own tests, and each checked against the version before it at
equal machine time. Never stack changes that have not been shown to work.

| Stage | What | Must show before the next stage |
|---|---|---|
| 0 — done | C++ AlphaZero builds (LibTorch from the pip wheel); tic-tac-toe control; Thud smoke test; C++ against Python layout control; throughput | — |
| 1 — done 2026-09-27 | **Baseline learning with unmodified OpenSpiel**: 64 x 4, 100 against 400 simulations at equal machine time, with a **match program** (head-to-head, pairs of battles with sides swapped); with unchanged code, the **tree-reuse potential** and the dwarfs' **visit spread**. Result: learning works through step 14, then the dwarfs' play collapsed; 100 beat 400; the dwarfs' searches are pure breadth. Run A2 (2x buffer), since done (2026-09-28): slower learning, no collapse | Learning works: later networks beat earlier ones head-to-head, the evaluation per side improves. And which of 100 or 400 is better |
| 2 — done 2026-09-27 | **Our own copy** of the C++ AlphaZero and its MCTS in `thud/az/`, changed in nothing but its namespace (`open_spiel::thud_az`; parameter names identical) — made by `import_from_upstream.py` from upstream commit 540bba6e, built by `thud/az/build.sh`. Passed: (1) **textual identity** — `import_from_upstream.py --check`: all 12 copies are exactly a fresh import (a one-character change is caught), which covers code no test reaches (the batching queue, the trainer's threads, resuming); (2) **`identity_test.cc`** against upstream's code: equal network outputs, equal searches without and with root noise and with random rollouts and the solver (50 of 50 positions each), a checkpoint of ours loads in upstream's code with equal outputs, an equal learning step; every control differs — which covers the layout probe; (3) the **tic-tac-toe control** through `az_trainer` (session 5's settings, 19 minutes): losses 1.55 / 0.50 → 1.27 / 0.07 → 0.96 / 0.04 at steps 1, 17, 26 (upstream's copy: 1.56 / 0.47 → 1.27 / 0.07 → 0.95 / 0.05), self-play draws 38% → 86% (upstream 41% → 83%), against MCTS at 40 / 126 / 400 simulations +0.36 / +0.26 / +0.12 at the end (upstream +0.34 / +0.38 / +0.06), draws against stronger MCTS. **Resuming works** in upstream's trainer (run A2) and in our copy (run C resumed 2026-09-28: step 17 continued from 352,553 positions with the full buffer and the latest model reloaded) | Textual identity; identical outputs, searches, training step; upstream loads our checkpoint; the tic-tac-toe control learns as upstream's did |
| 3a — done 2026-09-28 | **Value of untried moves** — urgent (user): the dwarfs' searches spread over nearly every move once the network judges them lost, so their policy targets stay flat, and the better the trolls get, the worse it becomes. **Implemented** in our copy (`thud/az/mcts.{h,cc}`, passed through the trainer as `--untried_move_value` and `--untried_move_reduction`, saved in `config.json`): three rules — `upstream` (0), `sibling_mean_minus_reduction` (the visit-weighted mean of the visited siblings minus 0.2 × √(their prior mass), KataGo's rule with the siblings' mean for the parent's value), `loss` (AlphaZero's) — at every node, **defaulting to sibling_mean_minus_reduction** (user, 2026-09-27; an exception to the upstream-default rule above). Tests: `untried_move_test.cc` (the formula on a hand-built node; on 85 self-play positions of run A's step 14 at 100 simulations the dwarfs' searches visit a median 99 moves with upstream's rule, 31 with the default, 1 with `loss`, which without root noise never leaves its first move; the trolls' 17, 23, 1); `identity_test.cc` still passes with `upstream`, and the default changes 50 of 50 searches. **Run C** (run A's settings with the default rule, 6 hours, 2026-09-27 20:31 to 2026-09-28 02:32): **no collapse, and much stronger dwarf play** — against the anchor step 8 +10.4, 12 +43.5, 14 +40.1, 16 +46.4 (run A: +18.9, +23.1, +26.1, +3.9); at step 16 as dwarfs +21.6 (A: −24.9); the dwarfs' searches visited a median 19 moves at every step (A: 95-99). Head-to-head at equal positions, C step 16 against A step 16: **+20.9** a pair (+17.3 to +24.4, 20 of 20 pairs); against A's best, step 14: −1.2 (−6.9 to +4.4) searching with upstream's rule, +3.9 (−0.2 to +7.9) with the new one — neither significant. Details in *First training runs*. **Continued to step 29** (2026-09-29): even with step 16 head-to-head (+1.1), but its dwarf play much weaker against A step 14 (−20.0 as dwarfs, step 16 −2.4; −11.5 a pair) and the anchor, with upstream's rule in the searches — forgetting or the evaluation's rule? (*First training runs*). **Evaluated as trained** (Step 1, 2026-09-29): no collapse (C's dwarfs never below −0.6 against the anchor), but a drift from step 16 on — step 29 beats step 16 (+4.1), yet its dwarfs lost 10 points against the anchor and it loses to A step 14 (−8.5): specialisation; Step 2 (the buffer) indicated — the quick forgetting measurement found the dwarfs' move probabilities drifting; **Step 2** (run D, a 4x memory, 2026-09-30): no policy drift, D29 beats C29 (+7.3) and C16 (+8.4), still loses to A14 (−5.4) — forgetting explains part; **run E** (D continued with a 7x memory to step 44, 2026-10-01): E44 beats D29 (+9.7), its dwarfs recover against the anchor (+8.7, D29 +3.2), no forgetting, still loses to A14 (−3.5) | Beats run A head-to-head at equal positions, and the dwarfs' searches narrow |
| 3b — after Step 1 (below) | **Playout cap randomisation**, with settings per side in the code but **equal to start** (proposal in *Changes to the search and trainer*) — unless the **uneven match** (C's final network, step 29, against itself, 400 against 100 simulations, parked 2026-09-29: per-side settings become a setting to tune later) shows that extra simulations gain the dwarfs clearly more than the trolls; then the dwarfs get full searches more often, or budgets scale with the number of legal moves. (User asked about more simulations for the dwarfs, 2026-09-27. The case for them was upstream's rule, which spread the dwarfs' searches over every move; since 3a their searches are about as focused as the trolls' — but over 7-11% of their legal moves, the trolls' over 34-78% (medians in run C's buffers), so whether more simulations help them more is measured, not assumed. Unequal budgets tilt self-play towards the dwarfs, a bias to measure. The trolls' floor of ~100 simulations came from upstream's rule, under which a search visits every move once before any twice; it no longer applies.) | Beats the previous best setting head-to-head at equal time |
| 3c — postponed 2026-09-29 | **Tree reuse, one tree shared by both sides** ([detailed plan](#plan-tree-reuse)) — **postponed** (user, 2026-09-29; why, how to build and how to test it in *Changes to the search and trainer*, tree reuse: AlphaZero, KataGo and Leela Chess Zero do not reuse in self-play, because reuse weakens root noise; it would add ~15-30% more visits a search — the cache spares the network calls of re-traversing the previous search's positions, not the simulations; the dwarfs' collapse involves exploration) — only if the reusable share stays large (own-tree reuse ~0. Shared-tree share = the most visited move's share, from the buffer statistics: with upstream's rule the dwarfs' 1-3%, the trolls' 57-77% while they won easily, then 17-20% (run A); **with the new rule ~13-14% for the dwarfs and ~13-17% for the trolls at 100 simulations through step 16 (run C), rising to 18-20% for both by step 23 in its continuation, and for the dwarfs to 21-30% at steps 26-29 (the trolls 18-20%) — roughly 15-30% more simulations per search, against playout caps' 1.37x**; re-read as the policy sharpens, since the watcher records it every step). **Priority** (user asked, 2026-09-28): kept after 3b — on 2026-09-28 it bought ~15-20% more simulations a search (on 2026-09-29 the dwarfs' share reached the ~30% mark below at run C's step 29: one reading so far, to discuss with the user), playout caps 1.37x in KataGo's measurement, and it is the larger change (a tree kept across moves and shared by both sides, root noise re-applied, a larger memory limit than the trainer's 10 MB); 3b's budget semantics (new simulations, or topping up to N visits) are chosen with reuse in mind. **Move it up** if the shared-tree share rises above ~30% for either side in the watcher's statistics, or when 3b is done | Same searches with reuse off; beats 3b's setting head-to-head |
| 4 | Settings: `uct_c`, root noise α (0.03 and 0.3 against 0.1), temperature drop | Each change beats the previous setting head-to-head |
| 5 — built 2026-10-02 | **Convolutional policy head** (user, 2026-09-26: later in the roadmap; started 2026-10-01 at the user's request) — first on the layout-probe harness, with an exhaustive test of the action-to-plane map. It is the one planned change that makes our networks unloadable by unmodified OpenSpiel. **Built** behind `--nn_model=resnet_conv_policy` (as AlphaZero's and Leela Chess Zero's heads; 420,988 weights at 64 x 4 against 9,244,626), map and model tested (*Changes to the search and trainer*); **the harness passed** (2026-10-02, `az_head_probe`, held-out and training positions, both heads, 32 x 2 and 64 x 4, seeds 1-3): the dwarfs' policy mass on hurls 98.8-99.4% on held-out positions against the linear head's 75-78% (which reproduces the layout control), no overfitting (the linear head: 94-96% on its training positions), 3x closer to symmetric; ~15% slower per full batch of 32 or learning step, faster per small batch, and 12% slower over run C'; then **run C'** (`~/thud-runs/stage5_conv.sh`): run C's settings with the new head as the only change, from scratch to step 16, against C as trained at equal steps and against the anchor — its gate (the harness not clearly failing) was met; trained 2026-10-02 06:50-13:38, 12% slower than C, no overfitting, but **its dwarfs much weaker** than C's at equal steps (against the anchor −10.3 at step 16, C +9.5; the trolls equal); **C'16 loses to C16 head-to-head, −8.5** (30 of 40 pairs): stage 5 fails in this run; the cause to analyse first (for the user) | Faster policy learning on the harness, no more overfitting; then no worse in self-play head-to-head |
| 5b — built 2026-10-02 | **Symmetry augmentation** (user, 2026-10-01: right after the head, as its own change) — each sampled position turned or mirrored by a random one of the board's **8** symmetries (not 16: *Changes to the search and trainer*), behind `--symmetry_augmentation`, default off; tested; on the harness with both heads (the 2 x 2, 2026-10-02): **the linear head gains much** (held-out hurl mass 75.0% → 86.8%, its overfitting gone), **the new head little** (98.8% → 99.1%, policy 20% closer to symmetric); no measurable cost. **Self-play: G'16 beats G16 by +10.2** (2026-10-03; its dwarfs better at every step) — **adopted** (the user, 2026-10-03), in every run from now on | Less overfitting or faster learning on the harness; then no worse in self-play head-to-head |
| 5c — decided 2026-10-02, started 2026-10-03 | **Instrumentation** (the user, 2026-10-02): per-side splits of the trainer's losses and value statistics, self-play results as margins and how games ended, search statistics per side (breadth, the prior's entropy, how far the search moves it) — **built and checked 2026-10-03**; and **a ladder of anchors with a rating** for strength (*How we evaluate networks*) — **the rating script built 2026-10-03** (`ladder.py`; anchors A14, E44, D29, C29, C16, and G'44 at the top since the promotion rule was decided, 2026-10-04). The fixed validation set was **shelved** (the user, 2026-10-03): the pilot showed strong searches agreeing on the best move only ~20% of the time, so its policy targets would measure a reference's style; its value-only variant judged of low value. **The evaluation watcher and the game analyser** (items 5 and 6) **built 2026-10-05**, for the GPU phase's tuning | Each statistic checked against an independent computation (done: the mixed numbers, replayed games, `az_buffer_stats`, a hand-built position per ending); the ladder's ratings reproduce the matches we have |
| 6 | Cloud GPU, longer runs — first a weaker, cheaper GPU with many CPU cores, stronger ones as the network grows (the user, 2026-10-03; options in *Cloud GPU options*; the steps: [the machine switch](#plan-machine-switch)) | Throughput measured there first, and **every machine-dependent setting reasoned about or benchmarked on each new machine** (buffer, network and batch sizes, threads, cadence; *Cloud GPU options*) |

**After the depth-5 teacher: how to teach the network better** (the user and Claude,
2026-10-24). The teacher at depth 5 for the dwarfs (arms D5 and D54) is the last cheap step
in depth; the user expects it to be learnt out within days. Then the question is what
teaches the network better — the user: not depth 6, and alpha-beta should stop being the
main teacher.

- **The trigger — when the teacher is used up**, read from measurements rather than guessed:
  the network's KL above its targets stops falling (D5: 0.48, 0.44, 0.42 over its 10 steps,
  still falling); each segment's gain against the previous network shrinks; and, decisive,
  **the teacher against the search** (to build): on the same self-play positions, the
  teacher's policy and the search's own visits each compared with a much longer search's
  (thousands of simulations, as `az_target_quality` did on 2026-10-01) — once the search's
  visits come closer to it than the teacher's policy does, the teacher holds the network
  back.
- **The first measurement** (2026-10-25, `az_teacher_vs_search` on R4_281 and run R4's last
  games, the teacher at 5/5, references of 4,000 simulations; their stability against 8,000:
  the dwarfs' most visited move agrees 66%, the trolls' 79%). For picking the long search's
  best move the search already beats the teacher by far — the dwarfs' 100-simulation visits
  agree 35%, the teacher 7% (its ~130 effective moves rarely single the move out; mass on
  it 0.11 against 0.05) — but for the whole distribution the recorded target (0.3 visits +
  0.7 teacher) comes closest (total variation 0.30, the visits 0.61, the teacher 0.36): the
  teacher still adds what the narrow 100-simulation visits miss. The trolls' teacher is as
  close as their visits (no difference shown), the target closer than both. A caveat:
  total variation favours a broad candidate when the reference is broad (an even spread
  scores 0.50 against the dwarfs' visits' 0.61), so the next run of it adds a control — the
  visits smoothed toward an even spread by the teacher's weight — and the candidates'
  expected value under the reference's own move values. **More simulations settle the
  dwarfs' search now** (unlike 2026-10-04): agreement with the reference 35%, 48%, 47% at
  100, 200 and 400 simulations, the distance 0.61, 0.50, 0.38; the trolls' 16%, 19%, 22%.
- **The student against its teacher** (2026-10-25, `az_match b=teacher:DEPTH`: the teacher
  as a player, a move drawn evenly among its best-scored): R4_281 beats teacher:4 by +16.3
  (+14.5 to +18.2; 39 of 40 pairs) and teacher:5 by +12.2 (+9.9 to +14.5; 37 won) — the
  network already plays better than what teaches it, all of it on the trolls' side (as
  trolls +27.7 and +24.3); as dwarfs it loses to the teacher's trolls by −11.4 and −12.1,
  where hexparrot's trolls lose to our dwarfs by +18: material-greedy trolls searching 4-5
  plies punish every unsafe dwarf move. A candidate (not decided): the training opponent at
  that strength — today `alphabeta:2` for 30% of the positions — so that the dwarfs' value
  learns those losses from results. **Built 2026-10-26** (`--alphabeta_player=teacher`, the
  user: straight into the main line, no arm — its benefit may take longer than an arm's 10
  steps): run R6, from R5_331, the opponent as the trolls the teacher at depth 5, as the
  dwarfs as before (the search at depth 2; the user: level up our dwarfs first, **the
  teacher on the other side later** — `--alphabeta_player=search,teacher
  --alphabeta_depth=2,5`; the other side from step 586 of run R8, the user, 2026-11-03:
  *Later, when a trigger fires*); watched each segment by its dwarfs against teacher:5 (R5_331's
  baseline taken before R6 starts), the blunder gate, and its match against R5_331. **The
  rule** (the user, softened from Claude's): after two segments, if the dwarfs against
  teacher:5 have not improved on R5_331's and R6 does not beat R5_331, one more segment; if
  still neither, back to R5_331 with the old opponent; a failed blunder gate stops it at once
  to be looked at.
- **Run R7** (2026-10-27, from R6_366: the dwarfs' searches 200 simulations, the trolls'
  100, the trolls' teacher at depth 4; segments of 20 steps after the first, to 376): it
  runs until a safeguard fails — the blunder gate, a broken run (the trainer stops itself on
  a NaN loss or a batch norm that did not count its batches), memory, <a id="plan-tripwire"></a>**the collapse
  tripwire** (2026-10-28, the user; `~/thud-runs/collapse_tripwire.py`, detached: every new
  step against the 20 before it started — the dwarfs' prior breadth, their self-play margin,
  game lengths, two-step means; alert at 60% of the breadth, a drop of 5 points in the
  margin or games 1.5x longer; it interrupts the trainer at 35% of the breadth with the
  margin's drop, or at 15% alone (**25% since 2026-12-23**, the user: R8's baseline at 6 effective moves
  made 15% 0.9, below the measure's minimum of 1; G' then stops at 65): run G''s collapse would have alerted at step 58 and
  stopped at 67, R4-R7's own 127 steps stay quiet; **since 2026-11-23 the margin is the dwarfs'
  against the training opponent** (the user: the self-play margin falls when either side gains on
  the other — in R8 it stopped the trainer at step 983 on the trolls' gain, the opponent margin
  level; `--margin-from STEP` gives that margin its own baseline, as the opponent must be the
  same: R8's trolls opponent at depth 6 from 866 took the dwarfs' margin from −0.6 to −6.5;
  without games against the opponent the margin is unknown and only the 15% (now 25%) stops — **decided
  2026-12-02 for the cut to 0: `--margin selfplay`**, the tests' margin the dwarfs' self-play one
  against its own baseline, the same 20 steps as the breadth's, started fresh at the cut (a fresh
  baseline makes the breadth's 35% a real narrowing, not a drift as at 983; the stops' fixed-opponent
  reading, the dwarfs against teacher:6, beside it); tested by replay — the default line for line as
  before on R8's steps from 966, run G''s collapse stopping at 67 as in October, R8's 180 steps from 966
  never stopping, and on R8's own rows with a synthetic step: the prior at 31% and the self-play
  margin 8 points down stop, either alone alerts, the old version only alerted)) — or it plateaus.
  **The plateau rule** (the user, 2026-10-27): watched are the dwarfs against teacher:5
  (R6_361: −6.92), the match against R6_366, hexparrot:3, the blunders, the dwarfs' KL above
  their targets, and from the stop at 396 a match against the previous segment's network
  (paired, so that a segment's gain shows directly, not as the difference of two noisy
  matches against a fixed one); a 20-step segment without a gain beyond the noise, then one
  more to confirm (~40 steps; R6's rule ~30), is a plateau. Then its cause decides the next
  lever (*Levers still open*): the targets the limit (the network fits them: its KL above
  them small and flat) — the finer evaluation, the teacher's taper, Gumbel targets, more
  simulations; the network the limit (the KL high, plasticity high) — growth or the
  plasticity fix; the data — the bigger buffer. **Since 2026-12-07 the gain rate beside it**
  ([detailed plan](#plan-plateau-rate)): the match against the previous network sees only gains of ~3 a
  segment; the rate pools every R8-against-R8 match of the last 100 steps (at 1265 +0.80 a segment,
  +0.38 to +1.23: climbing), *flat* only when its interval lies below +0.5 a segment.
- **Depth 6: not the main route.** Each ply multiplies the cost again (depth 4 to 5: ~3x
  for the dwarfs, ~15x for the trolls, after every speed-up), and the teacher sees only
  material within its horizon — none of the positional value (cohesion, mobility, blocked
  lines) the network's value can learn, so a deeper material teacher matters less as the
  network gets better. Only if the measurement above still favours a deeper teacher.
- **The last alpha-beta measure: a finer evaluation for the teacher** (the user) — designed
  2026-11-04, in its own section below (*The teacher's finer evaluation*): a threat term at the
  search's frontier that corrects the material scores, and positional terms at the root that
  order the moves inside a tied group. Unlike arm T (the ties shared by the search's own
  visits, which narrowed the dwarfs' prior) it brings in information from outside the
  network-and-search loop; the risk: the network learns the terms' biases where they are wrong.
- **Then taper the teacher**, gated (*Tapers by results*, the design's conditions; arm RLT,
  the dwarfs' weight 0.35, lost −3.98 on 2026-10-20, when the network still needed it), with
  the search's own targets taking over. **When, and how** (the user, 2026-10-27): two
  signals per side, the taper starting when both agree — (1) the teacher absorbed: the
  network prior's distance from the teacher's policy (`mean_kl_teacher_prior`, logged every
  step since 2026-10-27, with `mean_prior_on_teacher_best`) falls to a floor and stays there
  while the visits' (`mean_kl_visits_prior`) does not — the trend counts, not the two levels,
  since the targets pull the network 70% towards the teacher (read anew, the user, 2026-11-14:
  no longer moving toward the teacher, rather than at a floor — since `uct_c` 0.75 the KL rises
  with the sharper prior while the prior's mass on the teacher's best moves still rises, so the
  mass counts, and the share of positions where the network's top move is among the teacher's
  best-scored moves (`az_teacher_vs_search`'s `teacher_best`, built 2026-11-14, at every stop from 825));
  **signal (1) replaced 2026-11-16** (the user: a network still moving toward the teacher may be
  learning bad targets from it): the trend cannot tell good teaching from bad — the mixture pulls
  the prior toward the teacher whether it is right or not, a better network loses material less
  and drifts toward the teacher's best moves without its help, and the trainer's
  `mean_prior_on_teacher_best` measures the teacher policy's single favourite (since step 606 the
  positional terms' choice among the best-scored moves: 0.18 for the dwarfs at 825, against 0.585
  on the best-scored moves themselves). Now: **the network against its long search**, paired on
  the stop's positions (`teacher_absorbed.py absorbed`): its top move among the teacher's
  best-scored moves less often than the long search's, beyond the noise — the teacher still has
  something the search backs, keep it; as often — absorbed; more often — the network copies the
  teacher where its search does not follow. And **the deeper teacher as an outside judge**
  (`teacher_absorbed.py judge`, depths 6,6 against the run's 5,4 on the same positions): where a
  top move lies outside the shallow teacher's best, the share inside the deep one's, against a
  random move outside — the shallow objection a horizon effect, or real. Both at every stop from
  845 (`~/thud-runs/teacher_judge_2026-11-16.sh`); the trend kept as a monitor only. The long
  search is the network's own and leans its way, so the games stay the final judge (each step
  gated); (2) the teacher no better than
  the search: `az_teacher_vs_search` (at the stops 396, 436, 476), the trainer's own visits as
  close to the network's long search as the teacher's policy (since 2026-11-17 the long search at
  `uct_c` 0.75, the run's own weight, read at 4,000 and 8,000 simulations; before, at 2 and 0.75
  — the user). Then slowly, each step gated by
  the plateau rule's numbers (no loss against the previous segment's network): the dwarfs'
  weight 0.7, 0.6, 0.5, ..., the trolls' 0.3, 0.25, 0.2, ... (the user: finer for the trolls),
  one step a 20-step segment. **First step** (the user, 2026-10-29): the dwarfs' 0.7 → 0.5
  from step 457, gated (`taper` in `r7_run_2026-10-27.sh`: held if R7_456 loses to R7_436 with
  its 95% interval below 0). **The teacher's weight swept offline** (2026-10-29, `az_teacher_vs_search
  mixes=`, R7_436, against the network's long search, paired per position): the dwarfs' target
  at 0.5 as close as at 0.7 (−0.012, −0.024 to +0.001), at 0.3 farther (+0.042) — their best
  between 0.5 and 0.7; the trolls' at 0.5 closer than at their 0.3 (−0.020, −0.027 to −0.013),
  at 0.85 too (−0.025) — their teacher still adds:
  - **Gumbel targets** (Danihelka et al., ICLR 2022): the policy target from the moves'
    search values (completed Q) instead of their visits — at 100 simulations over ~250
    dwarf moves most moves get 0-1 visits, so visit counts are a noisy target; the notes of
    2026-10-04 below (*Changes to the search and trainer*) have the formula (`mctx`'s
    `qtransform_completed_by_mix_value`) and the caveats with our PUCT search; Gumbel's
    root search (sampled candidates, sequential halving) would go with it.
  - **More simulations** (S400, and playout-cap randomisation, built and off): the user,
    2026-10-24 — the equal-time argument counted at the start, when games mattered more
    than their targets; now the targets limit learning (the fit test, 2026-10-22) and
    better targets are worth more time per step, at least while training. Claude agrees,
    with one piece of evidence to recheck: on 2026-10-04 (G'44, a weak network with a
    near-flat dwarf prior) more simulations spread the dwarfs' search rather than settling
    it (two noise seeds' top moves agreeing 6%, 11%, 10% at 100, 200, 400 simulations); the
    dwarfs' prior is still broad today (110-140 effective moves), so first `az_noise_probe
    sims=100,200,400` on the current network — if it settles now, S400; if not, Gumbel's
    value targets first. On a GPU machine more simulations cost little.
- **Stronger trolls, so that the dwarfs learn from honest games** (the user, 2026-10-30). Our
  dwarfs are the weaker side against the same outside opponents (R7_456: against teacher:5 as
  trolls +28.75, as dwarfs −7.38; against hexparrot:3 +27.52 and +19.75) — maybe partly the
  game (its rules swap sides between two battles), partly their ~250 moves and broad prior.
  The dwarfs learn from games against our own trolls: trolls that miss a punishment leave a
  bad dwarf position looking fine, and the dwarfs' values too optimistic. The early problem —
  the dwarfs losing nearly every game, so that all their moves looked alike — is not ours now
  (self-play balanced: the dwarfs' margin −0.4 over steps 437-456, 95% of the games to the
  no-capture limit). And the final player plays both sides: troll points count as much.
  **Steps**, one a segment, each gated as the taper is: (1) the trolls' teacher weight 0.3 →
  0.5 from step 477 (the sweep of 2026-10-29: their target closer to the long search at 0.5);
  (2) then by the match without root noise (2026-10-30, at the 476 stop): if Gumbel's search
  itself made the trolls stronger, Gumbel for the trolls only (a per-player Gumbel option, in
  the trainer and `az_match`, to build); if it was the root noise, a smaller ε for the trolls
  is a trade against their exploration, to weigh with the user — **it was the root noise**
  (2026-10-30: without noise Gumbel's trolls only +1.78 over today's; and today's trolls score
  ~12 points a game worse with their self-play noise, −4.60 against +7.28 without — so the
  dwarfs train against trolls much weaker than ours): **the trolls' ε 0.25 → 0.1 from step 497**
  (the user, 2026-10-31; set by `caps_arms_2026-10-31.sh` before R7's relaunch, after test B);
  playout caps' fast searches have no noise either — **kept** (R7_516, 2026-11-01: against
  R7_496 −0.95, n.s.; hexparrot:3 +48.48 against +44.80; the dwarfs against teacher:5 −7.25
  against −6.65, our trolls there +27.80 against +28.45; the dwarfs' self-play margin −1.2 →
  ~−6, the tripwire's alerts on the margin alone; blunders 3.2% against 4.9%); (3) more simulations for the
  trolls (200) — **with the dwarfs' doubled, 400/200 from step 526** (the user, 2026-11-01; the
  levers table, *More simulations*): the dwarfs' self-play margin's level before it ~−6, so
  the saturation rule below reads ~−16. **Watch**, every step and at every stop: the dwarfs' self-play margin
  (`learner.jsonl`; expected to fall a few points), the dwarfs' prior breadth and game
  lengths (the tripwire), the share of games ending at the no-capture limit, the matches by
  side against the previous segment's network and against teacher:5 (our trolls' number
  should rise, our dwarfs' should not fall), the blunders, the dwarfs' KL above their
  targets. **React** (thresholds ours, not measured): a fall of the dwarfs' self-play margin
  by up to ~5 points is expected — the tripwire then logs ALERT against its baseline from
  before the change, while its STOP needs the prior's breadth to fall too; undo the step (back
  to the previous setting) if the dwarfs against teacher:5 fall beyond the noise at the stop
  and at the next, or if the dwarfs' self-play margin stays more than ~10 points below its
  level before the change for a whole segment (saturation: the dwarfs' signal fading), or at
  the tripwire's STOP; otherwise the plateau rule decides the next step.
- **Alpha-beta keeps its other roles**: the training opponent (30% of the positions) and
  the regression gates, where it catches tactical blunders.

**The teacher's finer evaluation** (the user and Claude, 2026-11-03/04; *Levers still open*).
The teacher scores moves by material alone, so it ties many and says nothing inside a tie: at
R7's 565 stop 50.5% of the dwarfs' ~288 moves tied for its best score (92.9% of its policy's
mass), 59.1% of the trolls' ~38 (95.8%). And it is blind beyond its horizon. Two additions,
each behind its own switch, off by default; tests first, then the gates below, in order.

1. **A threat term at the frontier — a correction of the material scores** (the user's choice
   (b), 2026-11-04). Today the search applies plies 1-4 and stands in for the 5th with a scan:
   one ply above the leaves only a capture changes the material, so a node there is worth its
   material plus its best capture, found without generating a move (the frontier rule,
   `ThudState::BestCapture`, `material_search.h`). What the opponent could take at ply 6
   stays invisible. Scanning after a real 5th ply would be depth 6 itself — ~23x depth 5 for
   the dwarfs (2.8 s a position), ~14x for the trolls (2026-10-27). So the threat is scanned at
   the frontier itself: **T**, the most points the opponent could capture against the side to
   move there if it were the opponent's move (the same scan for the other side; new in
   `ThudState`). The side to move can cancel a threat with its 5th move in two ways: **by a
   capture** (usually a handful a position) — apply each, scan after it, and that line has
   depth 6's exact value (chess's quiescence search: at the horizon only the captures searched,
   after Shannon 1950); **by a quiet move** (nearly all the moves: the threatened piece moved,
   the landing square or the line blocked) — which one rescues only trying them shows, the
   full ply's work, so the quiet alternative is estimated. The variants (`threat=`):
   - `off`: today's search, bit for bit;
   - `scan`: the frontier's value M + max(0, C) − w·T (M the material, C the best capture's
     gain, both from the side to move's view);
   - `captures`: the better of M − w·T (the best quiet move, estimated) and, for each capture
     c, M + gain(c) − T(c), T(c) scanned after c (exact) — needs a generator of the capture
     moves alone (new in `ThudState`; the full move list would be the full ply's cost);
   - in both, a quiet move that ends the battle (the no-capture limit or the turn limit
     reached) has no threat subtracted, and a capture that ends it scores the battle's return.

   **The weight w**, per side at the frontier, fitted against depth 6 (below). In the trainer's
   teacher (5 for the dwarfs, 4 for the trolls) the dwarfs are at the frontier in both
   searches, so T is the trolls' threat; teacher:5 as the trolls (the matches, the training
   opponent from step 586) puts the trolls there. The scores become fractional: integers in a
   finer unit through the search and its table, converted back for the policy's temperature
   and the root window's margin. A third level, only if both variants leave a large gap to
   depth 6: the likely rescues tried (the threatened pieces' own moves, moves onto the attack
   squares) — a fraction of a ply.

2. **Positional terms at the root — a tie-break.** Six terms on the position after each root
   move, E = Σ wᵢ·fᵢ from the dwarfs' view (the trolls prefer E low):
   - **dwarf cohesion**: pairs of dwarfs on neighbouring squares, each pair once — every pair
     a two-dwarf hurl line; against it, a troll landing beside a clump takes all of its
     neighbours (Saucistophe's clustering term);
   - **dwarf hurl reach**: the distinct squares, empty or holding a troll, that a dwarf could
     reach by a hurl of 2 or more squares (its line at least that long behind it, the squares
     between empty) — the ground a troll cannot step onto without risking a hurl;
   - **troll cohesion**: pairs of trolls on neighbouring squares — every pair a two-troll shove
     line (Saucistophe's tuned AI gives it its largest positional weight);
   - **troll shove reach**: the distinct empty squares a troll could reach by a shove (2 to N
     squares, the path empty), whether a dwarf stands beside them or not — a dwarf blocking a
     shove line (hexparrot's line blocks) shrinks it;
   - **troll mobility**: the trolls' steps onto empty squares (Saucistophe's; hemming the
     trolls in is the dwarfs' long game);
   - **distance**: the trolls' mean distance in king moves to their nearest dwarf
     (hexparrot's trolls close in on it when nothing else is on).

   Left out: **threatened pieces and dwarfs next to trolls at the root** (the depth-5 search
   plays those captures out: inside a tied group every move has the same material after 5
   plies, so a threat left there is one the search found harmless; threats belong at the
   frontier, item 1), and **dwarf mobility** (queen moves, ~290: mostly open board;
   Saucistophe's tuned weight 0). **The weights fitted, not guessed** — even the signs are
   unclear (cohesion gives hurl lines but feeds multi-captures), and the one tuned set we know,
   Saucistophe's genetic algorithm (dwarf cohesion 0, troll cohesion 2 a neighbour, troll
   mobility 1 a move, against 13-15 a piece), was tuned on a small board at depth 3: weak
   evidence. The fit: the final margin of our own games regressed on the material, the side to
   move and the six terms at every position (least squares; R7's logged self-play at 400/200
   and the matches at 200), whole games held out, intervals by resampling whole games — as
   chess engines tune their evaluations on game results (Texel's tuning method) and Logistello
   fitted Othello's patterns (Buro). The weights in points of final margin; a term whose
   interval includes 0 dropped. **Gate 1, measured 2026-11-04** (`thud/experiments/
   terms_fit.py`; R7's 983 self-play games at 400/200, steps 526-565, 195,790 positions, and 480
   games of the matches between R7's networks at 200, 150,929; `~/thud-runs/terms_fit_2026-11-
   04/`): the six predict the held-out games' results better than material alone in both sets
   — the mean squared error 9.83 → 8.04 in self-play (gain +1.79, +1.33 to +2.34), 11.20 → 9.11
   in the matches (+2.09, +0.86 to +3.47), more on the first 100 plies (+3.09, +7.52) — but only
   two agree between the sets: **the dwarfs' hurl reach** (kept in all four fits, +0.08 to
   +0.18 a square) and **the troll pairs** (both whole-game fits, −0.17 and −0.23 a pair);
   dwarf cohesion and troll mobility only in the matches, the distance only in self-play, and
   the shove reach is the troll pairs again (correlation 0.97-0.99). Those two hold 90-98% of the
   six's gain in every fit (`subsets.txt`). **Kept: the hurl reach and the troll pairs**,
   weighted by the pooled fit over every position — **+0.104 points a square of reach (+0.095 to
   +0.113), −0.197 a troll pair (−0.231 to −0.170)**; the first 100 plies alone give the reach
   twice that (+0.20). The fit is correlational — which move a term favours, only the match
   (gate 4) tests; and at the teacher's temperature a move with a point more (~10 squares of
   reach) gets e^4 ≈ 55x its group-mate's share, so the match tries a softer split too.
   **In the teacher's policy** (`--kickstart_ties=positional`):
   each group of moves with equal scores keeps its total — the scores (material, with the
   threat term) alone decide between groups, stricter than "the terms below one dwarf" — and
   inside the group the total is shared by softmax(E / 0.25), the teacher's own temperature,
   so a predicted point counts as a captured dwarf would. The teacher as a player
   (`b=teacher:N`) draws its move from the best group by the same shares. Cost: the terms on
   the ~290 positions after the root moves, against the search's ~0.12 s.

**The tests, written first** (with a positive control wherever a test could pass by doing
nothing; *Tests*):
- off is today: the scores and the nodes bit for bit (`teacher_identity_test` extended);
- each positional term on hand-built positions with known values: lone pieces, lines of 2-4,
  the board's edge, the Thudstone in a line, a dwarf blocking a shove path, a troll on a hurl
  square, the 2-square minimum of both reaches;
- the opponent's capture scan against brute force (the same board with the other side to
  move, every move applied) on random positions of random games; a position with a known
  threat as the control;
- the captures-only generator against the full move list filtered by `Captures()`;
- `captures`' capture lines equal a brute-force two plies (the capture applied, the
  opponent's every reply); a known recapture (a troll that takes and lands beside a dwarf
  line) as the control;
- the pruned search with the term equal to plain minimax with the same frontier value
  (fractional values through alpha-beta and the table), depths 2-4;
- the battle's end: a quiet move at the no-capture or turn limit subtracts no threat;
- the policy: the groups' totals unchanged, zero weights today's policy, the split
  softmax(E / 0.25); the teacher as a player choosing inside the exact best group;
- the Python fit's terms equal the C++ ones on the same positions;
- end to end: `trainer_test.sh` and `az_match_test.sh` with the switches on.

**The gates, in order** (each can stop its part):
1. **The positional fit** (Python; minutes on one core, beside R8 in the idle class): the
   terms that survive; none, and the positional part stops.
2. **The threat term against depth 6** (offline, ~100-200 of R7's positions a side; the
   dwarfs' teacher at 5 against depth 6, the trolls' at 4 against depth 5): plain, `scan` and
   `captures` over a grid of w — the scores' error against the reference, how often the best
   move is the reference's, the policy's distance from the reference's. The variant and w that
   agree best, if clearly better than plain (the positions resampled); neither, and the threat
   part stops. **Measured 2026-11-04** (`az_threat_probe`; `~/thud-runs/threat_probe_2026-11-
   04/`: 150 positions a side of R7's last 160 logged self-play games, in the training's game;
   beside R8, so the times only rough): at weight 0.25 both variants bring the teacher's policy
   closer to the deeper search's — the dwarfs' KL 0.482 → 0.371 with `scan` (−0.112, −0.160 to
   −0.069) and → 0.338 with `captures` (−0.145, −0.260 to −0.070), their mass on its best moves
   +0.016 and +0.018 (both above 0); the trolls' (4 against 5) 0.295 → 0.221 and 0.230 (−0.074,
   −0.065, both below 0); at 0.5 about plain, at 0.75 and 1 worse (KL +0.11 to +0.46): the quiet
   move rescues most threatened pieces, so a threat counts about a quarter. `captures` at 0 (the
   capture lines exact, no estimate) alone changes little (−0.034, the interval across 0). The
   cost on the loaded machine: the dwarfs' 214 ms a position → 431 (`scan`) and 565
   (`captures`), the trolls' 14 → 18 and 26. **Gate 2 passed** at 0.25 for both. **With the
   trolls at the frontier** (teacher:5's trolls, 5 against 6, the same 150 positions): any weight
   above 0 is worse (KL +0.29 to +2.7: a troll a hurl threatens can almost always step away), but
   `captures` at 0 — the capture lines exact — brings the trolls' teacher much closer (KL 0.263 →
   0.056, −0.206, −0.285 to −0.138; its mass on the best +0.035; the error 0.123 → 0.023 points),
   at 3.3x the time (259 → 847 ms). So **the weights by the side at the frontier: ~0.25 for the
   dwarfs, 0 for the trolls, with `captures`** (`--teacher_threat_weights=0.25,0`); in the trainer's
   teacher (5/4) the dwarfs are at the frontier in both searches, so only theirs counts there.
   The finer grid (0.1-0.4, done 04:25) confirms the dwarfs' weight: `captures` best and flat
   from 0.2 to 0.3 (KL −0.137 to −0.145; 0.1 −0.101, 0.4 −0.127), `scan` at 0.25-0.3 (−0.112,
   −0.113). **The setting for gates 3 and 4: `captures`, the weights 0.25 (dwarfs) and 0
   (trolls).** The timings (gate 3) at a stop, on a quiet machine.
3. **Timings** (the user, 2026-11-04): the teacher's milliseconds a position per side at its
   depths for each variant (`az_threat_probe`'s `ms`; `az_teacher_stats` has no threat
   switch; the positional terms' cost shows in the trainer step), then a trainer step with the chosen teacher (`bench_trainer.sh`) — at a stop,
   not beside R8, the CPU's limit recorded. **The teacher's times at 586** (2026-11-05):
   `captures:0.25` 307 ms a dwarf position at depth 5 against plain's 115 (2.68x; KL against
   depth 6 0.557 → 0.402), 16 against 8 ms a troll position at depth 4 (1.88x). **The trainer
   step (2026-11-06): no cost visible, below the measurement's resolution** — finer 2,550 s at
   a mean CPU limit of 71%, plain 3,504 s at 62% (a run partly on battery, 2,645 s at 77%, set
   aside); scaled by the limit 0.84-0.90x. The limit's swings exceed the ~10% expected.
   **Confirmed on R8 after the switch** (2026-11-07): steps 607-623 at the CPU limit of
   592-605 take as long (scaled to full power 1,875 s against 1,887; the inference batches full
   before and after, 15.99 of 16: the network sets self-play's pace). Not so on a machine where
   the network is cheap (a GPU): there the teacher's 2.68x a dwarf position would likely show.
4. **The match**: teacher:5 with the chosen additions against the main line's network on the
   40 openings, paired opening by opening with the plain teacher:5 match of the same stop; the
   network's margin against it lower beyond the noise passes. **Passed 2026-11-05 in all three
   arms** (R8_585 against plain teacher:5 +23.48; 80 of 80 openings alike in each): the threat
   alone −3.75 (−6.70 to −0.80), with the positional terms at the teacher's temperature 0.25
   −5.88 (−9.67 to −2.08; the trolls' side −4.38), at 1 −4.38 (−7.67 to −1.08).
   **Whether to switch it on is decided with the user once gates 3 and 4 are in** (the user,
   2026-11-04: ~10% more compute a step, gate 2's rough estimate, is acceptable, since the
   teacher is tapered out later). **Decided 2026-11-06 (the user): on, at R8's 605 stop** —
   gate 4's strongest arm (the threat term `captures` at 0.25,0, the positional terms
   0.104,-0.197 at the teacher's temperature 0.25), for kickstarting's teacher only (item 5).

   **Gates 3 and 4 run at the 586 stop, after the user's Windows reboot** (set 2026-11-05; the
   user: the gates first, then R8). R8 is stopped at step 586 (`~/thud-runs/r8_run.stop`);
   `runR8` is only read, never written. Everything on the branch's binaries in
   `~/thud-dev/build-shared/` (built 11-04 04:22 from `067ecea6`; run `thud/build_programs.sh`
   in `~/thud-dev` first, a second if nothing changed), the machine otherwise quiet, the CPU's
   limit logged. One detached script, `~/thud-runs/gates34_2026-11-05.sh`, **run from 22:19
   on 2026-11-05 to 04:51 on 11-06**, results in `~/thud-runs/gates34_2026-11-05/` and `progress.log`
   (`gates34:`). Before it started, its parts were tested: the summaries on gate 2's probe output,
   which they reproduce; the pairing with controls — the plain match against itself gives 0 with
   80 of 80 openings alike, a seed-3 match is flagged with 0 of 80; the finer config, whose
   guard refuses a config that is not plain; and a short run of `az_match` and `az_threat_probe`
   with the exact arguments (`az_match` rejects unknown arguments). It runs in this order
   (~4.5-5 hours in all):
   - *a. The teacher's times* (~15 minutes, one core): `az_threat_probe logs=$HOME/thud-runs/runR8
     last=8 max=150 depths=5,4 weights=0.25` on R8's own latest games — `ms` a position per
     side for plain, `scan:0.25` and `captures:0.25`. In the trainer's searches (5/4) the dwarfs
     are at the frontier in both, so `captures:0.25` there is the setting `0.25,0`.
     `az_teacher_stats` has no threat switch, so it is not used. The positional terms' cost
     shows in the trainer step (c).
   - *b. Gate 4, the match* (~1-1.5 hours, the three at once): R8_585 (`runR8:585`) against
     teacher:5 with `teacher_threat=captures teacher_threat_weights=0.25,0`, three arms — the
     threat alone; with `teacher_terms=0.104,-0.197 teacher_terms_temperature=0.25` (the
     teacher's own temperature); the same terms with `teacher_terms_temperature=1` (the softer
     split). Every other argument as r8_run's `R8_585_vs_teacher5`, so that the openings are
     the same: `seed=1 pairs=40 threads=40 cache=32768 untried=sibling_mean_minus_reduction
     temperature_a=1,1 temperature_b=1.5,1 precision_a=bfloat16 precision_b=bfloat16
     progress=300 games=..._games.jsonl`. The threads, as three at once:
     `inference_threads=3`, `OMP_NUM_THREADS=1` (9 OpenMP threads in all; the games are the
     same whatever the threads). Each arm is paired opening by opening with
     `~/thud-runs/runR8_eval/R8_585_vs_teacher5.jsonl` (plain teacher:5, +23.48), per side and in
     all, as `fresh_2026-11-03.sh` pairs its matches (the `pair` lines' `a_as_dwarfs` and
     `a_as_trolls`, the t interval). An arm passes if the network's margin falls beyond the
     noise (the interval below 0): a stronger teacher.
   - *c. Gate 3's trainer step* (~3 hours: `thud/experiments/bench_trainer.sh` trains two steps
     a setting and times the second; R8's steps take ~45 minutes): plain against finer, each
     at the trainer's setting `64,16,3,2,4,bfloat16`, `BIN=$HOME/thud-dev/build-shared`,
     `BENCH_READY` mains power, `BENCH_PROBE` the CPU limit counter (as
     `bench_learner_2026-10-20.sh`). Two state folders hold copies of `runR8`'s files at 586
     (`learner.jsonl`, `config.json`, `vpnet.pb`, `replay_buffer.data` 734 MB,
     `checkpoint--1.pt`, `checkpoint--1-optimizer.pt`). The finer one's `config.json` adds
     `"kickstart_ties": "positional"`, `"teacher_threat": "captures"`, `"teacher_threat_weights":
     "0.25,0"` and `"teacher_terms_weights": "0.104,-0.197"`. The training opponent (teacher:5)
     stays plain, as the branch builds it: `ConfigureTeacher` is applied to the kickstart
     teacher only. The cost is the finer step's period over plain's, at equal CPU limits.
   Then R8 resumes, whatever the gates show (the decision is the user's, later; R8 does not wait
   for it). The script does it itself unless `~/thud-runs/r8_run.hold` exists: `rm
   ~/thud-runs/r8_run.stop`, then `setsid nohup ~/thud-runs/r8_run_2026-11-03.sh >>
   ~/thud-runs/r8_run_2026-11-03.log 2>&1 < /dev/null &`. It builds the main repo's programs
   (with the seeding fix) and skips the 585 point and the sweep as done (`lr_sweep_565/done`).
   It also starts the collapse tripwire if that is not running, then trains steps 587-605.
   **c's plain step again** (2026-11-06): the laptop ran on battery 00:08-00:43, through most
   of the plain run's timed step, so `~/thud-runs/gate3_plain_again_2026-11-06.sh` (detached
   since 00:46) holds R8 at the script's end (`r8_run.hold`, its own, removed only if
   untouched), moves that run to `gates34_2026-11-05/bench_plain_battery`, then runs gates34
   again: a, b and the finer step are skipped as done, the plain step reruns, the summary
   follows, and R8 resumes as above (~04:15) unless `r8_run.hold` exists then.
5. **Switched on R8 at the 605 stop** (the user, 2026-11-06), in place of a separate training
   arm (one machine: an arm would stop R8): the teacher's target only. The comparison: R8_625
   against R8_605, with R8_605 against R8_585 as the plain line's own trend (no plain run beside
   it: a weak control). The way back, if it goes badly: plain R8_605 — `runR8/config_plain_605.json`,
   `runR8_snap605`'s buffer, checkpoint 605. `~/thud-runs/switch_605_2026-11-06.sh` holds R8 at
   the stop (`r8_run.stop`), tests that step 605 and its evaluation are done and the code merged,
   sets the four settings in `runR8/config.json` and starts `r8_run_2026-11-06.sh` (a copy of
   R8's script, the running one left untouched): it builds the merged code, measures R8_605
   against the finer teacher:5 and the finer teacher against the search (the references), then
   trains 606-625; the switch script then logs whether the trainer's actors report the finer
   evaluation. Tested in a sandbox (the switch, and the four failures that leave R8 stopped: no
   merge, a step other than 605, a config not plain, actors not reporting it).
   **The stop's evaluation from 605**: the match against teacher:5 is against the finer teacher
   (`r8_run_2026-11-06.sh`, `FINER_TEACHER`; the user, 2026-11-06: it replaces the plain one,
   since both take ~40 minutes; R8_605 is measured against both, R8_585 against the finer one
   +17.60 in gate 4), and the teacher against the search applies the run's own teacher — its
   finer evaluation and its ties (`TeacherTies`, below) — at 605 (beside the plain one), 625
   and 645 (files `teacher_vs_search_R8_N_finer`), and from 665 at every stop with the teacher's
   weight swept (`mixes=0.4,0.3,0.2,0.1`; `r8_run_2026-11-08.sh`, the user, 2026-11-08).
   **What to watch after the switch**: the policy loss (expected up at first; in fact down, the
   dwarfs' 4.39 → 4.22 by step 623, the narrower targets easier to fit); the prior's KL from the
   teacher falling (with the finer teacher 0.80 for the dwarfs and 0.25 for the trolls at step
   587 in gate 3's step; 0.82 and 0.26 at 606, 0.58 and 0.21 by 623 — not comparable with the
   plain teacher's 0.62, another distribution); the dwarfs' targets narrower (~95 → ~65
   effective moves, flat from step 615), their prior following (108 → 74 by 623); the finer
   targets reach the buffer at ~5% a step (half of it by ~615, all by ~626). **The tripwire
   restarted with a new baseline** (2026-11-07, 11:31, the user agreed; its notes: after a
   deliberate change that narrows the prior): steps 616-623, after the targets settled — the
   dwarfs' prior 78 effective moves, margin −5.3, games 195 plies; its alert below 47 effective
   moves or a margin below −10.3, its stop below 27 with that margin, or below 12. (R7's baseline
   475-494, 104 and −1.2, would have alerted near the new levels: at 62 effective moves and a
   margin of −6.2.) `r8_run_2026-11-07.sh` and its copies to `r8_run_2026-11-10.sh` start it so
   (`collapse_tripwire.py watch ~/thud-runs/runR8 624 --baseline 8`) after a WSL end. **Restarted
   again at the switch to `uct_c` 0.75 after the 745 stop** (2026-11-12, the targets narrowing by
   design: the dwarfs' ~41 → ~33 effective moves): steps 726-745 its baseline (`watch
   ~/thud-runs/runR8 746 --baseline 20`), started so by `switch_745_2026-11-12.sh` and after a WSL
   end by `r8_run_2026-11-12.sh`.
   **The training opponent: switched after the 645 stop, on from step 646** (17:13 on 11-08, the
   conditions held; the actors report it on; the teacher at depth 5 on 30% of the
   positions; the user, 2026-11-06: soon; 2026-11-07: after 645), one change at a time — the
   opponent changes the games and so the value targets too, and R8_625 against R8_605 and R8_645
   against R8_625 read the teacher's switch alone (from 626 the finer targets fill the buffer, so
   626-645 is the first whole segment on them). Gate 4 measured the teacher as a player, the
   opponent's use: stronger in all three arms. **Built 2026-11-07** (branch `opponent-finer`):
   `--alphabeta_finer`, the opponent with the teacher's finer evaluation (`MakeOpponent`:
   `ConfigureTeacher` on the opponent; it needs `alphabeta_player=teacher` and the finer
   evaluation on, else the trainer stops in its `main`, for a config.json too); each game against
   the teacher opponent logs its choices on a line of their own (`AlphaBetaPlayer::Choice`: the
   moves tied for its best, its draw's effective number, the share with a single move — the plain
   opponent's too, a baseline); `az_opponent_probe`, the opponent plain against finer on a run's
   games against it (the moves it chooses among, its time a move); tests: `alphabeta_training_test`
   10, `trainer_test.sh` 18.
   **The risks, and what watches them** (the user's questions, 2026-11-07). (a) *A less varied
   opponent*: the plain one draws evenly among the moves tied for its best, the finer one among
   fewer, by the terms. Measured at the 625 stop (`az_opponent_probe` on R8's last 160 games
   against it, 300 positions a side; `~/thud-runs/opponent_probe_2026-11-07/`): as the dwarfs 47.2
   tied moves a move (median 26) → its draw 21.3 effective (median 12.8), a single move in 1.3% →
   8.3% of positions; as the trolls 16.8 → 17.9 effective (a single move 14.0% → 12.0%; its move
   among the plain one's best in 86%; at the 645 stop alike — 40.7 → 18.2 and 16.8 → 17.2, a move
   2.56x and 3.40x as long; at 665, on games against the finer one, 53.3 → 25.1 and 18.0 → 18.0,
   2.59x and 3.48x, the trolls' move among the plain one's best in 88%). So the dwarf opponent's choice about halves, the trolls'
   does not shrink — far from a fixed opponent (Claude had said "a few moves" from the prior's mass
   on the teacher's best, which counts the best single move of a tie-shared policy, not the
   player's draw). R8's own moves vary too (sampled in the first 10 plies). Watched: the opponent's
   choices in every segment's summary, the probe at each stop, and the sign of R8 learning to beat
   this one opponent rather than to play — its margin against the opponent in training
   (`vs_alphabeta`, in the summary: steps 606-624 as the dwarfs −4.6, as the trolls +28.2;
   646-665, against the finer one, −5.5 and +23.7) rising
   much faster than its matches against R6_366, R7_565 and hexparrot:3. The remedy if it narrows
   too far: more randomness in the opponent's draw (a higher temperature for its terms, or moves
   within a margin of the best counted as tied) or part of its games plain — the user to decide.
   (b) *A stronger opponent*: R8 scores ~5 points less against the finer teacher:5 (R8_605 +14.95
   against +20.40) — wanted (it wins 39 of 40 pairs against it, so it is not too strong), but the
   games against it, 30% of the positions, end worse for R8: their value targets shift, the value
   loss may rise for a while. (c) *Cost*: a move 2.66x as long as the dwarfs (91 → 241 ms in the
   probe, beside the stop's matches), 3.05x as the trolls (84 → 257 ms); at ~3,200 opponent moves
   a side a step ~1,000 core-seconds more a step, about half of what the teacher's switch added,
   which did not show (the network sets self-play's pace); the measurement is the step time at
   equal CPU limits after the switch, as for the teacher. (d) *New code*: tested, off by default,
   so a build at a segment's start changes nothing (`alphabeta_training_test` 10: with it off the
   opponent chooses as the plain one; `identity_test`).
   **The switch**: `~/thud-runs/switch_645_2026-11-07.sh` waits for the segment to 645 to start,
   holds R8 at its stop, tests the step, the stop's evaluation, the merged code and the config,
   then the conditions agreed with the user: R8_625 and R8_645 not worse beyond the noise (against
   the previous network the 95% interval's top at 0 or above; against R6_366 and R7_565 the top of
   R8_645's at R8_605's margin or above), R8_645's regression gates passed, the tripwire quiet
   since its new baseline, the dwarfs' prior settled (steps 641-645's mean within 10% of
   636-640's). If they hold, `alphabeta_finer` set (the plain-opponent config kept as
   `runR8/config_plain_opponent_645.json`; with `runR8_snap645` and checkpoint 645 the way back);
   if not, R8 goes on with the opponent plain and we decide together. Either way it starts
   `r8_run_2026-11-07.sh` (a copy: the summaries above, the opponent probe at each stop from 645,
   the tripwire's new baseline if it must be started, segments on to 705) and, after a switch,
   tests that the actors report it. Tested in a sandbox: the switch, three failed conditions (a
   worse network, an alert, an unsettled prior: R8 goes on, not switched) and two failures that
   keep R8 stopped (another step, the code not merged).

**Where the work happens**: a git worktree (`~/thud-dev`, branch `teacher-terms` from `thud`)
with its own build folders, built and tested beside R8 in the idle class — R8's queue builds
from the main checkout before every segment, and a failed build ends the run. Merged into
`thud` once every test passes, everything off by default, so that the queue's next build
changes nothing the trainer does (the identity test). **Merged 2026-11-06**, rebased over the
actors' seeding fix (no conflict), with one addition: `TeacherTies` (`thud/az/alpha_zero.h`), the
trainer's tie sharing in one function that the probes rebuilding its targets also use —
`az_teacher_vs_search` and `az_relabel` read a run's config but had built the plain teacher with
even ties whatever it said (no run so far used other ties, so no result is affected), and now
apply its finer evaluation (`ConfigureTeacher`) and its ties (`kickstart_test` 9, `trainer_test.sh`
17).

**Built and tested** (2026-11-04, on the branch; merged 2026-11-06): the game's scans —
`ThudState::BestCaptureFor`, `CaptureActions`, `HasQuietMove` (`thud_test`: against the same
board with the other side to move, the move list filtered by `Captures`, the legal moves; the
coverage required; capture steps dropped from `CaptureActions` is caught); the threat term,
`MaterialSearch::SetThreat` (`threat_search_test`); the two kept terms, `thud/az/
teacher_terms.h` (`teacher_terms_test`, `teacher_terms_cross_test`); `AlphaBetaPlayer::
SetThreat` (a search a thread for each threat setting, the table's values depending on it),
`SetPositionalTerms`, `TermsScores` and its draw inside the best group, `TeacherTiesByTerms`
(`kickstart_test` 8); the trainer's `--teacher_threat`, `--teacher_threat_weights`,
`--kickstart_ties=positional` with `--teacher_terms_weights`, checked at the start
(`trainer_test.sh` 16; the training opponent unchanged by them); `az_match`'s
`teacher_threat=`, `teacher_threat_weights=`, `teacher_terms=` and `teacher_terms_temperature=`
for `b=teacher:N` (`az_match_test.sh` 9); `az_threat_probe` (gate 2); `build_programs.sh`
refusing only for its own checkout's running programs (another checkout's run does not use its
binaries). In the worktree every quick test passes, `trainer_test.sh` and `az_match_test.sh` in
full, the two new C++ tests also sanitized. `trainer_test.sh` 7 (`az_restructure copy=none`, its
fresh network's values unlike the source's) failed once in four runs, its folder gone; that
path is unchanged by the branch — watched. `run_tests.sh --full` there passed (45 of 45,
04:19-04:46, the playthrough diff and every full test). With the merge, `CLAUDE.md`'s list of the
trainer's flags and of our programs and tests (`--teacher_threat`, `--teacher_threat_weights`,
`--kickstart_ties=positional`, `--teacher_terms_weights`; `az_threat_probe`; the new tests).

**Levers still open** (the user, 2026-10-27: keep track of what we still have to help the
network improve; kept up to date here — tried and settled ones say so). As of run R7 (from
R6_366: the teacher at 5/4, the training opponent as the trolls the teacher at depth 5, the
dwarfs' searches 200 simulations, the trolls' 100; 400/200 from step 526):

| Lever | Status | Trigger, or what it needs |
|---|---|---|
| **The trolls' teacher weight 0.3 → 0.5** (2026-10-29: the sweep: their target closer to the long search at 0.5, −0.020) | **on from step 477** (the user, 2026-10-30: stronger trolls, the plan's *Stronger trolls*; set by `gumbel_noise_2026-10-30.sh` before R7's relaunch) | the first step of *Stronger trolls* (earlier: after Gumbel, the user, 2026-10-29; Gumbel stayed off) |
| **More simulations, 400/200** (both sides doubled; the trolls' 200 is *Stronger trolls*' step 3) | **on from step 526** (the user, 2026-11-01: R7 flat at 200/100 for three segments; at once — R7 interrupted after step 525, a short segment 517-525 evaluated as any, then segments to 545, 565, 585, 605, set by the extended `r7_run_2026-10-27.sh`, with the search's memory limit 32 MB; no test first: R7 gains nothing at 200/100, so a slower recipe costs little, and each segment is gated against the previous network) | the budget experiment (R7_456 against itself: 400/200 +10.2 a pair over 200/100, 800/400 +17.7 — the second doubling gains less) and test (A) (deeper targets train a stronger network, +2.80); each step ~2x as long (~45 minutes), the same 21,845 new positions and learning a step, the buffer unchanged (one change at a time; its 21 steps of 200/100 games dilute the first segment, so the plateau rule's second segment counts) |
| **More simulations, 800/400** | later (the user, 2026-11-01); since 2026-11-21 measured on top of the surprise search first (E2, [detailed plan](#plan-surprise-search): 20 steps after the surprise search's step, for the user to decide); **E2 at the 1045 stop +2.77 (+1.22 to +4.32) at equal steps; waits for the plateau, E2 again there** (the user, 2026-11-27); **no gain at 1445** (E2 again on R8_1445, 2026-12-14, test 1 of [the plateau tests](#plan-plateau-tests): −0.14, −1.21 to +0.93, 162 pairs — as at 1105, +0.65); 1600/800 and 400/800 not tested (the user and Claude, 2026-12-14: the dwarfs' targets barely move beyond 400, the trolls near the maximum against the references and a stronger troll a risk to the dwarfs' signal) | on the GPU, where simulations cost little, or when 400/200 plateaus; each step ~2x today's (~27 hours a segment here). Tree reuse (from 926) already gives the trolls' searches about as many inherited visits as they run. **The search's memory limit** (`--max_memory_mb`, built 2026-11-01; until then fixed at 10 in the trainer, upstream's): a dwarf search at 800 needs an estimated ~116,000 nodes of the 119,000 that 10 MB holds (88 bytes a node, ~145 children an expansion), beyond which the search garbage-collects rarely visited subtrees (the root's counts kept); at most 1 + simulations x legal moves, so 32 MB (381,000 nodes) holds any 800-simulation search with fewer than ~475 legal moves. R7 runs at 32 from step 526; the trainer now logs each side's trees (`median_tree_mb`, `max_tree_mb`, `collected_share`), the measurement this estimate lacked — **measured at 400/200** (R7's step 526): the dwarfs' trees a median 2.4 MB, at most 7.2, the trolls' 0.9 and 3.6, none collected (the estimate ~2x too high); at 800 the dwarfs' largest would be ~14 MB, beyond the old 10, well inside 32. The teacher against the search measures 800's gain over the trainer's 400/200 at 556 and 596 |
| **Playout cap randomisation** (deep searches on a share of the moves; since 2026-11-21 the surprise search, [detailed plan](#plan-surprise-search)) | built, off; **measured offline 2026-10-30** (R7_456, 100 positions a side, against the network's 4,000-simulation search): the recorded target at 800 simulations only a little closer than today's at 200 (dwarfs −0.028, −0.038 to −0.019; trolls at 800 −0.042), at 400 −0.022 and −0.026; **choosing the deep searches** (the user: instead of drawing them): of the normal search's cheap signals only the surprise, KL(visits ‖ prior) (KataGo's), predicts where 800 simulations improve the target — rank correlation +0.41 dwarfs, +0.36 trolls, its top quarter holding 49% and 40% of the gain (a random quarter 25%); the top two moves' closeness predicts nothing (−0.04, +0.03), the unstable evaluation (Huang, Coulom and Lin 2010) little | cheaper deep targets; chosen by surprise with importance weights (1/q) against the bias of the recorded positions, or KataGo's weighting — a training arm decides; **test (A)** (the user, 2026-10-30; `az_relabel`, `~/thud-runs/relabel_test_2026-10-30.sh`, after the root-noise match): R7's newest 150 games' positions searched again by R7_476 at 200/100 and at 800/400, four buffers of the same positions (all low, all deep, deep on a random quarter, deep on the most surprised quarter — the last two at the same cost), R7_476 trained on each alike (128 batches), then each prior against R7_476's 4,000-simulation search on held-out games and matches against all_low; every position recorded, so no 1/q weights are needed there; caps' other half (fewer recorded positions, more games) only training runs can test — and those start from a buffer of ~21 steps of R7's own games (458,752 positions, 21,845 a step), which dilutes a change of the search until the buffer has turned over; **test (A)'s result (2026-10-30/31**, 29,800 positions of R7's newest 150 games, every 10th game held out; R7_476 trained 128 batches on each): against the all-low network, 40 pairs at 200/100 without root noise — all deep **+2.80** (+0.61 to +4.99), surprise-picked quarter +1.43 (−0.13 to +2.98), random quarter +0.97 (−1.00 to +2.95): deeper targets train a stronger network even from this little training, and the surprise pick did a little better than the random one at the same cost (not beyond the noise); the deep search changed the targets by 0.096 (dwarfs, mean distance), the surprise quarter holding 35% of that change (random 25%); the priors against R7_476's 4,000-simulation search on the held-out games barely moved (surprise −0.0039 and random −0.0024 closer than all-low for the dwarfs, all deep +0.0022; R7_476 untrained closest for the trolls: the small training drifts the prior) — the matches, not this yardstick, decide; **test (B)** (the user, 2026-10-31; `~/thud-runs/caps_arms_2026-10-31.sh`, after R7_496's evaluation): capsB (a quarter at 800/400 recorded, the rest at 100, no noise, not recorded) against ctrlB (R7's recipe), side by side for 12 hours on half the machine each, from R7_496 with the buffer cut to its newest 5 steps (109,225 positions, reuse 5: R7's 21,845 a step and ~3 samples a position), then matches; **test (B)'s result (2026-11-01**, 12 hours unpaused): capsB 2 steps (497-498), ctrlB 15 (497-511) — a recorded position costs caps ~1,100/700 simulations against 200/100; capsB498 against ctrlB511 **+2.88** (−0.06 to +5.81), each against R7_496 −1.35 (−3.49 to +0.79) and −1.60 (−3.59 to +0.39): caps ahead by ~+1.6 over both paths (≈ −0.5 to +3.6) — at equal compute at least as good as R7's recipe, not beyond the noise; neither arm gained on R7_496 (R7 on a plateau); **set aside** (the user, 2026-11-01: the gain too small — the searches doubled on every move instead; capsB's 800 searches may have reached the search's memory limit near their ends, see *More simulations, 800/400*); **test (A) again after the 845 stop** (the user, 2026-11-16: at `uct_c` 0.75, with more games; `~/thud-runs/measure_845_2026-11-16.sh`, ~9.5 hours, R8 paused): R8_845 at 400/200 and 800/400 on R8's newest 150 games, 160 pairs each at the trainer's budgets, 400/200 (the user, 2026-11-16) — what it tests is deepening the most surprised quarter with every position kept, not the trainer's caps (a random share, the rest unrecorded); if the surprised quarter pays, the build is a search that goes on when surprised; **its result (2026-11-17**, 10,928 dwarf and 10,911 troll positions, R8_845 trained alike on each, 160 pairs against all_low at 400/200, `uct_c` 0.75): all deep **+1.45** (+0.55 to +2.35), the surprised quarter **+0.96** (+0.14 to +1.77), a random quarter +0.39 (−0.50 to +1.28) — **by the rule fixed beforehand the surprise search is shown** (its interval above 0, its margin not below the random quarter's; the two quarters' difference not measured beyond the noise); all deep above 0 too, at four times the extra search; the surprised quarter held 35% of the deep search's change to the dwarfs' targets (random 25%); the priors on held-out games within ±0.003 of all_low's (context only); the build, a search that goes on when surprised: **deferred until tree reuse is on** (the user, 2026-11-18: +1 for ~25% more search may not pay for the time; Claude: per extra simulation it bought ~2.6x what deepening every target did — +0.96 for +25% against +1.45 for +100% — but small and uncertain, from one short training; reuse gives the trolls' searches +58% visits for free, so read it again after reuse) |
| **The training opponent as the dwarfs at the teacher's strength** (our trolls' opponent) | **from step 586** (the user, 2026-11-03: soon, if not too costly; `opponent` in `r8_run_2026-11-03.sh`, after F565's first segment, so that the comparison with R7 sees one change at a time): `--alphabeta_player=teacher --alphabeta_depth=5,5`; until then the dwarfs OpenSpiel's alpha-beta at depth 2 with random values at its leaves, which our trolls beat by +31.1 of 32 a game (R7's step 565: 37 games, the worst +30) | the cost estimated at ~1-2% of a step (~3,500 opponent moves a step at ~80-150 ms; the step times will show it); the gain likely small: our trolls beat the teacher's dwarfs too, by ~+28 a battle in the teacher:5 matches (R7_545 +27.65, R7_565 +28.52) — our own dwarfs in self-play stay their strongest opponent |
| **Gumbel AlphaZero** (value-based targets, an even root search) | **part one built 2026-10-29** (the user: tests first, part two today or tomorrow): the completed-Q policy target, `--policy_target=completed_q` (`CompletedQPolicy`, matching mctx 0.0.71 to ~1e-16 on five roots; its wiring with the network's prior before noise and the mover's value — `completed_q_test`; `trainer_test.sh` 11), and `az_teacher_vs_search`'s candidates `completed_q` and `cq_target`; **part two built 2026-10-29**: Gumbel's search, `--gumbel_search` (`MCTSBot::SetGumbel`: sequential halving at the root over 16 actions sampled with Gumbel noise, the deterministic rule below it, the move the halving's winner, no root noise, the completed-Q target; its schedule and both rules as mctx's, its searches' root counts following the schedule exactly, PUCT's not — `gumbel_search_test`; `trainer_test.sh` 12), and `az_teacher_vs_search gumbel=1` | established (Danihelka et al., ICLR 2022; DeepMind's mctx), no guarantee for us; its gains largest with few simulations per legal move, the dwarfs' case (200 over ~250); first measured offline against the network's long search; **measured offline 2026-10-29** (`az_teacher_vs_search` on R7_436, 100 positions a side against the network's 4,000-simulation search): on our PUCT trees the completed-Q target is no better — the dwarfs' alone 0.395 against the visits' 0.442 in distance but its top move agreeing 0.33 against 0.54, the trolls' 0.395 against 0.260, and the recorded target with it 0.305 against today's 0.237 (trolls 0.278 against 0.208): with most moves at 0-1 visits its values are noise it amplifies; so not adopted alone — part two, the root search that gives the values it needs, then the two measured together; **part two measured offline 2026-10-29** (R7_436, 100 positions a side, against the network's 4,000-simulation PUCT search, paired): Gumbel's target farther than today's — mixed with the teacher +0.121 for the dwarfs (0.393 against 0.272), +0.153 for the trolls; alone, the dwarfs' top move the reference's 17% of the time (the visits 45%: 16 sampled of ~250 moves under a prior of ~140 effective moves miss the best), the trolls' 31% (the visits 21%) with twice the mass on it but far sharper (8.5 effective moves against 15.9). Not switched on in R7; the yardstick, a long PUCT search, favours PUCT-shaped targets, so only matches can settle it — next: more sampled actions for the dwarfs (32, 64) measured the same way, or an arm; **then (2026-10-29, the user: a match, and 128 and 256 too)**: `az_teacher_vs_search considered=16,32,64,128,256` (256 is every simulation one visit, the same search as any count at or above the budget — 200 for the dwarfs, 100 for the trolls — so 512 would repeat it) on R7_456 (with the Gumbel search's move, `gumbel_move`), and matches of R7_456 searching the Gumbel way against itself with PUCT at the trainer's budgets (200 dwarfs, 100 trolls; `az_match gumbel_a=M`, scale 1) for M = 16, 32, 64, both sides in self-play's conditions (`noise=0,1 sample_plies=10`: the trolls' root noise and the first 10 plies sampled, as the trainer plays; the Gumbel side plays the halving's winner throughout) — each side's self-play player against the other's, the same network on both, so that only the search differs; between steps 456 and 457, the run stopped for them (~1.5 hours); **measured 2026-10-29** (R7_456): offline, Gumbel's target moves closer to the long search as the count grows (the dwarfs' mixed target +0.124, +0.113, +0.087, +0.069, +0.059 against today's for 16, 32, 64, 128, 256 — never closer), its played move agreeing with the long search's best only 9-18% (PUCT's most visited 39%); the matches: 16 actions +1.68 (−3.62 to +6.97), 32 −15.93, 64 −23.05 against PUCT — at 200 simulations more candidates leave each too few visits, and the dwarfs pay; **not switched on**; next, the budget experiment (2026-10-30, the decision log): 200, 400, 800 simulations; **the budget experiment's matches (2026-10-30**, R7_456 against itself, 40 pairs each, self-play's conditions, rated together, today's search at 200 = 0): today's search at 400 +10.2, at 800 +17.7 (the margins add up: the loop's chi-square 0.11 on 1); Gumbel at its best count only ties today's search at the same budget — at 200 with 16 +1.7, at 400 with 16 −0.6 and 32 −1.0, at 800 with 32 +1.7 — and loses with too few or too many (200: 4 −17.3, 8 −4.8, 32 −15.9, 64 −23.1; 400: 8 −12.1; 800: 16 −5.2, 64 −7.6); by side, in every match **its dwarfs worse and its trolls better** (the control, today's search against itself: as dwarfs +3.5, as trolls −4.6; Gumbel's best: as dwarfs −7 to −9, as trolls +8 to +10) — but the trolls' comparison is confounded: today's trolls search with root noise in self-play's conditions, Gumbel's without; **not switched on**; next: a match without root noise to separate the two; **the match without root noise (2026-10-30)**: Gumbel 16 against today's search −6.92 (−10.68 to −3.17); by side against today's search against itself without noise (as dwarfs −7.12, as trolls +7.28): Gumbel's dwarfs −8.85, its trolls +1.78 — so its trolls' gain was the root noise today's trolls search with (+13.65 with it), not Gumbel; **Gumbel stays off** (at our budgets it adds nothing on either side); **re-measured offline at the 665 stop** (the user, 2026-11-08: the priors narrower now — the dwarfs' ~70 effective moves against ~140, the cause of its dwarfs' misses; `hold_665b_2026-11-08.sh`, `considered=16,32,64`), a match against PUCT only if that reading moved; **it did not** (R8_665: the dwarfs' Gumbel target against the visits +0.262, +0.211, +0.218 with 16, 32, 64 candidates; its policy's best the long search's in 24-26% against the visits' 72.5%; the trolls' +0.142, +0.086, +0.070) — more candidates do not help, so the narrower prior was no remedy; stays off, no match |
| **A finer evaluation for the teacher** (a threat term at the frontier; positional terms at the root for its ties) | **designed 2026-11-04** (*The teacher's finer evaluation*, above); **gates 1 and 2 passed** (the fit kept the hurl reach and the troll pairs; the threat term at weight 0.25 closer to the deeper search); **gates 3 and 4 passed** (no step cost visible; a stronger teacher in all three arms); **merged 2026-11-06, on R8 from step 606** (kickstarting's teacher; the user) | the training opponent's switch after the 645 stop (built 2026-11-07, `--alphabeta_finer`; its conditions and watch: item 5) — **switched, on from step 646**; R8_625 against R8_605 +0.07, R8_645 against R8_625 +2.95 (+0.33 to +5.57) |
| **The teacher's taper** | **begun**: the dwarfs' weight 0.7 → 0.5 from step 457 (the user, 2026-10-29, gated), **0.5 → 0.3 from step 706** (the user, 2026-11-11); the trolls' raised instead, 0.3 → 0.5 from step 477 (*Stronger trolls*), then 0.5 → 0.3 from step 666 | the next step down when both of a side's signals agree (*Then taper the teacher*, above: since 2026-11-16 the network's top move among the teacher's best-scored moves as often as its long search's, with the deeper teacher as the judge — before, the prior's distance from the teacher at a floor; the search as close to the long search as the teacher); the dwarfs' second signal at 625 (+0.017, the interval across 0): the step waits for 645's reading, at 665 at the earliest (the user, 2026-11-07); **at 645** the dwarfs' −0.000 (−0.020 to +0.019), their prior's KL from the teacher still falling (0.546 → 0.515): no step yet; the trolls' +0.006 (−0.006 to +0.017), theirs flat (0.216) — both their signals agree: a trolls' step, the user (2026-11-08) fine with it after a look at 665's results (the teacher against the search at 665 too, with the weights swept); R8 waits at the 665 stop for the decision (the user), so from 666; **at 665** (the weights swept): the trolls' target −0.003 (−0.014 to +0.009), the closest at a weight of ~0.3 (−0.010, −0.018 to −0.003; 0.1 −0.006, 0.2 −0.009, 0.4 −0.008), their KL flat (0.214 → 0.212); the dwarfs' +0.007, the closest at 0.2-0.3 (−0.025), their KL still falling (0.538 → 0.484), a lower weight narrowing their targets; a little teacher closer than none for both; Claude: the trolls 0.5 → 0.3 from 666, the dwarfs kept; **the trolls' 0.5 → 0.3 from step 666** (the user, 2026-11-09); **at 685**: R8_685 against R8_665 +3.12 (+0.54 to +5.71); the trolls' target at 0.3 at the flat bottom (−0.007; 0.1 −0.006, 0.2 −0.008, 0.4 −0.003), their KL 0.219 → 0.211; their teacher:5 margin 20.70 (23.75), its gate passed (−3.05 ± 1.75), but down since 605 (−4.93 ± 1.74, from before the taper); the dwarfs' dip at 0.2-0.3 again (−0.026 at 0.3, their 0.5 +0.003), their KL still falling (0.472 → 0.458); Claude: the trolls kept at 0.3 to 705 (back to 0.5 if their teacher:5 margin drops again), the dwarfs' step to 0.3 the next candidate if the trolls hold; **at 705**: R8_705 against R8_685 −0.28 (−2.64 to +2.09); the trolls held (teacher:5 22.32; paired against R8_685 +1.63 ± 1.70), kept at 0.3; the dwarfs' signals agree — their KL from the teacher flat (0.458 at 685's end, 0.467 at 705's), and their target at 0.5 now farther from the long search than the visits alone (+0.030, +0.008 to +0.053; 685: +0.003), the closest at 0.1-0.2 (−0.011, −0.013), 0.3 as close as the visits (−0.007, −0.020 to +0.006); **the dwarfs' 0.5 → 0.3 from step 706** (the user, 2026-11-11; `runR8/config.json`, the old one `config_dwarfs05_705.json`), read at 725 against R8_705 (back to 0.5 if it loses): kept (R8_725 +0.72, n.s.); **at 785** (both references since 765: the long search at 2 and at the run's 0.75, the latter less settled — 4,000 simulations agree with 8,000 on 74-77% of the moves, at 2 on 89-90%): the dwarfs' target at 0.3 against the visits −0.026 at 2 but **+0.019 (+0.004 to +0.034) at 0.75** (765: +0.008, n.s.), and 0.2 at least as close as 0.3 at every stop since 725 under each reference (785: −0.033 and +0.005); their prior's KL from the teacher rising since the step (0.46 at 705, 0.67 in 746-765, 0.78 in 786-798; the visits' 0.29 → 0.35, jumping at 746 with the sharper search) — but their prior's mass on the teacher's best moves still rising (0.127 in 686-705, 0.137 in 706-725, 0.153 in 746-765, 0.173 in 786-798): moving toward the teacher on its best moves, the KL's rise plausibly the sharper prior (37-40 effective moves) paying for the teacher's broad mass, not tested; the trolls' target at 0.3 still closer than the visits under both (−0.016, −0.009), 0.1-0.3 alike, their KL 0.21 → 0.26 since 746, their mass on its best rising too (0.431 → 0.475); **signal (1) read anew** (the user, 2026-11-14): no longer moving toward the teacher, rather than at a floor — by the prior's mass on its best moves (not met for either side at 785), and by the network's top move among the teacher's best-scored moves (`az_teacher_vs_search`'s `teacher_best`, built 2026-11-14, at every stop from 825) (*Then taper the teacher*); **the dwarfs' step waits a stop more** (the user, 2026-11-14): decided at 845 on 825's and 845's readings, from 846 at the earliest (none in the segment to 825: R9's tested F805 alone, R8's since 2026-11-15 the step's last); the trolls kept; **at 845, by the rule fixed beforehand: the dwarfs' 0.3 → 0.2 from step 846** (`~/thud-runs/taper_845_2026-11-16.py`, 2026-11-17): no loss against R8_825 (−0.03 at 2, −0.45 at 0.75), absorbed, the judge +0.341 (+0.240 to +0.443), the gate passed; 0 not taken — under the long search at 2 the visits alone farther than the target at 0.3 (0.181 against 0.155 at 4,000 simulations, 0.211 against 0.161 at 8,000), at 0.75 closer at 4,000 (0.212 against 0.238) and level at 8,000 (0.282 against 0.285); 0.2 the closest at 2 (0.143, 0.158) and level with the visits at 0.75 (0.218, 0.274), 0.1 at 0.75 as close (0.211, 0.274); **the dwarfs' later steps judged by the long search at `uct_c` 0.75**, the run's own weight, not at 2 (the user, 2026-11-17; the teacher kept a little longer at 0.2, the next step's timing and rule with the user) — that reference the less settled one (4,000 against 8,000 simulations 0.109 apart for the dwarfs at 845, at 2 0.056), so both its depths are read; **the trolls' 0.3 → 0.2 from step 1286** (by the rule fixed beforehand, [detailed plan](#plan-trolls-taper): at 1265 and 1285 the target at 0.2 at least as close to the long search as at 0.3 at both references — at 1285 by a hair, 0.2804 against 0.2807 and 0.3393 against 0.3400 — the trolls' prior broader than their targets, the dwarfs' margin +0.5 over the tripwire's baseline; the gate passed; read at 1305 against R8_1285, back to 0.3 if it loses: **kept** — R8_1305 +1.73 (+0.07 to +3.38), 0.2 now the closest of 0.1-0.3 at both references (0.2656 against 0.2688 at 0.1 and 0.2734 at 0.3 at 4,000); the next step, 0.2 → 0.1, needs 0.1 at least as close at two stops in a row, so not before 1345; at 1325 and 1345 closer at 4,000 but not at 8,000, at 1365 and 1385 at neither, at 1405 at both, at 1425 at 4,000 only, so not before 1465) |
| **The training opponent's taper** (both sides to 0 in the end; the dwarfs' games against it the costly ones: 25% of the actors' time for 14% of the positions) | **0.3 → 0.1 on from step 1106; 0.1 → 0 indicated at the 1145 stop (2026-12-02)** (the user, 2026-11-22: both sides together, 0.3 → 0.1, then 0, each a gated step once a cut is indicated for both — not the trolls alone: slower); indicated by the margins (1 point better against the opponent than in self-play, two stops in a row) and the capture probes at their baselines (985's): 0.3 → 0.1 at 985, 0.1 → 0 at 1125 and 1145 | 0.1 → 0 queued at the 1185 stop, from 1186 (the user, 2026-12-02; `~/thud-runs/r8_run_2026-12-03c.sh`, with the searches' memory limit 128 → 256 MB in the same step, the user, 2026-12-03), the tripwire then on the self-play margin; [detailed plan](#plan-opponent-taper) |
| **The teacher at depth 6** | not the main route | only if the teacher-vs-search measurement still favours depth |
| **The bigger buffer** (KataGo's formula, ~1M) | **retried 2026-10-29: no gain**, kept at 458,752 (the forward test at the 456 stop: twice the buffer minus today's, policy +0.0017 with the seeds' spread 0.0027, value −0.0003; the decision log) | only on a new reason, such as 400/200's positions costing twice as much: twice the buffer in 400/200 positions alone exists from the 585 stop (steps 544-585) |
| **The learning-rate sweep** (the trainer may underfit, or learn too fast) | **done 2026-11-05 (03:02-16:29): no rate beats 0.0001 by the rule** — on the future, 0.00003 policy −0.0017 and value −0.0004 against it (both seeds alike, below the seeds' largest spread, 0.0081 and 0.0047), 0.0003 +0.0151 and +0.0009, 0.001 +0.0392 and +0.0037, both worse than F565 untrained (`thud/PROGRESS.md`, 2026-11-05); **0.0001 kept** (read with the user, 2026-11-07). It did not run at the 585 stop (2026-11-04: twin actors — two seeded alike, playing identical games — left 2,650 duplicates in the future, which failed its test); R8 stopped at step 586 for it, the sweep from after midnight on 2026-11-05 (the user: once the laptop has had 15 minutes without input; `r8_resume_2026-11-05.sh`), the future the newest 435,825 positions (the 438,475 less the duplicates) (the user, 2026-11-03; `lr_sweep` in `r8_run_2026-11-03.sh`, ~5 hours, as the buffer's forward test of 2026-10-29): F565 trained 640 batches (10 steps' worth, its own optimizer) on the buffer R8 started from (R7's at 565) at the trainer's 0.0001, at 0.0003 and 0.001, and at 0.00003 (added 2026-11-04 on the user's question whether a smaller rate is needed: F565 ends at 0.0001, and offline training at 0.0001 overfit at once on 2026-10-12), each reached by a linear warm-up over 128 batches (as a change of the trainer's rate would be: in the toy test 2 batches straight at 0.001 made the policy loss 0.26 worse and the value loss 9x), seeds 1 and 2; each, and F565 itself, scored on steps 566-585's positions, which none of them learnt | a rate scoring lower on the future than 0.0001's by more than the seeds' spread: then a training arm or the trainer's rate, with the user |
| **Grow the network** (Net2Net, `az_grow`) | built; its cost estimated (2026-11-11, multiply-adds a square, the network ~90% of a step): 64 x 6 ~1.3x a step, 96 x 4 ~1.9x, 96 x 6 ~2.7x, 128 x 6 ~4.5x — 96 x 4 at 800/400 ~3.9x; **measured after the 705 stop** (R8_705 grown exactly to each size, `az_search_cost` at the trainer's setting; `~/thud-runs/measure_2026-11-11.sh`). The indicator (the plateau rule): the dwarfs' KL above their segment's targets 0.206, 0.190, 0.177, 0.171 at 625-685 (still falling), the trolls' ~0.09-0.10 (flat) — part of it the targets' own noise, unmeasured. A cheaper capacity test than a training run (proposed 2026-11-11; agreed 2026-11-13 for the first plateau after the fresh network F805, before any growth; with F805 weaker and R8 going on, 2026-11-15, for R8's next plateau): R8's buffer snapshots (`runR8_snapEND`, every stop) — R8_685 and its Net2Net copies (64 x 6, 96 x 4, small noise) trained alike on the 685 snapshot (~640 batches each), scored on steps 686-705's positions, which none learnt, then matches between them at equal simulations; ~3-4 hours | when learning flattens (KL and matches flat over several segments), or the capacity test says the network is the limit; **kept at 64 x 4 for the fresh network after the 805 stop** (the user, 2026-11-13: worried about the steps' cost; a larger one trained and evaluated beside it would add ~10-15 hours to the pause) — grown from the main line's network (R8's, since F805 came out weaker, 2026-11-15), 64 x 6 first, at a plateau; **not before the tactical planes' uptake has levelled** (the user, 2026-12-07; [the rule](#plan-plateau-rate): not before the 1305 stop, decided at the 1345 stop at the latest), with the gain rate flat and the capacity test pointing at the network; **the capacity test queued for R8's pause after 1445** (64 x 6 and 96 x 4 from R8_1425, test 3 of [the plateau tests](#plan-plateau-tests)); **no gain** (2026-12-15: 64 x 6 level with the plain network, +0.69, −0.64 to +2.02, 96 x 4 below it, −1.84, −3.24 to −0.44; the held-out policy loss no better) — R8 on at 64 x 4; **the capacity probe read capacity** (2026-12-27, [its result](#plan-capacity-probe-cpu): a fresh 96 x 6 beat a fresh 64 x 4 trained alike) — grow, trained long: **on the GPU** (the user, 2026-12-27) |
| **Plasticity fixes** (a fresh network trained on the archive; shrink and perturb) | built (`az_restructure copy=none`; since 2026-12-13 `az_grow shrink=ALPHA`); **a fresh network, F565, trained on the night of 2026-11-03** (the user, 2026-11-03: R7 flat for four segments; on the 400/200 positions alone, steps 526-565, ~874,000 — two buffers, merged by `az_merge_buffers` from the 545 and 565 snapshots — without a test of the window first; `~/thud-runs/fresh_2026-11-03.sh`: the 10-18 reset's recipe at 6,000 + 500 batches, matched against R7_565 over 80 pairs; then the main line goes on from it as run R8, `r8_run_2026-11-03.sh` — back to R7 only after the user and Claude have looked at the results) | if plasticity keeps rising (R5/R6 ~1.0-1.3 at times, R4 ~0.55; since the 376 stop the test stops at 700 batches, where every network reads ~3.3-4.4 — `PROGRESS.md`, 2026-11-03); or a plateau, as R7's now; **for R8 (the user, 2026-11-13): a few more segments, then a fresh network** on F565's recipe (plasticity 0.92 at 585 → 1.92 at 765; **decided 2026-11-13: after the 805 stop, on steps 766-805**, all at `uct_c` 0.75, the size kept — `~/thud-runs/switch_805_2026-11-13.sh` ends R8 there, `fresh_2026-11-13.sh` trains and evaluates F805 (~6.5 hours' training, ~1.2 hours' evaluation, R8 paused), then the main line on from it as run R9 (`r9_run_2026-11-13.sh`)); **F805 weaker than R8_805** (−5.08 over 80 pairs at `uct_c` 0.75), **R9 ended after its first segment, R8 on from 806** (the user, 2026-11-15); **next, at a plateau** (the user, 2026-11-15): shrink and perturb first, a head reset second, distillation into a fresh network third (the decision log, 2026-11-15); **shrink and perturb not before the tactical planes' uptake has levelled** (the user, 2026-12-07, as growth: [the rule](#plan-plateau-rate)); **built 2026-12-13** (`az_grow shrink=ALPHA`) and **tested offline in R8's pause after 1445** — test 2 of [the plateau tests](#plan-plateau-tests), R8_1425 at α 0.8 and 0.5; **both worse** (2026-12-14: −4.19 and −16.66 against the plain network, the held-out policy loss higher; neither restored plasticity — 2.03 and 2.23 against the plain network's 1.85, a fresh one's 0.61) |
| **Training the dwarfs more than the trolls** (more learning on dwarf positions); larger filters in the policy head | ideas (2026-10-02) | not designed |
| **Search settings never tuned**: `uct_c`, root noise, the temperature and its drop, the policy temperature per side | not tuned; **`uct_c` swept again on R8_1105, 2026-11-29 ([detailed plan](#plan-uct-resweep)): 0.5 +2.31 against 0.75 over 80 pairs, a candidate (2026-11-30), on from step 1146 (the user, 2026-12-01 and 12-02; set at the 1145 stop, 16:42 on 12-02)**; **swept again on R8_1465** (the user, 2026-12-15: 0.25, 0.35, 0.65 and 0.75 against 0.5, R8 held after the 1465 stop; [step 6](#plan-uct-resweep)): **0.5 stays** (2026-12-16: 0.35 +1.20, −0.01 to +2.41, 80 pairs; 0.65 and 0.75 clearly worse, 0.25 level; 2026-12-17 the confirmation, [the re-sweep](#plan-uct-resweep) 7: 0.35 +0.86 over 400 pairs at 400/200, +0.25 to +1.47, but −0.15 at 800/400 — the gain not at the trainer's tree size, 0.5 stays); their sources (2026-11-11): `uct_c` 2 OpenSpiel's default, never tested; the untried-move reduction 0.2 Leela Zero's rule, not tuned; root noise α 0.1 a compromise between AlphaZero's rule for the dwarfs (~0.025) and the trolls (~0.3), ε measured by its cost in play only (dwarfs 0, trolls 0.1; α per side exists, `--player_policy_alpha`, and acts on the trolls alone while the dwarfs have no noise; the dwarfs' ε 0.1 from 886 in R8, perhaps more later — the user, 2026-11-18, the decision log's queue); 10 sampled plies OpenSpiel's default (AlphaZero 30 in chess); the simulations measured. `uct_c` the most doubtful: the values are margins over 32, one dwarf ~0.03, while a typical move's exploration bonus is ~0.18 (5% prior, 10 of 400 visits) — Claude's reading of the formula. **The first pass** (the cheap filter of *How we tune the algorithm settings*; the user, 2026-11-11: ~3 hours, not the days of training arms): R8_705 against itself at the trainer's budgets (400/200), A's `uct_c` 0.5, 1, 1.5, 4 and its reduction 0.1, 0.4, 40 pairs each (`az_match uct_c_a=`, `reduction_a=`, built 2026-11-11, `az_match_test.sh` 10), after the 705 stop (`~/thud-runs/measure_2026-11-11.sh`) — which settings make a trained network *play* better, not learn better. **`uct_c` flagged**: 0.5 **+12.93** (+10.47 to +15.38), 39 of 40 pairs; 1 **+8.25** (+6.09 to +10.41) — the lower, the stronger in play, more than any training gain in weeks (1.5 +2.50, +0.42 to +4.58; 4 −6.00, −8.75 to −3.25); the untried-move reduction not flagged at 2 (0.1 −1.20, −2.94 to +0.54; 0.4 +0.42, −1.42 to +2.27) — to test again at the chosen `uct_c`, where untried moves weigh more (**after the 845 stop**, 2026-11-16: 0.05, 0.1 and 0.4 against 0.2 at 0.75 and 400/200, 80 pairs each, ~3 hours, `~/thud-runs/measure_845_2026-11-16.sh`; **at 0.75 not flagged** (R8_845, 2026-11-17): 0.05 +0.95 (−0.37 to +2.27), 0.1 −0.06 (−1.25 to +1.13), 0.4 −1.24 (−2.58 to +0.11) — the lower leaning stronger, as a lower `uct_c` suggests; **0.05 tested again on fresh openings** (the user: promising; seeds 11-13, 240 pairs, after test A's redo, R8 held ~2.6 hours more, `~/thud-runs/confirm_red005_2026-11-17.sh`; the rule fixed before them, the user agreed, 0.025 not added): shown if the pooled 320 pairs' interval lies above 0 and the fresh 240's mean above 0 — then a gated recipe step, its slot the user's; **not shown** (2026-11-18: the fresh 240 −0.14, −0.87 to +0.59, seeds 11-13 −0.10, +0.07, −0.40; pooled +0.13, −0.51 to +0.77): the first 80 pairs' lead was chance, 0.2 stays (the GPU tuning sweeps it again); 0.025 and 0.1 not resolvable from 0.05 here (their differences likely well under a point), left to the GPU tuning); **the sweep between 0 and 1** (the user, 2026-11-11): 0.1, 0.25, 0.75 alike (R8_705, so that the five points form one curve), **at the 725 stop** (`uct_sweep` in `r8_run_2026-11-10.sh`, ~1.6 hours; 0 itself left out: with no exploration term the search follows the first move it tries at every node, the prior unused; run instead on 11-12 01:59-03:25, R8 paused): **0.1 −1.50** (−4.01 to +1.01), **0.25 +10.80** (+8.79 to +12.81), **0.75 +9.12** (+6.71 to +11.54) — in play a broad optimum from 0.25 to 1, its peak near 0.5. What it means for training — sharper visit targets, less exploration, the taper's reference searches at 2 — is the user's call; **the plan** (agreed 2026-11-11): the sweep, then an offline check of the targets at the best value against 2 (**built 2026-11-12**: `az_teacher_vs_search uct_cs=C,...` — the candidates `visits_cC` and `target_cC`, the trainer's own search at weight C seeded as at 2, so the pairs differ by the weight alone — and `ref_uct_c=`, the long search's weight; at the 725 stop through `~/thud-runs/stop725_extra.sh`: R8_725's own positions, the weights 0.1-1 against the long search at 2 and at the sweep's best, ~20 minutes; **its result**: the trolls' targets at 0.5-1 closer to the long search under both references, at 0.75 agreeing with its best move +0.12 and +0.09; the dwarfs' under the two references opposite at 0.5, −0.14 and +0.14, as good or better under both at 0.75, +0.01 and +0.12, and 1; 0.25 and 0.1 worse; the dwarfs' targets 41 effective moves at 2, 33 at 0.75, 36 at 1, 28 at 0.5), then an arm from R8_725 or a direct switch with the gates (the user's call at 725) — **decided 2026-11-12: a direct switch, `uct_c` 0.75 in R8 from step 746** (`~/thud-runs/switch_745_2026-11-12.sh`; each stop's matches from 745 at 2 and at 0.75, the tripwire on steps 726-745's baseline, the targets' breadth and the openings' variety in the stop's summary; to retest at 0.75: the untried-move reduction); **the first segment at 0.75** (steps 746-765): R8_765 against R8_745 +3.27 (+1.00 to +5.55) at 2, +1.18 (−1.44 to +3.79) at 0.75 — the segment before, at 2, −0.33; R8_765 the best of R8 against R7_565 (+6.30 at 2, +9.55 at 0.75) and R6_366 (+4.40, +6.22); the dwarfs' targets 43-44 → 32-36 effective moves, the 4-move openings' variety 82% → 64%, the tripwire quiet | training arms only for a setting the first pass flags (~2 days a setting here, ~6 for all three), or on the GPU, several runs a setting (*the settings to revisit*, group 3); **`uct_c` re-swept as the network changes** (the user, 2026-11-11: a more accurate network allows a deeper search) — after a clear gain in strength (Claude: every ~100 steps), growth, or a budget change, the first pass's matches on the newest network (*How we tune the algorithm settings*, 5) |
| **The trolls' teacher at depth 5 again** (or deeper) | **out of the queue 2026-12-02, parked** (`uct_c` 0.5 took its slot at 1146; the user, 12-02: kept for later rather than dropped — in theory the better teacher, though three probes showed no gain, and not worth a 40-step slot now; its cost ~1-3% of a step since the alpha-beta speed-ups, [the re-sweep](#plan-uct-resweep), 5); back at 4 since run R7 (the user, 2026-10-27, to save compute: its depth 5 never showed a gain, arm DS, and cost ~180-230 ms a troll position against ~12); **probed at the 645 stop** (the user, 2026-11-07: `az_teacher_vs_search depths=5,5`) — at 625 the trolls' depth-4 target was no closer to the long search than the visits (+0.018), and at depth 5 with the capture lines exact the teacher came near a depth-6 search (KL 0.263 → 0.056); its cost now, estimated, ~16 → ~300-450 ms a troll position, ~3,000-5,000 core-seconds a step (~15-20% of a step's compute; the user, 2026-11-08: acceptable); **at 645 no closer than depth 4** (`teacher_vs_search_R8_645_finer_depths55`: their target against the visits +0.002, −0.015 to +0.018; the teacher +0.066, at depth 4 +0.074) — by the rule not deepened, the trolls' teacher tapered instead (at 665 the sweep's closest weight ~0.3; the step's size the user's); **at depth 6 on R8_825's positions** (2026-11-16, the judge's probe at depths 6,6): their target against the visits −0.033, at depth 4 −0.028 (each its own probe: within the noise) — the third reading without a gain; the user (2026-11-16): deeper anyway, 6 if affordable, else 5; Claude: 6 ~50-70% of a step (the player's 326 → 1,145 ms a troll move from depth 5 to 6), not on this evidence; **at 5 a gated step of the queue** (the decision log, 2026-11-16): **after the dwarfs' two-step taper** (the decision log, 2026-11-18: 906 the dwarfs' 0.2 → 0.1, then their 0 at the next free stop) — at 926 if the taper's rule does not hold there, else at the stop after the dwarfs' 0 (946 without tree reuse, 966 with it); once planned for 906 (the reduction 0.05 not shown), and with 0.05 at 906 after tree reuse (the decision log, 2026-11-17) | if its target is closer to the long search than the visits; else the trolls' teacher is tapered |
| **An exploiter** (a network trained only to beat a frozen R8: what self-play and our own ladder cannot show — AlphaStar's league exploiters, Vinyals et al., Nature 2019; an adversary found a blind spot in KataGo's play with cyclic groups that self-play had not fixed, Wang et al., ICML 2023) | not built (the user, 2026-11-27: the ladder's rungs share our blind spots); needs a network as the trainer's opponent (today alpha-beta only) and a training run | **at the end of R8's training, as a final robustness pass** (the user, 2026-12-15: a hole closed mid-run can reopen as R8 goes on — AlphaStar keeps its exploiters in the league for that reason, and new adversaries beat KataGo again after its adversarial training, Tseng et al., 2024), or on a GPU beside the main line; built then, against the trainer as it is then |
| **An inexact alpha-beta as a stronger teacher or reference** (late-move reductions, null-move pruning, a quiescence search; [the alpha-beta plan](#plan-alphabeta-speed), *Not in this plan*) | **shelved** (the user, 2026-11-27: not now; the exact speed-ups first); a new reference need only be frozen and reproducible — the existing ones stay exact, their readings compared from stop to stop | shown significantly stronger than the exact teacher in a match at equal time a move; the only way to the dwarfs at depth 7 or beyond (exactly ~20 s a move) |
| **Speed** (what makes deeper teachers and more simulations affordable) | the table below | — |
| **Tree reuse** (3c) | before the GPU: tests, the reuse, a real run here (the user, 2026-10-27; the GPU checklist, item 8) — not for today's speed (~7% more visits a search, its network calls mostly spared by the cache already; the speed levers) | before renting |
| **Match-aware play; the end-of-battle limits re-measured** | later | a strong single-battle agent (*Deferred decisions*) |
| *Tried and settled*: policy target pruning (no), the ties shared by the search (T: no; a gentler half-shared form untested), the teacher at 5/4 or 4/5 alone (no), lowering the teacher's weight early (RLT: no) | — | the design's §10 |

**Speed levers** (the user, 2026-10-27: keep a table of the speed improvements still open; the
measured ones say so):

| Speed lever | Status | Gain |
|---|---|---|
| The teacher's transposition table | on since 2026-10-24 | depth 4 none, depth 5 6-14% of the teacher's time |
| The teacher's move order without a full sort | on since 2026-10-24 | depth 4 ~40%, depth 5 ~30% of the teacher's time |
| The trolls' teacher at depth 4 (5/4) | in run R7 (2026-10-27) | the teacher's most expensive part: ~15% of all compute, estimated |
| The game's piece sets (no scan of all 165 squares in move generation, BestCapture and the end check), the move table (DecodeAction read from a table, inline inside the library), the dwarfs' capture check from the trolls' side (≤8 trolls, not ~30 dwarfs) | on since run R7 (2026-10-27) | **measured together** on the idle machine (`~/thud-runs/speedup_2026-10-27/`, run R6's positions, two rounds): the teacher at depth 5 1.58x for the dwarfs (158 to 100 ms a position), 1.62x for the trolls (226 to 139); at depth 4 1.36x for the dwarfs (51 to 37), 1.62x for the trolls (10.9 to 6.7); the tree search with a free network unchanged (0.98-1.02x: its own work, not the rules', sets its pace). With R7's teacher (5/4) ~53 ms a position on average, against R6's (5/5, old code) ~192 |
| Actors waiting for room rather than dropping games | built 2026-10-27 | none: the queue (buffer size / reuse, 21,845 games) never fills; run R6's dropped games (60 of 1,513, ~4%) were the games still in play at its two segment stops, all within minutes of them, which a stop discards anyway (corrected 2026-10-27; first read as a full queue) |
| Keeping the waiting games across a segment's stop (the lighter carry-over) and the stop between moves | built 2026-10-27, in run R7 from step 377 (its first carry at the end of 396) | estimated ~25 minutes a segment, ~3% of the time at 20-step segments; to be measured at 397 (that step's time against its neighbours'). At a run's last step the learner puts the games waiting in the queue into the buffer and writes `carried_games.txt` ("AFTER_STEP STATES GAMES"), so the next start's first step collects that many fewer new positions (what an unstopped run learns: those games are the previous network's, as every step's first games are); the actors and the evaluator end their games in play at a stop (the trainer's exit had waited ~5 minutes for games it threw away). Before: upstream's shutdown cleared the ~50 waiting games and the next segment's first step made all ~125 of its games anew (run R6's step 362: 2,601 s against ~1,700; run R7's 367: 2,464 against 1,563) |
| Compile flags (`-fno-semantic-interposition`, `-mcpu=native`, ThinLTO) | measured 2026-10-23 | none |
| PGO, BOLT, an allocator, the game compiled into our programs, LibTorch's build | not tried; **LibTorch's build looked at 2026-11-18** (the user asked): the wheel bundles Arm's Compute Library, and oneDNN runs every convolution of ours through it (`ONEDNN_VERBOSE`: `indirect_gemm:acl` in bfloat16 and float32, its kernels chosen at run time for the CPU's features), the convolutions ~80% of the forward (`torch.profiler` on `layout_bench.py`'s network, 64 x 4, batches of 16, the batch norms 7%, copies 5-8%, the rest elementwise) — so a build from source with `-mcpu=native` recompiles mostly the other ~20% (less with the folded layout): a few percent expected, at ~2-4 hours of the whole machine plus its setup; **a newer wheel the cheaper test** (torch 2.15.0, 2026-10-28, cp314 aarch64; newer oneDNN and ACL): **tried 2026-11-18 (the user): no clear gain, 2.10 stays** — PyPI's aarch64 wheel is now the CUDA build (it requires the CUDA toolkit, cuDNN, NCCL), so PyTorch's CPU wheel `2.15.0+cpu` (download.pytorch.org/whl/cpu; Arm's Compute Library and OpenBLAS bundled as in 2.10's, oneDNN 3.13.3 against 3.7.1) in its own venv `~/venvs/torch215`; our programs and tests built against it in `build-t215/` and `build-tests-t215/` (`thud/programs.mk` and `thud/tests.mk` with `LIB=`, `OUT=`, `TORCH=`; the game's library links no LibTorch, so it and abseil are shared with `build-shared/` by symlinks) — compiled without an error; `~/thud-runs/torch215_held_2026-11-18.sh` (R8 held 20:30-20:55 on 11-18): every test that runs a program linking LibTorch passes (26 of 27; `trainer_test`'s check 18 needs the sanitized `az_opponent_probe`, which links no LibTorch and was not built there — its other checks pass); **R8_865's outputs bit for bit 2.10's** on 600 positions (`outputs_dump.cc`, printed to 9 digits: float32 and bfloat16, plain and folded channels-last, batches of 1 and 16; 2.10 against itself the floor, 0; the comparison sees bfloat16 against float32, 0.0014 mean value difference, and float32 batches of 16 against 1, ~1e-7), though ACL differs (v53.2.0 against v52.6.0) — the precision probe likewise identical (bfloat16 97.5%, 11 near ties of 15); **the speed** (`az_search_cost` at the trainer's setting, R8_865, three pairs of processes alternating, each a warm-up and two rounds; the CPU's limit 70-95%): 2.15 over 2.10, the median of six paired ratios — bfloat16 folded channels-last (the trainer's) **1.017** (0.924-1.240, 5 of 6 above 1; 3,260 → 3,414 simulations/s), bfloat16 plain 0.985, float32 folded channels-last 1.009, float32 plain 1.010 — within the noise, at most a few percent; not adopted (Claude: the switch's work and risk for ≤ ~2%); the venv and build folders kept for a later look; **the LibTorch version revisited at the GPU switch** (the user, 2026-11-18: a CUDA machine needs its own wheel anyway — the same tests, the outputs against this machine's, the benchmark) | *the settings to revisit*, group 6 |
| Tree reuse (3c) ([detailed plan](#plan-tree-reuse)) | to build and test here before the GPU (the user, 2026-10-27; the GPU checklist, item 8); as a speed-up not worth it now (measured 2026-10-27) | ~7% more visits a search: after move 10 the most visited move is played (temperature_drop), and it holds only 3.5% of the dwarfs' visits (median, run R6) and 14.5% of the trolls', so at 200/100 the subtree carried over is ~7 visits of the trolls' 100 and ~15 of the dwarfs' 200. The network calls for it are mostly spared already: re-visited positions hit the evaluation cache (15% of the value requests, run R6's step 366; the cache holds ~the last 30 searches an actor), so reuse adds visits, not cheaper ones. **Likely useful later** (the user, 2026-10-27: when?): in actual play — matches, gating, against people: the most visited move played, no root noise to weaken, longer searches, so a large share carried over; KataGo reuses only there (*Changes to the search and trainer*, tree reuse); with many more simulations a move or a sharper network (the visits concentrate; the plan's trigger: the share past 30%); on a GPU, where a re-visit answered by the cache still costs the CPU its observation and its hash. Not with a deeper teacher: a separate search, outside the tree. **Measured again 2026-11-16** (the user: the search narrower since `uct_c` 0.75; `az_tree_reuse`, R8_825, 64 self-play games at R8's settings, 10,155 searches): **one tree shared by both sides gives each trolls' search 58% of its 200 visits to start with** (median 41%), each dwarfs' search 12% of its 400 (median 7%); a tree a side 9-10%. The cache does not give this: it spares the network a position seen before, but each re-visit takes one of the search's simulations. **Built 2026-11-16** (the user: tests first): `--tree_reuse` — one tree for both sides, each search from the subtree the previous one grew under the move played (descended by the training opponent's moves too), max_simulations more on top, the reused root's reward negated for the player to move, root noise re-applied, its nodes counted against the memory limit; `learner.jsonl`'s `mean_reused_share` per side; `tree_reuse_test` (each of its checks shown to fail on a matching break of the code) and `trainer_test.sh` part 20; off by default; its place in the queue the user's |
| The search without state copies (`UndoAction` along the path) | dropped (the user, 2026-10-27) | ~0.01% of self-play: the tree search and the game cost 3-4 µs a simulation on one core (R6's positions, a free network), the network ~2,300 core-µs; the copies ~4% of the former (a short profile). Revisit only if a GPU's profile says so |
| The alpha-beta search, faster and exact ([detailed plan](#plan-alphabeta-speed)): the bound one ply above the frontier, the move order (history, iterative deepening, exchange-aware captures, countermoves), enhanced transposition cutoffs, a move buffer, PVS again | planned 2026-11-27 (the user: go ahead); **built in `~/thud-dev` the same day**: the dwarfs' captures from the trolls' side, the penalty's scan skipped at weight 0 and from a table, the bound with its guard (the move order already good: the history heuristic, iterative deepening and PVS last); merged after the 1065 stop's build; **re-profiled the same day** (the capture scans 42-68% of the time): **the lazy frontier built** (the threat scan and the frontier's captures only where the window decides: 1.32-1.85x by setting), the dwarfs next to each cell as a count tried and dropped (0.85-1.20x); left: making and unmaking inline, profile-guided optimisation; an inexact alpha-beta shelved (*Levers still open*) | exact, the scores the same; on frozen positions (rough times beside the trainer): the trolls at depth 5 ~9x (0.31 of the nodes), the opponent's dwarfs ~2.9x, its trolls at depth 6 ~2x, the dwarfs at depth 6 ~200 ms a move; to time at a stop |
| The teacher's search: principal-variation search (exact) | tried 2026-10-27, dropped; **tried again 2026-11-27 after the bound: on** in the automatic rules (exact scores from depth 5, with a margin from depth 6; [the alpha-beta plan](#plan-alphabeta-speed)), with iterative deepening the trolls at depth 5 ~1.97x; the history heuristic built, off | on 2026-10-27 none: the nodes +2.6% for the dwarfs and −6.6% for the trolls at depth 5, +14% for the dwarfs at depth 4 (60 positions a side of run R6). A history table for the quiet moves not tried: the move order already has the table's move, captures first and killers, and a full sort of the moves was a quarter of depth 5's time |
| The teacher's root window (each root move after the first searched only far enough to show it is m points or more below the best: an upper bound for those, `MaterialSearch::Scores`' margin) | built 2026-10-27; m = 1 for the teacher's choice as a player — the training opponent, `az_match b=teacher:N` — in run R7 from step 377 | **exact there** (only the best moves exact, nothing else ranks with them: the same move): 0.61 of the nodes for the trolls at depth 5 (1.5x), 0.57 for the dwarfs (1.3x; 60 positions a side of run R6) — the opponent's moves ~6% of self-play, the teacher:5 match ~16 minutes a stop. For kickstarting's policy m = 3 (the smallest whose bound stays small: at 2 it reached 10% of the policy in one of 60 dwarf positions, at 3 0.16%; `az_teacher_stats`' gap line) saves only 1.4-8% of the dwarfs' nodes at depth 5 (60 and 24 positions) and 12% of the trolls' at depth 4: `--kickstart_root_margin` stays 0 (exact). **At depth 6** (the user asked, 2026-10-27; 24 positions a side of run R6, `az_teacher_stats quick=1`): no larger gain — the dwarfs' nodes at margin 1 0.855, at 3 0.984; the trolls' 0.45 and 0.77, as at depth 5 — and depth 6 itself costs ~23x depth 5 for the dwarfs (2.8 s a position against 0.12) and ~14x for the trolls; the promise held there too (0 violations, 5 positions a side, margins 1 and 3) |
| Fewer evaluations between segments | done 2026-10-27 for run R7's stop at 376 on (the user) | each stop cost ~1 h 40 min (R6's segment to 351: the trainer's exit 6 min, the probes 40 — the plasticity test alone 28 — the matches 51): now no match against R201 (the precision probe on the R6_366 match's games), the plasticity test at every other stop (376, 416, 456), the fixed probe only on the networks no earlier result has (`~/thud-runs/fixed_probe_cache.py`: a network measured again alone gives its rows bit for bit; fixed_361 rebuilt from fixed_351 plus R6_361's own rows byte for byte), the teacher:5 match beside the R6_366 match (the CPU was ~50-75% busy during the matches); with the segments of 20 steps. Estimated ~45 minutes a stop, ~60 with the plasticity test: to be measured at 376; from 416 (the user, 2026-10-28) the plasticity test at 700 batches (the loss there tracks the 1,000-batch one: correlation 0.93 over 21 networks, every earlier result reporting its 700) and its control, a fresh network (0.17-0.27 in 21 runs), every 4th time — `~/thud-runs/plasticity_control.py` decides from the results, the regression gates take the control only at the candidate's batches and name its file (`regression_gates_test` 5b): ~28 → ~10 minutes |
| Gumbel (as good targets with fewer simulations) | built 2026-10-29, off: at 200-800 simulations it at best ties today's search (the Gumbel row) | none |
| Playout cap randomisation | built, off; test (B) 2026-11-01: at equal compute at least as good as R7's recipe (+2.88, −0.06 to +5.81), set aside (the user) | deep targets on a share of the moves |
| Inference with the batch norms folded into the convolutions before them, and the channels-last memory layout (NHWC) | **built and measured: both together 1.13x at the trainer's setting** (`~/thud-runs/layout_c_2026-11-11.sh`, 17:40-17:46 on 11-11: R8_705's self-play search, 64 searches, batches of 16, 3 inference threads, bfloat16, OMP 2; `az_search_cost rounds=6`, the CPU's limit 79-95%; the median of each round's ratio to plain: folded 1.009 (0.90-1.08), channels-last 1.085 (0.79-1.17), **both 1.128 (1.00-1.19, five of six rounds above 1.10)**; plain 2,993 simulations/s, both 3,359); a trainer and `az_match` option since (`--inference_layout`, `layout_a=`, `layout_b=`; off by default; `az_teacher_vs_search` follows the run's); **on in R8 from step 726** (the user, 2026-11-11: the rounding does not matter; `runR8/config.json`, the old one `config_plain_layout_725.json`; channels-last alone computes bit for bit the same, folding changes bfloat16's rounding, by up to 0.0028 in `layout_test`'s priors; the stop's matches stay plain, `r8_run_2026-11-10.sh` running). **Its rounding on R8_705** (`az_precision_probe layouts=plain,folded_channels_last`, the 705 stop's 600 positions, against float32): bfloat16 folded channels-last *closer* to float32 than plain bfloat16 — the values' difference 0.00122 mean, 0.00499 largest (plain 0.00157, 0.00734; one dwarf ~0.031), the priors' total variation 0.00288 mean (0.00382), the top move the same 98.5% (97.8%); the searches' move float32's 94.8% (95.3%), 26 of the 31 differences near ties (23 of 28), float32 against itself 99.5% — the fold computed in double and rounded once. The probe measures the run's layout at the stops since (its `layouts=`, by default the run's). History: (the user, 2026-11-11: "let's try" the layout, then "test it in C++", the layouts interleaved — old, new, old, new — against the CPU's slow drift). The Python stand-in first (`thud/experiments/layout_bench.py`: the network's structure on the same LibTorch, the four variants tested for the same function in float32 — the control, a fold without ε, 0.0014 away — then timed in a fixed order): inconclusive — at the trainer's setting (3 x OMP 2) folded 0.98, channels-last 0.91, both 0.91, but ±25% between rounds as the CPU's limit fell from 100% to 83% and the later variants ran later; at the matches' (6 x 1) both together 1.09 (1.07-1.13 in each round), either alone none; at width 96 both 1.05. In C++: `VPNetModel::SetInferenceLayout` (plain, folded, channels_last, folded_channels_last; in the inference copy only, so the saved networks keep their batch norms and format; the fold computed in double from the network at every refresh; channels-last's policy planes read through their own map, without a copy back to NCHW); `layout_test` (each layout the plain copy's function — float32 within 1e-5, channels-last bit for bit, bfloat16 folded within 0.0028 — with controls, the copy following the weights, learning unchanged); `az_search_cost layout=LIST rounds=N` (the rounds forwards and backwards through the grid, medians and paired ratios). **Again on the GPU** (*the settings to revisit*, 1) | the stand-in: 0 to ~10%; the C++: search 1.13x with both, 1.085x channels-last alone — a step ~10% shorter (the network ~90% of it) |
| Fewer games against the training opponent ([detailed plan](#plan-opponent-taper)) | both sides together: 0.3 → 0.1 on from step 1106, 0.1 → 0 indicated 2026-12-02 | measured 2026-11-22 per recorded position: the dwarfs' games 2x self-play's actor time, the trolls' 0.86x; estimated: both sides 0.3 → 0.1 ~7% a step, both to 0 ~10% (the trolls' alone ~2-3% slower, not taken) |
| The GPU machine | — | the network is ~90% of a step here |

**Later, when a trigger fires** (details in *Notes for later*):

- **The training opponent as the dwarfs at the teacher's strength** — **on from step 586**
  (the user, 2026-11-03: "let's increase that to 5 soon", on seeing that our trolls beat the
  depth-2 dwarfs by +31.1 of 32; *Levers still open*). Since run R6 the opponent played the
  trolls as the teacher at depth 5 but the dwarfs as OpenSpiel's alpha-beta at depth 2 with
  random values at its leaves (`--alphabeta_player=search,teacher --alphabeta_depth=2,5`; the
  user, 2026-10-26/27: our dwarfs levelled up first, until the two sides were almost equally
  strong — not reached: our dwarfs against teacher:5 still ~−7); from step 586
  `--alphabeta_player=teacher --alphabeta_depth=5,5`.

- **Before publishing a network**: check that OpenSpiel's default LibTorch (2.3.0,
  `global_variables.sh:89`) loads checkpoints saved with our 2.10, and remember that any
  user needs our Thud implementation (this fork) — Thud is not upstream.

- **Grow the network** (user: "will almost certainly be needed") — when improvement
  flattens. KataGo's recipe, possible without changing upstream code.
- **The replay buffer** — tested 2x as run A2 (2026-09-27/28: slower learning, no collapse
  by 351,000 positions, weak evidence); left at the default for now (user, 2026-09-28).
  Retest on the triggers in *Notes for later*: events (before growing the network, faster
  self-play, playout caps, a change of reuse or learning rate) and — only when pronounced
  and persistent against a fixed reference — signals (stalled learning, a newer network
  losing, swinging results, a growing gap between fresh and training loss, game length).
  Every self-play position of runs A2 to D is archived (~99.4%: the archiver copies a
  few hundred positions late after each third step). Since the 7x buffer (run E on) no
  archiver has run (run E's archive folder is empty): a run's final buffer holds its
  last ~21 steps, which for our branch runs of 19 steps is every position they made
  (run K: ~415,000 new positions, the buffer 458,752), and the actors' logs keep every
  self-play game's moves (not its policy targets); long runs will need the archiver
  again (`~/thud-runs/archive_buffer.sh`, a copy every `reuse` steps; corrected
  2026-10-09).
- **Match-aware play** — after a strong single-battle agent (*Deferred decisions*).
- **End-of-battle limits** — re-measure once the engine plays strongly (*Deferred
  decisions*).
- **Gumbel AlphaZero** — **built and measured 2026-10-29/30, off**: at 200, 400 and 800
  simulations it at best ties today's search (the Gumbel row in *Levers still open*);
  revisit only with a much sharper dwarf prior (its 16 sampled candidates then less likely
  to miss the best move).
- **Convolutional policy heads, again** (the user, 2026-10-03) — **done: since runs L and M
  (2026-10-11/12) the convolutional head serves both sides; the hybrid (the trolls only)
  is superseded** (the user, 2026-10-15). The original note: for both sides, or for
  the trolls only (the hybrid), once our networks are much stronger: run C' compared
  them at step 16 of a 64 x 4 network, where the dwarfs' policy had barely begun to
  learn; with a stronger, larger network, a warm start or a higher learning rate for
  the head, the verdict may differ (*Changes to the search and trainer*, run C').

**What we have tried, and what to keep** (overview, 2026-10-02, at the user's request;
rows added through 2026-10-08; the evidence is in the sections named in the decision log
below):

| Feature | What we found | Verdict |
|---|---|---|
| C++ AlphaZero instead of Python | Python's model has a layout bug and is slow | **Keep** C++ |
| Batched inference (32 actors, 2 inference threads) | 2.7-7x faster self-play | **Keep** |
| Our own copy of the AlphaZero code | Proven identical to upstream; needed for every change | **Keep** |
| 100 simulations a move (against 400) | 100 won at equal machine time early in training | ~~Keep for now~~ — **superseded**: 200/100 from run R7 (2026-10-27), 400/200 from step 526 (2026-11-01), 800/400 later |
| Root noise α 0.1 | A compromise between the sides' move counts; never compared; the dwarfs' ε 0 since 2026-10-13 (C3: under ε 0.25 no self-play game kept a dwarf; with D1 +5.5, the noise's own share ~1.8 points, never tested alone) | **Keep** for the trolls; **the dwarfs' ε 0.1 a gated step of the queue** (2026-11-16: the search narrower at `uct_c` 0.75, the taper removing the teacher's breadth, the dwarfs' blunders 3.8% against ~21% then) |
| Untried moves at the siblings' mean − 0.2 (3a) | Stopped run A's collapse; much stronger dwarfs (C16 beat A16 by +20.9) | **Keep** (default) |
| Larger replay buffer, 2x / 4x / 7x | 2x weak evidence; 4x (D) stopped forgetting, beat C29 +7.3; 7x (E) beat D29 +9.7, no forgetting; 7x from step 1 with augmentation (G') loses to C at step 16 but beats C29 by +13.3 and E44 by +8.0 at equal steps — though it stalls the dwarfs' policy | **Keep 7x from step 1** |
| Growing buffer (from 65,536, KataGo's rule; run W) | Started the dwarfs' policy ~15-20 steps earlier than G', but W29 loses to G'29 by −20.2 — its trolls drifted (against the anchor +3.8 at step 29, G' +22.8) | **Drop** (`--replay_buffer_start_size` stays, off) |
| `learner_batches` (fixed training per step) | Lets a larger buffer keep run C's training per step | **Keep** |
| Margins as the value target | The value learns the expected margin, our objective | **Keep** |
| Matches with each network on its own rule, read per side | Showed the dwarfs' drift that mixed results hid | **Keep** |
| Overfitting measure in the trainer | Works (control 7.12 against 3.76); none in run C' | **Keep** (a log only) |
| Symmetry augmentation (5b) | Harness: linear head 75% → 87%, overfitting gone; self-play: G'16 beats G16 by +10.2, its dwarfs better at every step | **Keep**, in every run |
| Convolutional policy head (5) | Harness: 99% against 75-78%; self-play: run C' −8.5 against C — its dwarf policy barely learnt, but its trolls are much better (+18.4 against E44's dwarfs) | ~~Revisit as a troll-only head~~ — **superseded** (2026-10-15): the convolutional head for both sides since runs L and M (L102 beat K102 by +10.72 a pair, its dwarfs included) |
| Convolutional policy head on a trained trunk (2026-10-10) | The long-capture probe: K83's linear head ignores multi-square hurls; the same frozen trunk with a convolutional head trained on run K's buffer (convK83) makes 2-square hurls its top move 81% of the time and shoves visible at every distance; convK83 beat K83 by +16.8 a pair (39 of 40) | **Testing** in training (run L against run K continued) |
| Playout caps (3b) | Built 2026-10-15; deeper targets train a stronger network (test A, 2026-10-31: +2.80); at equal compute caps at least as good as R7's recipe with 7.5x fewer learning steps (test B, 2026-11-01: +2.88, not beyond the noise) | **Set aside** (the user, 2026-11-01: too small a gain; 400/200 on every move instead, from step 526); on the shelf until 400/200 plateaus, then against 800/400 on every move (the user, 2026-11-09: the narrower priors do not bear on caps as on Gumbel) |
| Tree reuse (3c) ([detailed plan](#plan-tree-reuse)) | Built 2026-11-16 (`--tree_reuse`, off by default; on R8 once measured and approved by the user, after the noise and the reduction, before the trolls' teacher — at 926 at the earliest; the decision log, and the detailed plan's status); ~15-30% more simulations a search in run C (2026-09-28), ~7% in run R6 (2026-10-27: the dwarfs' searches far broader; the speed levers); 2026-11-16 at `uct_c` 0.75, one shared tree: the trolls 58% of their 200, the dwarfs 12% of their 400 (R8_825); root noise re-applied to a reused root | **Build and test it here before renting** (the user, 2026-10-27; the GPU checklist, item 8): it pays in actual play (matches, gating, against people: no noise, long searches — where KataGo reuses), with many more simulations, a sharper network or a CPU-bound GPU machine |
| Resignation | Fits margins badly | **Drop** |
| Policy target pruning with forced playouts (KataGo; 2026-10-04) | Built behind a switch; the diagnostic: at 100 simulations there are almost no forced playouts to prune — G'44's dwarf targets hold 65% of their mass on noise-boosted moves raw and 65% pruned | **Drop** here (`--policy_target_pruning` stays, off); revisit with more simulations |
| A replay buffer that moves positions into their slots and compacts itself after loading (2026-10-05) | Upstream's kept every slot at the largest position it had held and loaded with 45% to spare | **Keep**; the fix sent upstream (PR #1637) |
| The dwarfs' policy temperature 1.5 (run H, 2026-10-07: the network's prior flattened inside the dwarfs' searches, at every dwarf node) | No collapse in 19 steps, where G' collapsed within 8 from the same start; H83 beat G'64 by +11.75 (37 of 40 pairs), its dwarfs ~+10 stronger on the ladder; one run each, no other value tried | Kept through run R7's step 416 (run H's settings carried into runs I-M and on); **back to 1 from step 417** (the user, 2026-10-28): the problem reversed — the dwarfs' prior now too broad (144-162 effective moves; R7_396's dwarfs ~4 points better at 200 simulations than at the matches' 100) and kickstarting (since run K) anchoring their targets; the risk, a collapse like G''s, watched by the prior's breadth and the dwarfs' self-play margin |
| Players without a network as yardsticks (hexparrot, alpha-beta depths 1-3, MCTS; 2026-10-07) | Every network loses — to hexparrot by 47-57 a pair, to depth 2 by ~50; they exposed the dwarfs' blunders, which self-play hid | **Keep**, for evaluation; to join the ladder and the trainer's evaluator |
| More search against the blunders (G'64 at 800 simulations) | Lost as badly: −53.9 against hexparrot (−55.4 at 100), −49.5 against depth 2 (−49.5) | **Not the fix** |
| Training against alpha-beta, 30% of the positions at depth 2 (run I) | Its trolls learnt to punish (an adjacent dwarf taken 46% of the time in self-play, run H 23.5%), its dwarfs did not (every game against depth 2 ended at −32: no signal); I83 against H83 +2.73 (−0.55 to +6.00), not promoted | **Keep as run K's base**; not enough alone |
| Alpha-beta's depth per side, depth-1 trolls (run J) | No gain for the dwarfs (they still lose every dwarf against depth 1); J83 against I83 −10.20 (−14.48 to −5.92) | **Drop** |
| Kickstarting from alpha-beta's move scores, depth 2 (2026-10-08) | Run K (weight 0.3, temperature 0.25): K83 beat I83 by +30.0 a pair (40 of 40) and H83 by +30.6 (40 of 40); the first win against an outside opponent (alpha-beta depth 1, +8.7); mostly the trolls | **Keep** (K83 the top anchor) |
| Input planes from the rules (20 planes 2026-10-08, replaced by 50 on 2026-10-11) | 48 move planes (direction x distance, at the moving piece) and 2 maps; every test passes (hand-built positions, the move generator, all 8 symmetries, each plane on its own channel, the surgery exact) | **Testing** (run M against run L) |
| A 32 x 2 network | Its convolutions see only 11 x 11 squares | **Drop**; keep 64 x 4, grow when learning flattens |
| `uct_c`, temperature drop | Not tried | **Later**, on the GPU |
| Gumbel AlphaZero | Built 2026-10-29; at 200, 400 and 800 simulations it at best ties today's search, its dwarfs worse (sampled candidates miss their best move); its trolls' apparent gain was today's root noise | **Off** (2026-10-30) |

**Ideas raised, not yet tried** (2026-10-02, the user): larger filters in the
convolutional head (5x5, 7x7); training the dwarfs more than the trolls (more learning
on dwarf positions); a convolutional head for the trolls only. Discussed in *Changes to
the search and trainer*, run C'.

**Decided** (details and reasons in the sections named):

| Date | Decision | By | Where |
|---|---|---|---|
| 2026-09-25 | AlphaZero-style learning with OpenSpiel's C++ AlphaZero; CPU first, then a cloud GPU | user | this phase |
| 2026-09-25 | Single battle, margins as returns; match-aware play later | user | *Deferred decisions* |
| 2026-09-25 | Resignation off | user | *Settings*, 5 |
| 2026-09-26 | Root noise α = 0.1; 0.03 and 0.3 to test later | user | *Settings*, 2 |
| 2026-09-26 | Defaults in `thud/experiments/az_thud.flags`, no upstream change | user | *Settings* |
| 2026-09-26 | Batched inference (32 actors, batches of 32, 2 inference threads, `OMP_NUM_THREADS=4`) | measured | *Throughput* |
| 2026-09-26 | Network 64 x 4 to start; grow later | user | *Settings*, 6 |
| 2026-09-26 | First runs: 100 against 400 simulations at equal time, decided head-to-head | user | *First training runs* |
| 2026-09-26 | Convolutional head: later in the roadmap (stage 5), first on the layout-check harness — a Thud game is far easier to get accepted upstream than a new network type, so upstream compatibility matters | user | *Changes to the search and trainer* |
| 2026-09-26 | Our own copy of the C++ AlphaZero and its MCTS, for the changes of stage 3 | user | *Deferred decisions* |
| 2026-09-26 | Untried moves: measure first | user | *Margins as the value target* |
| 2026-09-26 | Replay buffer: default 65,536 positions for now | user | *Notes for later* |
| 2026-09-27 | Compare networks against a common anchor (run A's untrained start) as well, since they rise and fall | Claude, overnight | *First training runs* |
| 2026-09-27 | 100 simulations for now; revisit with playout caps, not assumed good enough later | user | *First training runs* |
| 2026-09-27 | The value of untried moves first in stage 3, as urgent | user | roadmap |
| 2026-09-27 | Increase the replay buffer: test 2x first as run A2 (on unmodified OpenSpiel); archive every self-play position from now on, for growing the network and training other heads | user (archive: Claude's proposal) | *Notes for later* |
| 2026-09-27 | Before stage 2: run A's learning curve (each checkpoint against the anchor) and the 400-simulation match, while the user is away | user | *First training runs* |
| 2026-09-27 | Stage 1's gate met (learning works through step 14); the dwarfs' collapse at steps 15-16 is the first problem for stage 3a | user confirmed | *First training runs* |
| 2026-09-27 | Stage 2 done: our copy in `thud/az/`, proven identical (textual check, identity check, tic-tac-toe control) | measured | roadmap |
| 2026-09-27 | Untried moves: three rules (upstream, siblings' mean minus reduction, loss) behind a flag, **default siblings' mean minus 0.2 × √(prior mass)**, applied at every node; test identity with upstream's rule too | user | roadmap, 3a |
| 2026-09-27 | Matches search with our copy (`az_match`, `untried=`, default upstream's rule, which reproduces the earlier matches exactly) | Claude | *First training runs* |
| 2026-09-28 | Stage 3a done: the siblings' mean minus a reduction stops run A's collapse and strengthens the dwarfs (run C) | measured, for the user to confirm | roadmap, 3a |
| 2026-09-28 | Replay buffer: leave it for now; retest when learning stalls and before training a bigger network from a smaller one's games | user | *Notes for later* |
| 2026-09-28 | Match intervals use Student's t (1.96 before: slightly too narrow) | Claude | *First training runs* |
| 2026-09-28 | Playout caps: settings per side in the code, equal to start (`p` 0.25); the dwarfs get more only if the uneven match shows that extra simulations gain them clearly more than the trolls | Claude's recommendation, recorded at the user's request | roadmap, 3b; *Changes to the search and trainer* |
| 2026-09-29 | The 400-simulation match (A final against B final searching at 400) dropped for the time being; the uneven match waits for the user's word | user | *First training runs*; roadmap, 3b |
| 2026-09-29 | Verify the untried-move rule and the dwarf collapse by evaluating every network as trained (Step 1: C on the new rule, A and the anchor on upstream's); Step 2, a larger buffer, only if C's dwarfs decline as trained; the uneven match parked | user | *First training runs* |
| 2026-09-29 | Matches: each network may search with its own rule (`untried_a`/`untried_b`); several matches at once with OMP 1, or 64 threads with batch 32 for a large match (tuning: 1,720-1,923 against ~1,050 simulations/s) | Claude, measured | *First training runs* |
| 2026-09-29 | Tree reuse (3c) postponed, with why, how to build (with Leela Zero's reset and root noise re-applied) and how to test it recorded | user | *Changes to the search and trainer* |
| 2026-09-29 | Step back: on this CPU only "does it work" questions, tuning on the GPU (3c and 4 after the switch) | Claude's proposal, **open** | status block |
| 2026-09-30 | Step 2: the quick forgetting check first, then option C (a larger buffer with C's cadence and C's training per step) if warranted — warranted by the check; run D branched from C step 15 | user (green light), Claude (judged warranted) | *First training runs* |
| 2026-09-30 | Option C's new setting (`learner_batches`) and the new meaning of the buffer size and reuse to be revisited later | user | *Settings to determine*, 7 |
| 2026-10-02 | Convolutional policy head built as AlphaZero's and Leela Chess Zero's (3x3 convolution, batch norm, ReLU; 3x3 convolution to 120 planes; a fixed map to the 19,800 actions), behind a switch; first on the layout-check harness, with held-out and training positions for overfitting, after the night's runs | user (go-ahead, queue after the runs), Claude (design, from the sources) | *Changes to the search and trainer* |
| 2026-10-02 | Thud's board has 8 symmetries, not a regular octagon's 16 — kept in every change | user asked, checked | *Changes to the search and trainer*, symmetry augmentation |
| 2026-10-02 | Symmetry augmentation as its own change, a switch off by default, compared with and without the new head on the harness | user | *Changes to the search and trainer* |
| 2026-10-02 | Overfitting check in the trainer: before each learning step, the loss on new positions against positions it has trained on, logged | user | *Notes for later*, replay buffer signals |
| 2026-10-02 | A 2,000-simulation reference is stable enough (4,000 gives the same gain from 100 to 400); the recommendation — no run F on this CPU, playout caps on the GPU — is no longer provisional, still for the user to decide | measured | *Changes to the search and trainer*, playout caps |
| 2026-10-02 | The convolutional policy head passes the harness (no overfitting, hurls learnt on held-out positions); run C' goes ahead by its gate | measured | *Changes to the search and trainer* |
| 2026-10-02 | Symmetry augmentation passes the harness: much better for the linear head, slightly for the new one; its self-play test waits for run C' and the user | measured | *Changes to the search and trainer* |
| 2026-10-02 | Run C' (the new head in run C's settings) loses to C at equal steps (−8.5), its dwarfs far weaker: the head is not adopted for now, to be revisited later; analyse the cause before any further run with it | measured, by the roadmap's rule; the user (revisit later) | *Changes to the search and trainer*, run C' |
| 2026-10-02 | Next runs: G — fresh, a 7x memory from step 1, the old (linear) head — and G', the same with symmetry augmentation, compared at equal steps (one change at a time) | user (Claude recommended the control run) | *Changes to the search and trainer*, symmetry augmentation |
| 2026-10-02 | Instrumentation items 1-4 (per-side splits, self-play margins and endings, search statistics, a fixed validation set) built after runs G and G', as stage 5c | user | *Instrumentation* |
| 2026-10-02 | Training the dwarfs more than the trolls: wait for runs G and G' — augmentation may already help the dwarfs | user | *Changes to the search and trainer*, run C' |
| 2026-10-02 | Are the convolutional head's trolls better? C'16 and C16 each against E44 (40 pairs each), queued after runs G and G' | user | *Changes to the search and trainer*, run C' |
| 2026-10-03 | Symmetry augmentation works in self-play (G'16 beats G16 by +10.2): use it in every run from now on | measured; the user (adopted) | *Changes to the search and trainer*, symmetry augmentation |
| 2026-10-03 | A 7x memory from step 1 loses to C's 1x at step 16 (G16 vs C16 −7.9): grow the buffer from a small start (KataGo's formula with c = 65,536 rather than its 250,000) instead of starting large | measured; for the user to confirm | *Changes to the search and trainer*, symmetry augmentation (runs G and G') |
| 2026-10-03 | Continue run G' (augmented, 7x) tonight from step 16: does the long memory pay off later? Compare at equal steps with C29 and D29 (and E44 if it gets that far) | user (proposed), Claude (agreed) | *Changes to the search and trainer*, symmetry augmentation (runs G and G') |
| 2026-10-03 | Stage 5c (instrumentation) before the next new run | user | roadmap, 5c |
| 2026-10-03 | How we evaluate networks: strength by a ladder of fixed anchors with one rating (linear cost), training health by a fixed validation set; the set versioned, with three signals that a version is outdated (no headroom, decoupling from the ratings, the reference beaten at its own budget); its reference chosen by a pilot | user (with Claude's proposal) | *Instrumentation*, *How we evaluate networks* |
| 2026-10-03 | The convolutional head's trolls are much better (against E44's dwarfs +9.8 against C16's −8.6), its dwarfs much worse: a hybrid head (convolutional for the trolls, linear for the dwarfs) is a strong candidate | measured; for the user to decide | *Changes to the search and trainer*, run C' |
| 2026-10-03 | Cloud GPU: start on a weaker, cheaper one with many CPU cores, move to stronger ones later; on every machine switch, reason about or benchmark the machine-dependent settings first | user | roadmap, 6; *Cloud GPU options* |
| 2026-10-03 | Re-evaluate convolutional policy heads (for both sides, or the trolls only) once our networks are much stronger | user | *Later, when a trigger fires* |
| 2026-10-03 | No fixed validation set (the pilot: strong searches agree on the best move only ~20% of the time; a value-only set of low value): the ladder for strength, the trainer's statistics for training health, as Leela Zero and Leela Chess Zero do | user | *How we evaluate networks* |
| 2026-10-04 | Run G' (fresh, 7x, augmentation) is the strongest network: beats C29, D29, E44 at equal steps and A14 (+3.2); top of the ladder (+6.9 against E44) | measured | *Changes to the search and trainer*, runs G and G' |
| 2026-10-04 | Next change: KataGo's forced playouts and policy target pruning in our copy (behind a switch); first the noise diagnostic on pruned targets (do two noise seeds agree much more?), then a run against G' at equal steps; the hybrid head after it | user (Claude's proposal) | *Changes to the search and trainer*, runs G and G' |
| 2026-10-04 | Ladder promotion rule: beat the top anchor in ≥ 40 pairs with the 95% interval of the pair margin above 0 (≈ Leela Zero's 55% of 400 games); G'44 promoted to top anchor | user | *How we evaluate networks* |
| 2026-10-05 | The growing buffer is not adopted: run W started the dwarfs' policy earlier but W29 loses to G'29 by −20.2 (its trolls drifted); G''s settings (7x from step 1, augmentation) stay the baseline; the dwarfs' policy is not what limits strength at this stage | measured; the user (confirmed) | *Changes to the search and trainer*, run W |
| 2026-10-05 | Tune the algorithm settings (`uct_c` with the untried-move reduction, root noise, the temperature's drop) on the GPU, not on this CPU; continue run G' tonight meanwhile | user | *Cloud GPU options*, How we tune the algorithm settings |
| 2026-10-05 | Instrumentation items 5 and 6 (the evaluation watcher, the game analyser) built now, for the GPU tuning; item 7 only if training turns unstable | user | *Instrumentation* |
| 2026-10-05 | The replay buffer moves each position into its slot and compacts itself after loading (our copy, `thud/az/replay_buffer.h`; upstream's kept every slot at the largest position it held and loaded with 45% spare); run G' stopped after step 54 to resume on it | user | *Instrumentation*, the buffer's memory |
| 2026-10-05 | The batching evaluator's moves reverted: they saved neither compute nor RAM, and similarity to upstream helps | user | *Instrumentation*, the buffer's memory |
| 2026-10-05 | The load test's second half not run: its first half's answer is clear (the evaluation watcher costs ~25-35% of self-play beside the trainer on this machine, mostly efficiency) | user | *Instrumentation*, item 5 |
| 2026-10-05 | Send the replay buffer fix upstream as its own small PR (generic, no Thud content; after the Google CLA, with the GitHub noreply address) — opened 2026-10-06 as [#1637](https://github.com/google-deepmind/open_spiel/pull/1637) | user | *Upstreaming*, a first, smaller PR |
| 2026-10-06 | G'44 stays the top anchor; promotion also needs the ladder rating above the top anchor's, the 95% interval of the difference above 0 (G'73 met the head-to-head test only by exploiting G'44's dwarfs: ladder difference +0.4, −2.0 to +2.8). Part 2 of G''s evaluation (the strength curve, steps 48-72) before deciding how to go on | user | *How we evaluate networks*; runs G and G' |
| 2026-10-07 | G'64 the top anchor (it passes both tests of the tightened promotion rule: +8.60 against G'44 in 40 pairs, ladder difference +5.8, +3.7 to +7.9); G'44 stays an anchor | user | *How we evaluate networks* |
| 2026-10-07 | Outside opponents: hexparrot's AI through a bridge first; OpenSpiel's MCTS with far more than 1,000 simulations and its alpha-beta at a strong depth, all overnight; equal-time comparisons later, by an iteratively deepening alpha-beta | user | *How we evaluate networks* (outside opponents) |
| 2026-10-07 | Training against alpha-beta: 30% of the training positions (not games: those games are short and half recorded) from games of our network against OpenSpiel's alpha-beta at depth 2 (each side half the time), only our network's positions recorded; first test a constant share in run I (G'64 with run H's settings plus these games) against run H's steps 65-83; in long runs tapered by results per side to a ~10% floor, stronger opponents as ours improve; not imitation first | user | *How we evaluate networks* (training against alpha-beta) |
| 2026-10-07 | H83 the top anchor (both tests of the promotion rule: +11.75 against G'64 in 40 pairs, ladder difference +12.2, +8.7 to +15.6); run H the main line proposed; G'64 stays an anchor | user | *How we evaluate networks*; run H |
| 2026-10-08 | Run J: run I with alpha-beta's depth per side (1 as the trolls, so that our dwarfs' games against it carry a signal; 2 as the dwarfs), against run I from the same start | user | *How we evaluate networks* (training against alpha-beta) |
| 2026-10-08 | Kickstarting first, the input features from the rules as their own experiment later: the capture check showed the prior following the targets (G'64 → I83: captures 0.123 → 0.169 of the trolls' prior), so the network can represent captures, and the targets ask for them too weakly (the confirmation, the other half of what the user agreed would decide, runs on the night of 2026-10-08) | measured (the check the user agreed would decide) | *How we evaluate networks*: input features from the rules, kickstarting |
| 2026-10-08 | Kickstarting's teacher at depth 2 for both sides: depth 3 is affordable for the trolls (~20-35% of the trainer's throughput) but what the diagnosis found lies within depth 2 | user | kickstarting |
| 2026-10-08 | Run K: run I plus kickstarting (weight 0.3, temperature 0.25, depth 2), from run I's start, against run I; launched on the user's go | Claude (proposed), user (adopted) | kickstarting |
| 2026-10-08 | The settings built since 2026-10-05 join the list to revisit on a new machine: alpha-beta's CPU cost (group 1), simulations per side and alpha-beta's depths (2), the policy temperature per side (3), the scaffolds' schedules (a new group 5) | user (asked), Claude | *Cloud GPU options* |
| 2026-10-09 | A tool to restructure a network — copy weights (function-preserving) or train from a saved replay buffer — designed now, built when run K's results pick the first change of structure (input features, a convolutional or hybrid head, or none yet) | user (asked), Claude (design) | *How we evaluate networks*, a tool to restructure a network |
| 2026-10-10 | K83 the top anchor (both tests of the promotion rule: +30.57 against H83 in 40 pairs, +27.28 to +33.87; ladder difference +42.9, +37.2 to +48.6); H83 stays an anchor | user | *How we evaluate networks*; kickstarting |
| 2026-10-11 | Run L (convK83, the convolutional head, trained on with run K's recipe) against run K continued, same start and steps; then run M (the input planes) against run L: one change a run | user (Claude's order; the user: clean evaluation) | the long-capture probe; a tool to restructure a network |
| 2026-10-11 | The input planes: 58 at first (56 move planes, direction x distance 1-7 at the moving piece's square, shared by both sides; 2 maps at the affected squares, takeable and danger merged); tests before code; learning traced over many steps; the destination risk re-evaluated after run M | user | *How we evaluate networks*: the input planes, as decided |
| 2026-10-11 | 50 input planes, not 58: the 8 diagonal move planes of 6 and 7 squares left out — a capture of k squares needs 2k squares in a line, the longest diagonals hold 10, so they are zero in every position (checked: the board has room for every kept kind, direction and distance and none of these); a uniform layout brings nothing (a convolution ignores its channels' order) | user | the input planes, as decided |
| 2026-10-12 | Run M (the input planes) ties run L (M102 against L102 +0.65 a pair, −1.63 to +2.93): **the main line is M** — the planes kept in case they help later (longer dwarf lines, long hurls), as the network does use them; promotion test M102 against K83; the standing checks on M102 and L102 | user | the input planes, as decided |
| 2026-10-12 | M102 the top anchor (both tests of the promotion rule: +11.97 against K83 in 40 pairs, +8.97 to +14.98; ladder difference +35.4, +15.8 to +55.1); K83 stays an anchor | user | *How we evaluate networks*; run M |
| 2026-10-13 | The dwarfs' training signal: test runs from M102 — a control and **D1** (a higher kickstarting weight for the dwarfs, 0.7 by check 2's rule, the trolls at 0.3); check 2b first (teacher-guided dwarfs under the trainer's noise: D1 alone, or with per-side noise C3); B1′ or C7 only if D1 leaves the side-to-move gap open. **0.7 is the cap** (the user: "That needs to be enough. If it's not enough then we need to taper … later than anticipated") — at 0.85-1.0 the dwarfs' target would be (nearly) the imitation ruled out on 2026-10-07; check 2 at those mixes is not run | user (Claude recommended, after the checks of the night and the third review) | *the dwarfs' training signal*; `thud/DESIGN_dwarf_signal.md` §8 |
| 2026-10-13 | D1's taper slow and gated: −0.1 at most once per buffer length (~20 steps), only once our dwarfs match the teacher against the same trolls and the regression gates hold ("I'd rather be safe than sorry"); after the third review also only once the search no longer amplifies unsafe dwarf moves (the visits' mass on them no higher than the prior's) | user; the last condition Claude's, from the review | the design, §5 D1 |
| 2026-10-13 | Regression gates added to the promotion rule (test 3): alpha-beta per side, blunders, troll kills, short hurls, the trolls' captures; long hurls monitored; each at 2 standard errors against the top anchor, each with a positive control (the set refined after the design's third review: troll kills added, the trolls measured against alpha-beta 2's dwarfs, standard errors by bootstrap) | user (asked for them and approved the first set; Claude proposed and refined it) | *How we evaluate networks*, promotion rule; the design, §7 |
| 2026-10-14 | The test runs' win rule (the design's §7): the head-to-head's 95% interval above 0 (one-sided at 2.5%, as the promotion rule; 5% considered and declined — a win is rerun anyway, and power is not the problem), the dwarf side against hexparrot and alpha-beta 1 and the trolls against alpha-beta 2's dwarfs not worse than the control's by more than 2 standard errors, not worse than M102 on the dwarf side; settled before the evaluation's results | user | the design, §7 |
| 2026-10-15 | The replication of run N (D1 + C3): a rerun of run N only (run N2, from M102's state, the same config), compared with C121 as run N was — not of the control too: the control proved no weak straw man (C121 beat M102 by +7.20), so one night covers the main risk, a lucky run | user (Claude proposed it instead of the design's rerun of both) | the design, §7 and §10 |
| 2026-10-15 | D1's taper gets a further condition: the value's side-to-move gap closed (check 4) — once the teacher is tapered the dwarfs' policy targets come from the search, which relies on that value | user (Claude proposed) | the design, §5 D1 and §10 |
| 2026-10-15 | Before renting a GPU, every feature it needs built and tested here, every relevant setting exposed (the *GPU readiness checklist* in *Cloud GPU options*; when decided, of its 28 rows 9 done, 2 built but untested, 17 missing — among them Net2Net growth, a learning-rate schedule, a device option for our tools, profiling the batching path) | user | *Cloud GPU options* |
| 2026-10-15 | The hybrid head (convolutional for the trolls, linear for the dwarfs; 2026-10-03) superseded: since runs L and M the convolutional head serves both sides, the dwarfs included (L102 against K102 +10.72; against hexparrot L102 −21.4, K102 −37.1) | user | the head table above; *the long-capture probe* |
| 2026-10-15 | Tests kept complete and run by one command: every feature with a check (the new ones: `grow_test`, `teacher_mix_test`, `trainer_test.sh`, `az_match_test.sh`, the playthrough replay, the sanitized checks), all built without `-DNDEBUG` and run by `thud/run_tests.sh` (quick ~20 s, `--full` ~3 min); git hooks run them — pre-commit the quick ones when a commit changes code, pre-push all when the pushed commits do; the *Tests* list tracks each check, its control, and every gap | user | *Cloud GPU options*, *Tests* |
| 2026-10-15 | After the replication: **a longer D1 + C3 run first** (run N continued from N121, 40 steps to 161, check 4 and the share of self-play games keeping dwarfs every 10 steps), not yet a value test run (B1′, or C7 reversing the rule of 2026-10-07) — the cheapest way to learn whether the value's gap closes as our own dwarfs survive more | user (Claude proposed) | *How we evaluate networks* (the dwarfs' training signal); the design's §10 |
| 2026-10-15 | The GPU checklist's stable features built and checked while run N continues: a learning-rate schedule and a value-loss weight, a watchdog with crash-safe saving, a transfer script, a setup script, the throughput sweep; the batching path profiled (the trainer paused briefly for exclusive measurements, the user's permission) | user | *Cloud GPU options* |
| 2026-10-15 | The legal policy on by default (the priors from the legal moves' logits alone; equal to ~1e-7, every compared search identical); upstream's computation kept behind the switch, for identity_test | user (Claude proposed) | *Cloud GPU options*, the batching path |
| 2026-10-15 | Upstream: the json.h comment fix not opened; the LoadBuffer fix as its own PR after #1637 is merged | user | *Upstreaming*, further candidates |
| 2026-10-15 | One word per concept for what "check" had meant: **tests** (our test programs, files `*_test`, `thud/run_tests.sh`, `build-tests/`), **measurements** (the design's numbered ones: measurement 4 = the value by side to move), **probes** (analysis programs: `az_blunder_probe`, `az_noise_probe`, `az_head_probe`, `az_layout_probe`), **assertions**, **measures** (logged statistics); the session log keeps the old words | user | *Tests*; CLAUDE.md |
| 2026-10-15 | The taper's condition (d): the gap counts as closed when, with the dwarfs to move, a far dwarf is worth at least 80% of its worth with the trolls to move, in two measurements in a row | user (Claude proposed) | the design's §5 |
| 2026-10-15 | The taper's condition (c), stricter: step the dwarfs' teacher weight from w to w′ only if the unsafe-move loop's gain after the step, (1 − w′) × R, is at most 0.8, R (the search's visit share on unsafe dwarf moves over the prior's) at its 95% upper bound; to revisit once in use | user (Claude proposed) | the design's §5 |
| 2026-10-17 | The run programs built by `thud/programs.mk` through `thud/build_programs.sh` (incremental; a second when nothing changed), run first by every queue and by `run_tests.sh --full`; it builds nothing while one of them runs (a stale `az_capture_targets` had aborted night12's probe) | user (Claude proposed) | CLAUDE.md, *Build and test*; *Tests* |
| 2026-10-17 | E1 tested offline first: N161 trained on on run N's last buffer as the trainer learns (its own optimizer, the batch norms in evaluation mode), 640 batches at value-loss weights 1, 4 and 16 and a control at twice the rate, seeds 1 and 2; read by measurement 4 with intervals that resample whole games, paired between networks; the best weight then online against weight 1 (10 steps each); a finer sweep around it only if its neighbours differ beyond the seeds' noise — **stopped the same day** (the user: the batch-norm finding first, kept apart from E1) | user (Claude proposed) | the design's §10, *E1's offline sweep* |
| 2026-10-17 | The batch-norm race first, kept apart from E1 (with proper batch norms the gap may change): fixed in our copy (a lock on the network; each learning step checks its batch norms' counts and stops the program if they are off), no upstream change; N161 converted (its batch norms set to the true statistics of what reaches them, the function unchanged — Net2Net's step — not retrained from scratch: the buffer holds only ~21 steps, and a start other than N161 would confound the comparison); **N′** = the converted N161 trained on 640 batches in training mode, against w1s1 (the same the old way): held-out losses, measurement 4, a match; then 10 self-play steps each, the fix (our trainer, two copies, `explicit_learning`) against the control (`az_trainer_d1`, the race), value-loss weight 1 | user (Claude proposed; the user named N′) | the design's §10; *Upstreaming*, candidate 4 |
| 2026-10-17 | Upstream: the race's fix as a PR with a reproduction on Connect Four, prepared in a separate worktree once tonight's runs are going (a slow PR review says nothing about upstream's upkeep: the user) | user | *Upstreaming*, candidate 4 |
| 2026-10-17 | Upstream: wait for the new maintainers (#1621) a few weeks, then ping them on #1637 and #1646 — around 2026-11-07 if nothing has moved | user | *Upstreaming*, upstream's state |
| 2026-10-18 | The input planes kept: they cost ~0-5% of the speed (search within the rounds' spread, learning +5%) and ~0.1 GB, never hurt (run M tied run L), and may help long hurls and shoves; game-specific inputs speed learning in KataGo (arXiv 1902.10565) | user | *the input planes, as decided* |
| 2026-10-18 | The capacity tests before training on (the user: a network that lost capacity is restarted, cheaply): dead channels, random targets, a reset from the buffer — the reset network beats Np181 by +13.2 (39 of 40 pairs), and fits random targets as fresh networks do where Np181 hardly does | user | `thud/DESIGN_dwarf_signal.md` §10, *The capacity tests* |
| 2026-10-18 | The capacity tests (dead channels, plasticity) monitored with every new best network: `regression_gates.py --dormant --plasticity` reports them, never failing; each network measured gets a row in the capacity record (`DESIGN_dwarf_signal.md` §7) | user | `DESIGN_dwarf_signal.md` §7 |
| 2026-10-19 | WSL's memory stays as it is (no `memory=20GB`); a larger buffer, if any, through compact storage (a position took 9.4 KB: 1,350 observation floats and 24 bytes per legal move — **built 2026-10-19**, `thud/az/position_buffer.h`: R201's buffer 4.47 GB → 0.66 GB, 6.8x; training on it bit for bit the same) and buffer snapshots on disk for resets (one per ~20 steps, merged with `az_merge_buffers`; the first: `~/thud-runs/runR_snap201/`); not all games ever played: old games' targets come from weaker searches — KataGo grows its window sublinearly (250,000 positions at first, ~22 million at the end of its main run; arXiv 1902.10565), ours is a fixed 458,752 | user | *Changes to the search and trainer*, the buffer |
| 2026-10-19 | The no-capture limit 100 in self-play only (`--game=thud(max_turns_without_capture=100)`; every evaluation keeps 200, so results stay comparable): in run R's games 94% ended at the 200 limit, 37% of the positions in that final stall, 3.6% of the captures after more than 100 quiet turns (80% the trolls'). The indicators to revisit it: late captures per battle in evaluation games (our trolls 0.26-0.31, hexparrot's 0.01), the trolls' margins, and in self-play the share of games ending at the limit | user | the design's §10 |
| 2026-10-19 | One change at a time from R201: RL (the limit 100) and RLT (the limit 100, the teacher 0.35 on the dwarfs' positions), 10 steps each, against R's own steps 202-211; a round robin and hexparrot after; R pauses after step 211 until the results | user | status block, `~/thud-runs/limit_teacher_2026-10-19.sh` |
| 2026-10-19 | The window: a cap of 6x (2,752,512 positions, ~4.1 GB compact — today's buffer's memory) with KataGo's rule (`--replay_buffer_start_size=250000`: ~2.3x now, 3x at 5 million positions generated, ~6x at 14 million, ~10 days at our pace), `replay_buffer_reuse` 126 (a step every 21,845 new positions); tested first offline (`~/thud-runs/forward_window_2026-10-20.sh`: R201 trained on today's window and on KataGo's, scored on the next 10 steps' positions) — 2026-10-20: KataGo's window scored worse, today's kept (the checklist's row) | user | the buffer |
| 2026-10-19 | Self-play inference in bfloat16 (R201 against itself in float32: +1.65, −1.29 to +4.59; the search's move the same in 93.5% of positions, near ties where not); **evaluation matches in bfloat16 for both networks from the next evaluation on** (`precision_a=bfloat16 precision_b=bfloat16`), after a short tune of the match settings in bfloat16; the stored float32 reference games (N161 and M102 against hexparrot and alpha-beta) kept as they are, the switch noted with each result (the precision moves a margin by ~1.3 a pair at most, far below the differences compared); tonight's evaluation (`arms3`) stays float32, as queued | user | status block, mixed precision |
| 2026-10-19 | After tonight's runs: the learner's speed first (its own threads; the learner set the pace in the trainer benchmark), then every setting worth tuning tuned reasonably — self-play in the trainer (by its step time), matches (a match-throughput sweep, then bfloat16), offline training (its threads) | user | the GPU checklist, *Still to build or measure here* |
| 2026-10-20 | **Run R continues from RL211**: the no-capture limit 100 in self-play (evaluation keeps 200), the teacher's weight 0.7 on the dwarfs' positions (0.3 on the trolls'), today's buffer (458,752 positions) — once the tuning is done (the trainer benchmark of the learner's threads, offline training, the plasticity test, the matches), with the best settings it finds; those settings then for every later experiment | user | status block; `DESIGN_dwarf_signal.md` §10, *Run R and the arms* |
| 2026-10-20 | The bigger buffer retried once run R's own games can fill ~1 million positions (KataGo's rule at our total; ~20 steps after RL211): the forward test again, with R's own positions only (the first test's extra positions came from the runs before the reset) | user | the GPU checklist, the window's row |
| 2026-10-20 | The settings by use, tuned here, for every later experiment (`CLAUDE.md`, *The settings by use*): the trainer 64 actors, batches of 16, 3 inference threads x OMP 2, the learner's own 4, bfloat16; matches between networks 3 at once, 40 threads, batches of 16, 2 inference threads each, OMP 1, bfloat16; against hexparrot 40 threads, 4 inference threads, OMP 2; offline training and the plasticity test at OMP 8; never more threads than cores | user | the GPU checklist, items 2, 6, 7 |
| 2026-10-23 | A faster teacher by **undo in the game** (`ThudState::UndoAction`), not a second board of its own: the profile put the cost in copying states and counting material, not in the rules; one implementation of the rules is safer (the user: tests first, above all for hurls, shoves and every capture; the choice left to Claude) | user, Claude | the GPU checklist, item 3 |
| 2026-10-23 | The teacher's ties shared by the search (`--kickstart_ties=search`), the second arm for sharper targets after policy target pruning (the user agreed the order: pruning, the ties, 400 simulations, then our own alpha-beta and Gumbel targets): the fit test found the dwarfs' targets as spread as ~80 equal moves; the teacher ties a third of the dwarfs' moves for the best score (`az_teacher_stats`, 60 positions of run R: 33% of 266 moves, 84% of its mass), and shares them evenly | user | `DESIGN_dwarf_signal.md` §10, the fit test |
| 2026-10-23 | **R261 is the new best network** (against R201 +16.98, +15.15 to +18.80, all 40 pairs; hexparrot:3 +42.9; the gates pass) — the main line continues from it, with whichever arms win; the arms branch from R251's snapshot and compare with R261 at equal steps | user | status block |
| 2026-10-23 | Policy target pruning not adopted: P261 against R261 −4.08 (−6.31 to −1.84), its targets no sharper (the dwarfs' entropy 4.345 against 4.330) | Claude, by the rule fixed beforehand | `DESIGN_dwarf_signal.md` §10 |
| 2026-10-23 | The targets' entropy and the networks' KL above it, and the teacher's ties, **in every segment's standard evaluation** (~3 minutes): the segment's own positions, the new network and the previous one (`r2_run_2026-10-20.sh`'s `targets`; the arms measure the same) | user | the main line's script |
| 2026-10-23 | The matches against hexparrot kept in every evaluation: ~6.5 minutes beside the 28-minute match against R201, and their games feed the gated rows (blunders, troll kills, late captures); every pair is won now, so a stronger fixed opponent (our alpha-beta at depth 3, fast since 2026-10-23) is an option for later | user | `CLAUDE.md`, the settings by use |
| 2026-10-23 | The arms in this order: P (pruning), **D3 (the teacher at depth 3, moved up: the user)**, T (the ties shared by the search), then S400 | user | `~/thud-runs/depth3_arm_2026-10-23.sh`, `ties_arm_2026-10-23.sh` |
| 2026-10-23 | D3's result (+1.70, −1.47 to +4.87: not shown by the rule; its targets sharper, with more for the network to learn, KL 0.42 against 0.08) — wait for arm T, then perhaps the main line from R261 with both the depth-3 teacher and the ties shared by the search | user | `DESIGN_dwarf_signal.md` §10 |
| 2026-10-23 | **Arm D4** (the teacher at depth 4, by the teacher's own search) queued after arm T: depth 4 cuts the dwarfs' moves tied for the teacher's best from ~87 to ~48; its evaluation adds the network's KL above its targets at steps 251, 256 and 261 — the ceiling of what it can learn, and how fast | user | `~/thud-runs/depth4_arm_2026-10-23.sh` |
| 2026-10-23 | **Nothing goes into the main line before the user and Claude have looked at all the arms' results together** (T, D3, D4); merging the code (the faster search) into the main checkout changes no recipe | user | status block |
| 2026-10-23 | T's result (T261 against R261 −1.23, −3.59 to +1.14: not shown by the rule; its targets much sharper, the dwarfs' entropy 3.02 against 4.33, the trolls' 2.72 against 3.16, and more for the network to learn, KL 0.49 against 0.08; the dwarfs' prior narrowed from ~95 to ~70 moves from step 256, R's 78-104, above the proposed tripwire of ~60) — the decision with D4's result, together | Claude, by the rule fixed beforehand; the decision the user's | `DESIGN_dwarf_signal.md` §10 |
| 2026-10-23 | **The main line continues from D4_261 with the depth-4 teacher** (the user, after all three arms' results): D4_261 against R261 +4.15 (+0.99 to +7.31) by the rule, confirmed on seeds 4-6 — pooled over 160 pairs +4.69 (+3.11 to +6.26), 105 won, 50 lost; its gain on the dwarfs' side, their prior wider (87-114 moves), its KL above its own targets falling (0.90, 0.77, 0.68 at steps 251, 256, 261). T not adopted (not shown, the dwarfs' prior narrowing); D3 superseded. Run R4 (`runR4`, networks R4_271, R4_281, ...), each segment's matches adding one against R261 | user, Claude | `~/thud-runs/r4_run_2026-10-23.sh` |
| 2026-10-23 | Compile flags: none worth it (`-fno-semantic-interposition`, `-mcpu=native`, ThinLTO all within the noise on the depth-4 teacher, the same results); the build stays as it is, and the build techniques not tried join the list to revisit on a new machine (group 6) | user, Claude | the GPU options, *the settings to revisit*, 6 |
| 2026-10-24 | **The teacher's transposition table, on by default** (the user: if the tests make us confident): the same scores (OpenSpiel's alpha-beta at depths 3-4, the search without a table at 5, random windows by the fail-soft rule, 0 of 800 searches on self-play positions; 5 broken tables and 5 broken hash updates each caught); its key's counters only near the limits (the user's quantisation); and the move order without a full sort (~40% at depth 4, ~30% at 5). Merged into `thud` before the arms below | user, Claude | `thud/az/material_search.h`, the GPU checklist, item 3 |
| 2026-10-24 | **Arms DS (the teacher at depth 4 for the dwarfs, 5 for the trolls) and D5 (5 for both)** from D4_261 against R4_271 (120 pairs each, three seeds); they also measure depth 5's cost (seconds a step, games waiting, the teacher's time on the idle machine). The main line paused after R4_271 (against R201 +23.75, R261 +14.00) and goes on from 271 at depth 4 afterwards | user | `~/thud-runs/depth_arms_2026-10-24.sh` |
| 2026-10-26 | **The training opponent as strong as the teacher, straight into the main line** (the user: no arm, its benefit may take longer than 10 steps; it is the right thing to build): `--alphabeta_player=search,teacher --alphabeta_depth=2,5` (the teacher as the trolls only; its dwarfs later) from R5_331 as run R6, watched each segment (the dwarfs against teacher:5, the blunder gate, against R5_331); back to R5_331 only if after three segments neither the dwarfs against teacher:5 nor R6 against R5_331 improved; run R5 kept at 5/5 until then (the user) | user | `~/thud-runs/r6_run_2026-10-26.sh`, `switch_r6_2026-10-26.sh` |
| 2026-10-24 | DS's and D5's results: DS (trolls at depth 5) −0.97 (−3.23 to +1.30), no; **D5 (depth 5 for both) +2.43 (+0.50 to +4.37), yes**, its gain the dwarfs'; D5's steps ~40% longer than D4's at a like CPU limit (1,557 s against 1,098) — **corrected the same day: ~60% longer** than depth 4 with the same code (R4's steps 272-281 952 s at 76%; D4's 1,098 s ran before the faster move order). The main line's teacher depth: the user's decision | Claude, by the rule fixed beforehand | `DESIGN_dwarf_signal.md` §10 |
| 2026-10-25 | D54's result: D54_281 against R4_281 +0.26 (−1.59 to +2.11) over 120 pairs — not shown; by the rule fixed beforehand **run R5 from R4_281 at 5/5** (since 2026-10-25 04:01, after a crash in its setup and the measurements of the gap). DS, D54 and D5 together: neither side's depth 5 alone shows, both together did once (D5, from D4_261) — an interaction, a teacher whose lead shrinks as the network improves (R4_281 sat as close to D54's depth-5 targets as D54's own network: KL 0.36 against 0.35), or D5's +2.43 partly chance among four arms | Claude, by the rule; the user's to revisit | the design's §10 |
| 2026-10-24 | **Arm D54 (depth 5 for the dwarfs, 4 for the trolls; the user: test it, then train with it for the time being, 5/5 perhaps later)** from R4_271 against R4_281 (120 pairs); the rule fixed before: the interval above 0 → run R5 from D54_281 at 5/4; else run R5 from R4_281 at 5/5 (D5's regime). Run R4 stopped after R4_281 (against R201 +28.93, R261 +18.68) | user | `~/thud-runs/d54_arm_2026-10-24.sh`, `r5_run_2026-10-24.sh` |
| 2026-10-18 | **The reset network is the main line, run R** (R181: the reset at the run's step 181), continued in self-play from N′'s run's state at step 181, run N's recipe unchanged; started after 02:00 once the laptop has been idle 20 minutes; each segment adds the plasticity test, to see whether R keeps learning | user | status block, `~/thud-runs/r_run_2026-10-19.sh` |
| 2026-10-27 | **Segments of 20 steps** from run R7's second segment on (376, 396, 416, ...; the first stays at 376): each stop costs ~1 h 40 min of evaluation plus the trainer's restart; `r7_run_2026-10-27.sh` changed while it waited, the running trainer kept | user | the speed levers |
| 2026-10-27 | **The search without state copies dropped**: ~0.01% of self-play here | user | the speed levers |
| 2026-10-27 | **The teacher's speed-ups**: principal-variation search tried and dropped (no gain); the root window built — at 1 for the teacher's choice as a player (exact: the same moves; the opponent 1.5x faster at depth 5), not for kickstarting's policy (at 3, its smallest safe margin by the score distribution, 1.4% of the dwarfs' nodes) | user; Claude (the margins, from the measurement) | the speed levers |
| 2026-10-27 | **The lighter carry-over and the stop between moves** (the user prefers it to keeping the games in a file of their own): the waiting games into the buffer at a run's last step, the note `carried_games.txt`; on in run R7 from step 377 | user | the speed levers |
| 2026-10-27 | **Shorter evaluations between segments**: no R201 match, the plasticity test every other stop, the fixed probe's earlier rows reused, teacher:5 beside R6_366 | user | the speed levers |
| 2026-10-28 | **The dwarfs' policy temperature 1.5 → 1 in run R7 from step 417**: their prior too broad, and the matches search each network at the temperatures it trained with (`temperature_of` in `r7_run_2026-10-27.sh`); if 416's results point elsewhere, the run is interrupted and changed | user | the policy temperature's row |
| 2026-10-29 | **The buffer stays at its size**: the forward test at the 456 stop (R7_436 trained on today's buffer and on twice it, two seeds each, scored on the positions of steps 437-456) — twice the buffer minus today's: policy +0.0017 (the seeds' spread 0.0027), value −0.0003 (0.0028): no gain | measured | the window's row |
| 2026-10-29 | **The dwarfs' teacher weight 0.7 → 0.5 from step 457** (the gate: R7_456 against R7_436 −1.93, −5.35 to +1.50, not a loss beyond the noise) | user | the Gumbel row, *After the depth-5 teacher* |
| 2026-10-29 | **Gumbel not switched on at 200/100**: R7_456 against itself in self-play's conditions — Gumbel with 16 actions +1.68 (−3.62 to +6.97) against PUCT, with 32 −15.93, with 64 −23.05 (the dwarfs' side most); its targets farther from the long search than today's at every count but 256 (which only matches the visits alone) | measured | the Gumbel row |
| 2026-10-30 | **The budget experiment** (the user: much better targets for the trainer at a reasonable cost; Gumbel at 400, 800 if we can): on R7_456 after the 476 stop (~13 hours, R7 paused), the targets offline at 200, 400 and 800 (PUCT, and Gumbel with 8-128 actions) and 11 matches — not a round robin (66 matches for 12 settings) but each Gumbel setting against PUCT at its budget, PUCT 400 against 200 and 800 against 400 and 200 (a loop to test that margins add up), and PUCT 200 against itself (the control), put on one scale by least squares on the margins (Massey's method) | user | the Gumbel row |
| 2026-10-30 | **The budget experiment's result**: more simulations play much stronger (today's search at 400 +10.2 points a pair over 200, at 800 +17.7) — far more than the offline distance suggested (the target at 800 only −0.028 closer); Gumbel at best ties today's search at each budget, its dwarfs worse and its trolls better (the trolls' confounded by root noise); Gumbel stays off | measured | the Gumbel row, the playout cap row |
| 2026-10-30 | **Stronger trolls, step by step**: the trolls' teacher weight 0.3 → 0.5 from step 477; then Gumbel for the trolls if the root-noise match shows Gumbel's search helps them; the metrics and the reactions in *Stronger trolls* | user | *Stronger trolls*, the levers table |
| 2026-10-30 | **Gumbel stays off**: without root noise its trolls gain only +1.78 (n.s.) and its dwarfs lose −8.85 — its trolls' earlier gain was today's trolls' root noise, which costs them ~12 points a game in self-play's conditions (an open question for the user: a smaller ε for the trolls) | measured | the Gumbel row, *Stronger trolls* |
| 2026-10-31 | **Test (A): deeper targets train a stronger network** (all at 800/400 +2.80 against all at 200/100, 0.61 to 4.99; the surprise-picked quarter +1.43, the random quarter +0.97); **test (B) started**: playout caps against R7's recipe, equal compute, side by side, the buffer cut to 5 steps | user | the playout cap row |
| 2026-10-31 | **The trolls' root noise ε 0.25 → 0.1 from step 497** (stronger trolls, step 2: their self-play noise cost them ~12 points a game; α stays 0.1) | user | *Stronger trolls* |
| 2026-11-01 | **Test (B)'s result**: at equal compute playout caps at least as good as R7's recipe — capsB498 (2 steps) against ctrlB511 (15 steps) +2.88 (−0.06 to +5.81), ~+1.6 over both paths (≈ −0.5 to +3.6), not beyond the noise; neither arm above R7_496 (−1.35, −1.60) | measured | the playout cap row |
| 2026-11-01 | **The trolls' ε 0.1 kept** (R7_516: against R7_496 −0.95, n.s.; hexparrot:3 +48.48 against R7_496's +44.80; the dwarfs against teacher:5 −7.25 against −6.65; the dwarfs' self-play margin ~5 lower, as expected); **R7 on a plateau** (three segments without a gain against the previous network: −0.07, −0.93, −0.95), its cause the targets — deeper targets in the main line, for the user to decide | measured | *Stronger trolls*, the plateau rule |
| 2026-11-01 | **Playout caps set aside; the searches doubled, 400/200 from step 526 (first planned for 537; the user: at once), without a test first** (R7 flat at 200/100, so a slower recipe costs little; each segment gated); **800/400 later** — on the GPU or when 400/200 plateaus, after raising the search's memory limit | user | the levers table, *More simulations* |
| 2026-11-03 | **A fresh network, F565, on R7's 400/200 positions (steps 526-565), and the main line on from it as run R8** (R7 flat for four segments; back to R7 only after looking at the results together); **the training opponent's dwarfs the teacher at depth 5 from step 586** (our trolls beat the depth-2 dwarfs by +31.1 of 32); **the learning-rate sweep at the 585 stop**; the no-capture limit in self-play unchanged at 100 (Claude's reading of the quiet stretches: lower would cut real play — for the user; *Deferred decisions*) | user, Claude | *Levers still open* |
| 2026-11-04 | **The teacher's finer evaluation designed**: a threat term at the search's frontier that corrects the material scores (the user's choice (b) of a tie-break or a correction; variants `scan` and `captures` behind a switch, its weight fitted against depth 6) and six positional terms at the root sharing each tied group's mass (their weights fitted to our games' results); tests first, then the fit, the comparison with depth 6, timings and a match as gates; the work in a separate worktree while R8 runs. **The learning-rate sweep gets 0.00003** (the user: is a smaller rate needed too?) | user, Claude | *The teacher's finer evaluation*; *Levers still open* |
| 2026-11-07 | **The trolls' teacher at depth 5 probed at the 645 stop** (`az_teacher_vs_search depths=5,5`: tapered or deepened, by whether its target beats the visits); the dwarfs' taper step waits for 645's reading; the learning rate stays 0.0001 (the sweep); upstream pinged on 2026-12-07, not now | user | *Levers still open*; `thud/PROGRESS.md`, 2026-11-07 |
| 2026-11-07 | **The training opponent's finer evaluation after the 645 stop** (`--alphabeta_finer`), if R8_625 and R8_645 are not worse beyond the noise, R8_645's gates pass, the tripwire is quiet and the dwarfs' prior has settled — else R8 goes on with the opponent plain and we decide together; watched: the opponent's choices, R8's margin against it, the step time; the tripwire restarted with a new baseline (steps 616-623, after the finer targets settled) | user (Claude proposed the conditions, the probes and the baseline) | *The teacher's finer evaluation*, item 5 |
| 2026-11-06 | **The teacher's finer evaluation on R8 from step 606** (gates 3 and 4: stronger in all three arms, no step cost visible beyond the CPU limit's swings), the strongest arm, kickstarting's teacher only; **the stop's teacher:5 match against the finer teacher from 605**, and the teacher against the search with the run's own teacher (R8_605 measured against both); **the training opponent to switch soon** (code first), one change at a time | user (Claude proposed the order) | *The teacher's finer evaluation*, item 5 |
| 2026-11-11 | **R8 held after the 705 stop for three measurements** (~3.5 hours, then R8 on by itself): the layout benchmark (folded batch norms, channels-last; the user: "let's try" the layout, and measure it again on the GPU — *the settings to revisit*, 1), the grown networks' search speed (64 x 6 to 128 x 6), and the search settings' first pass (`uct_c`, the untried-move reduction; ~3 hours accepted, the training arms' days not) | user | the speed levers; *Levers still open*: growth, search settings |
| 2026-11-11 | **The dwarfs' teacher 0.5 → 0.3 from step 706**: both taper signals agree at 705 (their prior's KL from the teacher flat; their target at 0.5 farther from the long search than the visits, +0.030); read at 725 against R8_705, back to 0.5 if it loses | user (Claude proposed) | *The teacher's taper* |
| 2026-11-11 | **The inference layout tested in C++**, the layouts interleaved (the user: old, new, old, new, the median); R8 held ~10 minutes more for it (`layout_c_2026-11-11.sh`, then R8 on by itself) | user | the speed levers |
| 2026-11-11 | **`uct_c` swept between 0 and 1** (0.1, 0.25, 0.75, as the first pass's matches, on R8_705) **at the 725 stop**, after the first pass flagged it (0.5 +12.93, 1 +8.25 against 2); R8 resumes after the layout measurement | user | *Search settings never tuned* |
| 2026-11-11 | **From play to training, the plan for `uct_c`**: the sweep at the 725 stop picks the best in play; an offline check of the targets at the weights 0.1-1 against 2 (built 2026-11-12: `az_teacher_vs_search uct_cs=`, `ref_uct_c=`; `~/thud-runs/stop725_extra.sh` in the stop); then an arm from R8_725 or a direct switch with the gates, the user's call at 725 (one change at a time: the dwarfs' taper read first); `uct_c` re-swept as the network changes | user (Claude proposed) | *Search settings never tuned* |
| 2026-11-11 | **The inference layout folded channels-last in R8 from step 726** (1.13x the search at the trainer's setting; the user does not mind the rounding — on R8_705 closer to float32 than plain bfloat16) | user | the speed levers |
| 2026-11-12 | **`uct_c` 0.75 in R8 from step 746**, a direct switch with the gates (the sweep: 0.5 +12.93, 0.75 +9.12, 1 +8.25 against 2; the targets at 0.75 as good or better for both sides under the long search at 2 and at 0.5; 0.75 and 1 not distinguishable, 0.75 a little ahead); each stop's matches from 745 at 2 and at 0.75; the tripwire restarted on steps 726-745 (the targets narrow by design: the dwarfs' ~41 → ~33 effective moves) | user (Claude proposed) | *Search settings never tuned* |
| 2026-11-13 | **A fresh network after the 805 stop, at R8's size, 64 x 4**: F805 on F565's recipe, trained on steps 766-805 (all at `uct_c` 0.75, ~877,000 positions), ~6.5 hours' training and ~1.2 hours' evaluation with R8 paused; the main line on from it by default as run R9 (going back to R8 only after a review), R8_805 in R7_565's place among each stop's matches. **The size kept**: a larger network costs every step (measured on 11-11: 64 x 6 1.31x, 96 x 4 2.0x, 96 x 6 2.55x, 128 x 6 4.36x), and training a larger one beside it with both evaluated would add ~10-15 hours to the pause while answering only whether it starts ahead, not whether it learns longer; growing (Net2Net, `az_grow`, minutes, 64 x 6 first) at a plateau with the network the limit, after the capacity test (~3-4 hours). Triggers: R8's plasticity 0.92 at 585 → 1.92 at 765, 15 of the value head's 64 hidden units dead. **Outcome (2026-11-15): F805 weaker** — −5.08 (−6.82 to −3.33) against R8_805 over 80 pairs at `uct_c` 0.75, −4.83 at 2; R9_825 −5.12 and −4.12 against R8_805 after one segment; R9 ended, R8 on from 806 (below, 2026-11-15) | user (Claude proposed) | *Plasticity fixes*, *Grow the network* |
| 2026-11-13 | **Each stop's evaluation kept as it is, both weights' matches and every probe** (~112 minutes a stop: the probes 12, the matches at 2 45, at 0.75 40, the teacher against the search 13); Claude's proposal set aside for now (one round — the match against the previous network at both weights, the anchors and the teacher at one; the teacher against the search every other stop, its reference at 2 only — ~70 minutes, ~7% more training time): the user, the switch to 0.75 recent, both weights to be seen for a while. **Revisit** after about five stops with both (to 865) or when probes are added: whether the matches at 2 still tell something those at 0.75 do not — per stop the gain against the previous network and the anchors at each weight, against its interval (so far one stop each way: 745 −0.33 at 2, +1.35 at 0.75; 765 +3.27 and +1.18) | user | *Instrumentation* |
| 2026-11-13 | **Elo ratings of every network** (`thud/experiments/elo_ratings.py`: a Bradley-Terry fit to the pairs of every match at the stops' protocol, R6_366 = 0; the chart a private claude.ai page) and **two bridging matches** for the early main line, which had met no network after R6_366 (R8_765 against R6_341 +4.40, R6_366 against R6_361 −0.80), and **bridging matches at `uct_c` 0.75** for the old landmarks (R6_366, R5_331, R4_281, R261) with links between the scales (each landmark and R8_765 at 0.75 against itself at 2: +1.02 for R261 to +6.97 for R8_765; the joint fit's intervals at 0.75 ±71-156), so that the ratings can go on at 0.75 once the matches at 2 end, in one fit with the old ones (in `elo_ratings.py` and the chart at the revisit, ~865); **a stronger absolute reference**: the finer teacher deeper, timed in the 805 pause, at the stops if a 40-pair match fits in 45 minutes (depth 6 for both sides likely does not; the trolls alone deeper needs a depth per side in `az_match` — built 2026-11-14 (the user): `b=teacher:D,T`; the finer teacher:5,6 at the first stop after the fresh network in any case (the user: run it once; R9_825 +15.05, 35 of 40 pairs won, 32 minutes), later when 6,6 is not affordable and 5,6 is — so at every stop (6,6 ~110 minutes, 5,6 ~28, the timing in `fresh_2026-11-13/teacher6.txt`); the limit 45 → 60 minutes (the user: not too close to the estimate — ~35, range 30-45, from the trolls' 1.6 s a move at depth 6 timed alone, 30 positions, against 0.36 s at depth 5) — it would not end the 40-0 pairs, our trolls beating its dwarfs by ~+24) | user (Claude proposed) | *Instrumentation* |
| 2026-11-14 | **The teacher's temperature swept offline at every stop from 825** (`az_teacher_vs_search temperatures=0.05,0.1,0.15,0.25,0.5`: the teacher's policy and the target at each, against the long search at 2 and at 0.75, as the weights were swept on 2026-10-29): the threat term scores in quarter points, which the temperature 0.25 (chosen 2026-10-08 for whole points: one point 55x less likely) leaves soft (a quarter point 2.7x) — a large group of slightly worse moves can then outweigh the best-scored few, and the positional split put one of them above them all (R8_785: the teacher's own top move outside its best group in 5 of 40 dwarf positions); a change in training only after the sweep and the user's call (one segment, gated as the weight steps); **first reading (R9_825): 0.25 stays** — every colder temperature (0.05-0.15) moves the target away from the long search on both sides under both references, 0.5 no closer for the dwarfs and within the noise for the trolls | user (Claude proposed) | *The teacher's taper* |
| 2026-11-14 | **The taper's signal (1) read anew**: no longer moving toward the teacher, rather than at a floor (the KL rises since `uct_c` 0.75 with the sharper prior; the prior's mass on the teacher's best moves counts, still rising for both sides at 785); **the dwarfs' step 0.3 → 0.2 decided at 845**, on 825's and 845's readings | user (Claude proposed the first; the user the stop more) | *The teacher's taper* |
| 2026-11-14 | **An exploiter kept for later, with its trigger**: a network trained only to beat one frozen network of ours, to find the blind spots self-play shares with itself; started at a plateau that the fresh network and the capacity test have not lifted (three stops in a row without a significant gain), at an earlier sign of a blind spot (a newer network losing to an older one), or once a second machine can run it beside the main line | user asked; Claude's criterion | *Deferred decisions* |
| 2026-11-15 | **Back to R8 from step 805**: F805 −5.08 (−6.82 to −3.33) against R8_805 over 80 pairs at `uct_c` 0.75, −4.83 at 2; R9_825, after one segment, −5.12 and −4.12 against R8_805, +0.75 and +0.57 against F805 (n.s.), its plasticity 0.93 → 1.43. R9 ended during step 826; R8 on from 806 with R9's stop protocol and R8's opponents (`~/thud-runs/r8_run_2026-11-15.sh`, made from `r9_run_2026-11-13.sh` by `make_r8b.py`; the teacher:5 gates by `t5_gates_2026-11-15.sh`). F805 fit its 877,039 positions less well than F565 its 880,688 (its policy loss 0.040 above its source's, F565's 0.010; the dwarfs' 0.059) — plausibly the narrower data since `uct_c` 0.75 (the openings, the targets' breadth) and the teacher's smaller share in the targets (0.3 against 0.5); not tested (a fresh network on 80 steps against one on 40 trained longer, ~7 hours each: only if a fresh network is tried again) | user (Claude proposed) | *Plasticity fixes* |
| 2026-11-15 | **No plasticity fix now; at a plateau, shrink and perturb first** (Ash and Adams, 2020: the weights scaled down, a little fresh initial noise added; among the strongest at keeping plasticity in Dohare et al., Nature 2024), a head reset second (the dead channels all in the heads, 15 of 705 at 805, none in the trunk; `az_restructure copy=not_policy` resets the policy head), distillation into a fresh network third (ITER, Igl et al., 2021: the fresh network learns the old one's outputs, not only the targets — at F805's weak point); ReDo (Sokar et al., 2023) left out (29 of 705 dormant, all in the heads). R8 not at a plateau yet: 805 its first segment without a gain (the rule: one more to confirm), its plasticity readings falling (1.92, 1.80, 1.53 at 765-805; the fresh control itself 0.40-0.66 between stops) | user (Claude proposed) | *Plasticity fixes* |
| 2026-11-16 | **R8 on a plateau at 825, its cause the targets**: a second segment without a gain against the previous network (R8_825 against R8_805 −1.30, −3.29 to +0.69, at `uct_c` 2; +0.62, −0.86 to +2.11, at 0.75; 805's −0.53 and −0.70) — a soft one: against R7_565 and R6_366 at both weights +1.3 to +2.4 each over R8_805's results, about +2 together, its interval touching 0; the network fits its targets (its KL above them flat, dwarfs 0.177 → 0.170, trolls 0.123 → 0.123) and its plasticity improves (1.53 → 1.40; a fresh network 0.49). The dwarfs' taper step still decided at 845 (the user: wait for the next stop); the next lever for the targets under discussion | user | the plateau rule |
| 2026-11-16 | **The taper's first signal replaced**: not the trend of the prior's mass on the teacher's best moves (the mixture's pull raises it whether the teacher is right or not; it measures the positional terms' favourite) but the network against its long search on the teacher's best-scored moves, paired, and the teacher at depths 6,6 as an outside judge where a top move lies outside the run's teacher's best — at every stop from 845 (`teacher_absorbed.py`, `teacher_judge_2026-11-16.sh`; `az_teacher_vs_search` prints the moves since); the trend a monitor only. At 825: the dwarfs' top move among the best as often as the long search's (+0.000, −0.060 to +0.060; 4 positions each way), the trolls' more often (+0.060, −0.020 to +0.140; 12 against 6); the judge (R8_825, the trainer paused 10 minutes): where the dwarfs' top move lies outside the depth-5 teacher's best (32 of 100 positions), the depth-6 teacher's best holds 78% of them against 43% for a random move outside (+0.356, +0.258 to +0.456) — the depth-5 objections mostly a horizon effect; the trolls' outside the depth-4 best 47% against 23% (+0.236, +0.103 to +0.383) | user (Claude proposed) | *Then taper the teacher* |
| 2026-11-21 | **The stops' probes reviewed for merging** (the user: can one run answer two questions, or a search run on answer a question about deepening, without distorting either?): **the judge in the stop's own probe** — its probe at the run's depths repeated the stop's teacher-against-search pass (the same 200 positions, the teacher's best moves alike in 200 of 200, the long search's top move in 197: run-to-run noise), so the judge now reads that pass as its SHALLOW, and the deeper teacher (6,6) is computed in the same pass (`az_teacher_vs_search judge_depths= judge_out=`) as its DEEP, both against the very same searches: ~26-32 minutes of probes a stop saved, from the 1005 stop (`r8_run_2026-11-21.sh`; its own probes kept as the fallback). **Not merged**: E1's surprise-against-random match inferred from the matches against low (test A's redo: correlated +0.36 by opening, so ±0.97 against ±0.85 direct; it runs once — the user: not worth it); a reference continued from a candidate's search (it would hold the candidate's visits), the 4,000 reference continued to 8,000 (it would inflate their stability reading), E1's arms as one replay (the deepened trees' carry-over is what E1 measures), E2 folded into E1 (another network, and one shared fine-tune would correlate the two verdicts). **Also from the 1005 stop** (the user): the training opponent's probe (its question settled 11-07) and the precision probe (97-98% at every stop since 10-19) retired (`OPPONENT_PROBE_ENDS`, `PRECISION_ENDS` empty; the regression gates skip the precision row then), the plasticity test kept at every stop; **the deepening's movement logged in the trainer** (#plan-surprise-search, step 5) | user (Claude proposed) | *Instrumentation* |
| 2026-11-21 | **`uct_c` 2 dropped at the stops from 1005** (the user; Claude proposed: at nine stops with both weights, 765-925, the match against the previous network never lost at either and the two never disagreed beyond the noise, so 2 never decided a gate; 0.75 is the run's own weight and the more sensitive to the dwarfs' narrowing): every match at 0.75 — `recipe_step_2026-11-16.py --uct 0.75` (the gate at 0.75 alone; both, its default, for the running script), hexparrot:3 and the finer teacher:5 at 0.75 with their gates' anchors replayed there once before E1 (`anchors_075` in `r8_run_2026-11-21.sh`: N161 against hexparrot:3, R8_665 against the finer teacher:5, seed 1 as at 2), the deeper teachers' matches at 0.75 too; ~22-25 minutes a stop. **The Elo chart keeps every network**: `elo_ratings.py` fits both weights jointly — a network at 0.75 a player of its own (`NAME@0.75`), joined through the bridges of 2026-11-13 (each landmark at 0.75 against itself at 2) and the matches at 0.75; a player without a network the same at both — the user's question: no assumption of equal Elo differences at both weights is needed (the links differ: R8_765 +6.97 a pair, R261 +1.02); `elo_ratings_test.py`; the chart's page with a series at 0.75 | user (Claude proposed) | *Instrumentation* |
| 2026-11-22 | **The deepening before the trolls' teacher at depth 5** (the user asked to move it earlier; Claude: possible, and the better order — the surprise search's measured gain, +0.96 in test A, against no gain ever shown for the trolls at depth 5, arm DS): **E1 at the 965 stop**, its selection on at 966, the trolls' teacher at depth 5 at the stop after it with E2 first (986; at 966 if E1 shows neither); E1 so measured with the trolls' teacher at depth 4 — its arms share the teacher, the interaction expected small. `r8_run_2026-11-17.sh` ended by hand while its trainer ran 946-965 (the trainer untouched), `r8_run_2026-11-21.sh` reordered and started to run the 965 stop, so **the 965 stop already at `uct_c` 0.75 alone** (the 2026-11-21 protocol, 40 steps early); E2 once (a rerun at every later stop found and fixed) | user (Claude agreed) | [detailed plan](#plan-surprise-search) |
| 2026-11-23 | **E1 at the 985 stop, everything after it 20 steps later** (superseded at 17:28 the same day: the headroom test there, E1 at 1005 — the row after the next): the 965 stop's E1 skipped by a bug in `r8_run_2026-11-21.sh` (with `nullglob`, `ls GLOB` without a match lists the current folder and succeeds: E1 counted as done, its decision read as ".", nothing set at 966 — the trolls' teacher at depth 5 neither), so steps 966-985 ran on the 946 recipe; `r8_run_2026-11-23.sh` fixes it (and the trainer's flag test, which pipefail failed on `--helpfull`'s exit status 1, and the fixed probe's networks, which asked for R8_985 at the 965 stop), tested on stand-ins with the old copy as the control, swapped in while the trainer ran on: E1 on R8_985, its selection or the trolls' teacher at depth 5 at 986, E2 at 1005 if the surprise search is set | Claude (a fix restoring the user's order; the user to veto) | [detailed plan](#plan-surprise-search) |
| 2026-11-23 | **Late sampling from 986; the finer teacher:5,6 and both capture probes at every stop** (the user: try late sampling — when?; build the stronger teacher:5,6 as the dwarfs' watch; a deeper judge once the dwarfs agree substantially less with the 6-ply one). Late sampling at 0.5 for plies 10-40, both sides, a gated step at the 985 stop (Claude's timing, for the user's veto: the otherwise unchanged segment, before the opponent's cut); teacher:5,6 at every stop (28 minutes) with an alert when R8's dwarfs score more than 2 points below the median of the three readings before; both capture probes at every stop on their frozen positions (the dwarfs' 264 at depth 6, an alert below 97% of the needed captures by the search — then depth 8 on the missed positions, ~30 minutes each, to tell outgrown from regressed; the trolls' 200 at depths 4 and 6, the taper's baselines). Not depth 7: it ends on the dwarfs' own move and favours quiet moves (at depth 5 192 positions need the capture, at 4 226, at 6 214). `r8_run_2026-11-23c.sh` | user, Claude (the timing) | [late sampling](#plan-late-sampling), [the taper](#plan-opponent-taper) |
| 2026-11-23 | **The headroom test at the 985 stop in E1's place; E1 at the 1005 stop** (E1 moved to the 1025 stop on 2026-11-24 with the changes 40 steps apart, two rows below; the user asked how to train the dwarfs more — per-side root noise, the trolls frozen for a while; Claude: the dwarfs already get half the positions and twice the simulations, against freezing on the main line — one network, so the trolls' half would drift and the dwarfs learn the frozen trolls — and for this test first; the user agreed and asked to hold E1 back, as it might be wanted for the dwarfs alone): R8_985 at 4x the budgets against 1x per side, against itself and R7_565, 40 pairs each, reported; nothing set at 986; `r8_run_2026-11-23b.sh` swapped in at 17:28 while the trainer ran step 985 | user (Claude proposed) | [detailed plan](#plan-headroom) |
| 2026-11-23 | **The tripwire's margin against the training opponent** (`collapse_tripwire.py`; the self-play margin only logged): it had stopped R8's trainer at step 983 (the dwarfs' self-play margin −11.2 against the baseline's −5.7, their breadth 21%) while the dwarfs' margin against the opponent held (−5.9 over 966-983 as over 946-965) and our trolls gained against the fixed opponents — the self-play margin measures the sides' difference, the opponent margin the dwarfs alone. The new margin's baseline steps 926-945 (−6.0; the opponent's trolls at depth 6 from 866 had moved it from −0.6), the breadth's unchanged; replayed: no stop on R8's log, a stop at 979 with the margin 6 points lower from 978 (the positive control). R8 resumed at 984 | user (Claude proposed) | [the tripwire](#plan-tripwire) |
| 2026-11-24 | **Recipe changes 40 steps apart, the stops every 20** (the user: a change shows in the network only with a delay, so overlapping changes cannot be told apart; Claude agreed: the buffer holds ~21 steps of positions — 458,752 against ~21,900 a step — and tree reuse's gains grew over 60 steps, +1.57, +2.75, +6.65 at the 945, 965 and 985 stops; the dwarfs' self-play margin since ~976, −9 → −14 by 995, is not attributable between tree reuse and late sampling): a change's first stop the safety check, its second the reading; a harmful change reverted at once; late sampling's segment 986-1025, the next change at 1026 at the earliest, the dwarfs' root noise at 1066 at the earliest; **E1 from the 1005 stop to the 1025 stop** (right before the slot it decides; ~7-8 hours not spent now); the queue re-ranked at the 1025 stop (`~/thud-runs/r8_run_2026-11-24.sh`, `SPACING`) | user | [the surprise search](#plan-surprise-search), *When* |
| 2026-11-24 | **The dwarfs' root noise measured before it is raised** ([detailed plan](#plan-dwarf-noise)): its cost in play at ε 0, 0.1 and 0.25 in self-play's conditions at the 1005 stop (`az_match` with late sampling and ε per player, new); no rule, the user decides | user | [the dwarfs' root noise](#plan-dwarf-noise) |
| 2026-11-24 | **New input planes measured before built** ([detailed plan](#plan-new-planes)): the dwarfs' losses classified by the candidate facts, then R8_985's trunk probed for the facts left; planes built and A/B-tested only for facts that matter and are not encoded; no full-width alpha-beta in a plane (a depth-5 search costs ~100-200 network evaluations a position) | user (Claude's candidates) | [new input planes](#plan-new-planes) |
| 2026-11-24 | **The 1026 fallback: the opponent's taper** (superseded 2026-11-25: the dwarfs' root noise first, the taper at 1066 — the row for 2026-11-25) — if E1 shows neither selection at the 1025 stop, both sides 0.3 → 0.1 at 1026 (indicated for both at 985; ~7% faster steps), the trolls' teacher at depth 5 after it at the next free stop (`~/thud-runs/r8_run_2026-11-24b.sh`, swapped in at 11:25) | user (Claude's proposal) | [the taper](#plan-opponent-taper) |
| 2026-11-24 | **The quiet-turn counter read as the turns left, capped at 100** (Claude's option 2 of three: the stops' matches at 100, the turns left, mixed limits in training): identical in self-play, so no retraining and no slot; in a 200-limit match the network had read half the real turns left; live in the stops' matches from the 1045 stop with one paired match | user | [new input planes](#plan-new-planes), the counter |
| 2026-11-24 | **The value head tested offline at the 1045 stop, four variants** ([detailed plan](#plan-value-head)): the control (its own head trained on), a fresh head of the same size, a wider one (32 filters, 128 units), ReDo on its dormant units; ~3.5-4 hours, the stop ~6-7 hours; a slot (1106 at the earliest) only if one fits clearly better, for the user | user | [the value head](#plan-value-head) |
| 2026-11-25 | **The dwarfs' root noise 0.1 → 0.25 first in the queue after E1** (the trolls' 0.1 kept): at 1026 if E1 shows neither selection (the taper then at 1066, the trolls' teacher at depth 5 after it), else at 1066 after the selection's step — Claude's proposal on the 1005 stop's measurement (0.25 − 0.1 +0.51, −1.93 to +2.95 points a battle: no cost) and the dwarfs' prior's breadth nearing the tripwire's stop (17% of its baseline at 1016, the stop below 15%); also E2 when due at a stop the spacing leaves without a change (24b's `next_step` returned before it) | user (Claude's proposal) | [the dwarfs' root noise](#plan-dwarf-noise), [the taper](#plan-opponent-taper) |
| 2026-11-27 | **800/400 waits for the plateau; E2 again there** (E2 at 1045: +2.77, +1.22 to +4.32, at equal steps): the user asked whether a gain in E2 could come from the run's other changes — no (Claude: a controlled comparison from one network on the same games), but at equal compute 800/400 must more than double the gain a step while 400/200 still gains ~+5 a segment; E2 runs again, once, at the stop that completes two stops in a row without a clear gain over the previous network (Claude's rule, the user agreed) | user (Claude's rule) | [detailed plan](#plan-surprise-search) |
| 2026-11-27 | **The exchange plane built though the trunk encodes it** (probe (b): AUC 0.972 against the input's 0.865): cheap, makes sure the network has it, may free capacity (the user; Claude agreed, the effect expected too small to measure); with any plane the long-move and trap facts warrant, in one network change at the queue's next free slot, 1186, gated, no A/B branch; built in a separate worktree. A fresh start, when one comes, as a pair with and without the new planes | user | [new input planes](#plan-new-planes) |
| 2026-11-27 | **The wide value head again at lower learning rates** (at 1045 it collapsed at 0.001; A, B and D: no variant clearly better than the control, ReDo level with it): A and C at 0.0003 and 0.0001 at the 1065 stop, offline | user (Claude proposed) | [the value head](#plan-value-head) |
| 2026-11-27 | **A ladder of frozen R8 networks for the ratings, from the 1085 stop** (the user asked for a better absolute reference than the teacher, >1,500 Elo below; the 11-13 answer — the finer teacher deeper — runs at every stop as 5,6, still swept, and 6,6 costs ~110 minutes): the stops' matches against R6_366 and R7_565 (swept 40-0, nothing to the fit) replaced by two rungs the current network beats in ~60-85% of pairs, first R8_1005 and R8_1045; a rung swept above ~90% of pairs dropped and a newer network frozen as the top rung; the same compute (the close match against R8_1025 ended first at 1045). The user's doubt: an ancestor shares our blind spots — so the ladder measures progress only, and the outside opponents (hexparrot, the teachers: their per-side margins, the dwarfs' watch) and the probes stay as the gap-finders; lost: the point margins against R6_366 and R7_565. **An exploiter** — a network trained only to beat a frozen R8 (AlphaStar's league exploiters, Vinyals et al., Nature 2019; the adversary that beat KataGo, Wang et al., ICML 2023) — put among the open levers | user (Claude proposed) | *Levers still open*; *Instrumentation* |
| 2026-11-27 | **An inexact alpha-beta shelved** (late-move reductions, null-move pruning, a quiescence search): not built now, the exact speed-ups first; kept because a new teacher or reference need only be frozen, not exact, and it is the only way to the dwarfs at depth 7 or beyond (exactly ~20 s a move); taken up only if shown significantly stronger than the exact teacher at equal time a move | user (Claude proposed) | *Levers still open*; [the alpha-beta plan](#plan-alphabeta-speed) |
| 2026-11-28 | **No value-head slot** (the 1065 stop: the wide head collapsed again at 0.0003 and was level with its control at 0.0001, +0.0002 and +0.0001, intervals across 0; at 1045 B, C and D no better than the control): the head's size and freshness are not what limits the value fit; R8's own head trained on fits ~7-10% better offline just by training longer | Claude (flagged); **confirmed by the user, 2026-11-29**: the value head not in the queue | [the value head](#plan-value-head) |
| 2026-11-29 | **The finer teacher at 6,6 at every stop, in place of 5,6, from the 1105 stop** (the 1085 stop: the 6,6 match took 24 minutes with the merged alpha-beta, 110 estimated on 11-13; the 5,6 match repeated the others game for game — R8's dwarfs' 40 games the 6,6 match's, its trolls' 40 teacher:5's — so 6,6 gives all of it plus the deeper dwarfs' half for ~5 minutes; the dwarfs' watch reads the same games): `~/thud-runs/r8_run_2026-11-29.sh`, `TEACHER56_MATCH` off | user (Claude proposed) | [the alpha-beta search](#plan-alphabeta-speed) |
| 2026-11-29 | **The long-move safety plane into the 1186 slot, with the exchange plane** (probe (c) at 1085: not encoded — R8_1085's torso 0.645 against an untrained network's 0.612 and the input's 0.604; step (a): long moves taken at once 2.2-2.7x as often, ~1-1.6 dwarfs a game); its encoding still to design (the fact a direction at the dwarf's square, the distances apart) | user ("something they should know for good play, and we can provide it easily") | [new input planes](#plan-new-planes) |
| 2026-11-29 | **Two more facts probed before any plane: threats a move ahead and the dwarfs' group sizes** (Claude's plane ideas 12 and 13: a quiet troll move that threatens a dwarf, by a shove, in a fork; groups of 3, 6, 12 or more), at the 1105 stop; a plane candidate only if not encoded, for 1186 if it reads by then | user (Claude proposed) | [new input planes](#plan-new-planes) |
| 2026-11-29 | **The finer teacher:6,7 once at the 1105 stop** (the teacher's trolls at depth 7, 2.2x depth 6's time; its dwarfs at 7 out of reach, ~12.7 s a move, and from 5 to 6 they moved R8's trolls by only 0.5 points); its time logged for whether it runs at every stop | Claude (flagged; the user asked whether depth 7 is feasible as a fixed reference) | [alpha-beta speed](#plan-alphabeta-speed) |
| 2026-11-30 | **The finer teacher:6,7 not at every stop; teacher:6 alone stays** (the 1105 stop: 29 minutes against 6's 26; R8's dwarfs −5.67 against its trolls at 7, −7.75 at 6 — the deeper trolls no harder for R8's dwarfs, one reading; its trolls' half the 6 match's games; replacing 6 would cost the dwarfs' watch its series at depth 6) | user (Claude's recommendation) | [alpha-beta speed](#plan-alphabeta-speed) |
| 2026-11-30 | **The threat planes into the 1186 slot: `dwarf_threat_next` and `dwarf_fork_next`**, with the exchange and long-move planes; not the shove or group facts (probe (d) at the 1105 stop); their cost per evaluation measured first | user (Claude's recommendation) | [new input planes](#plan-new-planes) |
| 2026-11-29 | **`uct_c` swept again, on R8_1105, tonight after E2** (R8 held ~1.5-3 hours before the segment to 1125): A at 0.5, 1, 2 against the run's 0.75 at 400/200, the targets offline, a second batch only if a weight beat 0.75, the bridge at the stops' 100 simulations, and a rule fixed beforehand; a candidate is a recipe change for the user's decision and slot (next free 1226) | user ("soon"); tonight rather than at the 1125 stop Claude's call, flagged | [the re-sweep](#plan-uct-resweep) |
| 2026-12-01 | **`uct_c` 0.5 from step 1226**: the re-sweep made 0.5 a candidate (+2.31, +0.48 to +4.14, over 80 pairs against 0.75, its targets no worse and sharper); 1226 the queue's next free slot after the trolls' teacher at depth 5 (1146) and the planes (1186). The budget check at the 1125 stop stands as the test — at or below 0 at 800/400, the question goes back to the user first. The stops at both weights for a bridge from 1245; the Elo fit and the tripwire's baseline made ready | user (Claude's recommendation) | [the re-sweep](#plan-uct-resweep), 5 |
| 2026-12-02 | **`uct_c` 0.5 at 1146 instead, the trolls' teacher at depth 5 out of the queue**: 0.5 has a measured gain (+2.31 at 400/200, +1.77 at 800/400), depth 5 none in three probes; R8 level with the previous network for three stops; 1146 the slot depth 5 held (SPACING after the taper at 1106). The stops' second round at 0.5 from 1165: the previous network, the rungs and the bridge (smaller than the 12-01 plan's every match). Depth 5 parked, not dropped (the user, the same day: in theory better, not worth a slot now) | user (Claude's recommendation) | [the re-sweep](#plan-uct-resweep), 5 |
| 2026-12-02 | **The opponent's cut 0.1 → 0 at 1186, the new input planes at 1226** (the order swapped): the taper's rule met at 1125 and 1145, the cut ready apart from the tripwire, whose margin against the opponent has no games at share 0 — now `--margin selfplay`, started fresh at the cut; the planes not yet built, so 1226 takes the time pressure off them | user (Claude's recommendation) | [the taper](#plan-opponent-taper), 4; [the planes](#plan-new-planes) |
| 2026-12-03 | **The searches' memory limit 128 → 256 MB with the opponent's cut at 1186**, in its gated step (one change for the spacing; neither set if its gates refuse): since `uct_c` 0.5 the dwarfs' largest tree reached the 128 MB limit (step 1168), the trolls pruning in 0.02% of their searches | user | [the taper](#plan-opponent-taper), 4 |
| 2026-12-03 | **The tactical planes' optimizer tested before the switch, at the 1205 stop** (the zero moments' steps up to ~6.6x the learning rate for the new channels, tested for one step only): four offline runs, a rule fixed beforehand; the switch at 1225 only on "ok", else the user decides | user (Claude proposed) | [#plan-planes-optimizer](#plan-planes-optimizer) |
| 2026-12-03 | **The Elo fit on the players the matches pin down** (`elo_ratings.py`): the prior of sd 1,000 about 0 on every player had pulled the top of the main line ~190 points down and its start ~820 up, and set the numbers of the players no match pins down (99 of 196: hexparrot, MCTS, alpha-beta, the deeper teachers, R191, N161, the experiments before run N); now only the anchor's strongly connected component of "scored against" is fitted, on its own matches (sd 10,000 only fixing the shift), the rest get no number, only the direction they are unbounded in; the chart from v17 | user (Claude proposed) | *Instrumentation* |
| 2026-12-03 | **The stops at `uct_c` 0.5 alone from the 1245 stop** (the 1225 stop the last at both weights): every match, the gates (their anchors replayed at 0.5 once), the ladder, the plateau rule, the recipe steps and the teacher against the search at 0.5; no round at 0.75, no bridge; ~50 minutes less a stop (the first one's anchors aside) | user | [the re-sweep](#plan-uct-resweep), 5 (g) |
| 2026-12-07 | **The gain rate and the planes' uptake at every stop; drastic changes wait for the uptake to level**: the plateau rule's single match against the previous network cannot show a gain of ~1 a segment, so every R8-against-R8 match of the last 100 steps is pooled into one rate with its interval (climbing, flat below 0.5, unclear); the tactical planes' policy effect traced at every stop, levelled when it rises by less than 10% over each of the last two segments (since 2026-12-12: each stop's latest rise below 10% at three stops in a row); growth and shrink and perturb not before the 1305 stop, decided at 1345 at the latest | user | [the gain rate](#plan-plateau-rate), [the new planes](#plan-new-planes) |
| 2026-12-07 | **The trolls' teacher's taper by a rule fixed beforehand** (no veto, the user, 2026-12-10), 0.1 a step on the 40-step grid, gated: the lower weight's target at least as close to the long search at both references at two stops in a row, the trolls' prior no sharper than their targets, the dwarfs' margin steady; held at 1285, so **0.3 → 0.2 from step 1286** (2026-12-08) | user (when), Claude (the rule; flagged) | [the trolls' taper](#plan-trolls-taper) |
| 2026-12-10 | **Growth waits for sustained stagnation, no deadline**: the gain rate's estimate below +0.5 a segment and not climbing at three stops in a row (60 steps), and the planes' uptake levelled (since 2026-12-12 also three stops in a row, below); the 1345 deadline dropped (R8 climbing at +0.93 a segment at 1325, the planes still rising) | user (the definition Claude's, for veto) | [the gain rate](#plan-plateau-rate) |
| 2026-12-12 | **The planes' uptake levelled only at three stops in a row**: each stop's latest rise (END−20 → END) below 10% at three stops in a row, in place of one stop's two rises (the rises jump around: 1345's +3% was followed by 1365's +16%); the first such stop 1385, so 1425 at the earliest | user ("3 or 4 stops"; Claude chose 3, for veto) | [the gain rate](#plan-plateau-rate) |
| 2026-12-13 | **R8 pauses after the 1445 stop to decide how it goes on** (R8 flat: the gain rate +0.32 at 1405, −0.12 at 1425, three level matches against the previous network in a row; the planes levelled at 1425): `r8_run_2026-12-11.sh` runs out there, the next copy not started. Claude's proposal, for the user's word: the capacity test agreed on 2026-11-13 with a shrink-and-perturb arm — R8_1425 as it is, shrunk and perturbed, grown to 64 x 6 and to 96 x 4, trained alike on the 1425 snapshot, scored on 1426-1445's positions, then matches; growth if the larger learns clearly better, shrink and perturb if it does as well, the search and the teacher if neither beats the plain network; **the user's order: doubling (E2 again) first, a shrink-and-perturb test second, the extended capacity test third** | user (the pause, the tests' order), Claude (the tests' design) | [the plateau tests](#plan-plateau-tests) |
| 2026-12-15 | **The exploiter at the end of R8's training, not at this plateau** (the user asked whether holes closed now could open again later, wasting the work): yes — AlphaStar keeps its exploiters in its league because fixed weaknesses return, and new adversaries beat KataGo again after its adversarial training (Tseng et al., 2024); an exploiter mostly buys robustness against play aimed at a network, which our matches and ratings barely measure, so it is unlikely to lift R8's plateau; it costs ~32 hours a 20 steps here (half of each game's searches the frozen opponent's, unrecorded). So: a final robustness pass at the end of training (or on a GPU beside the main line), built then; trigger (a) dropped. R8 goes on unchanged from 1446 (resumed 2026-12-15 after the plateau tests found no gain) | user (Claude agreed) | the exploiter's rows (*Levers still open*, *Deferred decisions*) |
| 2026-12-15 | **The machine switch prepared here first** (the user: the settings never tuned — root noise, the temperature, its drop — are swept only at a GPU's speed, so the switch should come within days; the steps revisited, and whatever can be prepared here done here, not in paid time): the target Lambda's GH200 (64 ARM cores, $2.59 an hour), the user's to confirm; found on the way — the setup would have installed a CPU-only LibTorch on it (`torch==2.10.0` from PyPI), so `2.10.0+cu128`, and `build-shared/` without OpenSpiel's LibTorch parts (byte for byte the same library), so that no CUDA toolkit is needed — both tested here the same evening; the image's Ubuntu 24.04 to test in a WSL distribution | user | [the machine switch](#plan-machine-switch) |
| 2026-12-17 | **No growth for now; the GPU switch postponed a few days** (the user: "let's keep the network as is for the moment"; the switch later, being busy to watch its details now): growth's two conditions met at 1445, 1465 and 1485, but [the plateau tests](#plan-plateau-tests) showed no gain from 64 x 6 or 96 x 4 at equal training; R8 trains on here at 64 x 4 meanwhile, and [the machine switch](#plan-machine-switch) stays prepared (code, tests, the provider's choice open) | user | [the plateau tests](#plan-plateau-tests); [the machine switch](#plan-machine-switch) |
| 2026-12-17 | **The stops' references revised** (the user asked whether they still give signal; Claude proposed, the user agreed): the rungs are the progress measure, the teachers and hexparrot regression alarms (flat while the rungs moved 7 points); from the 1525 stop the teacher:5 gate against R8_665 pooled over its two seeds and unpaired (five false alarms of fourteen), the rungs at 80 pairs, a third rung R8_1445; ~40 minutes more a stop | user | [the references](#plan-references) |
| 2026-12-18 | **The capacity probe, parts 1 and 2, built; R8 stopped for the user's trip** (the user, 2026-12-17/18: is the network or the data the limit? — "please build parts 1 and 2 now"; away with the laptop 12-18 09:00 to 12-20 23:00) | [the detailed plan](#plan-capacity-probe): part 1, `az_absorption`, runs in the trip's pause before 09:00 (`~/thud-runs/absorption_2026-12-18.sh`); part 2, `capacity_probe.sh`, for the first GPU session (here ~2-5 days with R8 paused). R8 stopped right after a learning step from 06:30 (`~/thud-runs/trip_stop_2026-12-18.sh`: a 62-hour pause would not hold — the trainer's 40-hour `timeout`, sleep on battery); restarted by hand after the trip. The reading's thresholds (0.01 nats) and part 1's networks Claude's, for the user's veto |
| 2026-12-27 | **Growth waits for the GPU** (the user, after the capacity probe read capacity: at 96 x 6 a step here ~2.55x as long, ~90 minutes, and the probe's 96 x 6 converged after ~25,000 batches, ~390 of R8's steps — months here before a gain could show): R8 trains on here at 64 x 4. On the GPU (Claude's proposal, not yet agreed in detail): R8 grown to 96 x 6 by `az_grow` (Net2Net, the function kept; not a fresh network — both of the probe's fresh networks stayed below R8_1545 against the yardstick), the network to grow chosen by a match of the live one against R8_1465 (the chart's top, within its noise), noise 0.01, a fresh Adam with a warm-up; a detailed plan before it is built | user | [the capacity probe](#plan-capacity-probe-cpu) |
| 2026-11-22 | **E1 redesigned before it ran: design (b)** (the user, from Claude's three: the first design's power too low — a gain of test A's +0.96 shown ~64% of the time, random against surprise unresolvable at ~2,600 pairs): two arms, low and surp, surp against low in three matches of 160 pairs pooled (480, ±0.47: ~98% at +0.96, ~52% at +0.48, false positives 2.5%), ~6.3 hours; the random arm dropped; not taken (c), 240 pairs pooled with test A's 160 (~3.7 hours, ~20% false positives if reuse took the whole gain). `r8_run_2026-11-21.sh` stopped while it waited, changed, started again | user (Claude proposed) | [detailed plan](#plan-surprise-search) |
| 2026-11-22 | **The training opponent's taper queued** (replaced the same evening, next row; the user asked why the opponent still had 30% after the teacher's taper — it was never tapered — and decided: the trolls' share 0.3 → 0.1 at the back of the queue, after the trolls' teacher at depth 5, with `az_capture_choice` on the network before it and at every stop after, beside the teacher:5 trolls gate; both sides to 0 later; a probe of the dwarfs' captures needed first). Claude: no full collapse expected (every collapse so far the dwarfs'), the risk the trolls forgetting to punish weaker dwarfs, which those two readings watch; no gain a stop could show. Measured after the decision: the trolls' cut makes a step ~2-3% slower, not faster (their positions against the opponent are cheaper than self-play's); the speed lies in the dwarfs' games (2x a self-play position's actor time) | user (Claude proposed the share per side and the readings) | [detailed plan](#plan-opponent-taper) |
| 2026-11-22 | **The training opponent: no cut of the trolls alone; both sides together once a cut is indicated for both** (the user, after the measurement: the trolls' cut alone ~2-3% slower; both sides 0.3 → 0.1 ~7% faster, then to 0; the share per side dropped, not needed). The indication (Claude's rule; the 1 point the user's, from Claude's offer): a side's margin against the opponent at least 1 point better than its self-play margin over a segment's games at two stops in a row, and its capture probe no worse than its baseline — the trolls' margins met (+28.6 against +7.6 at 965), the dwarfs' at 965 (−5.8 against −7.6) but not at 945 (−6.0 against −6.9): the 985 stop decides; the dwarfs' capture probe to be built by the 1005 stop (the user: not now) | user (Claude proposed the rule) | [detailed plan](#plan-opponent-taper) |
| 2026-11-16 | **The queue after the plateau at 825, one change a segment, each gated** (the user, from Claude's ranking; the gate: no loss against the previous network at either `uct_c`, the teacher:5 gates passed): **846** the dwarfs' taper by a rule fixed beforehand (`~/thud-runs/taper_845_2026-11-16.py`; the user: decide it yourself if the evidence is very strong, and say so loudly; 0 is fine): with no loss, the dwarfs not below their long search on the teacher's best, the judge above 0 and their teacher:5 gate passed — the weight 0 if the visits alone come at least as close to the long search as today's target under both references, else 0.2 if 0.2 does, else held for the user (on 825's readings: 0.2 — at `uct_c` 2 the target 0.023 closer than the visits); **866** the training opponent's trolls at depth 6 (`--alphabeta_depth=5,6`; our dwarfs −0.6 against its depth-5 trolls in the segment's games, −5.9 in self-play, −9.38 against depth-6 trolls; ~+10% a step, Claude's estimate); **886** the dwarfs' root noise (`player_policy_epsilon` 0,0.1 → 0.1,0.1; **it may need to go above 0.1**, the user, 2026-11-18: the dwarfs' prior narrowing to 32 and 29 effective moves at 850 and 860 against the baseline's 36, the first segment with their teacher at 0.2 — later runs and probes decide: the tripwire's breadth after 886, the stops' readings; AlphaZero's ε was 0.25) — both armed (`recipe_step_2026-11-16.py`, a key not yet in config.json looked for when due); **906** the untried-move reduction 0.05 if its confirmation showed it (the user, 2026-11-17: before the trolls' teacher; armed by `~/thud-runs/step906_2026-11-17.sh`) — **not shown** (04:39 on 11-18: the fresh 240 pairs −0.14, −0.87 to +0.59), so 906 free: **906 the dwarfs' teacher 0.2 → 0.1, then 0.1 → 0 at the next free stop** by a rule fixed beforehand (the decision log, 2026-11-18; first planned for 906: the trolls' teacher at depth 5, now after the taper — the noise first: cheap, and the deeper trolls' teacher without a target gain in three readings); **tree reuse** (`--tree_reuse`; on R8_825 the trolls' searches would start with 58% more visits, the dwarfs' 12%) once the detailed plan's test 6 is done and the user has approved its verdict (the user, 2026-11-16: not before it is properly tested, and after the other changes; first put at 866, moved the same evening; the trainer with it in place since 17:45 on 11-16, off — the segments before it its soak test), at **926** if approved by the 925 stop, else at the stop after the approval (it would have come before the trolls' teacher had 0.05 taken 906, the decision log, 2026-11-17); 906 onwards run by `~/thud-runs/r8_run_2026-11-17.sh` (written 2026-11-17, segments to 925-985; started by `r8_next_2026-11-17.sh` once `r8_run_2026-11-15.sh` has logged its 905 stop done): the steps armed for 905 allowed to finish, the dwarfs' teacher 0.2 → 0.1 at 906, from 925 on at each stop the queue's next step (`next_step`: tree reuse if approved — its settings in `~/thud-runs/tree_reuse_approved_R8.txt`, written only at the user's word — else the dwarfs' 0.1 → 0 if `~/thud-runs/taper_check_2026-11-18.py`'s rule holds, else the trolls' teacher; gated as every step, a step not set coming up again at the next stop), test 6 on R8_905 before step 906 with no trainer running, the teacher:5 gates and the judge built in, the opponent's probe at its own depths; then by the measurements — a search that goes on when surprised (if test A's redo shows it — **shown**, 2026-11-17: the surprised quarter +0.96, +0.14 to +1.77, the random one +0.39; deferred until tree reuse is on, the user, 2026-11-18: the gain may not pay for ~25% more search), the untried-move reduction (if its re-tune flags one) — by rules fixed before either result (Claude, 2026-11-17; the user agreed): the reduction flagged if a setting's 95% interval against 0.2 lies above 0 (three settings, so one may clear 0 by chance: a lower end below +1 confirmed on 80 more pairs with another seed before it is queued); the surprise search shown if surp_deep's interval against all_low lies above 0 and its margin is not below rand_deep's (the same cost; else the surprise pick adds nothing to random deepening, the caps set aside on 2026-11-01); all_deep alone above 0: deeper targets pay, 800/400 on every move stays queued; none above 0: deeper targets do not pay at 400/200 now; the probe on held-out games context only, as in 2026-10-31's test; decided by ~11-19 evening, when the run script from 906 is written, unless a result earns a place ahead of the queue (the reduction: none flagged at 845, 0.05 not shown on fresh openings, above); 800/400 after these or on a GPU; the value target with the search's value and auxiliary targets later. **After the 845 stop, R8 held ~17.5 hours** (from 11:13 on 11-17 to 04:39 on 11-18) for the reduction's re-tune, test A's redo at 400/200 (`measure_845_2026-11-16.sh`) and 0.05's confirmation (`confirm_red005_2026-11-17.sh`, itself paused 21:43-03:07 at the user's request) | user (Claude ranked) | *Levers still open* |
| 2026-11-17 | **The dwarfs' teacher 0.3 → 0.2 from step 846**, by the rule fixed beforehand (0 not taken: under the long search at `uct_c` 2 the visits alone clearly farther than the target, at 0.75 closer at 4,000 simulations, level at 8,000); **the taper's later steps judged by the long search at `uct_c` 0.75**, the run's own weight, not at 2; the teacher kept a little longer at 0.2 | user | *The teacher's taper* |
| 2026-11-17 | **Tree reuse before the trolls' teacher at depth 5**: with the reduction 0.05 at 906, reuse at 926 if the user approves test 6's verdict by the 925 stop, the trolls' teacher at 946 (without the approval at 926, reuse after it; 0.05 not shown: 906 then the trolls' teacher — since 2026-11-18 the dwarfs' 0.2 → 0.1 there, the trolls' teacher after the dwarfs' 0, the decision log) — reuse is free (the trolls' searches +58% visits, R8_825), the deeper trolls' teacher costs ~15-20% a step after three readings without a target gain, and its gain can be read again with reuse on; the noise (886) and 0.05 (906) stay before reuse, so that test 6 measures it with the recipe it trains with; `~/thud-runs/r8_run_2026-11-17.sh`'s `next_step` | user (Claude proposed) | *Levers still open* |
| 2026-11-18 | **Slimmer stops from 925** (`r8_run_2026-11-17.sh`; the stops to 905 stay as `r8_run_2026-11-15.sh` runs them): at `uct_c` 2 only the matches the gates read — against the previous network (recipe_step), hexparrot:3 (the regression gates) and the finer teacher:5 (the teacher:5 gates against R8_665's games at 2) — R6_366 and R7_565 at 0.75 alone; the long search at 0.75 alone (the taper's readings since 2026-11-17; `REF2_ENDS`); the finer teacher:5,6 match at every other stop (925, 965; `TEACHER56_ENDS`); the precision probe on the R6_366 match's games at 0.75. A stop took 2.5-4.5 hours (825, 845); ~1-2 hours saved, estimated, to be measured at 925 | user (Claude proposed) | the speed levers |
| 2026-11-18 | **The dwarfs' teacher tapered in two steps, after their root noise**: 0.2 → 0.1 at 906 (gated as every step), then 0.1 → 0 at the next free stop by a rule fixed before its readings (`~/thud-runs/taper_check_2026-11-18.py`): the dwarfs' target no closer to the long search at `uct_c` 0.75 than the visits alone (point estimates, the 845 rule's test) and — **since 2026-11-20** (the user agreed, Claude proposed) — their prior no sharper than their own targets at the stop (R8_END's policy entropy on the segment's dwarfs' positions at least the targets', the stop's "targets of steps to END" line) and their self-play margin less than 5 points below the tripwire's baseline; else the weight stays 0.1, asked again at the next stop. These replace the first version's floor, the prior at least 70% of the tripwire's baseline, which the taper itself rules out: the target's breadth is mostly the teacher's share (R8_885, the long search's probe at 0.75: the teacher 96 effective moves, the visits alone 8.6; the target 23.5 at 0.3, 17.7 at 0.2, 12.9 at 0.1), so the breadth, its baseline taken at 0.3, falls to ~45% at 0.1 by construction (62% at 0.2 already); a collapse shows instead as a prior sharper than its targets with a falling margin (run G). From 785 to 885 the dwarfs' prior stayed 0.14-0.18 nats broader than its targets. The user also kept 906's step (2026-11-20, asked whether to put it after tree reuse with more root noise: reuse adds ~12% to the dwarfs' searches, too little to change their breadth, and the noise from 886, not yet moving it, is read first at 905). Tree reuse keeps its place if approved (926 by the 925 stop; the dwarfs' 0 then at 946), the trolls' teacher at depth 5 after the dwarfs' 0. The 865 stop's reading: at 0.75 the target at 0.2 farther than the visits, +0.021 (+0.013 to +0.029), at 0.1 +0.006 (+0.002 to +0.010), at `uct_c` 2 0.2 −0.008 and 0.1 −0.015 (−0.020 to −0.010); the 845 rule would have taken 0 at once. Two steps (Claude proposed, the user agreed): 0.1 nearly free by the measure and its target still broader (13.8 effective moves against the visits' 9.2), while each step so far narrowed the dwarfs' prior (36 → 29 effective moves since 846) — a half step shows what the next costs; `r8_run_2026-11-17.sh`'s prologue and `next_step` | user (Claude proposed) | *The teacher's taper* |
| 2026-11-21 | **The surprise search: built, then measured before it is switched on** (the user: tests first; the kinds of selective deeper search against each other, e.g. random against surprise; the surprise search first, 800/400 on top later): `--deep_search=off|surprise|random`; E1 — low, a random quarter and the surprise quarter to 800/400, replayed with tree reuse, 160 pairs each, three matches — at the first stop after the queue (the dwarfs' teacher to 0, the trolls' teacher at depth 5) has landed and run 20 steps, the shown selection on at the next step by the rule fixed beforehand; E2 — 800/400 on top, 20 steps later, for the user to decide (it doubles a step's time) | user | [detailed plan](#plan-surprise-search) |
| 2026-11-04 | **The actors' seeding fixed** (twin actors: upstream seeds each actor from the clock alone and every search with 0; now the clock and the actor's number, the searches from the actor's generator — no recipe change); **R8 stopped at step 586 for the learning-rate sweep, run from after midnight once the laptop has had 15 minutes without input**, then R8 resumed with the fix | user (Claude proposed the fix) | *Levers still open*; *Tests* |

**Considered and set aside** (with the reason): the Python AlphaZero (a layout bug, and
slow; fallback note below); a 32 x 2 network (its convolutions see 11 x 11 squares);
two tree levels, move then capture (7% fewer head weights, an extra network call);
keeping every n-th position only (wastes two thirds of the searches; a large buffer is
the usual remedy); a 3 GB buffer now (network updates every 70 minutes to 4.7 hours);
resignation (fits margins badly).

**Why C++, not Python:**

- OpenSpiel's own docs: "The Python implementation uses one process per actor/evaluator,
  doesn't support batching for inference [...]. The C++ implementation, by contrast, uses
  threads, a shared cache, supports batched inference, and can do both inference and
  training on GPUs. As such the C++ implementation can take advantage of additional
  hardware and can train significantly faster." (`docs/alpha_zero.md:37-43`)
- Measured on Thud (`thud/experiments/az_speed.py`): OpenSpiel's Python AlphaZero search
  manages **12-24 simulations/s per process**, whatever the network's size, because its
  network costs 27-52 ms per position: upstream's `Model.inference` is never compiled — its
  `@jax.jit` is commented out as "much slower" (`model_linen.py:451`), plausibly because it
  wraps a function defined anew on every call, which recompiles. The Python search alone
  does 7,000-13,000 simulations/s; compiled once, the network takes 0.7-3.6 ms per position
  (resnets 32 x 2 to 128 x 6), and in compiled batches of 64, 0.07-0.68 ms.
- The Python models also convolve over the wrong axes (below); the C++ model reads the
  planes first, as OpenSpiel's observations are laid out (`alpha_zero_torch/model.cc:39`,
  `:82`).
- A GPU needs batched inference, which only the C++ version has — and the cloud phase is
  the one that matters for training.

**LibTorch on this ARM64 machine** (checked 2026-09-25; corrects the earlier assumption in
`CLAUDE.md`): PyTorch publishes no standalone LibTorch download for aarch64 Linux, but its
pip wheel `torch-2.10.0-cp314-cp314-manylinux_2_28_aarch64` (146 MB, the version OpenSpiel
pins for Python above 3.13, `python_extra_deps.sh:70`) contains LibTorch complete:
`libtorch.so`, `libtorch_cpu.so`, `libc10.so`, the C++ API headers, and
`share/cmake/Torch/TorchConfig.cmake` (`torch.utils.cmake_prefix_path`). It is built with
the C++11 string ABI (240 `__cxx11` symbols in `libc10.so`), as our clang build is.
OpenSpiel's CMake finds Torch with `find_package(Torch)` after appending its own download
folder to `CMAKE_PREFIX_PATH` (`open_spiel/CMakeLists.txt:255-258`), so the wheel's folder
can be passed in without editing upstream code. **Tried 2026-09-25, and it works**
unchanged: the C++ AlphaZero, its example programs and OpenSpiel's three LibTorch tests
build with LibTorch 2.10 from the wheel in 215 s, with no errors, no warnings and no patch
to upstream code (commands: `CLAUDE.md`, *Build and test*).

**Risks of the C++ route**, from its README: it "was a user contribution [...] and is not
regularly tested nor maintained by the core team [...] it may not build or work as
originally intended", and there are "known problems with the C++ PyTorch: inteferences
with pybind11 versions", with a workaround (OpenSpiel issue #966). OpenSpiel pins LibTorch
2.3.0 (`global_variables.sh:89`), while Python 3.14 has torch 2.10 and later only, so
LibTorch API changes may need small patches to upstream code — each with a §4(b) change
notice and listed in `CLAUDE.md`. **Neither risk has materialised** (2026-09-25): 2.10 needed
no patch, and `build-torch/` builds only the C++ targets we need; issue #966's pybind11
clash hits the Python bindings (`pyspiel`) in a LibTorch build, which we do not build
there — `pyspiel` keeps coming from `build/`. A full `make` in `build-torch/` was not tried.
One harmless runtime warning: PyTorch 2.10 deprecates the `uint8` legal-moves mask
(`kByte`, `vpnet.cc:183`, `:256`) that `torch::where` receives (`model.cc:210`, `:259`):
"where received a uint8 condition tensor".

**Time limit** (user: "a generous limit"): about two working sessions to get the C++
AlphaZero building on this machine and passing the tic-tac-toe control (step 4). Stop
earlier and ask the user if it needs LibTorch built from source, or more than small,
mechanical API-compatibility patches to upstream code. **Met 2026-09-25, within the
first session, with no patch at all.**

- [x] OpenSpiel's pinned JAX set in the venv (2026-09-25): needed by the Python route and
  its tests; numpy went from 2.5.3 to 2.3.5, because flax 0.12.3 requires numpy below 2.4.
- [x] Python AlphaZero control (2026-09-25): its model and evaluator tests pass, and its
  example trains on tic-tac-toe.
- [x] Install `torch==2.10.0` in the venv; build OpenSpiel with LibTorch and libnop in a
  separate `build-torch/` (Release), leaving `build/` and `build-release/` untouched
  (2026-09-25; libnop at `35e800d8`, as `install.sh` clones it).
- [x] Control (2026-09-25): OpenSpiel's LibTorch tests pass (`torch_integration_test`,
  `torch_model_test`, and `torch_vpnet_test`, which trains the resnet on all 4,520
  tic-tac-toe states and requires both losses below 0.1). Then `alpha_zero_torch_example`
  on tic-tac-toe with the Python example's settings (resnet 256 x 2, 40 simulations, 2,048
  new states per step, batches of 128, 2 actors, 2 evaluators; resignation off, as Python
  has none), 26 steps. It learns, much as the Python control did. That control was
  upstream's Python AlphaZero **unmodified, layout bug included**, which on tic-tac-toe
  probably costs little (not measured): the observation is (3, 3, 3)
  (`tic_tac_toe.h:154-155`), so the misread convolution still slides over a 3 x 3 grid with
  3 channels, and the centre window covers the whole board. So this shows that the C++
  pipeline learns. It neither measures the layout bug nor shows that the two separate
  implementations are equal:

  | | C++, step 1 → 17 → 26 | Python, step 1 → 17 |
  |---|---|---|
  | Policy / value loss | 1.56 / 0.47 → 1.27 / 0.07 → 0.95 / 0.05 | 1.53 / 0.23 → 1.03 / 0.03 |
  | Self-play draws | 41% → 51% → 83% | 42% → 80% |
  | Against MCTS, 40 / 126 / 400 simulations | −0.62 / −0.78 / −1.0 → +0.32 / +0.30 / +0.06 → +0.34 / +0.38 / +0.06 | about −0.5 each → +0.42 / +0.20 / +0.10 |
  | Against MCTS, 1,265 to 40,000 simulations | −1.0 → draws → draws | about −0.5 → draws |

  Against MCTS: mean result of the last 50 games per level, +1 a win. 21 minutes, **48 s
  per step against Python's 106 s** — training-bound (49 s per step for 64 batches, while
  the actors fill their queue in parallel), so this says little about Thud, where the
  search dominates: that is the throughput step.
- [x] Thud smoke test (2026-09-25): resnet 32 x 2, 50 simulations, 512 new states per
  step, 2 steps, 2 actors, 1 evaluator against MCTS with 50 simulations, resignation off.
  Everything works: games finish (self-play 114-230 moves, evaluation 110-296, far from
  the 800-turn limit),
  the learner trains (value loss 0.82 → 0.42), checkpoints and the replay buffer are
  written, the evaluator plays, and it exits cleanly. The trolls won all 10 self-play
  games by the full margin, and all 6 evaluation games whichever side AlphaZero took, so
  its average against MCTS was 0 — at this strength the side decides, which is why the
  evaluation is read per side. It was slow, 0.8 states/s (about 20 simulations/s per
  actor): see the throughput step.
- [x] **Thud layout control, C++ against Python** (user, 2026-09-25: compare fairly, with
  exactly the Python runs' parameters) — **passes, 2026-09-25: the C++ model reads Thud's
  board correctly.** `az_layout_probe.py`'s supervised task, trained with upstream's C++
  model, unmodified (`VPNetModel::Learn`), on exactly the Python runs' data and settings:
  `az_layout_probe.py --export` writes the random games (0-399 for training,
  10,000-10,099 for testing), checksums of the positions taken from them (every 7th turn),
  and each seed's batch order; the new `az_layout_probe.cc` replays the games with Thud's
  C++ code, stops unless its 20,036 + 4,816 positions reproduce the checksums (a
  tampered count and a tampered plane sum were both caught), and trains on the same
  batches in the same order — resnet 32 x 2, learning rate 1e-3, weight decay 1e-4,
  1,500 steps of 128, seeds 1-3. Built as OpenSpiel's `docs/library.md` describes, with no
  CMake change: `build-shared/libopen_spiel.so` plus upstream's `model.cc` and `vpnet.cc`
  compiled alongside (`thud/experiments/build_az_program.sh az_layout_probe`). On the
  held-out positions at step 1,500, mean of the seeds (range):

  | Task | Baseline | Python as is | Python planes last | **C++** |
  |---|---|---|---|---|
  | Dwarfs: is a hurl available? (value head) | 66.9% | 79.0% (77.4-81.0) | 98.0% (97.9-98.2) | **97.9%** (97.8-97.9) |
  | Trolls: is a capture available? (value head) | 91.8% | 91.2% (90.2-92.2) | 99.4% (99.3-99.5) | **99.0%** (98.0-99.5) |
  | Dwarfs: policy mass on hurls | 1.2% | 13.7% (9.5-16.0) | 68.1% (63.8-71.6) | **77.9%** (75.8-81.3) |

  The value heads match planes last step by step (the dwarfs' question at 97.4% by step
  500 in both). The C++ policy learns the hurls faster (47% at step 500, against 10% for
  planes last); the differences that cannot be matched without changing upstream code
  may explain it: the initialisation; the value loss (C++ `MSELoss`, `model.cc:353`;
  Python `optax.l2_loss`, which halves it, `model_linen.py:373`); the L2 term (C++
  `weight_decay * sum(w^2) / 2` over all but the biases, batch-norm scales included,
  `model.cc:356-373`; Python `weight_decay * sum(w^2)` without biases and batch norm,
  `model_linen.py:316-322`). Both runs dip on the trolls' question at step 1,250 (C++
  95.0%, planes last 97.7%), plausibly from the shared batch order. The trolls' policy
  scores about 99% everywhere, uninformative as before. Wall times are not comparable
  (different parallelism). There is no Python AlphaZero self-play run on Thud to compare
  against (too slow, above); for self-play the like-for-like comparison is the
  tic-tac-toe control.
- [x] **Throughput on this CPU — final report** (measured 2026-09-25 and -26): the
  numbers that decide the network size, the simulations and when to move to the cloud.

  **Bottom line.** Thud's search is network-bound, and batched inference is what makes
  this CPU usable: in the trainer itself, with the learner running, 100 simulations a
  move, a 32 x 2 network makes ~4,260 simulations/s (~550 games an hour), 64 x 4 ~1,710
  (~220 games an hour); a 128 x 6 network manages ~350 however it is run (~45 games an
  hour, benchmark only). This CPU suits small networks and small runs; anything larger
  belongs on a GPU.

  **How it was measured.**
  - The benchmark `thud/experiments/az_throughput.cc`, run by `az_throughput.sh`
    (sections 1-7), uses upstream's own pieces, unmodified: `MCTSBot` with PUCT as the
    actors use it, `VPNetEvaluator` with its shared cache (2^18 entries) and optional
    batching, and `VPNetModel`, freshly initialised (the speed does not depend on the
    weights). Each searcher plays its own random games and searches every third
    position, so no position repeats; 100 simulations a search. Rates are timed with a
    monotonic clock after a warm-up and split into two halves; that clock stops while the
    machine sleeps, so sleep cannot distort them.
  - The trainer (`alpha_zero_torch_example`, our flagfile, no evaluators, 8,192-position
    buffer used 4 times, learning every 2,048 new positions) was measured from its actors'
    logs, which record when each actor starts and when each game ends, with all its
    moves: moves per second per actor, averaged, times the number of actors. Not from the
    learner's steps, which see only whole games, in bursts. The trainer logs wall-clock
    time, so these runs need a machine that does not sleep: the final runs had sleep off
    and a pause detector alongside (wall clock against WSL's uptime every 10 s: no pause
    in 90 minutes).
  - Mains power, Windows power mode "best performance", 10 cores in WSL. Chess and
    Connect Four were measured alongside, as no published figures compare (the AlphaZero
    paper's are on TPUs with far larger networks).

  **Where the time goes: the network, and for Thud a large fixed cost per call.**

  | Network | Network alone, 1 thread, ms per position (one at a time / in batches of 64): Thud; chess; Connect Four | One search, 1 thread, simulations/s: Thud; chess; Connect Four |
  |---|---|---|
  | 32 x 2 | 5.5 / 0.63; 0.66 / 0.12; 0.18 / 0.06 | 180; 1,585; 10,400 |
  | 64 x 4 | 7.4 / 2.1; 1.2 / 0.51; 0.67 / 0.29 | 140; 835; 2,555 |
  | 128 x 6 | 14.9 / 9.3; 3.9 / 2.7; 3.1 / 1.6 | 65; 260; 450 |

  - Thud's search is almost all network time: 180 simulations/s is 5.6 ms each, one
    network call at a 15% cache-hit rate. The tree costs little despite ~200 legal moves.
  - One position at a time, Thud costs 8x chess with the small network but 4x with the
    large one; in batches of 64 the large network's ratio falls to 3.5x, the board-size
    ratio (225 against 64 squares). That fits a large fixed cost per call — plausibly
    the policy head's 450 x 19,800 weights, 35.6 MB read for every call — which batching
    spreads over the batch.
  - These are single-thread times, not comparable with `az_speed.py`'s Python figures
    (JAX used all cores).

  **Using all 10 cores.**
  - LibTorch's OpenMP backend gives every caller 10 threads, so several callers
    oversubscribe the cores: three searches at once ran at 16 simulations/s each by
    default and 128 each with `OMP_NUM_THREADS=1` (the smoke test's network, 50
    simulations, `alpha_zero_torch_game_example --verbose`).
  - Without batching, one thread per search: chess 64 x 4 grows from 835 to 4,816
    simulations/s at 10 searches (5.8x), Thud 64 x 4 from 140 to 620 (4.4x; 140, 267,
    427, 620 for 1, 2, 4, 10). Single 20 s runs showed dips (2 searches slower than 1)
    that 30 s reruns did not reproduce; their cause is unknown.
  - **Batched inference**: searchers hand their positions to inference threads, which
    evaluate up to a batch at once (waiting at most 1 ms for more,
    `vpevaluator.cc:127-134`). One configuration was best for all three sizes: 32
    searchers, batches of 32, 2 inference threads with `OMP_NUM_THREADS=4` — about 8
    cores on the network, 2 for the searches' tree work:

    | Network | Best without batching (10 searches) | Batched, 32 searchers, 2 x 4 threads | Gain |
    |---|---|---|---|
    | 32 x 2 | ~600 | 4,245 simulations/s | ~7x |
    | 64 x 4 | 620 | 1,690 | 2.7x |
    | 128 x 6 | 355 | ~350 (330-372 in every configuration) | none |

    All 10 cores on inference (2 x 5) halves it; 4 x 2 and 3 x 3 are slower; 48
    searchers add nothing steady. The large network gains nothing: batches cut its cost
    per position only from 14.9 to 9.3 ms, as its convolutions dominate.
  - No throttling: 10 searches for 5 minutes gave 569 and 592 simulations/s in the two
    halves.

  **In the trainer** (30 minutes each, 2026-09-26, no pauses):

  | Configuration | Games finished (20 logged actors) | Moves/s per actor (range) | Simulations/s | Benchmark |
  |---|---|---|---|---|
  | 64 x 4, batched: 32 actors, batches of 32, 2 x 4 threads | 59 | 0.534 (0.514-0.565) | 1,707 | 1,690 |
  | 64 x 4, unbatched: 10 actors, 1 thread each | 28 | 0.513 (0.502-0.530) | 513 | 620 |
  | 32 x 2, batched, as above | 154 | 1.331 (1.317-1.349) | 4,259 | 4,245 |

  - The batched benchmark carries over exactly, learner and all; unbatched loses ~17% to
    the learner, whose single thread takes a core (its steps took 51-139 s). In the
    trainer, batching gains 3.3x on 64 x 4.
  - The learner, per 1,024 positions: alone on 10 idle threads 0.54 s (32 x 2), 1.9 s
    (64 x 4), 14.9 s (128 x 6); in the batched trainer, beside the actors, ~0.9 s (32 x 2)
    and ~4 s (64 x 4) — its steps (up to 8 batches) took ~7 and ~32 s, against a new step
    every ~50 and ~120 s.
  - Inference batches averaged 24-29 of 32 (64 x 4) and 28-31 (32 x 2); cache hits
    12-28%. Self-play games ran 103-584 moves (medians 268-284).
  - One CPU reading during an earlier batched run showed only about half to two thirds of
    the CPU busy, yet the rate matched the benchmark: there may be headroom, not yet
    explored.
  - Stopping the trainer with SIGINT waits for every running game to finish, which takes
    minutes; killing it loses nothing but the games in progress.

  **What it means**, from the trainer's rates and ~275 moves a game:

  | Network | Positions per hour | Games per hour | Games per day |
  |---|---|---|---|
  | 32 x 2 | ~153,000 | ~550 | ~13,000 |
  | 64 x 4 | ~61,000 | ~220 | ~5,300 |
  | 128 x 6 (benchmark) | ~12,600 | ~45 | ~1,100 |

  AlphaZero's 800 simulations a move would cut these eightfold; game lengths will change
  as play improves.

  **Pitfalls met**, worth remembering:
  - **Sleep freezes WSL.** This laptop was set to sleep after 5 minutes without input
    even on mains power (the user set it to never on 2026-09-26). WSL's clocks stop
    meanwhile and the wall clock jumps on resume. Monotonic-clock measurements survive;
    wall-clock ones do not — a first trainer test lost ~39 and ~9 minutes to sleep, and
    only its pause-free games could be used (they agreed with the final numbers), and the
    benchmark follow-up's 82 minutes of wall time were probably mostly sleep, not the
    overrunning searches I first blamed. Detect pauses by comparing `/proc/uptime` with
    the wall clock.
  - Single short runs are noisy; slow configurations need windows long enough for several
    searches per searcher (the first 128 x 6 batched runs were not).
  - `alpha_zero_torch_example --verbose` prints nothing: the flag is never passed on.
  - `pkill -f`/`pgrep -f` with a pattern that also occurs in their own command line match
    themselves; use `-x` with the process name.

  **Still open:** whether the batched trainer's idle CPU can be used (more actors or
  inference threads, measured in the trainer); 128 x 6 was not run in the trainer.
- [ ] **First training runs on this CPU: 100 against 400 simulations a move** (user,
  2026-09-26), 64 x 4 (user), batched inference, our flagfile, equal machine time for
  both (for example 6 hours each: ~1,300 against ~330 games). Decided by **head-to-head
  matches** between the two final networks, in Thud's match format (pairs of battles with
  the sides swapped, margins summed), both searching with the same budget, ~50 matches to
  start, more until the interval on the summed margin excludes 0 — with
  `thud/experiments/az_match.cc` (written 2026-09-26; OpenSpiel's game example loads one
  network only; since 2026-09-27 built on our copy, `thud/az/build.sh
  thud/experiments/az_match.cc`, with `untried=` for the search's rule — its default,
  upstream's, reproduced 4 of 4 earlier pairs exactly, margins and game lengths): both battles of a pair start from the same few random moves, searches
  are deterministic, each network has its own batched evaluator. Controls: a network
  against itself gives exactly 0 for every pair (each pair's second battle replays the
  first with the roles swapped: equal lengths, opposite margins); two different networks
  give non-zero pairs (the clean run's network after 11 steps against its own start, 6
  pairs at 10 simulations: −6.3 points a pair, 95% interval −11.0 to −1.6 — too little to
  conclude anything). Since 2026-09-28 `sims_a` and `sims_b` give each network its own
  number of simulations (default `sims`; for the uneven match, stage 3b): with the
  defaults, and with both set to 100, it plays exactly the earlier binary's games (C
  step 16 against A step 14, 2 pairs), and a 400/100 match mirrors exactly when the
  networks swap, its games differing from the 100/100 ones. That which network gets
  which budget is right is read from the code; the uneven match, where the 400 side
  should win, shows it again. Since 2026-09-29 `untried_a` and `untried_b` give each
  network its own rule for untried moves (default `untried`), so that each can search
  with the rule it was trained with, and `progress=SECONDS` reports the simulations per
  second to stderr. Controls: with the defaults, with and without the reports, it plays
  exactly the earlier binary's games; C step 16 on the new rule against A step 14 on
  upstream's mirrors exactly when the networks swap, its games differing from the
  both-upstream ones; the summary records both rules. **Throughput tuning**
  (2026-09-29, `~/thud-runs/tune_az_match.sh`, 6 minutes per setting on Step 1's long
  games, other programs using ~1% of the machine; games are identical whatever the
  threads, batches and OMP settings — checked on the same pairs with 16 threads and OMP 4
  and with 2 threads and OMP 1): one process with 16 threads, batch 16, OMP 4 — the
  setting of every match so far — 1,315 / 1,367 simulations/s at the start / end; 32
  threads 1,619; **64 threads, batch 32, OMP 4: 1,923** (+43%, and still rising with
  threads); the same with 2 inference threads and OMP 2 1,816; 2 processes of 32 threads,
  OMP 2, 1,694; 3 processes of 20 threads 1,521 with OMP 2, **1,720 with OMP 1**. Whole
  matches averaged only ~1,050: threads idle at the end, when the last long pairs run
  alone. So: a match of 64+ pairs on its own with 64 threads, batch 32, OMP 4; smaller
  matches up to 3 at once with OMP 1 and threads = pairs, the next starting as soon as
  one finishes. Since 2026-09-29 (user: measure what the evaluation cache saves)
  `cache=ENTRIES` sets each evaluator's cache (0: none — our copy of the evaluator now
  builds no cache at size 0, where upstream's `LRUCache` keeps at least 4 entries) and
  `share=1` gives a network playing itself one evaluator for both sides, as in
  self-play; the progress reports and the summary count the requests for values and for
  move probabilities and the share the cache answered (our copy's `VPNetEvaluator`
  counts both kinds; the trainer logs them after every learning step). Controls: with the
  defaults it plays exactly the earlier games; with the cache off, the same games and no
  hits; with a shared evaluator, the same games as with two. First counts, C step 29
  against itself with the new rule, one pair: value requests answered by the cache 38.8%
  with two evaluators, **69.4% with one shared** — each side's search re-evaluates the
  positions the other side's just evaluated — and move-probability requests 100% either
  way (the second request of a position the search expands). C step 16 against A step
  14, both on upstream's rule: value requests 0.1%, move-probability requests 100%, but
  only 5,903 of them against 58,904 values: under that rule the searches spread and
  rarely expand a node. **What the cache is worth** (2026-09-29 23:29-23:59,
  `~/thud-runs/tune_cache.sh`: C step 29 against itself with the new rule, 64 threads,
  batch 32, OMP 4, 6 minutes per setting, alone): with one shared evaluator as in
  self-play and today's cache **3,275-3,538 simulations/s, without a cache 1,301 — the
  cache makes the search 2.6-2.7x faster**; two separate evaluators 2,105. Per 100
  simulations ~100 value requests (40-45% answered by the cache: positions the preceding
  searches of both sides evaluated) and ~48 move-probability requests (all answered).
  A 4x cache (1,048,576 entries) seemed to give +42% (4,783 simulations/s), but that was
  the test's own artifact: a network against itself replays each pair's first battle in
  the second, and from ~4 minutes on, when the first short battles ended, the larger
  cache still held them (its value hit rate jumped from ~45% to 69-81%, today's stayed
  at ~40%). Before any replay (90-240 s) the 4x cache ran 3,438 against 3,275-3,538: no
  gain, as expected. (Engine identity: `identity_test.cc` still passes with the
  counters, 12 of 12.) **In real self-play the value hits are fewer**: run D's trainer
  logs, steps 16-25 (2026-09-30), 13-22% of ~2.2-2.9 million value requests per step
  hit the cache (move-probability requests 100%) — root noise at every root, the sampled
  opening moves and 32 concurrent games make consecutive searches overlap less than in
  the noise-free match. These repeats cost no network call but still a simulation each;
  tree reuse would keep their statistics instead (*Changes to the search and trainer*,
  tree reuse, corrected accordingly).
  As diagnostics: the evaluation against MCTS **per side** (Phase 5: that opponent's
  strength differs greatly between dwarfs and trolls), as the share of games won and the
  mean margin; how widely both sides' searches spread their visits, and whether the
  dwarfs' policy sharpens (*Margins as the value target*, below), read from the saved
  replay buffers; the loss curves. OpenSpiel's evaluation does not record which side AlphaZero played
  (`EvalResults` averages per level only, `alpha_zero.cc:214-257`), but each evaluator
  log line pairs the game's returns (`Game N: Returns: r0 r1`) with AlphaZero's own
  (`AZ: a`), so its side is the player whose return is `a` — whenever the margin is not
  0; at 0 both sides scored 0 anyway.
  **Run A (100 simulations), 2026-09-26 19:49 to 2026-09-27 01:55** (`~/thud-runs/
  stage1_sims100/`): 6 hours of machine time without a pause, 16 learning steps
  (21,845 new positions each), 365,611 positions (~16.9 a second), 17 checkpoints.
  - Policy loss 4.78 → 4.09; value loss 0.03-0.32, rising while the games were close.
  - Self-play results swung: the trolls won 494 of 496 games in steps 1-6, the dwarfs
    137 of 256 in steps 7-9, the trolls 645 of 777 in steps 10-16; games got shorter
    late (~300 → 143 moves).
  - Searches (`buffer_stats.jsonl`): the dwarfs' stayed pure breadth throughout (95-99
    of 100 simulations on different moves); the trolls' narrowed to 2-3 moves (most
    visited ~0.7) while they won easily, and widened to 15-22 moves (~0.18) once games
    were close — the untried-move rule reacting to values near 0.
  - Evaluation against fixed MCTS (68 games, 5-6 per cell), mean margin for AlphaZero,
    first half → second half: as dwarfs −16.2 → +1.2 (MCTS 100 simulations), −20.9 →
    −1.2 (316), −23.2 → −7.4 (1,000); as trolls +13.5 → +26.7, +3.7 → +21.6, −9.2 →
    +15.0. Every cell improved.
  - Head-to-head (`az_match`, 100 simulations, 20 pairs, summed margin per pair for the
    final network): **against its untrained start +3.9** (95% interval +1.5 to +6.3; 11
    pairs won, 6 drawn, 3 lost; better on both sides by ~4 points); **against step 8
    −5.1** (−8.4 to −1.8; 2 won, 6 drawn, 12 lost; worse on both sides by ~2.5 points).
    So it learned, then its final network fell below step 8's — the learning curve
    (below) shows the fall came only at steps 15-16, after a steady rise to step 14.
    That is one of the triggers noted for the replay buffer (a newer network losing to an
    older one): with 65,536 positions (~240 games, the last ~3 learning steps' worth) the
    network trains only on its latest games. Other possible causes: the dwarfs'
    near-flat policy targets (breadth searches) — since tested: run C, which fixed them,
    did not collapse, and the 2x buffer alone (A2) changed less — and the noise of
    20-pair matches.
  - Because the networks rise and fall, one final checkpoint against another is a noisy
    comparison; so every network also plays a **common anchor**, run A's untrained start.

  **Run B (400 simulations), 2026-09-27 02:30 to 08:30** (`~/thud-runs/stage1_sims400/`):
  6 hours of machine time without a pause, **4 learning steps**, 88,078 positions (a
  quarter of run A's: with the default buffer a learning step needs 21,845 new
  positions). The trolls won all 339 self-play games. The dwarfs' searches, broad only at
  first (62 of 400 simulations on different moves with the untrained network), spread to
  220 of 400 moves (the most visited 3.8%) once the network judged the dwarfs lost — the
  same untried-move effect as at 100. Its evaluation against MCTS (25 games; opponents of
  400 to 4,000 simulations, so not comparable with run A's) was lost heavily as dwarfs.

  **Stage 1 result: at equal machine time, 100 simulations beat 400 — early in training.**
  All at 100 simulations, summed margin per pair for the first network named:

  | Match | Pairs | Margin per pair (95% interval) | Pairs won / drawn / lost |
  |---|---|---|---|
  | A final vs B final | 30 | **+2.9** (+1.5 to +4.2) | 15 / 14 / 1 |
  | A final vs the anchor (A's untrained start) | 20 | +3.9 (+1.5 to +6.3) | 11 / 6 / 3 |
  | B final vs the anchor | 20 | +1.9 (−4.2 to +8.1) | 10 / 3 / 7 |
  | A final vs A step 8 | 20 | −5.1 (−8.4 to −1.8) | 2 / 6 / 12 |

  Limits: the matches searched with 100 simulations, which may suit run A's network (a
  400-simulation match was planned, then dropped for the time being — user, 2026-09-29:
  3b's playout caps revisit the budget); run B learned only 4 times against 16; 6 hours
  is early training. In every match the dwarfs lost by 19-32 points whichever network
  played them: both sides improve slowly, and the trolls' side dominates the results.
  Stage 1's gate looked only half met at this point (A's step 8 beats its final); run A's
  learning curve, below, settled it: met (user confirmed).

  **Run A's learning curve (2026-09-27): it learned steadily, then its dwarf play
  collapsed in the last two steps.** Against the anchor (run A's untrained start), 100
  simulations, 20 pairs each, summed margin per pair:

  | Run A network | Against the anchor (95% interval) | Pairs won | As dwarfs | As trolls |
  |---|---|---|---|---|
  | step 8 | +18.9 (+15.8 to +22.1) | 20 of 20 | −4.0 | +22.9 |
  | step 12 | +23.1 (+19.0 to +27.2) | 20 of 20 | −2.3 | +25.4 |
  | step 14 | +26.1 (+23.0 to +29.3) | 20 of 20 | +0.1 | +26.0 |
  | step 16 (final) | +3.9 (+1.5 to +6.3) | 11 of 20 | −24.9 | +28.8 |

  "Final" really is step 16: the trainer saves `checkpoint--1` at every step next to the
  numbered one (`alpha_zero.cc:428-432`), and both were written at 01:37:01. So the rise
  is real and the collapse too — and it is **only the dwarfs' play**; the trolls' kept
  improving. A plausible mechanism, not proven: the trolls win (self-play in steps 15-16:
  260 of 285 games), the value network judges every dwarf position lost, the dwarfs'
  searches spread one visit per move, their moves are chosen by nearly equal one-ply
  values, they play worse, the trolls win more — the loop the user expected to keep the
  dwarfs' policy flat, and the one the value of untried moves (stage 3a) targets.
  Consequences: **stage 1's gate — learning works — is met** for steps 0-14; the
  collapse is the first problem for stage 3a to solve. **100 simulations beat 400 even
  more clearly** than the final-against-final match said: run B's final network scored
  +1.9 against the anchor, run A's from step 8 on +18.9 to +26.1. Run A2 (2x buffer)
  must run past A's step 16 (~5.8 hours, ~351,000 positions) to show whether a larger
  buffer prevents the collapse.

  **Run C (stage 3a: untried moves valued at the siblings' mean minus 0.2 × √(their
  prior mass)), 2026-09-27 20:31 to 2026-09-28 02:32** (`~/thud-runs/stage3a_sims100/`,
  our copy's `az_trainer`, run A's settings otherwise): 6 hours without a pause, 16
  learning steps, 352,553 positions (run A: 350,988). Its dwarf searches visited a median
  19 moves at every step (the most visited 13-32%), run A's 95-99 (1-3%). Policy loss
  4.77 → 4.05 (A: 4.78 → 4.09). Self-play stayed the trolls' (the dwarfs won at most 8
  games a step), without run A's swings. Matches, 100 simulations, 20 pairs, the
  searches using upstream's rule unless noted:

  | Match | Margin per pair (95% interval) | Pairs won / drawn / lost | First network as dwarfs / as trolls |
  |---|---|---|---|
  | C step 8 vs the anchor | +10.4 (+5.2 to +15.6) | 15 / 1 / 4 | +3.1 / +7.3 |
  | C step 12 vs the anchor | +43.5 (+40.0 to +46.9) | 20 / 0 / 0 | +19.9 / +23.6 |
  | C step 14 vs the anchor | +40.1 (+36.9 to +43.3) | 20 / 0 / 0 | +12.5 / +27.6 |
  | C step 16 vs the anchor | +46.4 (+42.8 to +50.0) | 20 / 0 / 0 | +21.6 / +24.8 |
  | C step 16 vs A step 16 (equal positions) | **+20.9** (+17.3 to +24.4) | 20 / 0 / 0 | −3.4 / +24.2 |
  | C step 16 vs A step 14 (A's best) | −1.2 (−6.6 to +4.1) | 6 / 2 / 12 | −2.4 / +1.1 |
  | the same, both searching with the new rule | +3.9 (−0.2 to +7.9) | 14 / 0 / 6 | −12.3 / +16.2 |

  **How sure** (the user asked, 2026-09-28): certain that the rule changes the search as
  intended (19 moves visited against 95-99, at every step); certain that C's final
  network is far stronger than A's final (+20.9, t-interval +17.0 to +24.7); **not shown**
  that C beats A's best checkpoint (−1.2, −6.9 to +4.4; with the new rule in both
  searches +3.9, −0.2 to +7.9 — first reported as +0.1 to +7.6 with the normal factor
  1.96, see below). And none of these intervals covers the variation between training
  runs: one run per rule cannot show that the rule trains better — run A's collapse may
  have been bad luck. The evidence is consistent with the rule and with its mechanism,
  and AlphaZero and KataGo both avoid valuing untried moves as even games, so it stays
  the default. **Run C resumed** (user, 2026-09-28 12:27) for another ~6 hours — does it
  keep improving without collapsing, and does resuming work in our copy (needed before
  growing the network) — as the baseline for stage 3b, then played against A's best in
  100 pairs (results below); replicates of runs A and C (6 hours each) would settle the
  causal question, and are skipped unless it matters.

  **Run C continued to step 29** (2026-09-28 12:27-18:28 and 2026-09-29 08:12-10:08, 12
  hours of machine time in all, 660,943 positions; resuming works in our copy): the
  dwarfs' searches narrowed further (a median 11 moves visited, the most visited 0.30 at
  step 29), and the dwarfs did worse in self-play (mean return target −0.13 at step 25,
  −0.40 at step 29). Matches, 100 simulations, upstream's rule in the searches:

  | Match | Pairs | Margin per pair (95% interval) | Pairs won / drawn / lost | C step 29 as dwarfs / as trolls |
  |---|---|---|---|---|
  | C step 29 vs A step 14 | 100 | **−11.5** (−13.1 to −9.9) | 3 / 2 / 95 | −20.0 / +8.5 (step 16: −2.4 / +1.1) |
  | C step 29 vs C step 16 | 40 | +1.1 (−1.9 to +4.0) | 20 / 0 / 20 | +5.5 / −4.5 |
  | C step 29 vs the anchor | 20 | +21.2 (+16.6 to +25.7) | 19 / 1 / 0 | −4.5 / +25.7 (step 16: +21.6 / +24.8) |

  Step 29 is even with step 16 head-to-head and plays the trolls as well or better, but
  its dwarf play fell far against the networks trained with upstream's rule — against A
  step 14's trolls −20.0 (step 16: −2.4), against the untrained anchor's −4.5 (+21.6; the
  games lasted a median 395 moves, step 16's 131) — while against C step 16's trolls its
  dwarfs won by 5.5: not transitive. Two readings (settled below — as trained, a drift; the
  quick measurement: forgetting in the dwarfs' move probabilities): (a) **forgetting** — its
  dwarfs play well against the trolls they train against and lost what beat other trolls
  (the buffer holds ~3 learning steps; if so, the buffer's "newer network losing"
  trigger — pronounced here, not yet shown persistent); (b) **the evaluation** —
  upstream's rule spreads a side's search when the network judges that side losing.
  **Checked 2026-09-29** (`untried_move_test`, 3 self-play games per network with
  upstream's rule, 100 simulations; `~/thud-runs/stage1_matches/untried_check_C_step*.txt`):
  under upstream's rule the dwarfs' searches spread for **both** — step 16 a median 99
  moves visited (15 dwarf positions; its games were short), step 29 76 (87) — against 15
  and 9 under the new rule; the trolls' 11 for both under upstream's rule (12 and 18 under
  the new one). So step 29 does not lose because
  its searches spread where step 16's did not. But in these matches neither plays the
  dwarfs as trained: with nearly every move visited once, the search picks, among the
  ~100 moves the policy ranks highest, the one whose single evaluation is best
  (`CompareFinal`: visits, then total value) — a test of the value head one move ahead,
  not of the policy with its own search. The drop may lie there (forgetting in the value
  head, or values that no longer separate dwarf moves). The decisive measurement is the match
  against A step 14 with the new rule in both searches (backlog, user 2026-09-29);
  fairer still, each network searching with its own training rule (`az_match` has one
  `untried` for both). The user's
  hypothesis (2026-09-29) that dwarf play is harder to learn — the trolls start in lines
  of three around the Thudstone and can shove at once, the dwarfs must first line up
  towards a troll; they have 4-9x the moves; plain MCTS dwarfs need deep searches
  (Phase 5) — fits the trolls' faster start and the self-play results, but not a
  decline against fixed opponents.

  **The plan** (user, 2026-09-29: verify the rule and solve the dwarf collapse). Run A's
  collapse is certain — A was evaluated as trained. Run C's decline was seen only in
  matches where its dwarfs did not play as trained. **Step 1 — every network as
  trained** (`~/thud-runs/step1_as_trained.sh`, ~3.5 hours): C's networks search with
  the new rule, A's and the anchor with upstream's (`az_match`'s `untried_a`/`untried_b`),
  the decisive matches first — C29 against C16 (40 pairs), C16 and C29 against the
  anchor (20 each) — then C8, C12, C20, C24 against the anchor and C29 against A14 (60
  pairs). If C's dwarfs hold up, the rule prevented the collapse for about twice as many
  positions as run A lasted (~640,000 against ~330,000): 3a confirmed, and the per-side
  curve against the anchor becomes a health measurement at the end of every run. **Step 2,
  only if they decline as trained:** the replay buffer as the second cause — our buffer
  holds 65,536 positions, ~200-300 games, where AlphaGo Zero trained on its most recent
  500,000 games; run A2 (2x) had not collapsed where A did (weak); C29's results do not
  line up, a typical sign of a network specialising against its current opponent.
  First, optionally, ~10 minutes: does C29 predict older archived positions worse than
  C16 (the signature of forgetting)? Then a branch from C's last healthy checkpoint with
  a 4x buffer, trained to C29's number of positions and evaluated as in Step 1. Our copy
  must first learn to resume with a different buffer size (upstream's `LoadBuffer`
  refuses one), and the buffer size also sets how often the network learns (every
  `replay_buffer_size / replay_buffer_reuse` new positions) and how much work each
  learning step does (`replay_buffer.Size() / train_batch_size` batches,
  `alpha_zero.cc:425`), so that ratio is chosen deliberately. **Chosen: option C**
  (2026-09-30, user: the quick measurement first, then option C if warranted): our copy trains
  a fixed 64 batches per learning step (C's amount) drawn from the larger buffer, with
  C's cadence (a step every 21,845 new positions) — so only the memory changes, from ~3
  learning steps of games to ~12, and each position is still trained on ~3 times. (Option
  A, upstream with `replay_buffer_reuse` 3: updates 4x rarer; option B, reuse 12: 4x the
  training work and each position 12 times.) Its new setting, and the new meaning of the
  old ones, are to be revisited later (*Settings to determine*, 7). If the buffer does not fix
  it: the value targets (the dwarfs' are nearly all losses) or the asymmetry hypothesis.

  **Step 1's results** (2026-09-29 19:21-23:25, `step1_as_trained.sh`, each network as
  trained; 95% intervals):

  | Match | Pairs | Per pair | Won / drawn / lost | C as dwarfs / as trolls |
  |---|---|---|---|---|
  | C step 8 vs the anchor | 20 | +19.9 (+14.1 to +25.6) | 20 / 0 / 0 | +4.0 / +15.8 |
  | C step 12 vs the anchor | 20 | +30.9 (+26.9 to +35.0) | 20 / 0 / 0 | +2.4 / +28.6 |
  | C step 16 vs the anchor | 20 | +36.2 (+31.8 to +40.7) | 20 / 0 / 0 | **+9.5** / +26.8 |
  | C step 20 vs the anchor | 20 | +29.9 (+24.7 to +35.0) | 20 / 0 / 0 | +3.2 / +26.6 |
  | C step 24 vs the anchor | 20 | +29.3 (+26.0 to +32.6) | 20 / 0 / 0 | +0.9 / +28.4 |
  | C step 29 vs the anchor | 20 | +25.9 (+22.6 to +29.1) | 20 / 0 / 0 | **−0.6** / +26.4 |
  | C step 29 vs C step 16 | 40 | **+4.1** (+0.9 to +7.3) | 26 / 2 / 12 | +2.4 / +1.7 |
  | C step 29 vs A step 14 | 60 | **−8.5** (−10.9 to −6.2) | 9 / 1 / 50 | −16.8 / +8.3 |

  - **No collapse like run A's**: C's dwarfs never fall below −0.6 against the anchor
    (A step 16's: −24.9).
  - **But C drifted from step 16 on**: it beats step 16 head-to-head on both sides, yet
    its dwarfs lost 10.1 points against the anchor (95% −15.3 to −4.8, p = 0.001; the
    trolls −0.4, p = 0.80), and it loses clearly to A step 14, which step 16 had been
    even with (−1.2 with upstream's rule in both searches, +3.9 with the new one). Better
    against itself, worse against others: the signature of specialising on its own play
    (forgetting). By the rule above, **Step 2 is indicated** (the user decides).
  - The old evaluation exaggerated the decline (with upstream's rule C's dwarfs fell 26
    points against the anchor, as trained 10).
  - **The dwarfs' move probabilities look like their weak point**: C step 16's dwarfs beat
    the anchor by +9.5 as trained but by +21.6 when upstream's rule spread their search
    over ~99 moves and picked by one evaluation each — the value head judges dwarf moves
    better than the policy's focused search does. That speaks for playout caps (3b) and
    the convolutional policy head (5), which both aim at policy learning.
  - Stage 3a in the narrow sense holds: the rule prevents run A's collapse. Training with
    it has not produced a network better than A's best.

  **The quick forgetting measurement** (2026-09-30, `thud/experiments/az_forgetting.cc`, 3.5
  minutes; `~/thud-runs/stage1_matches/forgetting_2026-09-30.jsonl`): the same 4,096
  positions from each of C's archives (steps N-2..N for N = 3, 6, ..., 30), and for C's
  networks 0, 8, 12, 16, 20, 24, 29, per side, the value error against the game's
  margin, the move-probability loss against the visit counts (the trainer's losses)
  and how often the network's likeliest move is the most visited. Compare within an
  archive: across archives the targets sharpen, so the losses fall anyway. Control: in
  each archive the network trained most recently on it fits it best (C8 on 9, C12 on 12,
  C16 on 15, C20 on 21, C24 on 24, C29 on 30), and the untrained network worst. Values:
  no forgetting — C29 even predicts the old outcomes slightly better than C16-C24. **The
  dwarfs' move probabilities: strong drift, the trolls' hardly** — on archives 18 and 21
  C29's dwarf loss is 6.57 and 5.63 where C16-C24 had 4.46-5.03, on the oldest (3) 8.03,
  worse than the untrained network's near-uniform 5.44, while on the newest (30) it is
  the best of all (2.51); for the trolls C29 is only 0.1-0.2 worse than earlier networks
  on old archives. Most of it between steps 24 and 29 (archive 18: 5.03 → 6.57). C29's
  dwarf policy has narrowed onto a repertoire for its own current games, giving
  near-zero probability to moves earlier searches found worth visiting — consistent with
  its dwarfs losing to unfamiliar trolls in Step 1. Caveat: old targets come from weaker
  searches, so some disagreement is improvement; dwarf-only, this large and this abrupt,
  it reads as forgetting. **Step 2 started** (Claude, on the user's green light).

  **Step 2: run D** (2026-09-30, `~/thud-runs/step2_buffer4x.sh`, `~/thud-runs/
  stage2_buffer4x/`): run C branched at **step 15** — not 16, because C's archives 6, 9,
  12 and 15 hold exactly the positions of steps 4-15, what a 4x buffer holds at step 15 —
  with option C: `replay_buffer_size` 262,144, `replay_buffer_reuse` 12 (a learning step
  every 21,845 new positions, as in C) and `learner_batches` 64 (as in C; new in our
  copy's trainer, 0 = upstream's one pass over the buffer), to `max_steps` 29 (C's number
  of positions, ~636,000). Its buffer starts full: `thud/experiments/az_merge_buffers.cc`
  wrote the four archives, each in the order its positions were added, into one file of
  262,144 that upstream's `LoadBuffer` accepts, and read it back — 262,144 positions, all
  distinct, exactly the archived ones. (The archives miss ~0.6% of positions: the
  archiver copies a few hundred positions after each third step; e.g. 378 between
  archives 6 and 9.) Then, each network as trained: D29 against C29 (40 pairs), the
  anchor (20), A14 (60), C16 (40), D20 and D24 against the anchor (20 each), and the
  forgetting measurement of D's networks on C's archives. If D's dwarfs keep their repertoire
  and D beats C29 without losing to A14, forgetting was the cause.

  **Run D's results** (2026-09-30: steps 16-29 from 02:57, frozen 07:40-10:48 by a
  battery freeze, stopped at 10:54 with the Claude Code session that had started it,
  resumed detached at 14:43, step 29 at ~16:40; matches until 19:41, each network as
  trained):

  | Match | Pairs | Per pair (95%) | Won / drawn / lost | D as dwarfs / as trolls |
  |---|---|---|---|---|
  | D29 vs C29 | 40 | **+7.3** (+4.1 to +10.5) | 30 / 3 / 7 | +0.8 / +6.5 |
  | D29 vs C16 | 40 | **+8.4** (+5.1 to +11.8) | 32 / 1 / 7 | +7.5 / +0.9 |
  | D29 vs A14 | 60 | −5.4 (−8.1 to −2.7) | 20 / 4 / 36 | −12.4 / +7.0 |
  | D20 vs the anchor | 20 | +37.5 (+33.0 to +42.0) | 20 / 0 / 0 | +11.7 / +25.8 |
  | D24 vs the anchor | 20 | +33.9 (+29.0 to +38.7) | 20 / 0 / 0 | +8.1 / +25.8 |
  | D29 vs the anchor | 20 | +28.1 (+23.9 to +32.3) | 20 / 0 / 0 | +3.2 / +24.9 |

  - **The longer memory stops the dwarfs' policy from forgetting** (the forgetting
    measurement of D16-D29 on C's archives, same positions): D29's dwarf move-probability loss
    on archives 3, 18 and 21 is 5.74, 4.89 and 4.48, C16's level (5.73, 4.90, 4.58), where
    C29 had 8.03, 6.57 and 5.63; D's dwarf policy is also less peaked (its likeliest move
    is the most visited in 65% of archive 30's dwarf positions, C29's 88%). The trolls'
    and the values' numbers are much as in C.
  - **D is the strongest network of the C/D family**: D29 beats C29 by +7.3 and C16 by
    +8.4 (C29 beat C16 by +4.1); its dwarfs score +7.5 against C16's trolls.
  - **Against fixed opponents (other runs' networks) D is better than C but still declines**: against
    A14 −5.4 (C29: −8.5); its dwarfs against the anchor fall from +11.7 at step 20 to +3.2
    at step 29 (C: +3.2, +0.9, −0.6 at steps 20, 24, 29; D29 minus C29 +3.8, p = 0.07);
    the trolls stay at +25-26 in both runs.
  - Reading: forgetting was a real cause — the longer memory removes the policy's
    narrowing and makes a stronger network — but not the only one: D's dwarfs slip
    against the anchor without their policy narrowing (perhaps a cautious style learned
    against strong trolls, which exploits random ones less and need not cost strength),
    and the gap to A14 remains. By the rule above: D's dwarfs keep their repertoire and D
    beats C29, but D still loses to A14 — forgetting explains part, not all.
  - Still open (Step 1): C's dwarfs played better with a broad search picking by one
    evaluation per move than with their policy's focused one — their move probabilities
    remain the weak point, which playout caps (3b) and the convolutional policy head (5)
    address.

  **Run E** (2026-10-01, `~/thud-runs/stage3b_E.sh`, `~/thud-runs/stage3b_E_7x/`): run D
  continued from step 29 with a **7x memory** — 458,752 positions, `replay_buffer_reuse`
  21 (C's and D's cadence), `learner_batches` 64 — pre-filled with the newest positions of
  D's lineage (C's steps 7-15 and D's 16-29; `az_merge_buffers` now skips duplicates: D's
  archive 27 and final buffer overlap by 218,061), no playout caps, 6 hours of machine
  time from 13:17. It is stage 3b's control arm: run F starts from the same state
  (`replay_buffer_start.data`, D's checkpoint 29) with playout caps for the same machine
  time; 7x is common to both (the user, 2026-10-01: adopt it as the baseline rather than
  test it against 4x). The trainer runs at normal priority, other work at nice 19, and
  a load monitor (`load.log`) records the CPU the rest of the machine takes. The laptop
  slept on battery at ~15:12 (Windows logged nothing until "Wake from sleep detected" at
  16:43) and WSL restarted on waking, ending E after step 32 (checkpoint 32; the buffer
  after step 33's games was saved complete at 15:09) with 6,919 s of its 21,600 s used;
  resumed at 17:54 for the remaining 14,681 s (`stage3b_E_resume.sh`), its step 33
  learning from slightly more new games than usual. Without the buffer watcher from then
  on: it loaded a second 4.4 GB copy after every step, ~12 GB of WSL's 15 with the
  trainer's ~7 — not the cause (a memory kill ends single processes, not WSL), but too
  close; the statistics can be computed afterwards from the saved buffers. **Finished**
  at 21:59 at step 44 (its time budget, no pause since the resume; ~11 learning steps in
  6 hours of machine time, as expected).

  **Run E's results** (2026-10-02 00:45-03:27, `~/thud-runs/stage3b_E_eval.sh`, each
  network as trained; per-side intervals 95%, side differences by Welch's t-test):

  | Match | Pairs | Per pair (95%) | Won / drawn / lost | E as dwarfs / as trolls |
  |---|---|---|---|---|
  | E44 vs D29 | 40 | **+9.7** (+6.6 to +12.9) | 33 / 2 / 5 | +8.1 / +1.7 |
  | E44 vs A14 | 60 | −3.5 (−5.7 to −1.3) | 22 / 6 / 32 | −13.7 / +10.1 |
  | E36 vs the anchor | 20 | +30.6 (+26.6 to +34.5) | 20 / 0 / 0 | +4.6 / +26.0 |
  | E40 vs the anchor | 20 | +31.1 (+27.6 to +34.5) | 20 / 0 / 0 | +3.5 / +27.6 |
  | E44 vs the anchor | 20 | **+37.7** (+34.0 to +41.3) | 20 / 0 / 0 | +8.7 / +29.0 |

  - **E keeps improving**: E44 beats D29 by +9.7 (D29 had beaten C29 by +7.3), the gain
    mostly on the dwarf side (E's dwarfs +8.1 against D's trolls, D's −1.7 against E's).
  - **The dwarfs' slip against the anchor reversed, late**: +8.7 at step 44 against
    D29's +3.2 (p = 0.03), back at D20's +11.7 and C16's +9.5 (neither difference
    significant); E36 and E40 were still at D29's level (+4.6, +3.5), so the recovery
    came in the last steps — with 20 pairs, one reading. The trolls +29.0, the best yet
    (D29 +24.9, p = 0.005).
  - **A14 still wins, by less**: −3.5 (D29 −5.4, C29 −8.5); E44 minus D29 +1.9 (p =
    0.29, not significant) — E's trolls better (+10.1 against D29's +7.0, p = 0.04), its
    dwarfs not (−13.7 against −12.4).
  - **No forgetting** (`az_forgetting`, E33-E44 on C's archives, the same positions as
    before; `forgetting_E_2026-10-02.jsonl`): E44's dwarf move-probability loss on
    archives 18 and 21 is 4.96 and 4.48 (D29 4.89, 4.48; C29 6.57, 5.63); on the oldest
    archives (3-12, positions E's buffer no longer holds) a slow rise of ~0.2 over 11
    steps (archive 3: 5.74 → 5.97; C29 had 8.03); its likeliest dwarf move is the most
    visited in 64% of archive 30's positions (D29 65%, C29 88%). Trolls and values much
    as D29.
  - Reading: the 7x memory continues D's trend without its slip — the strongest network
    so far, still behind A14. What is left of A14's edge is on the dwarf side.

  **Match intervals until 2026-09-28 used the normal factor 1.96**; with 20 pairs Student's
  t (2.09 for 19 degrees of freedom) is right, about 7% wider. `az_match` uses t since.
  Recomputed: C step 16 against A step 16 +17.0 to +24.7; against the anchor +42.5 to
  +50.3; A step 14 against the anchor +22.8 to +29.5. No conclusion changed except that
  the new-rule match against A's best is no longer significant.
  Against the anchor C scored far more than A's best (+46 against +26) yet only matched it
  head-to-head: the anchor measures how badly a network beats an untrained one, which
  stops ranking strong networks — head-to-head matches are the measure between them.
  One run each: the regression might also have been avoided by chance.

  **Run A2 (2x buffer) resumed, 2026-09-28 04:35 to 07:16** with upstream's trainer from
  its `config.json`: it continued at step 6 from 263,020 positions with the full buffer
  and the latest model loaded — **resuming works** — to step 8 (step 9 was cut off by the
  time limit); no pause. Against the anchor: step 5 (219,092 positions) +9.4 (+5.5 to
  +13.4), step 8 (350,867) +16.6 (+11.5 to +21.7; as dwarfs −13.2, as trolls +29.8). At
  equal positions run A scored +18.9 at 176,000 and +23.1 at 264,000, but +3.9 at 351,000
  (the collapse). So the 2x buffer learned more slowly, and did not collapse by 351,000;
  one run, so weak evidence that the buffer helps stability — the untried-move rule
  changed far more.

- [ ] Cloud GPU (x86 + NVIDIA): OpenSpiel's documented setup, whose default LibTorch
  download is the CUDA build (`global_variables.sh:89`). Or ARM + NVIDIA (GH200, below):
  our aarch64 setup unchanged, with PyTorch's CUDA wheel for aarch64 instead of the CPU
  one — `torch-2.10.0+cu128-cp314-cp314-manylinux_2_28_aarch64.whl` exists on
  download.pytorch.org/whl/cu128 (checked 2026-10-03), our exact version and Python.

  <a id="plan-machine-switch"></a>**The machine switch, step by step** (the user, 2026-12-15: revisit the
  steps a switch of machines takes, and prepare on this machine whatever can be, so that no paid time
  goes to it; the *GPU readiness checklist* below lists the features, this the steps). **The target**,
  for the user to confirm: **Lambda's GH200** — 64 ARM cores (this laptop's architecture: our setup
  carries over), a 96 GB GPU, $2.59 an hour (2026-12-15), the image Lambda Stack 24.04 (Ubuntu 24.04,
  Python 3.12). x86 machines (Lambda's A10 or A100, 30 cores, $1.29 and $1.99) only if the GH200 is not
  available or disappoints: our build was never tested on x86.
  - *The user's decisions*: **D1** the provider, the machine and the budget (the speed test ~3 hours,
    ~$8 plus tax; a run day and night ~$62 a day, ~$435 a week); **D2** the account, the payment, our
    SSH key's public half in the dashboard, and perhaps an API key for Claude (launching, listing,
    terminating — termination is the only way to stop the billing; the key kept out of the repo);
    **D3** a persistent filesystem (it survives termination; same region; attached only at launch) or
    everything brought home before terminating.
  - *Prepared here, free*, in order:
    - **H1, torch with CUDA.** `setup_machine.sh` installs `torch==2.10.0`, whose aarch64 wheel on PyPI
      is the CPU build: on the GH200 it would build everything on a LibTorch without CUDA (step 8's
      assert catches it, after the whole build). Instead `torch==2.10.0+cu128` from
      download.pytorch.org/whl/cu128 (cp312 and cp314 for aarch64 exist, read 2026-12-15): our exact
      version, CUDA 12.8 (drivers from R570). Not 2.15: PyPI's aarch64 2.15 is a CUDA 13.2 build
      (drivers from R580) with no cp310. LibTorch's CMake configuration with CUDA needs a CUDA toolkit
      with nvcc of the same version (`Caffe2/public/cuda.cmake`: `find_package(CUDA)`,
      `find_package(CUDAToolkit REQUIRED)`, "Found two conflicting CUDA versions"); Lambda Stack's own
      toolkit's version is not documented, NVIDIA's pip package `nvidia-cuda-nvcc-cu12` gives a
      matching one in the venv (2026-12-15, below: it does not). **To test here**: `build-shared/` and our programs built against the
      cu128 wheel (without a GPU LibTorch runs on the CPU), every test run with it. **Done 2026-12-15,
      changed**: the cu128 wheel installs here (~6 GB with NVIDIA's libraries, in `~/venvs/torch210cu128`),
      but NVIDIA's pip `nvidia-cuda-nvcc-cu12` (12.8.93) carries `ptxas`, not `nvcc`, so CMake's
      configuration cannot be met from pip. Not needed: `libopen_spiel.so` holds nothing of LibTorch
      (no LibTorch library among its dependencies, no torch symbol among its 14,025), and built with
      `OPEN_SPIEL_BUILD_WITH_LIBTORCH=OFF` it is **byte for byte today's**; our programs link LibTorch
      themselves (`thud/programs.mk`, `thud/tests.mk`). So `setup_machine.sh` installs the cu128 wheel
      on aarch64 with a GPU (or `TORCH_CUDA=cu128`), stops if the venv's torch has no CUDA, and builds
      `build-shared/` without LibTorch when the wheel has CUDA — no CUDA toolkit needed. **The setup's whole run tested 2026-12-15** in a fresh clone
      (`~/setup-test-gpu`, `TORCH_CUDA=cu128 setup_machine.sh --skip-apt --no-bashrc --skip-tests`): every step
      in 25 minutes beside R8 in the idle class, torch `2.10.0+cu128`, `build-shared/` configured without
      LibTorch, its library the same 14,025 symbols and size as this checkout's (its bytes differ only by the
      clone's path in the source-file strings), the trainer linked to LibTorch's CUDA libraries; then
      `trainer_test` and `gpu_speed_test_test` passed there.
    - **H2, the OS.** The image is Ubuntu 24.04 (clang 18, cmake 3.28, Python 3.12), this laptop Ubuntu
      26.04 (clang 21, cmake 4.2, Python 3.14), and our code builds as C++20 (`open_spiel/CMakeLists.txt`).
      **To test here**: `setup_machine.sh` from a fresh clone in a fresh Ubuntu 24.04 WSL distribution
      (`wsl --install -d Ubuntu-24.04`: a change to Windows, the user's OK), every step but the GPU's.
      **Waits for the provider** (the user, 2026-12-16: test the OS once the provider and its images
      are known). Without a WSL distribution it could run in a rootless container here (an Ubuntu base
      image unpacked, entered with `unshare -r -m` — user namespaces work in this WSL, tested 2026-12-16 —
      nothing installed in Windows), for 22.04 and 24.04 alike, the images most providers offer. **What
      was checked without it** (2026-12-16): every Python file of ours and of `~/thud-runs/` (73), and the
      45 inline programs of R8's run script, parse as Python 3.10 and 3.12, and none calls a library
      function newer than 3.12; our C++ uses no library feature newer than Ubuntu 24.04's libstdc++ (no
      `std::print`, `std::ranges::to`, `std::flat_map`, `std::generator`, ...); the build flags hold
      nothing of this laptop (`-std=gnu++20 -O3`, no `-march`/`-mcpu`, LibTorch found through the venv's
      torch, any Python version); `setup_machine.sh` installs only `requirements.txt` and torch (not
      OpenSpiel's pinned extras), whose wheels exist for cp310 and cp312 on aarch64. Not checked: clang 18
      (24.04) or 14 (22.04) on our C++20, cmake 3.28 or 3.22 on OpenSpiel's configuration.
    - **H3, the speed test as one script** (`thud/gpu_speed_test.sh`): resumable, time-boxed, each
      part's results written as it ends; dry-run here on the CPU with small grids. Its parts: (a) the
      machine (`nvidia-smi`, the driver's and CUDA's versions, cores, memory); (b) the batching path's
      cap (`az_search_cost` with its tiny network on `cuda:0`); (c) the throughput sweep with R8's
      network (`az_search_cost parts=2 net=`: actors 64-512 x batches 16-256 x inference threads 1-8,
      bfloat16 and float32); (d) precision and layout on CUDA (`az_precision_probe`, `az_search_cost
      layout=`); (e) the trainer benchmark on R8's state (`bench_trainer.sh`, 3-4 settings from (c), 2
      steps each); (f) match throughput (`az_match devices=cuda:0`, 3-6 at once). Then its report, and
      the reminder to terminate. **Built 2026-12-15**: `thud/gpu_speed_test.sh RUN OUT` (parts
      `machine cap sweep layout precision bench match report`, `precision` only with `PRECISION_GAMES`,
      a match's `games=` file; `SMALL=1` for a dry run), with `bench_trainer.sh`'s new `BENCH_DEVICES`
      (the trainer's `--devices`) and `az_precision_probe device=` (it ran on `/cpu:0` alone); tested
      by `thud/gpu_speed_test_test.sh` (the full set, *Tests*), which passed in the fresh clone with the cu128
      wheel too.
    - **H4, R8's state packed**: `transfer_run.sh --state-only` (~0.7 GB: the buffer's 669 MB and the
      latest checkpoint); the upload's time from here measured.
    - **H5, a run script for the GPU machine**: the machine-dependent settings (devices, actors,
      inference threads and batch, OMP threads, the learner's threads, the stops' match settings) from a
      settings file, everything else R8's; with this laptop's file it must write today's command lines
      exactly (a test). The training settings stay R8's (buffer, batch, learning rate, simulations): the
      GPU changes the speed, not the recipe, so that R8's history stays comparable.
    - **H6, results home**: a pull every ~10 minutes (the progress log, the evaluations,
      `learner.jsonl`, new checkpoints), so that the Elo refit, the chart and the reports run here as
      now; tested between local folders; a last pull with checksums before termination. **Built
      2026-12-16**: `thud/pull_results.sh SOURCE DEST PATH... [--every S] [--once] [--final]
      [--with-buffer]` (rsync over ssh, never deleting here, the buffer and `*.tmp` left out; `--final`
      a checksum pass and a verifying dry run, exit 0 only if nothing is left to copy), tested by
      `thud/pull_results_test.sh` (quick, *Tests*; its controls: a same-size, same-time change that a
      plain pass misses and `--final` copies; an unreadable source file that fails `--final`). Which
      paths, and how the pulled matches join the Elo fit without counting a match twice (if R8's
      history is copied there and back), depend on where the stops run (*After the speed test*, below).
    - **H7, cost guards**: the speed test and every run end with the reminder to terminate; with the API
      key, a guard that terminates after hours idle or past a budget (written from Lambda's API
      documentation; testing it needs an instance).
    - **H8, SSH**: a key pair here (`~/.ssh/thud_gpu`), the host `gpu` in `~/.ssh/config`, with
      connection sharing for many short commands. **The key made 2026-12-15** (ed25519, no passphrase,
      so that Claude's commands can use it; its public half for the provider's dashboard); the host
      entry once there is an address.
    - **H9, the sweeps' detailed plan** (root noise, the temperature, its drop): values, branches,
      reading rules and their scripts, dry-run here at a tiny size, so that the paid hours only run them.
      **Written and built 2026-12-16**: [the training sweeps' plan](#plan-gpu-sweeps) — branches must be
      ≥ 40 steps (the buffer turns over in ~147), so their length waits for the speed test's figures;
      `thud/sweep.py` with `sweep_test.sh`, and the speed test's part `branches`, built and tested.
    - **H10, float16 and int8 inference** (the checklist: missing): only if (c) shows the inference
      setting the pace — bfloat16 is there. So too CUDA graphs (the forward captured once per batch
      size, replayed without launching each kernel: our small network's batches are likely launch-bound
      on a GPU) and pinned memory for the inputs' copies.
    - **H11, the CPU's own instructions** (2026-12-16, the user: which compile flags may need
      adapting): our build is generic ARMv8 (no `-mcpu`), so on the GH200 it would not use the Neoverse
      V2's newer instructions (SVE2 among them) — and with the network on the GPU, the search's CPU side
      (the tree, the game's moves, the teacher) may set the pace. **Built 2026-12-16**:
      `thud/build_native.sh [PROGRAM...]` builds the library and programs with `-mcpu=native` (or
      `CPU_FLAGS`) into `build-native/` (`thud/programs.mk`'s new `CPU_FLAGS` with `LIB=`), and the
      speed test's part `native` compares the search alone (`az_search_cost` part 1, 1 to all cores,
      each build twice, alternating); a run uses `build-native/` only on that result. **Tested by hand
      2026-12-16**: `build_native.sh` built the library and `az_search_cost` here in ~25 minutes beside R8
      (3 jobs, the idle class; `-mcpu=native` in every compile, the program linked to `build-native/`'s
      library), and the part passed with it (`SMALL=1`: 0.99x on one thread, 1.09x on two — beside R8,
      noise; the machine's own reading decides).
    - **H12, the machine's cores in our scripts** (2026-12-16): `build_programs.sh` and `run_tests.sh`
      capped their compile jobs at 10, this laptop's cores (on 64 cores the build would have used 10);
      now at most the cores, still by the memory available. The run scripts' thread settings are H5's.
    - **The network code on a GPU, reviewed** (2026-12-16; no GPU here, and LibTorch's `meta` device
      cannot stand in: `Module::to(meta)` refuses to move parameters, tried): our copy keeps
      upstream's device handling throughout (`vpnet.cc` moves every input to the model's device and
      every output back with `.to(kCPU)`; the learner's batches alike; checkpoints load onto the
      device; precision and layout are device-agnostic casts). One cost found: the convolutional
      policy head's action maps (19,800 indices, not registered buffers) stayed on the CPU and were
      copied to the device in every forward — on a GPU a copy and a wait each batch. **Fixed
      2026-12-16**: they follow the network through `to()` (`model.h`); `conv_policy_test`'s new
      check that `to(device, float64)` keeps them int64 (positive control: casting them fails it).
      Programs that take a device: `az_match devices=`, `az_search_cost devices=`, `az_restructure`,
      `az_grow`, `az_widen_run`, `az_batch_norm_convert`, `az_dormant_probe`, `az_plasticity` and
      `az_precision_probe device=`; the others run on the CPU (`/cpu:0` written in), the stops'
      `az_teacher_vs_search`, `az_capture_choice`, `az_dwarf_value_probe` and `az_relabel` among them.
  - *After the speed test, free* (the machine terminated at P3, so code that depends on its figures
    costs nothing; 2026-12-16): **A1, where the stops run** — on the machine (R8's run script as
    now: R8's history copied there, the stops' programs given `device=`, perhaps the stops overlapping
    the next segment on the spare cores) or here (the machine trains on; each stop's checkpoint pulled
    home and evaluated on this laptop, which is idle then; its decisions, such as the taper's, reach the
    machine a segment later) — decided on the speed test's figures: a segment's time there against a
    stop's here (~2-2.5 hours). **A2, the run script for the machine** (H5): its settings from the
    measured optimum; `mains()`, which asks Windows for the power source through `powershell.exe`,
    true where there is none (as written it would wait forever on Linux: the one Windows call in R8's
    run script, checked 2026-12-16); R8's paths are `$HOME`-relative already. **A3, the history the
    stops read** (if they run there): the networks they compare (the rungs, R8_665, N161 and the fixed
    probe's R2-R9 checkpoints, ~2 MB each), the frozen position sets, the gates' and the watch's
    earlier readings, the helper scripts in `~/thud-runs/` — listed and copied by a script, tested by
    a stop's dry run on a folder holding only them.
  - *On the machine, paid*: **P1** launch (Lambda Stack 24.04), clone, `setup_machine.sh` with H1's
    torch (the build on 64 cores: minutes), the quick tests and the GPU's smoke test (step 8; the full
    tests only if those fail); **P2** the speed test (H3, ~2 hours); **P3** the last pull, terminate —
    what an R8 step costs there decides the next, the user's call; **P4** if renting on: R8's state over
    (H4), R8 there with its run script (H5), the pull (H6), the sweeps (H9), the stops' evaluations
    there too.
  - *Lambda's terms* (docs.lambda.com, read 2026-12-15): billed by the minute from launch to
    termination, idle or not; no stopped state — shutting down from inside keeps the billing;
    termination erases the local disk; a filesystem survives it (billed per GiB a month even unattached,
    its price shown at creation, the docs' example $0.20; same region; attached only at launch); an API
    with a key launches, lists and terminates; Docker and NVIDIA's container toolkit preinstalled; for
    arm64 the images Lambda Stack 22.04 (Python 3.10) and 24.04 (Python 3.12, whose `apt full-upgrade`
    fails, the docs warn).

  **Cloud GPU options** (researched 2026-10-03, the user asked; prices change — recheck
  before renting). What decides it for us: the network is small (64 x 4, ~0.15 GFLOP an
  evaluation), so any current GPU has far more compute than our search can feed; the
  limit will be the **CPU cores** running the tree searches — a GPU wants batches of
  hundreds, i.e. hundreds of games searched in parallel. So cores per GPU matter more
  than the GPU model, until the network grows. Single-GPU instances, on-demand:

  | Provider, instance | GPU | vCPUs | RAM | $/hour | Note |
  |---|---|---|---|---|---|
  | Lambda GH200 | H100-class, 96 GB | 64 (ARM Neoverse V2) | 432 GiB | **2.59** (2.29 in October) | Same architecture as this laptop |
  | Lambda A10 | A10, 24 GB | 30 | 226 GiB | 1.29 | x86 |
  | Lambda A100 (SXM or PCIe) | A100, 40 GB (80 GB in October) | 30 | 220-225 GiB | 1.99 | x86 |
  | Lambda H100 PCIe | H100, 80 GB | 26 | 225 GiB | **3.79** (3.29) | x86 |
  | RunPod L40S | L40S, 48 GB | 8-16 (sources differ) | 94 GB | 0.79 community / 1.09 secure (one source 0.99) | x86; a container, not a machine |
  | RunPod L4 | L4, 24 GB | 8-12 | 50 GB | 0.39-0.69 (sources differ) | x86; a container |
  | RunPod RTX 4090 | 4090, 24 GB | 6-8 | 41 GB | 0.34 / **0.89** | Too few cores for us |
  | RunPod RTX 5090 | 5090, 32 GB | 9 | 35 GB | 0.69 / 0.99 (not rechecked) | Few cores |
  | Vast.ai (marketplace) RTX 4090 | 4090, 24 GB | varies, filterable | varies | median ~0.44-0.49 | Hosts vary in reliability; containers |
  | Hetzner GEX45 (dedicated, monthly) | RTX PRO 4000 Blackwell, 24 GB | i5-13500, 14 cores / 20 threads | 64 GB | €214 a month + setup (~€0.29/h at 24/7) | Germany/Finland |
  | Hetzner GEX131 (dedicated) | RTX PRO 6000 Blackwell, 96 GB | Xeon Gold 5412U, 24 cores | 256 GB | **€1,197-1,499 a month** + setup up to €1,499 (raised in 2026; €889 in October) | |

  Sources: lambda.ai/pricing and runpod.io/pricing (read 2026-10-03), Hetzner's GEX45
  and GEX131 announcements and reviews, getdeploying.com and Vast.ai's listings. **Rechecked
  2026-12-15**: Lambda's from lambda.com/pricing itself (lambda.ai redirects there); RunPod's, Vast.ai's
  and Hetzner's from third-party trackers and reviews dated October-December 2026 (they disagree in
  places, as marked; to read at the source before renting there). RunPod and Vast.ai rent containers,
  not machines: our setup would need a container image (Docker), which Lambda does not.
  **Recommendation** (Claude, for the user to decide): first measure here, free, how
  much CPU our search costs per simulation without the network (a trivial evaluator):
  that says how many cores a GPU needs. Then a 2-3 hour throughput test (~$10-20) on
  two contrasting machines — **Lambda GH200** (64 ARM cores, our setup unchanged) and a
  cheap x86 machine with many cores (Lambda A10, 30 vCPUs, or a Vast.ai 4090 host with
  ≥ 24 cores) — simulations a second at 64 x 4 and 128 x 6 with 64, 128 and 256 games
  in parallel; then rent by measured throughput per dollar. (2026-12-15: the GH200 alone first, its setup
  prepared here — [the machine switch](#plan-machine-switch), H1-H3; an x86 machine only if it
  disappoints.) For months of continuous
  runs a dedicated monthly server (Hetzner) becomes cheaper per hour, if its cores
  suffice.
  **How many CPU cores a GPU needs** — `thud/experiments/az_search_cost.cc` (new,
  2026-10-04): our search's CPU cost per simulation with a stand-in network that
  costs nothing (per side, one core, then threads), and the rate through the
  trainer's batching evaluator with a nearly free network (an MLP of width 8, the
  trainer's cache). Smoke numbers under load (run W running; not results): ~14 µs a
  simulation for dwarf positions, ~6 µs for troll positions, on one core; batched only
  ~5,500 simulations a second with 32 threads — if that holds on an idle machine, the
  batching path, not the search, caps throughput, and a GPU would not help past it.
  **Result** (2026-10-05 13:02-13:20, idle machine, `~/thud-runs/search_cost.jsonl`;
  a first run of 200 positions took 8 seconds, too short, and was redone with 2,000):
  - **The search itself is cheap**: 3.8 µs a simulation for dwarf positions, 2.7 µs
    for troll positions, on one core (~306,000 a second); 1.2 million with 4 threads,
    1.9-2.3 million with 8 — near linear.
  - **Through the trainer's batching evaluator, with a network that costs almost
    nothing (an MLP of width 8), it caps**: with 2 inference threads (the trainer's
    setting) 4,400 / 12,400 / 24,400 / 24,800 / 24,800 simulations a second at 8 / 32 /
    64 / 128 / 256 search threads (batches of 32; of 128 it climbs more slowly to the
    same 25,600); **with 4 inference threads ~38,600**, with 8 no more (36,300); more
    cache shards (8, 32) change nothing (~37,000).
  - **It is not the cores**: at 256 search threads and 4 inference threads the program
    used 29.9 CPU-seconds in 6.9 s of wall time (user 23.7 s, sys 6.2 s) — ~4-5 of the 10
    cores; the kernel time suggests threads waking and sleeping on each other. Each
    simulation costs ~140 µs of CPU through the batching path against 3.3 µs for the
    search: **the evaluator's overhead is ~40x the search**. (`DeviceManager` does not
    lock the model; the cause is somewhere in the evaluator's queue, futures and the
    per-batch tensor work — 19,800 actions a position — to profile before scaling.)
  - **What it means for the GPU**: our trainer self-plays at ~1,700 simulations a
    second here (64 x 4), so a GPU can speed self-play up by up to ~20x before this
    CPU-side cap of ~25,000-40,000 a second binds, whatever the GPU — worthwhile, but
    capped. **Cores per GPU**: ~8-16 suffice for that cap (the cap, not the cores,
    limits); beyond it, more cores do not help — profiling and fixing the batching path
    does (fewer wake-ups per simulation, cheaper output handling). On the first GPU
    machine: measure the same cap there (`az_search_cost`), then the real network.
  `az_search_cost` takes `batched_threads=`, `inference_threads=`, `cache_shards=`.
  **Budget** (the user, 2026-10-03): a first phase of tens of dollars — tune the
  machine-dependent settings and get a feel for how well training works on a GPU —
  then decide how much to spend on pushing further.
  **Start on a weaker, cheaper GPU, move to stronger ones later** (the user,
  2026-10-03): at 64 x 4 even a mid-range GPU outruns our search, so the first machine
  should be cheap with many cores — e.g. Lambda A10 (30 vCPUs, $1.29/h) or a Vast.ai
  4090 host with ≥ 24 cores (~$0.3-0.6/h), both x86 — and the GH200 (or bigger) once
  the network grows. A cheap ARM option exists but does not fit: AWS g5g (Graviton2 +
  NVIDIA T4G; g5g.8xlarge 32 vCPUs, 64 GiB, $1.37/h) needs CUDA for the T4G's compute
  capability 7.5, which PyTorch's official aarch64 CUDA wheels leave out; only AWS's own
  builds (2.7, 2.9.1) have it.

  **On every machine switch, first reason about or benchmark the settings that depend
  on the machine** (the user, 2026-10-03) — this CPU's values (`CLAUDE.md`,
  *Environment*) do not carry over: the replay buffer's size (memory: ~9,700 bytes a
  position, plus the copy written each step, and how long that write takes); the
  network's size (what the machine runs fast enough); the inference batch size and the
  training batch size; the threads — actors (games searched in parallel), inference
  threads, `OMP_NUM_THREADS`, and for matches threads and batch; the learning cadence
  and the batches per step (`replay_buffer_reuse`, `learner_batches`), which set how
  often each position is trained on; simulations per move; the inference cache's
  size; and the time budget of runs. As on this CPU in Phase 6 (the throughput report),
  measured, not assumed — and the stage-1-style comparisons (100 against 400
  simulations, network sizes) may come out differently there.

  **The settings to revisit on a new machine, by kind** (agreed with the user,
  2026-10-05):
  1. *Machine settings* — speed only, not what is learnt; re-measured on every machine
     by a short benchmark, no training (`az_search_cost parts=2 net=... batched_threads=...
     batch=... inference_threads=... precision=float32,mixed,bfloat16`, OMP_NUM_THREADS
     varied): **the inference precision** (since 2026-10-19 — on a GPU's tensor cores
     float16 or bfloat16 run several times faster than float32, and the agreement test,
     `az_precision_probe`, and a match against float32 decide whether the lower
     precision plays the same; this CPU: bfloat16 1.56x float32 at each one's best
     setting (4,384 against 2,815 simulations/s), float16 has no fast kernel); **the memory
     layout and folded batch norms** (the user, 2026-11-11: measure the layout again on any
     new machine — it is the hardware's, not Thud's): channels-last (NHWC) against PyTorch's
     default NCHW, and each batch norm folded into the convolution before it, both in the
     inference copy only (the speed levers); NVIDIA documents NHWC as its tensor cores'
     native layout for convolutions, so that NCHW costs transposes there (its *Convolutional
     Layers User's Guide*, to be confirmed on the machine) — the answer here, a CPU, does not
     carry over; `az_search_cost layout=plain,folded,channels_last,folded_channels_last
     rounds=6 devices=cuda:0` (the C++ switch, `VPNetModel::SetInferenceLayout`, built
     2026-11-11; `thud/experiments/layout_bench.py --device cuda` the quick stand-in); **tuned
     apart for each use** (the user, 2026-10-19) — self-play inside the trainer (the
     learner shares the cores, and alpha-beta as opponent and teacher runs on the actors'
     threads: measured by the trainer's own step time, as `arms3` benchmarks two
     settings), matches (`az_match`: threads as pairs, batch, OMP_NUM_THREADS, how many
     matches at once, precision for both networks alike; opponents without a network —
     hexparrot, alpha-beta, MCTS — change the balance; measured by its simulations/s,
     `progress=`, or a match's wall time), and the probes and offline tools (`az_restructure`,
     `az_dwarf_value_probe`, `az_plasticity`: OMP_NUM_THREADS and their batches); actors
     (games searched at once: ~32 here, a GPU wants hundreds to fill its
     batches), inference threads and the inference batch size together — **keep at least
     batch x inference threads actors waiting**, else the threads take turns (2026-10-19:
     32 actors with batches of 32 and 2 threads ran at 1,512 simulations/s, with batches
     of 16 at 2,828), and pick the batch where the kernel is efficient (bfloat16 here
     needs 32 or more); `OMP_NUM_THREADS`;
     the inference cache's size and shards; network copies (devices — several on one
     GPU may get past the batching cap); match threads and batch; memory and disk (a
     7x buffer ~4.4 GB of RAM plus its copy written each step, ~26 s here; checkpoints
     ~110 MB a step at 64 x 4); and the CPU cores beside the GPU, which alpha-beta
     needs — as training opponent and as kickstarting's teacher it runs on the actors'
     CPU threads, ~21 ms a position at depth 2 here until 2026-10-23, ~4% of a self-play
     move (since then the opponent's alpha-beta runs with undo and material from the
     piece counts, which made the teacher 21x faster, 1.3 ms at depth 2 — the opponent's own
     time not measured — and the teacher's own search takes ~9 ms at depth 3 and ~165 ms at
     depth 4 beside a trainer, 89 ms a dwarf position and 15 ms a troll's at depth 4 on the
     idle machine: the GPU checklist, item 3): where the network gets
     much faster, that share grows, and alpha-beta may set the pace (added 2026-10-08).
  2. *Compute-budget settings* — what becomes affordable; they change learning, and
     our CPU answers were shaped by scarce compute: simulations a move (100 won here at
     equal time early in training — try 200-800); playout caps (3b); the network's size
     (grow when learning flattens); batches per learning step and the training batch
     size; the learning rate (tied to the batch size, never tuned); the buffer and the
     cadence (defined per position, so they carry over, but a faster machine fills the
     buffer in fewer hours); simulations per side (`--player_simulations`, built
     2026-10-06, not yet used); alpha-beta's depth as opponent and as teacher
     (`--alphabeta_depth`, `--kickstart_depth`: depth 3 costs ~180x depth 2 for the dwarfs
     (3.8 s a position) and ~23x for the trolls (0.5 s) with OpenSpiel's alpha-beta —
     more cores, or an alpha-beta of our own, make it affordable; added 2026-10-08. The
     teacher's own search since 2026-10-23: depth 3 ~9 ms, depth 4 ~165 ms a position beside a
     trainer; on the idle machine depth 4 89 ms a dwarf position and 15 ms a troll's, depth 5
     239 and 282 ms; arm D4 won, and its cost did not show in the step time — the learner sets
     the pace there; the main line runs at depth 4 since 2026-10-23).
  3. *Algorithm settings* — machine-independent but never tuned; on the GPU with
     several runs per setting: `uct_c` (2; the first pass, 2026-11-11, flagged it — R8_705 with
     0.5 +12.93, with 1 +8.25 in play against 2 — and **not a value to tune once**: the user,
     2026-11-11 — a network that predicts more accurately can be trusted with a narrower, deeper
     search, so the best `uct_c` moves as it grows stronger; it moves with the budget too, the
     exploration bonus growing with √N, so 800/400 or playout caps shift it, and with the
     network's size and the untried-move reduction; re-swept on the GPU at each of those
     changes, by the first pass's matches on the newest network — minutes there), the
     untried-move reduction (0.2), root noise
     (α 0.1, perhaps per side; ε 0.25), the temperature and its drop (10 moves); the
     policy temperature per side (`--player_policy_temperature` 1.5 for the dwarfs
     since run H, which beat G' continued from the same start — one run each — and
     never compared with other values; added 2026-10-08); augmentation stays on.
  4. *Evaluation settings* — pairs per match (40), simulations in matches (100), the
     ladder's anchors: independent of the machine, only the cost per pair changes.
  5. *Scaffold settings* (added 2026-10-08) — teachers meant to fade, not to stay:
     training against alpha-beta (`--alphabeta_share` 0.3; its taper planned by results
     per side to a ~10% floor, since 2026-11-22 both sides together to 0 once indicated for
     both — [detailed plan](#plan-opponent-taper) — not yet begun) and kickstarting (`--kickstart_weight` 0.3,
     `--kickstart_temperature` 0.25; tapered by hand in gated steps: the dwarfs' 0 since step
     946, the trolls' 0.3). Machine-
     independent; what to tune is less their values than their schedule — how long
     they stay and how fast they fade — judged per side by the ladder and by matches
     against players without a network, and only if they are still in the recipe by
     then (on a faster machine, a run from scratch may need them less, or for fewer
     steps).
  6. *Build settings* (added 2026-10-23; the user: what more the compiler can give) — speed
     only, every result the same; our own code only (LibTorch, ~90% of a self-play step on
     this CPU, comes prebuilt). **Measured here 2026-10-23, none worth it**
     (`~/thud-runs/compile_flags_2026-10-23.sh`: the depth-4 teacher, `az_teacher_stats` on
     80 of run R's self-play positions — our code alone, CPU-bound — OpenSpiel's shared
     library and the program built alike, three rounds alternating, beside arm D4's trainer,
     the CPU's limit 75-81%; seconds at best / on average): CMake's Release (`-O3
     -DNDEBUG`, as now) 11.52 / 12.17; + `-fno-semantic-interposition` (direct calls inside
     the library: a profile had shown `DecodeAction@plt` at ~5%) 12.27 / 12.50; +
     `-mcpu=native` 11.80 / 12.18; + ThinLTO (`-flto=thin`, the library and the program
     each) 11.82 / 11.99 — all within the noise (as now alone 11.5-13.1 s between rounds),
     every result the same as now's. The build stays as it is. On a new machine worth
     measuring only where our code's share of a step grows (a network much faster on a GPU,
     a deeper alpha-beta), with the same benchmark and then the trainer's step time:
     - the three flags above again (another CPU or compiler may differ; `-mcpu=native` /
       `-march=native` only for binaries built on the machine that runs them);
     - **the game compiled into our programs** rather than reached through
       `libopen_spiel.so`: no link-time optimisation crosses a shared library's boundary,
       so the move generation, `ApplyAction` and `UndoAction` stay calls through the PLT
       (not tried; a static library of what our programs use);
     - **profile-guided optimisation** (clang's `-fprofile-generate` / `-fprofile-use`,
       trained on a self-play step; or sampled profiles, AutoFDO) and **BOLT** (the binary's
       layout rearranged after linking, from a `perf` profile; best with branch records —
       on ARM, SPE or ETM — not checked whether WSL exposes them here);
     - **the allocator** (jemalloc, tcmalloc or mimalloc, through `LD_PRELOAD` first: the
       search allocates nodes and move lists in many threads at once);
     - **the compiler** (clang 21 here; GCC; another version);
     - **LibTorch's own build** (the pip wheel's here; on a GPU the CUDA wheel with cuDNN;
       on x86 the wheels' MKL and oneDNN; a build from source for the CPU's own
       instructions only if inference stays on the CPU);
     - **the safe part of fast math** (`-fno-math-errno`, FMA contraction across statements
       `-ffp-contract=fast`) only if the search's share grows on the GPU machine; full
       `-ffast-math` only after the code stops relying on NaN and infinity
       (`-ffinite-math-only` lets the compiler drop `std::isnan` / `std::isinf` tests) and
       the bit-exact tests move to tolerances (the user, 2026-10-23: likely little to gain).
  **Order on a new machine**: (1) set up and check correctness — the build, our test
  programs, `identity_test`, a short tic-tac-toe control; (2) benchmark group 1, ~1
  hour — `az_search_cost`, then actors x inference threads x batch with the real
  network; (3) **a baseline repeat**: G''s settings to step ~16, which should learn
  per step as on this CPU — the positive control for the move; (4) then groups 2 and 3,
  one change at a time, 2-3 runs per setting, and group 5's schedules if the scaffolds
  are still used. **Rule**: what is defined per step (the
  cadence, the buffer in positions, equal-steps comparisons) carries over between
  machines; what is defined per hour (time limits, equal-time comparisons) does not.

  **GPU readiness checklist** (the user, 2026-10-15: time on a rented GPU is expensive
  even when used badly, so every feature it needs is to be ready and tested here first,
  and every relevant setting exposed). State: **done** = built and tested (a test
  program, or real runs); **built, untested** = built but never run where it matters;
  **missing** = not built. *Before renting* = to do here first.

  **Still to build or measure here before renting** (updated 2026-10-19, the user: so that
  no GPU time is spent on what can be done on this machine), in order of need — **after
  tonight's runs (the user, 2026-10-19): the learner's speed first (item 6), then every
  setting worth tuning tuned reasonably: self-play in the trainer, matches, offline
  training (items 1, 2, 7)** — done 2026-10-20 (the settings: `CLAUDE.md`, *The settings by
  use*):
  1. **A trainer benchmark as a tool** — **built 2026-10-20**: `thud/experiments/bench_trainer.sh
     RUN OUT SETTING...` (a run's state copied, 2 steps each, the second timed; per setting
     the period, the learner's own time, its wait for positions, games waiting against
     taken — which side sets the pace — the threads, a pause check, `BENCH_READY` (e.g.
     mains power) and `BENCH_PROBE` (e.g. the CPU's performance limit) sampled once a
     minute; resumes from its results; `trainer_test.sh` 8). The first thing to run on the
     GPU (self-play's settings with the learner sharing the machine). **On this laptop
     record the CPU's limit with every timing** (found 2026-10-19/20: under sustained full
     load Windows held the CPU at 40% of its maximum for ~1.5 hours, and at 75-90% for most
     of the night and the morning; 100% when idle; the earlier runs' steps varied 21-37
     minutes, plausibly the same): `~/thud-runs/cpu_limit_log.sh` logs it once a minute.
  2. **A match-throughput sweep**: `az_match` over threads, batch, OMP_NUM_THREADS, matches
     at once and precision, by its simulations/s (`progress=`) — matches were last tuned
     2026-09-29, on another network, in float32; then the match settings here in bfloat16
     (the user: evaluation matches in bfloat16 from the next evaluation on). **Done here
     2026-10-20** (`~/thud-runs/tune_2026-10-20.sh`, `tune_hexparrot*_2026-10-20.sh`; the
     settings in `CLAUDE.md`, *The settings by use*): between networks 3 at once with 2
     inference threads each at OMP 1, 3,302 simulations/s (float32 2,097); against hexparrot
     40 threads, 4 inference threads at OMP 2, 1,674 (the old setting 590: its one inference
     thread had set the pace). On the GPU: the sweep again (its scripts as the template).
  3. **A faster alpha-beta of our own** (the row below): as opponent and as kickstarting's
     teacher alpha-beta runs on the CPU, ~21 ms a position at depth 2 here, ~4% of a
     self-play move until 2026-10-23 — with the network several times faster on a GPU its
     share grows several-fold and it may set the pace; or the teacher tapered first (the
     design). **First part done 2026-10-23** (the user: a deeper teacher for stronger
     samples; the design choice left to Claude): profiled first — ~73% of the teacher's time
     went to counting material by scanning the board at every leaf, and after that fix
     ~45-50% to copying states (`Clone`, the heap), ~9% to the move check after each move,
     ~5% to move generation — so **undo in the game itself** (`ThudState::UndoAction`, the
     rules kept in one place; a lean board of its own stays possible if a later profile asks)
     rather than a second implementation of the rules; its bookkeeping costs nothing
     measurable (random playouts 576,000 against 573,000 moves a second, within ±10% noise).
     Material from the state's piece counts, the tie-break's hash carried on from the root,
     OpenSpiel's alpha-beta with `use_undo=true`: depth 2 **1.3 ms a position, 21x**, the
     same scores and moves exactly (`teacher_identity_test`); **depth 3 179 ms a dwarf
     position, 33 ms a troll's** (3.8 s and 0.5 s before; measured beside a trainer) — next to
     a self-play move's ~2.5 s per actor, a depth-3 teacher now costs ~4-7% of a step, so it
     can be tested as an arm before any move ordering. **Then our own search**
     (`thud/az/material_search.h`, 2026-10-23; the user: move ordering, captures first, not
     ordering the deepest plies): a profile put ~80% of depth 3 in the frontier — every move
     generated to find the captures — so one ply above the leaves the search counts only
     the best capture (`ThudState::BestCapture`, without generating moves; and a cut-off on
     the material alone, which is a lower bound there). That rule is exact only while the
     evaluation is material alone, so it is tied to it in the code (`Evaluation::kMaterial`;
     any other evaluation runs without it — the user: assert it rather than hide it behind
     a switch). Above it, captures first (the biggest first) and killer moves. The same
     values exactly (OpenSpiel's alpha-beta at depths 3 and 4); on run R's self-play
     positions depth 3 ~9 ms a position, **depth 4 ~165 ms** beside a running trainer
     (unordered 4.7 s), and on the idle machine (2026-10-23, 40 positions a side, the CPU's
     limit 100%) depth 4 89 ms a dwarf position and 15 ms a troll's, depth 5 239 and 282 ms
     (~5x depth 4, not the ~18x of depth 3 to 4: depth 5 adds a troll ply to the dwarfs'
     searches and a dwarf ply to the trolls'). Arm D4's steps took no longer than the
     depth-2 arms' (1,098 s; P's 1,094): the reason given then, that the learner set the pace (40-50
     games waiting at every step's end), was wrong: ~120 games were taken a step, so the learner
     waited for most of them — self-play sets the pace (corrected 2026-10-27). At depth 3 the ordering gains
     little (the teacher scores every root move with a full window, so only the frontier's
     cut-off profits): captures first 2.3 against 4.1 ms a troll position, killers none.
     **Then** (2026-10-24, merged 05:00; the user: a transposition table, its key's
     counters only near the limits): the game's own Zobrist hash (`ThudState::BoardHash`);
     the table (cut-offs only from entries of the node's own depth, so the scores stay
     exact; on by default, the user — 0 of 800 searches on self-play positions differ); the
     sides alternate, so a transposition needs two moves by one side, 3 plies down: depth 4
     gains nothing, depth 5 6-14%. A profile then found a quarter of depth 5 in sorting every
     node's moves: only the few above priority 0 are sorted now — depth 4 ~40% faster, depth
     5 ~30% (beside a trainer: depth 4 93 and 26 ms a dwarf and a troll position, depth 5
     278 and 366). The teacher's depth per side (`--player_kickstart_depth`). Next in the
     profile (depth 5): the board scanned for pieces — `BestCapture` 27%, the side-can-move
     check 14%, move generation 15%; piece lists estimated ~20% (the side-can-move check
     most), a capture check from the trolls' side ~10% more, decoding actions from a table
     ~5%. Still to do: those, and the threat and line moves first.
  4. **Tapers by results, gated** (the row below): long unattended runs.
  5. **float16 inference** (the row below; the user, 2026-10-19: not now, but before
     renting): small, the same mechanism as bfloat16.
  6. **The learner's threads apart from the inference threads**: one OMP_NUM_THREADS for
     the whole trainer today, so a setting good for inference (2 threads each) slows the
     learner — on this CPU only; on a GPU both run there. Found 2026-10-19 (the trainer
     benchmark, bfloat16, 64 actors, 4 inference threads x 2): a learning step took 12.9
     minutes against 6.7 at 4 threads, self-play had the next step's positions ready
     before it ended (28 a second beside it), so the step took ~13 minutes — the learner
     sets the pace: 1.7x the old 22, not the sweep's 2.9x (the queue confirms it: 66 games
     waiting when the step's learning ended, 57 taken; with 2 inference threads x 4, the
     learner's 4 threads learnt in 409 s and self-play set the pace, 24 waiting, 65 taken).
     **Built 2026-10-20**: `--learner_threads` (the learner's own count; the inference
     threads keep OMP_NUM_THREADS's). LibTorch sets a thread's count lazily, at its first
     operation, from one value shared by all threads (PyTorch v2.10.0,
     `ParallelOpenMP.cpp`), so the learner's own `at::set_num_threads` would leak into
     inference threads that had not run yet: each inference thread sets its own
     (`VPNetEvaluator`'s `thread_count`), and `learner.jsonl` records every step's counts
     (`threads`); `thread_count_test`, `trainer_test.sh` 1-3. **Measured 2026-10-20** (the CPU's
     limit 77-81% throughout): 3 inference threads x 2 with the learner's own 4 — 796 s a
     step, the fastest; the learner sharing 4 x 2 856, its own 4 beside 4 x 2 951, its 6
     1,919 (14 threads on 10 cores), 2 x 4 1,038; the old float32 setting 1,630 (2.05x).
  7. **Offline training's threads** (`az_restructure`, resets, the forward tests:
     OMP_NUM_THREADS=8 by habit, never measured — the reset took ~4 hours). **Measured
     2026-10-20**: 8 is right (3.67 s a batch of 1,024; 10 3.61, 6 4.39, 4 5.02); two
     independent trainings at once at 5 each give ~10% more in all. The plasticity test
     likewise at 8 (10 is twice as slow).
  8. **Tree reuse (3c)** (the user, 2026-10-27): tests first, then the reuse itself, then a
     real run with it here — all before renting. Its value grows where the GPU takes us
     (longer searches, a sharper network, actual play, a CPU side that sets the pace), and
     debugging it on rented time would cost money; today it would add ~7% more visits a
     search (the speed levers), so here it is a test of correctness and of its effect on
     the targets (root noise re-applied at the reused root), not a speed-up. Its design and
     tests: *Changes to the search and trainer*, tree reuse.
  Done today (2026-10-19): the compact buffer (6.8x less memory), bfloat16 inference (2.9x
  self-play with the batching), the batching sweep, the precision probe and its monitored
  row. Measured on the machine itself, not built: the window's cap and rule (tested
  offline here first, `forward_window`: not adopted, 2026-10-20), int8 (only if inference still sets the pace).

  | Feature | Why on the GPU | State | To do |
  |---|---|---|---|
  | *Setup* | | | |
  | A build on the rented machine: LibTorch with CUDA (the pip wheel, as here), `build-torch/`, `build-shared/`, our programs | nothing runs without it | **built, partly tested** (2026-10-15): `thud/setup_machine.sh` — install.sh's packages and dependencies, the venv with torch 2.10.0 (on x86_64 PyPI's CUDA wheel), `~/.bashrc`, `build/` and `build-shared/`, our programs, hexparrot at its commit, every test, and with a GPU a CUDA smoke test; each step skipped when done; `build.sh`, `tests.mk` and `programs.mk` link LibTorch's CUDA libraries when the wheel has them (without, a CUDA device fails: "no CUDA backend"); our programs since 2026-10-17 by `thud/build_programs.sh` (`programs.mk`, incremental). The dry run on a fresh clone here passed every step (2026-10-15, `~/setup-test`); never on x86 or with CUDA; **found 2026-12-15**: on aarch64 its `torch==2.10.0` from PyPI is the CPU build, so on the GH200 it would install a LibTorch without CUDA ([the machine switch](#plan-machine-switch), H1) | *before renting*: H1 (the cu128 wheel, `build-shared/` without LibTorch; done 2026-12-15, the setup's whole run in a fresh clone too) and H2 (the setup in a fresh Ubuntu 24.04) of [the machine switch](#plan-machine-switch) |
  | The tests on the new machine (`thud/run_tests.sh --full`: every test, *Tests* below; the tic-tac-toe control) | correctness before any spending | **done** (here, 2026-10-15: 28 tests, ~4 min, none needs a run folder — the networks they read are made by `make_test_network`) | run them there first (the order above) |
  | The trainer on a GPU (`--devices=cuda:0`; several copies, `cuda:0,cuda:0`) | the network on the GPU | **built, untested on a GPU** (upstream's device handling; no GPU here); the setup script's step 8 runs it there: 2 steps on `cuda:0` and on `cuda:0,cuda:0`, the learner on `cuda:0` | on the machine: step 8 (`--gpu-smoke-only`) |
  | Our tools on a GPU: `az_match devices=LIST` (one copy of each network per entry, e.g. `cuda:0,cuda:0`) | matches at GPU speed | **built, untested on a GPU** (2026-10-15): the default reproduces the old binary exactly (pairs and request counts, one thread); two CPU copies play identical games (since 2026-10-15 a permanent test, `az_match_test.sh` 4, with the control that the summary records the copies); `cuda:0` here reaches Torch and fails as this CPU-only LibTorch must ("no CUDA backend") | on the machine: one short match |
  | — `az_restructure device=` | distillation at GPU speed | **built, untested on a GPU** (2026-10-15): the default writes byte-identical checkpoints (the input-plane surgery on convK83) | on the machine |
  | — `az_grow device=` | growth on the GPU | **built, untested on a GPU** | on the machine |
  | — the probes (`az_dwarf_value_probe`, `az_blunder_probe`, `az_risk_probe`, `az_long_capture_probe`, `az_input_plane_trace`, `az_feature_probe`, …) | — | **missing**: they hard-code `/cpu:0` — cheap enough on the CPU | only if one proves slow |
  | *Throughput* | | | |
  | `az_search_cost`: the search's CPU cost, the batching cap | how many cores a GPU needs | **done** (here: the search ~3.3 µs a simulation; with a tiny network the batching path capped at ~25,000-40,000 simulations/s, ~52,000 with the legal policy) | rerun there |
  | The batching path's overhead | possibly the GPU phase's limit (an extrapolation: below) | **profiled and one cause fixed** (2026-10-15, `perf`, the trainer paused 38 s): with the tiny network of `az_search_cost` (nearly free to evaluate), half the inference threads' time went to the policy over all 19,800 distinct actions — the mask and the softmax — not to queues or locks (< 2%), the searching threads mostly waiting on the 2 inference threads (~25% of the cores busy). **The legal policy** (`VPNetModel::SetLegalPolicy`, on by default): the logits of the legal moves alone, normalised in double — the priors within ~1e-7, the values bit for bit, all 120 compared searches identical (`legal_policy_test`); measured (the trainer paused 62 s): the tiny network 2.4x (Thud) and 1.5x (chess), **our real network on this CPU +1% (M102), chess at 64 x 4 ±0**: with real networks here the network's own forward passes dominate — the bottleneck on this CPU, as before. Whether the bookkeeping limits a GPU is unmeasured | on the machine: the sweep with the legal policy on and off (`legal_policy=`) |
  | A throughput sweep (actors x inference threads x batch with the real network) | the machine settings, group 1 | **built** (2026-10-15): `az_search_cost parts=2 net=RUN:STEP devices=... batched_threads=LIST batch=LIST inference_threads=LIST` — a line per setting, then the fastest; tested here on a test network (the format, the grid) | on the machine |
  | *Training: settings exposed* | | | |
  | The trainer's settings: `uct_c`, the untried-move rule and reduction, simulations (per player), policy temperatures (per player), root noise α and ε (per player), temperature and its drop, the learning rate, weight decay, batch size, batches per step, the buffer (size, reuse, growing start), symmetry augmentation, policy target pruning, alpha-beta's share and depth (per player), kickstarting's weight (per player), depth and temperature, network size and model, actors, inference threads, batch and cache | the tuning groups 1-5 | **done** — each with a test (`untried_move_test`, `conv_policy_test`, `augmentation_test`, `pruning_test`, `growing_buffer_test`, `search_settings_test`, `alphabeta_training_test`, `kickstart_test`), used in runs, and since 2026-10-15 all on at once end to end (`trainer_test.sh`) | — |
  | A learning-rate schedule (warm-up, decay) | long runs, bigger batches | **done** (2026-10-15): `--lr_warmup_steps`, `--lr_warmup_start` (a linear warm-up), `--lr_schedule=STEP:FACTOR,...` (AlphaZero's and KataGo's step-wise factors), on the network's own rate (vpnet.pb), the rate logged per step (`learning_rate` in learner.jsonl); `learning_settings_test` (the factors by hand, the config's round trip and old configs' defaults, the rate set, a step at rate 0 moving no parameter) and `trainer_test.sh` (the rates of 3 steps); found on the way: a checkpoint restores its optimizer's rate (so without a schedule a run trains at its checkpoint's rate), and `az_grow`'s default rate now the source's vpnet.pb's | — |
  | A value-loss weight (E1 of the design) | the value learns small effects poorly | **done** (2026-10-15): `--value_loss_weight` (the losses reported unweighted); `learning_settings_test`: at weight 0 the value head's own parameters exactly unchanged, at 1 they move, weight 2 moves the trunk differently | — |
  | Playout cap randomisation (3b) | recommended for the GPU | **done** (2026-10-15): `--playout_cap_full_share` (each of the network's moves searched in full and recorded with that probability) and `--playout_cap_fast_simulations` (the rest: no root noise, no forced playouts, not recorded; KataGo, arXiv 1902.10565, 3.1); `playout_cap_test` (off: the old games exactly; on at a quarter: 25.4% of 6,150 moves recorded, every one a full search; the fast bots without noise) and `trainer_test.sh` (half in full) | the setting to use: by test runs on the GPU (stage 3b) |
  | Tree reuse (3c) ([detailed plan](#plan-tree-reuse)) | long searches and actual play (no noise, the most visited move); a GPU's CPU side (a re-visit answered by the cache still costs its observation and hash) | **built 2026-11-16** (`--tree_reuse`, `tree_reuse_test`); the real run: R8 once measured (the detailed plan's test 6), gated — at `uct_c` 0.75 the trolls' searches 58% more visits, the dwarfs' 12% (R8_825; ~7% in R6 at `uct_c` 2) | *before renting* (the user, 2026-10-27): tests, the reuse, a real run here — item 8 |
  | Tapers by results (kickstarting per side, the alpha-beta share), gated | long unattended runs | **missing** — by hand, run to run. Its parts (the design's §5, conditions a-d): (a) the noise-free matches and (b) the regression gates are built; (c) measured by `az_unsafe_targets` (built 2026-10-15, `unsafe_targets_test`; N131: R = 0.70, upper end 0.85; a stricter rule decided 2026-10-15: the loop's gain after the step at most 0.8), and (d) is decided (the user, 2026-10-15: closed when a far dwarf with the dwarfs to move is worth at least 80% of its worth with the trolls to move, twice in a row; measurement 4 runs every 10 steps in the longer run) | after (c)'s probe: a supervisor between segments, as `night11` does for measurement 4 (moderate) |
  | The alpha-beta share per side; kickstarting's temperature per side | finer scaffolds | **missing** | if needed (small) |
  | A faster alpha-beta of our own (captures first, a table of positions, iterative deepening) | a depth-3 teacher; alpha-beta then sets the pace on the CPU beside the GPU | **partly done** (2026-10-23, the item above): undo, material from counts, searches by undo — depth 2 21x faster, the same results; move ordering, a table of positions and iterative deepening **missing** | depth 3 as an arm |
  | The value-target options B1′, C7, E2 (the design) | if D1 leaves the side-to-move gap open | **missing** — designed only | when needed |
  | Mixed precision | speed on large networks | **done here** (2026-10-19; on the GPU: float16 and int8, the rows below, and the retune); measured 2026-10-19 on this CPU (it has FP16, BF16 and int8 instructions: `fphp asimdhp bf16 i8mm`): LibTorch 2.10 runs a 64-channel 3x3 convolution on a batch of 32 at 7.7 ms in float32, 5.6 ms in bfloat16 (1.4x; relative error 3e-3), 112 ms in float16 (no fast kernel here); a network of our shape (PyTorch, batches of 32, 4 threads): float32 19.5 ms, bfloat16 14.5 ms (1.34x), int8 after static quantization 17.7 ms with qnnpack (1.10x), 115 ms with onednn; **the network is ~90% of a self-play step** (`az_search_cost`: 15,578 simulations/s behind a nearly free network, 1,526 with R201), so bfloat16 inference would make self-play ~1.3x faster here; **built** (2026-10-19: `--inference_precision=float32|mixed|bfloat16`, an inference copy of the network refreshed after every weight change; `precision_test`); the agreement on R201 (`az_precision_probe`, 600 positions of its games, 100-simulation searches without noise): mixed — values within 0.0016 on average (0.0058 at most), the top prior move the same in 98.7%, the searches' chosen move in 94.7% (bfloat16: 0.0023, 0.0073, 97.8%, 93.5%), where it differs a near tie in float32's own search (the visit gap's median 1%, 90th percentile 4%; mixed's value gap 0.006 and 0.027), against 99.5% for float32 searched again with another seed (the control) | **revisit on the GPU** (the user, 2026-10-19: tensor cores give FP16/BF16 their usual large gain there, and int8 via TensorRT); here bfloat16 inference behind a flag, tested by the agreement on buffer positions (values, top moves, the search's chosen move) and a match, after the limit and teacher arms; training stays in float32 |
  | A trainer benchmark (`bench_trainer.sh`, the item above) | self-play's settings on the machine, with the learner | **done** (2026-10-20; `trainer_test.sh` 8) | run there first |
  | A match-throughput sweep (the item above) | evaluations at the machine's speed | **done here** (2026-10-20; the item above) — was **missing** (`az_match progress=` gives simulations/s; no grid) | before renting; then the match settings in bfloat16 here |
  | The learner's threads apart from inference's (the item above) | the trainer on this CPU | **done** (2026-10-20): `--learner_threads`; `thread_count_test`, `trainer_test.sh` 1-3 | the setting by the trainer benchmark, here |
  | The compact replay buffer (`thud/az/position_buffer.h`) | a larger window in the same memory | **done** (2026-10-19: 4.47 GB → 0.66 GB on R201's buffer; training bit for bit the same; `position_buffer_test`) | — |
  | The window: a cap of 6x with KataGo's rule (`--replay_buffer_size`, `--replay_buffer_start_size=250000`, `--replay_buffer_reuse`) | more data per position learnt, as KataGo | **built** (flags); **tested offline 2026-10-20, not adopted**: R201 trained on KataGo's window at our 3.3 million positions (run N's and N′'s older positions merged in) predicts the next 10 steps worse than on today's — policy +0.0090 (the seeds' spread 0.0019), value +0.0045 (0.0040); `DESIGN_dwarf_signal.md` §10 | again once run R's own games fill ~1 million positions (the user, 2026-10-20: ~20 steps after RL211; R's own positions only) |
  | float16 inference (the user, 2026-10-19) | GPU speed with more precision than bfloat16 (10 bits against 7; the same tensor-core speed on NVIDIA GPUs; range to 65,504) | **missing**: `SetInferencePrecision` takes float32, mixed, bfloat16 — float16 and a mixed float16 are the same mechanism with `torch::kHalf` | build and test here for correctness (`precision_test`; on this CPU float16 is 15x slower, so not for speed), then on the GPU `az_precision_probe` and a match against float32, beside bfloat16 |
  | int8 inference (the user, 2026-10-19) | GPU speed if inference still sets the pace | **missing**: quantization with calibration on buffer positions; on NVIDIA GPUs through TensorRT (Torch-TensorRT's C++ interface); on this CPU PyTorch's int8 kernels gave 1.10x (qnnpack) and 0.17x (onednn) | only if the GPU's profile shows inference as the bottleneck after bfloat16 or float16; then the agreement probe and a match decide, as for bfloat16 |
  | The batching path's profile | the trainer's speed | **done** (2026-10-19, `az_search_cost` on a quiet machine): the network ~90% of self-play; the sweep (32/64/96 actors x batches of 16/32/64 x inference threads x OMP 2 or 4 x precision): today's setting (float32, 32 actors, batches of 32, 2 threads x 4) 1,495 simulations/s; the best float32 2,815 (32 actors, batches of 16, 2 x 4), mixed 3,604 and bfloat16 4,384 (both 64 actors, batches of 16, 4 inference threads x 2) — 2.9x | the arms with the chosen precision and setting, checked in the trainer's own states/s |
  | *Network growth* | | | |
  | Net2Net widening (more filters), function-preserving: `thud/az/az_grow.cc` (2026-10-15) | grow the network without starting over | **done** — every new trunk channel copies a random old one, the same choice in every layer (the input block, every residual block, the policy head's first convolution and batch norm, the value head's hidden layer), the weights reading them divided by the copies; tested on real networks: M102 (convolutional head, input planes) 64 → 96 and 64 → 128, K83 (linear head) 64 → 96, the outputs equal within 7e-7 (values) and 5e-6 (policies) on 200 positions of random games; **the control** (the same growth without the division) differs by 0.7-1.9, as it must; the saved network reloads with identical outputs. **Unit tests** (`grow_test`, 2026-10-15; the growth in `thud/az/net2net.h`): on small networks with random batch norms, the mapping's properties, the function kept (1e-7) for wider, deeper, both, the linear head, no growth; three controls (no division; a batch norm's statistics left uncopied; the new blocks not the identity), every tensor accounted for | — |
  | — symmetry breaking (`noise=`) | copies would stay copies under training | **done** — noise of that many times each tensor's standard deviation on the new channels' incoming weights; at 0.01 the outputs move by ≤ 0.005 (values) and ≤ 0.035 (policies); `grow_test` 5: without noise the copies stay equal through 30 learning steps, with 0.01 they part | the value to use: by the live test |
  | — the value head's hidden layer grown apart from the trunk; other models (`mlp`) | — | **missing** (the hidden layer follows the trunk's width; `az_grow` refuses other models) | if ever needed |
  | Net2Net deepening (extra residual blocks starting as the identity) | the same, in depth | **done** (`az_grow nn_depth=`, 2026-10-15): the new blocks after the old ones, their last batch norm's scale and shift at 0 (Goyal et al. 2017); the outputs equal the source's exactly (0) for M102 4 → 6 blocks, and with widening (128 x 6; K83 96 x 5) as above | — |
  | — a live test: training on from a grown network | that it learns, not just computes | **partly**: in miniature (`trainer_test.sh` 3, 2026-10-15: the trainer takes a grown 12 x 2 network, its buffer and log, and learns a step with finite losses); the real test still **missing** | a trainer segment from a grown M102 (e.g. 96 x 6, `noise=0.01`) in a gap between runs: no loss spike, the losses falling below the source's |
  | — the access it needs: `VPNetModel::NamedTensors()` (every parameter and buffer by name, sharing storage) | — | **done** (our copy, `thud/az/vpnet.h`) | — |
  | Distillation into a new structure from a buffer (`az_restructure nn_width= nn_depth= nn_model= freeze=none`) | a bigger network warm-started from a buffer | **built for a new head only** — tested for a new head (convK83; since 2026-10-15 `trainer_test.sh` 4: a new head on the frozen trunk) and new input planes; **into another width or depth it stops by design** (found 2026-10-15): its copy test requires the copied trunk to give the source's values, and at a new size almost nothing is copied | only if distillation is wanted beside `az_grow`: the test limited to what was copied (small) |
  | Input-plane surgery (`az_restructure input_planes=1 copy=all`) | new inputs | **done** (`input_planes_test`; run M) | — |
  | A fresh optimizer, a new learning rate (`az_fresh_optimizer`) | after surgery or growth | **done** | — |
  | *Evaluation and monitoring* | | | |
  | `az_match` (networks, alpha-beta, MCTS, hexparrot; self-play's conditions; the teacher in a prior) | matches | **done** | the device option (above) |
  | The ladder (`ladder.py`), the watcher (`watch_run.py`), the probes, the evaluation queues (`night9`-style) | evaluation | **done** | — |
  | The regression gates (standard errors, positive controls) | safe promotions and tapers | **built** (2026-10-15): `thud/experiments/regression_gates.py` — the design's seven measures, paired with the anchor on the same openings or positions (alpha-beta per side, blunders with a battle-clustered bootstrap, troll kills, short hurls, the trolls' captures; long hurls monitored); its blunder count equals `az_blunder_probe`'s on 4 networks; on real data N121 passes against M102, the positive controls fail (K83 short hurls, G'64 blunders, G'64 against I83 the trolls' captures); `regression_gates_test.py` on made inputs (itself: all pass at 0; each control fails its gate alone). **Two gates at their ceiling** (2026-11-08/09): troll kills (our dwarfs kill all 8 of hexparrot's trolls in every battle since R7_456: it measures our dwarfs), and the trolls' captures — its premise, the prior's top move a capture wherever one exists (N161 1.000), broke with the depth-5 teacher (R4_281 0.99, R5_331 0.895, R6_366 to R8_665 0.83-0.91) while the trolls grew far stronger, so it fails R8_665 (0.870) without a regression; **and the non-captures are sound** (`az_capture_choice`, 2026-11-09: in R8_665's 26 non-capture positions the teacher's material search at depth 6 rates its move among the best in all 26, above the best capture in 10, below it in none; the control, a random non-capture, below the best capture in 86-92%; R8_665's move among the teacher's best in 93% of all 200 positions, N161's in 78%). **The trolls' alpha-beta gate at its ceiling too**: R8_665 +30.30 of 32 against depth 2's dwarfs, 31 of 40 games at 30 or more; against the finer teacher:5 +23.75, room both ways, its games already at every stop (paired by opening: R8_645 − R8_605 −3.08 ± 1.45). **Since 2026-11-09 the teacher:5 gates** (the user: the trolls' gate at depth 5): `--games NAME:t5=FILE`, the finer teacher:5 match's games every stop plays, both sides paired by opening against R8_665 (the last network before the trolls' taper), run at R8's stops by `~/thud-runs/t5_gates_2026-11-09.sh` (685, 705); no depth-2 match at the stops. `az_capture_choice` a diagnostic, not a gate (the user, Claude agreeing: the network may outgrow a 6-ply judge at an unknown point, and then departing from it is no fault), run when the trolls' numbers drop; the trolls' captures gate not used for R8. The measurements it reads are matches and probes run by hand or a queue | a queue that measures a network (the matches and probes) and runs the gates |
  | *Robustness and logistics* | | | |
  | Resuming a run after an interruption | preemption, crashes | **done** (run C; run N after a Windows restart, 2026-10-14; since 2026-10-15 `trainer_test.sh` 2: the step follows on, the logs appended) | — |
  | Restarting a run by itself after a crash or a preemption (a watchdog) | spot instances | **done** (2026-10-15): `thud/az/watchdog.sh` (restarts on a crash or kill, resumes from config.json; gives up after 5 restarts without progress; a stop asked of it passed on as SIGINT), and crash-safe saving in our copy: the buffer and the checkpoints written under a temporary name and renamed; the resume skipping a truncated last record of learner.jsonl and ending the logs' unfinished lines; our `LoadBuffer` refusing a cut-off file (upstream's loads it without an error, half the positions lost: an upstream bug, *Upstreaming*). `watchdog_test.sh`: kills during a buffer write and a checkpoint write, a truncated record — the run finishes with every step once; the control: a half-written buffer refused; the stop; giving up | after a machine restart: start the watchdog again (cron `@reboot`) |
  | Moving runs to and from the machine (buffers ~4.5 GB, checkpoints, logs) | start from our networks, bring results home | **built, tested locally** (2026-10-15): `thud/transfer_run.sh FROM TO [--state-only]` (rsync, resumable; every file's SHA-256 compared; the copy's config.json path set to its folder; a running run refused); `transfer_test.sh` between local folders: the copy resumes into itself, the original untouched, `--state-only`, an interrupted copy completed. Over ssh untested (no second machine) | the first real transfer: a state-only push of a run |
  | A time and cost budget per run (timeouts) | money | **done** (the runners' timeouts) | — |

  **Tests** (the user, 2026-10-15: unit tests for the growth, "pretty complete" tests of
  the other features, commit hooks for them, and "carefully keep track of what's
  implemented and what's tested and what's missing, even if small subfeatures are
  missing"). `thud/run_tests.sh` builds what is out of date (`thud/tests.mk`, into
  `build-tests/`, **without `-DNDEBUG`**) and runs the quick tests (~20 s, four at once)
  or with `--full` all 37 (27 quick, 10 full only; 150 s for 33 on an idle machine, 2026-10-17) and then brings the
  programs our runs use up to date (`thud/build_programs.sh`, `thud/programs.mk`, into
  `build-shared/`: a stale `az_capture_targets` had aborted a night's probe; while one of
  them runs it builds nothing and says so); none needs a run folder — the networks the tests read
  are small untrained ones from `thud/az/make_test_network.cc`. **The hooks**:
  `.githooks/pre-commit` runs the quick tests when a commit changes code (the game, `thud/az/`,
  `thud/experiments/`, the tests, the hooks; docs alone go through), `.githooks/pre-push`
  all of them when the pushed commits change code, after its upstream guard (both tested
  2026-10-15 on copies with the tests replaced by a marker: docs-only and deletions skip,
  code runs, a failing test stops the push, the guard still refuses `thud/` upstream).
  Beside a running experiment the tests run one at a time in the idle class. Every
  test, with what it covers (and its control, the evidence that it can fail):

  | Test | Set, time | What it covers | Its control |
  |---|---|---|---|
  | `thud_test` (`open_spiel/games/thud/thud_test.cc`) | quick, 8 s | the rules: every move kind, captures, endings, the encoding, text formats, symmetries; OpenSpiel's generic tests; since 2026-10-23 `UndoAction` — every legal move of 17 hand-built positions undone and applied again (each kind of move; a capture step and a shove taking 7 dwarfs, the most a troll can, with dwarfs left and taking the last ones; a hurl of three squares taking the last troll; captures after quiet turns; the no-capture and turn limits reached), every field the state shows compared (its text, saved form, history, counters, legal moves, both observations); random games, uniform and capture-greedy, undone move by move to their start (from the opening and from a diagram); OpenSpiel's `RandomSimTestWithUndo`; `Captures` and `BestCapture` (2026-10-23) against applying every legal move, on the hand-built positions and random games; `BoardHash` (2026-10-24, the Zobrist hash for the teacher's table) against `BoardHashFromScratch` after every apply and undo of the undo tests, and at every position of 12 random games and every child of every 10th; the same hash for transpositions, a cycle back to the opening and the position read from text, another for the other side to move, none shared by two different positions; a fixed value for the opening; since 2026-10-27 (the speed-ups) the piece sets kept equal to the board after every apply, undo and redo and at every random-game position, `BestCapture` against every legal move's captures at every one of those positions, `DecodeAction`'s table against its arithmetic for all 19,800 actions, and the **golden fingerprint** — every position of 24 seeded random games (the legal actions in order, each one's captures, `BestCapture`, the end, the piece counts, the returns) folded into one number recorded with the code before the speed-ups | hand-worked expectations; for the undo, three deliberately broken undos each fail it (the captured dwarfs, the hurled troll, the no-capture counter not restored); `Captures` forgetting shoves, and `BestCapture` forgetting shoves or hurls, each fail it; five broken hash updates (the hurled troll, the captured dwarfs, the side to move, the from-square, undo) each fail it, and the opening's placeholder value did; five broken speed-ups (the hurl check's line reversed, captured dwarfs left in their set, a hurled troll not restored by undo, the pieces walked out of order, a distance off by one in the table) each fail it |
  | `teacher_identity_test` (new, 2026-10-23; also run sanitized; `deep` in the full set as `teacher_identity_deep`, ~8 min beside a trainer since part 6) | quick, 13 s (~40-60 s beside a trainer since part 6) | `AlphaBetaPlayer` (the teacher and the alpha-beta opponent) against its code before the speed-up, kept in the test: on 141 positions of random and capture-greedy games, `Scores` at depths 1 and 2 (23,195 moves) and `Choose` at depths 1 and 2 for two seeds exactly equal; the timings reported; `profile` runs the new code alone, for perf; since 2026-10-23 part 5: `MaterialSearch` (the teacher's search since then) at depth 3 on 30 positions equal to OpenSpiel's unordered alpha-beta exactly (6,223 moves), every ordering setting giving the same scores, and with `deep` depth 4 on 8 positions (2,218 moves); the battle ending inside the search — 60 positions with the no-capture counter 1-3 turns and the turn counter 1-2 turns short of their limits, each shown to end within the horizon; in these builds `MaterialSearch` also checks every 16th frontier node against a full search of it; part 6 (2026-10-24), the transposition table: (a) depth 3 on 30 positions against the reference, a fresh table each and one table for all, each searched twice, 2^16 entries and 16; (b) depths 4, 3, 2, 3, 4 in turn on one table against the search without one; (c) 8 positions searched with their own counters, then 1-3 turns short of the no-capture limit and 1-2 of the turn limit, in the training's game (limit 100; `deep`: the default game too), against the reference; (d) `deep`: depth 5 on 6 positions, the table against none; (e) 800 searches with random windows on one table, each checked by the fail-soft rule against the exact value; part 7 (2026-10-27), the teacher's golden fingerprint — every score at depths 3 and 4 on the first 40 and 6 positions, recorded with the code before the game's speed-ups; part 8 (2026-10-27): the root window at margins 1-3, depths 2-4 — the moves less than the margin below the best exact, the others bounded as promised, the best moves the same; the controls, some bounds not the score and each margin breaking the next one's promise | for part 5: the frontier rule with a hurl worth 1 instead of 4 is caught by that check alone (in `profile` mode, which compares nothing); `BestCapture` without capture steps or without one-square hurls fails `thud_test`; for part 6, five broken tables each fail the quick test: the counters left out of the key (parts 5 and 6c), deeper entries accepted (6b), bounds taken as exact (6b, 6e), keys not compared (parts 5, 6a-c), the bound types swapped (6e alone; before 6e existed only `deep`'s depth 5 caught it) | a troll worth 3 must change the scores; the two seeds must choose differently (they do in 82 positions); part 6: the table ends nodes (6a, 6d, 6e), depth 4's scores differ from depth 3's (6b), the limits change the scores (6c), the windows fall below, above and around the value (6e) |
  | `crosscheck_tests.py` | quick, 0.2 s | `thud_test`'s expectations recomputed by hexparrot's engine (needs hexparrot set up) | 2 known differences listed apart |
  | `playthrough` (in `run_tests.sh`) | full, 3.5 s | the baseline's recorded moves replayed, every line compared (as upstream's `playthrough_test.py`) | a copy with one board line changed must not replay equal |
  | `features_test` | quick, 3 s | the 50 input planes: hand-built positions, the planes against the move generator | — (exact expectations) |
  | `input_planes_test` | full, 65 s (265 s beside a run) | the planes inside the network: net surgery keeps the outputs, each plane reaches exactly its positions, learning reaches exactly the planes present; since 2026-12-02 also a network of the 62 planes widened from one of the 50, on the 12 tactical planes | judged against the next plane's positions it must fail |
  | `feature_probe_planes_test` (`az_feature_probe planes_test=1 games=20`, new, 2026-12-02) | full, 31 s beside a run | the 12 tactical planes (`thud_features.h`, from the observation) against the probe's maps from the game's own moves, every square, exactly, on random games (with `logs=` on a run's self-play: 12,803 of R8's positions, by hand); their speed | every plane lit on at least 50 positions; a position's planes against the maps a ply later must disagree on most; a mutant (only the moved troll's captures recomputed) failed 8,767 comparisons, by hand |
  | `conv_policy_test` | full, ~6 s (247 s → 8 s beside a trainer, 2026-10-15: the learning part stops once the loss halves, in 4-5 steps of the 150 allowed) | the convolutional policy head: each logit at its own plane and square, the masking, learning, checkpoints; since 2026-12-16 its action maps through `to(device, float64)` (they follow the network's device and stay int64: the outputs as in float32, both layouts) | rows and columns swapped must fail; a fresh network's outputs must differ from a reloaded one's; the maps cast with the network's type must fail the `to()` check (tried 2026-12-16: the plain layout's failed) |
  | `augmentation_test` | quick, 0.2 s | the 8 symmetries of observations, moves and policy targets | positions mirrored independently, as text |
  | `identity_test` | full, 88 s | our AlphaZero copy computes as upstream's, bit for bit: outputs (ours with the legal policy off, `SetLegalPolicy(false)`), a learning step, searches with and without noise, rollouts | another network, seed, step must differ |
  | `legal_policy_test` (new) | full, 44 s | the legal policy, our default, against upstream's computation, for the three models, batches of 1 and 32: the values bit for bit, the priors within 1e-6 (measured ~1e-7) summing to 1; reported: searches with it on and off (all 120 identical) | another network's priors must differ |
  | `batch_norm_test` (new, 2026-10-17) | quick, 3 s | the race's fix (`vpnet.h`): beside a thread running Inference without pause our network learns exactly as alone and each batch norm counts one batch a step; `BatchNormCountsDiffer`; evaluation mode after learning; `ConvertBatchNorms` on stale statistics (outputs unchanged, training mode then like evaluation mode, counts and momenta kept); `LossInTrainingMode` changes nothing; since 2026-10-18 `ConvertBatchNorms` without compensation (the dormant probe's fresh network: evaluation mode then computes training mode's losses, to 1.4e-6) | upstream's `VPNetModel` beside the thread must depart (it does: by 1.01); the stale network's training-mode losses must differ (by 0.19); the fresh network's, before, by at least 0.01 (0.08) |
  | `learning_settings_test` (new) | quick, 0.8 s | the learning-rate schedule's factors, the config's round trip and old configs' defaults, `SetLearningRate`, the rate a checkpoint restores, the value-loss weight, the saves under temporary names; since 2026-10-17 `Gradients` (each loss's own gradient over each head, the L2 term's against its definition to 1e-5, unweighted, no step, an empty set all 0) and `SetBatchNormsInEvaluation` (a step at rate 0 moves no output, its losses equal `Loss()`'s, the scales still learn) | a step at the network's rate must move the parameters; weight 1 must move the value head; a step at rate 0 in training mode must move the outputs; training mode's losses must differ from `Loss()`'s |
  | `watchdog_test.sh` (new) | full, 90 s | the watchdog and crash-safe saving: kills during a buffer write and a checkpoint write, a truncated record — the run finishes, every step once; the stop; giving up | a half-written buffer must be refused |
  | `transfer_test.sh` (new) | full, 24 s | `transfer_run.sh` between local folders: checksums, the copy's path, the copy resumes into itself, the original untouched, `--state-only`, a running run refused, an interrupted copy completed | the original's config.json must still point at the original |
  | `gpu_speed_test_test.sh` (new, 2026-12-15; [the machine switch](#plan-machine-switch), H3) | full, ~190 s beside a trainer | `thud/gpu_speed_test.sh` as a dry run on the CPU (`SMALL=1 DEVICE=/cpu:0`) on a tiny run with the 62 planes, bfloat16 and folded_channels_last: every part passes — the sweep at both precisions, two layout summaries, the precision probe's searches from a match's `games=` file, a benchmark period per setting run on `BENCH_DEVICES`, simulations/s for 1 and 2 matches at once, every report section; a rerun skips every part with the report unchanged; also passed with the programs linked to the cu128 wheel (2026-12-15, 31 of 31); since 2026-12-16 part native (H11) with `NATIVE_BIN` = the same programs, a ratio at 1 and 2 threads in `native.txt` and the report — `thud/build_native.sh` itself, a whole library's build, tested by hand (2026-12-16, below); and part branches ([the sweeps](#plan-gpu-sweeps)): 2 copies at once with half the fastest setting's actors on `BENCH_DEVICES`, their sum and overlap in `branches.txt` and the report | `DEVICE=cuda:0` without a GPU must fail the machine part ("torch sees no GPU"); part native with `NATIVE_BIN` an empty folder must fail; part branches with one copy's result removed must measure both copies again (a copy alone would not share the machine), and without a bench must fail |
  | `sweep_test.sh` (new, 2026-12-16; [the sweeps](#plan-gpu-sweeps)) | full, ~2 min beside a trainer | `thud/sweep.py` end to end on a tiny base (the 62 planes, width 8, depth 1, 2 steps): the control and ε 0.4 for the dwarfs, 2 seeds each, one step a branch — four branches at the base's step + 1, each config with the machine's settings, its arm's override and its own path, and the trainer's own record (`learner.jsonl`'s `config`) the same; the base untouched; a round robin of 10 complete matches; the report's spread, the base's gain and the rule; a rerun trains and plays nothing again, the report unchanged | the reading on stand-in ratings: an arm 3 points up with a small spread a candidate (the positive control), a level arm not, one seed an arm no candidate; a misspelt override key refused with nothing prepared; a base not at the step refused; a failing trainer (`/bin/false`) stops the run before any match; a copy of the driver that drops the overrides failed the override checks (mutation, by hand) |
  | `capacity_probe_test.sh` (new, 2026-12-18; [the capacity probe](#plan-capacity-probe)) | full, ~1 min | `capacity_probe.sh` end to end at SMOKE size on a tiny run of its own (2 trainer steps): the snapshot (the buffer byte for byte, the run's last step); the run — the yardstick, four arms (the base 8 x 1, 12 x 1, half the data, a second seed) with their sizes and shares in their summaries and the half-data arm on half the positions, the measures of five networks, the three matches the rules need and none other, the reading line; a rerun trains nothing again | a second snapshot into the same folder refused; run without a snapshot refused |
  | `capacity_probe_report_test.py` (new, 2026-12-18) | quick, 0.5 s | the reading's rules on made-up measures and matches: capacity, plasticity (by the CE, by the match), amount, quality | a CE gap without the match won, and one within the threshold, are no capacity; the base's second seed lower changes nothing |
  | `az_absorption self_test=1` (new, 2026-12-18) | quick, 2.3 s | the gap's estimate on synthetic visit counts around a known t̄: within 0.003 nats of the truth for q = t̄ and for q mixed with uniform | the uncorrected KL at least 0.01 too high (so the correction matters); the real searches in `trainer_test.sh` 29 |
  | `pull_results_test.sh` (new, 2026-12-16; [the machine switch](#plan-machine-switch), H6) | quick, ~3 s | `thud/pull_results.sh` between local folders: the named paths copied with their structure, the buffer, `*.tmp` and unnamed folders left out; a grown file and a new checkpoint copied alone; nothing deleted here; `--final` copies and verifies; `--with-buffer`; the loop copies within seconds and ends on `pull.stop` | a same-size, same-time change must be missed by a plain pass and copied by `--final`; an unreadable source file must fail `--final`; the loop's end must be logged (the first version ended by crashing, and this caught it) |
  | `playout_cap_test` (new) | quick, 1.3 s | playout cap randomisation: off plays the old games; on records about the share, every recorded position a full search; the fast bots | off, every move must be recorded |
  | `precision_test` (new, 2026-10-19) | quick, 1.4 s | the inference precision (`VPNetModel::SetInferencePrecision`) on built networks (random weights and batch norms, a peaked prior): float32 set explicitly bit for bit the default; mixed and bfloat16 within 0.01 of float32 (found 0.0012/0.0005 and 0.0017/0.0038), either policy computation alike; the copy follows learning and LoadCheckpoint bit for bit; learning stays float32 (the same losses and weights, tensor by tensor) | neither lower precision bit for bit float32, mixed and bfloat16 apart, another network 0.27 away (the tolerance tells networks apart); the copy moved by learning. A test-side fix: comparing saved checkpoint files failed — LibTorch writes a file's name into it, so files of different names differ; the weights are compared tensor by tensor |
  | `layout_test` (new, 2026-11-11) | quick, 6 s | the inference layout (`VPNetModel::SetInferenceLayout`): on bare models (both heads, float32) each layout the plain copy's values and logits within 1e-5, through `ValueAndPolicyAt` and `forward()`; controls — a folded copy skips its batch norms (changing them moves nothing, a plain copy 0.25), a fold without ε 0.00016-0.00029 away, the channels-last copies' weights and activations channels-last; on Thud networks each layout infers as its precision's plain copy (float32 within 1e-5, found 2.6e-7, channels-last bit for bit; mixed and bfloat16 within 0.01, found 0.0012 and 0.0028), both policy computations, "plain" bit for bit the default; the copy follows the weights (bit for bit a fresh network loading the checkpoint, the layout set before or after); learning unchanged (bit for bit); the settings' order irrelevant | — |
  | `thread_count_test` (new, 2026-10-20) | quick, 0.2 s | the LibTorch thread counts per thread (`VPNetModel::SetThreadCount`, `VPNetEvaluator`'s `thread_count`: the trainer's `--learner_threads`): a thread's count reported as set, and reaching its operations — a parallel add grew the process by OpenMP's 2 workers at 3 threads, by none at 1; a new thread that sets nothing takes the last count set anywhere (LibTorch's shared value), one that sets its own keeps it; the trainer's order — inference threads set to 2, then this thread to 3: they report 2 after their first batch | the counts 1 and 3 must grow the process differently; without `thread_count` the inference threads must take the learner's 3 (found: [3, 3]) |
  | `position_buffer_test` (new, 2026-10-19) | quick, 0.4 s | the compact buffer (`position_buffer.h`): the round trip (every field exact, the policy's probabilities as the learner's floats) for 1-300 distinct observation values, -0.0, aligned, subset and empty policies; 2,000 positions of random games exact at 6.8x fewer bytes; the same contents and samples as upstream's `CircularBuffer`; its file, upstream's file and `SaveLegacyBuffer`'s each read back the same; growth (a buffer of 1,000 into 2,500: oldest first, then the last 2,500 added); a file cut short refused; also under the sanitizers | a changed observation entry and a changed index byte must show; a file of other positions loads unequal; a file of 2,500 into 1,000 refused (the file of 1,000 loads); the whole file loads |
  | `regression_gates_test.py` (new) | quick, 0.9 s | the gates' arithmetic on made inputs: a network against itself; the blunder rule by hand; positions that do not match skipped; since 2026-10-18 the capacity tests' two monitored rows (dead channels by trunk and heads, the random targets' fit, beside the anchor's and a fresh network's); since 2026-10-19 the trunk's gradients (the weighted ratio and the cosine from the report before the first batch), the late captures (against hexparrot, after 100+ quiet turns; the count equals one by hand) and the inference precision (az_precision_probe's agreement, the near ties, the control; since 2026-11-11 a layout other than plain kept apart and named); since 2026-11-09 the two teacher:5 gates (t5 among the made inputs: 10 measures against itself); since 2026-12-17 (9) the teacher:5 gates unpaired, `--unpaired t5`: against itself, two files pooled with `+` to the formula's standard error ([the references](#plan-references)) | each made regression must fail its gate alone (since 2026-11-09 also the dwarfs' and the trolls' margins against teacher:5 lowered by 5, each side alone; since 2026-12-17 unpaired: 5 lower passes, 20 lower fails — the stand-ins' margins spread −30 to 30 —, and several files without the flag refused); lower long hurls only monitored; a network with every channel dead and no fit reported, never failed; opposed gradients (cosine −1) reported, never failed; battles cut short give fewer late captures, reported, never failed; searches that mostly differ in lower precision, reported, never failed |
  | `dwarf_value_report_test.py` (new, 2026-10-17) | quick, 0.8 s | measurement 4's intervals (`dwarf_value_report.py`): exact values, the 95% intervals' coverage (37 of 40), paired differences, reading the probe's records | resampling positions one by one must narrow the interval when each position is repeated in its game (it does, to 0.51; by games 1.00); a copy of a network must differ by exactly 0 |
  | `ladder_test.py` (new) | quick, 0.7 s | the ladder: known strengths recovered exactly (both links, a chain of matches), the 95% intervals' coverage with noise (77 of 80), differences, player names, loading az_match's files | one player 5 points a battle better must rise by 10 |
  | `position_edits_test` (new) | quick, 1.5 s | the value probe's position edits (`position_edits.h`): the far pieces, a piece removed, a dwarf moved — each against a computation of its own, on 707 positions | removing another piece must give another board |
  | `unsafe_targets_test` (new) | quick, 1 s | the taper's condition (c): the unsafe-move rule (by hand and against the board on 64,633 moves), R, its bootstrap upper end, the design's table of allowed steps | just above each bound must be refused |
  | `untried_move_test` | full, 107 s | the untried-move rules: the formula, and their effect on searches | upstream's rule must spread the dwarfs' searches |
  | `pruning_test` | quick, 13 s | forced playouts and policy target pruning; since 2026-10-27 (1b) a battle's last move with every visited child a lost battle and one playout each — the pruning's best the most visited, not BestChild()'s unvisited choice (the bug: a target of 0/0, a NaN policy target, found by trainer_test's part 4 now and then; runs since R6 do not prune) | k 0 must leave 3x more children short; 1b's control, BestChild() choosing the unvisited child, and the case failing on the code before |
  | `completed_q_test` (new, 2026-10-29) | quick, 3 s | the completed-Q policy target (Gumbel AlphaZero's): against mctx 0.0.71's own functions on five roots (within 1e-12; found ~1e-16), the prior when nothing is visited, the mixed value for unvisited children; real searches give distributions that favour the best-valued child; the trainer's wiring (the network's prior before root noise and policy temperature, the mover's value) on network searches | the controls: another value_scale fails the comparison; the noised priors and the other player's value give other targets |
  | `gumbel_search_test` (new, 2026-10-29) | quick, 10 s | the Gumbel search: its halving schedule as mctx 0.0.71's for eight budgets, its root and inner-node rules picking mctx's actions on hand-built nodes; Thud searches with a network (16 actions, 200 and 100 simulations): the budget, the root's counts exactly the schedule's, min(16, legal) children, the move among the most visited, at scale 0 the highest-prior children | the controls: PUCT's counts break the schedule, another seed visits another set |
  | `reuse_targets_test` (`reuse_targets_test.py`, new, 2026-11-16) | quick, 10 s | `reuse_targets.py` on lines made by hand: the distance, agreement with ties, the mass outside the prior's top three, the noise's effect, its boost and the changed top by hand; the rule's verdicts — full reuse, the reset, no reuse, worse on one side, hold when the noise ratio straddles ½ (full reuse at ¼), a side without noise n/a | the null (every variant the fresh search) decides nothing: the control gate; a deliberate break (an unclear noise reading taken as kept) failed exactly case 7 |
  | `tree_reuse_test` (new, 2026-11-16) | quick, 0.8 s | tree reuse (`MCTSearch(state, reused)`, `DetachChild`, `CountNodes`, `ReusableFor`, `PlayGame`'s `tree_reuse`; since the same evening `SetRootNoise` — the given noise by move on fresh and reused roots alike, an empty list the search as it was, none without root noise — and `ResetRootVisits` — one visit with its mean value a visited child, everything below unchanged): no subtree the old search exactly; re-rooting — the player to move, its reward negated, the visits kept, N new simulations on top with none lost and the root's reward changing as its children's; root noise on a reused root; the reused nodes counted against the memory limit; self-play reusing on both sides, the first target unchanged; against the alpha-beta opponent the network's own tree carried across its move, every root its visits given plus its budget | without reuse no visits given (self-play and against alpha-beta); without noise the reused priors unchanged; a fresh root does not collect; deliberate breaks — no reward flip, no noise, the nodes not counted, the opponent's move dropping the tree, a reused root drawing its noise despite the given one, the reset keeping the reward — each failed exactly its checks; drawn noise with one seed differs per move between a fresh root and a reused one (why `SetRootNoise` is needed) |
  | `search_continuation_test` (new, 2026-11-21) | quick, 1 s; also sanitized | `MCTSBot::ContinueSearch` (the surprise search, #plan-surprise-search): a search of N₁ + N₂ simulations and one of N₁ continued by N₂ with the same seed give the same tree, node for node — on a fresh root (the same peak), on a reused root (the visits given reported alike) and with garbage collection at 1 MB (the same collections, 15); the continuation leaves the root's noisy priors as they were | another seed gives another tree (the comparisons can fail); a search from the root as a reused one mixes fresh noise and changes the priors (the test sees a second mixing); the collection case collects (else it tests nothing) |
  | `deep_search_test` (new, 2026-11-21) | quick, 2 s | the surprise search's selection and self-play with it: share 0 deepens nothing and draws no number by either rule; random at 1 everything, at 0.25 25% ± 1 of 20,000; surprise on a hand-made window (threshold 76 of 1..100, 76 deepened, 75.5 not), 25% ± 1 of an independent stream, the sides' windows apart, the warm-up random at the share; `RootSurprise` on a hand-made root; `PlayGame` — at random share 1 every root its side's deep budget plus the visits given (with and without reuse), with surprise each position deepened exactly when its surprise reached its threshold, with reuse the next search inheriting the deepened tree; since the same evening the deepening's movement (`MaybeDeepen`'s total variation of the visits and the top move's change, as computed by hand on a twin search; in `PlayGame` on every deepened position); since 2026-11-22 how far the deepening's visits carry with reuse (`DeepCarried` on a twin: the visits added at the root, under the move played and under each reply, as computed by hand; in `PlayGame` at share 1 with reuse every deepened position's carried visits within what the next two searches were given, those under the reply within those under the move) | off and on at share 0 play the same game bit for bit (by either rule, with and without reuse), off marks no position; the deepened and the inherited visits' ratio (1.38) must exceed 1.2; carried visits at both levels above 0 (1,971 and 858 of 4,080 in the test's game), none without reuse or with deep search off |
  | `late_sampling_test` (new, 2026-11-23) | quick, 1 s alone | late sampling's move choice in `PlayGame` (#plan-late-sampling), six games of 60 turns at 32 simulations, a fixed skewed prior and value 0: off, the same moves as a call without the new arguments and every move from ply 10 a most-visited one; on (0.5 to ply 40), the first 10 moves as off, every move from ply 40 a most-visited one, some in between not, fewer at 0.5 than at 1; every recorded target in the window the visits (n/N for integer n, N up to twice the budget) | the squared visits — a target at the late temperature — fail the visits test | sampling must happen in the window (the positive control); a battle's last move left out (every child ends it, and `BestChild` takes the proven outcome over the visits: the test's first run failed on it at ply 59 of 60) |
  | `counter_reading_test` (new, 2026-11-26; also sanitized) | quick, < 1 s | the quiet-turn counter's readings (`network_observation.h`, #plan-new-planes, the counter) on games played with quiet moves: at L = 100 both the game's observation bit for bit (300 states, c up to 99); at 200 the plane max(0, c − 100) / 100 on every square and the other planes the game's (600 states), the worked values 0, 100, 101, 150, 199 → 0, 0, 0.01, 0.5, 0.99, the old reading the game's; at 50, c = 0 and 25 → 0.5 and 0.75; tic-tac-toe unchanged; the names | the readings must differ at exactly the states with c > 0 (a reading that returned the game's observation fails) | terminal states left out (the game's observation needs a player to move) |
  | `counter_wiring_test` (new, 2026-11-26) | quick, 2 s | where the reading reaches the network: `VPNetEvaluator` by default the network on the game's observation, with `kTurnsLeft` on `NetworkObservation`'s (L = 200, c = 150), the same at L = 100; `PlayGame`'s recorded observations in the reading given (L = 101, 40 positions), the game's own without it; `AlphaZeroConfig`'s `counter_game_limit` (false by default, written, read back, false from a config.json without it) | the network's prior must differ between the readings (1.8e-5 on the fresh network; its value did not — every rectifier of its value head off — so the first control, on the value, failed and was moved to the prior); 28 recorded positions with c ≥ 2, where the readings differ | — |
  | `value_head_test` (new, 2026-11-26) | quick, 3 s | the value head's size as model options (#plan-value-head): by default vpnet.pb upstream's line exactly and the head upstream's; 4 filters and 32 units for both heads: the file's " value_head 4 32", read back, the parameters' shapes, a checkpoint bit for bit, folded channels-last within 1e-5 of plain; 60 learning steps on one batch halve the value loss | at a learning rate of 0 the loss must not fall (test-side fix: at 0.01 the convolutional head's run diverged, 0.30 → 1.12; at 0.001 both heads fit) | — |
  | `feature_probe_exchange_test` (`az_feature_probe self_test=1`, new, 2026-11-26) | quick, < 1 s | the exchange map (#plan-new-planes, step (b)) on a hand-made position: one costly landing (a line of two hurls back), three safe, nothing else; with the dwarfs to move the same map; since 2026-11-27 step (b)'s rest: the trap map (a troll ringed by eight dwarfs trapped, a far troll not threatened) and the long-move maps (a dwarf's 13-square move east safe with the troll far off, unsafe with a troll one step from its landing; with a dwarf in the way the shorter longest move judged, safe), each with the dwarfs to move the same; since 2026-11-29 the threat maps (a step threat beside a dwarf out of reach; a dwarf a capture takes now not probed; a shove threat from a step that makes a line of three; a fork from one step between two dwarfs; the dwarfs to move the same) and the group map (groups of three, six and one, joined through diagonals) | the trap map's: with one ring square empty the troll escapes (0); the long-move maps': the move south safe on both boards (only the east entry changes); the threat maps': without the third troll no threat, with one dwarf a square further each threatened by a different step (no fork), two dwarfs one capture takes together (no fork); the group map's: a dwarf joining the line diagonally (four); a mutant without the shove flag and with every two-dwarf threat a fork fails exactly the shove and the one-capture checks | — |
  | `value_head_report_test` (`value_head_report_test.py`, new, 2026-11-26) | quick, 1 s | `value_head_report.py`: a variant 0.1 better on each dwarfs' error has their difference by hand exactly, its interval below 0 (clearly better), the trolls' 0 with an interval of width 0; noise added: worse on both sides; files of other positions refused | a variant equal to the control: differences 0, not clearly better | — |
  | `elo_ratings_test` (`elo_ratings_test.py`, new, 2026-11-21) | quick, 1 s | `elo_ratings.py`'s joint fit at `uct_c` 2 and 0.75 (since 2026-12-02 also 0.5: `NAME@0.5`, joined through its bridge to 0.75, unjoined without it, a match at 0.35 left out) on hand-made match files: a network at 0.75 a player of its own (`NAME@0.75`, its row's `uct_c`), at 2 its name, a teacher one player at both; a match at another weight and one with another reduction left out and counted; a lone link of 28-4-8 gives +190.5, the hand value; since 2026-11-27 an experiment's arm (`runR8_eval/e2_R8_1045/train_double`) a side network `E2_double_1045`, one step past 1045 | without the links (the bridge, the teacher at both weights) the players at 0.75 are not joined to the anchor; another folder's `train_double` keeps its path (kind early) |
  | `search_settings_test` | quick, 0.8 s | per-player simulations, policy temperatures, root noise α and ε (InitAZBot); since 2026-11-01 (part 6) the self-play searches' memory limit (`max_memory_mb` through InitAZBot) and the trees' counters: at 10 MB a 400-simulation search of either side never collects and its peak equals the tree's own node count; the JSON keeps the setting, an old config loads 10 | temperatures {1, 1} must change nothing, {2, 1} must spread a sharp prior; with no list both sides noised; at 1 MB the same dwarf search must collect, its peak at the limit |
  | `growing_buffer_test`, `replay_buffer_test`, `az_buffer_truncate self_test` | quick, < 1 s | the growing buffer's size; our replay buffer against upstream's (contents, samples, saved bytes, memory; since 2026-10-15 a file cut short: ours refuses it); truncating a buffer (upstream's format only: files of the compact buffer need not be truncated, they are written under a temporary name); since 2026-10-19 the compact buffer's SampleNewest against upstream's buffer's, before and after it wraps (a different seed: other positions) | upstream's ratchet must show; upstream's must load the cut file without an error (its bug) |
  | `instrumentation_test` | quick, 0.6 s | how a game's end is classified, every ending; since 2026-10-27 `PushPatiently`, the actors' push (it waits for room on a full queue, and returns soon after a stop); since 2026-11-04 `ActorGenerator`, the actors' seeding (64 actors of one clock tick, and their searches, draw apart; repeatable; the clock's high bits count). The actor's use of it was measured once, not a standing test (`~/thud-runs/dupcheck_2026-11-04/wiring.sh`: 8 actors, one step — the start position's targets 6 distinct of 13 with the old trainer, 14 of 14 with the new) | a position one move short; a single try of 50 ms on the full queue fails; upstream's seeding gives the 64 actors one stream, and clocks 2^32 apart one |
  | `alphabeta_training_test` | quick, 0.2 s | games against alpha-beta: only our network's positions recorded, its moves AlphaBetaPlayer's, per-side depths, the log line, the configuration's round trip | another seed must change a move; self-play must record both sides; since 2026-11-07 part 10, the training opponent's finer evaluation: `MakeOpponent` with `alphabeta_finer` off chooses as a plain opponent built by hand (the teacher's finer evaluation on), with it on as one given the finer evaluation by hand — the same moves and `Choice`, both sides; `Choice` (the plain draw even, the finer one's within its ties, its move among its best); the setting round-trips, an older config.json loads without it; PlayGame's choices line (its moves and means as `Choice`'s, the game line as before) — controls: the finer opponent unlike the plain one somewhere, its draw uneven somewhere, the search opponent's game logs no choices |
  | `kickstart_test` | quick since 2026-10-23, ~2.5 s (25 s before the teacher's speed-up, so full until then) | the teacher's scores and policy, the mixed targets, the weight per player; since 2026-10-23 the ties shared by the search (`TeacherTiesBySearch` by hand, the recorded targets exactly, the setting's round trip) | depth 1 must score the position's moves alike; the mixed target must differ from the unmixed; the shared ties must differ from the teacher's and, in a game, from the even ties'; since 2026-11-06 `TeacherTies` (part 9): the configured teacher as one set up by hand, the search's and the terms' sharing as their functions', a plain teacher's policy unchanged — controls: the finer teacher's differs from the plain one's, the search's sharing from the terms' |
  | `teacher_mix_test` (new) | quick, 0.3 s | `az_match teacher_mix_a`: the mix per player, exactly; the values unchanged; the cache | the teacher must differ from the prior at both nodes |
  | `grow_test` (new) | quick, 2.4 s | Net2Net (`net2net.h`): the mapping; the function kept for wider, deeper, both, the linear head, no growth; every tensor accounted for; copies stay equal under training without noise, part with it; a grown network reloads | three: no division; a batch norm's statistics left uncopied; new blocks not the identity — each must exceed 10x the tolerance |
  | `trainer_test.sh` (new) | quick, 44 s | the trainer end to end with every feature of ours on (two device copies, batching, augmentation, pruning, 2 learner batches, alpha-beta games, kickstarting and noise per player, a learning-rate warm-up and schedule, a value-loss weight, mixed precision with the batch norms folded and channels-last since 2026-11-11, recorded in config.json and every step of learner.jsonl): checkpoints, buffer, logs, config; since 2026-11-12 every step's settings in learner.jsonl (`config`, equal to config.json); resuming (the step follows on, the rates the schedule's, logs appended; since 2026-11-12 with `uct_c` 1.25 set between the segments: the resumed step records it, the earlier steps keep 2 — the control); training on from an `az_grow` network (since 2026-12-13 also `shrink=0.5`, part 3b: its own tests, the same seed the same network, another seed another — the control — and `shrink=1` none); `az_restructure` (a new head, frozen trunk; since 2026-10-17 two copies with `--explicit_learning` in the first run and one device in the grown one, each step's batch norms counting exactly its batches; `az_batch_norm_convert` (part 6); also training on at value-loss weight 4 with a warm-up and keep=every — the rates, the gradient sizes, the summary — and with `optimizer=source`); `az_fresh_optimizer`; since 2026-10-18 the capacity tools (part 7): `az_dormant_probe`, `az_plasticity`, `az_restructure copy=none`; since 2026-10-20 the learner's own thread count (parts 1-3: the learner at 3 against OMP_NUM_THREADS 2 in every step's `threads`, kept on resuming) and the trainer benchmark (part 8, `bench_trainer.sh`: a line per setting with its period, learning, wait, games waiting and taken, the bound, the counts as set and a stand-in probe's mean; the buffers deleted, the logs kept; run again, the same results without training); since 2026-10-25 `az_teacher_vs_search` (part 9: on the run's own games with its teacher at depths 1 and 2, two budgets against two references — every candidate's numbers in range, the summaries per side, candidate and reference); part 10 (2026-10-27): the carry-over — the waiting games into the buffer at a run's last step and the note, the resumed first step's record, buffer and collection by exactly the carried counts, the games in play abandoned at the stop; the control, a stale note ignored and removed; part 11 (2026-10-29): a run with --policy_target=completed_q, recorded and logged; the control, the default run logs none; test-side fix (2026-10-29): part 1's check of the prior's distance from the teacher failed once, not reproduced — likely a short step whose self-play had no position of one side (all its games against alpha-beta), which has no statistics then; every side present must carry them and some step both; found 2026-10-30 from its log (a third failure): the side entries were there with 0 positions, so "present" now means positions to measure; part 12 (2026-10-29): a run with --gumbel_search, recorded and logged; the control, the default run logs none; part 13 (2026-10-30): an interrupt while the learner collects — the run exits by itself within 60 s, status 0 (the code before the fix hung there: R7's trainer, interrupted at step 462, waited for ever on the empty queue, its actors pushing no abandoned game); part 14 (2026-10-30): `az_relabel` — the four buffers read back with each position's target the one meant (the tool's own check), the picks a share of each side, the surprise picks the most surprised; the controls: the deep search changes the targets (all_low and all_deep differ, also at the bytes), and in its probe the same network twice pairs to exactly 0 while another does not; part 9 since 2026-10-29 also the Gumbel search's move (`gumbel_move`: one-hot, its agreement 0 or 1 and equal to its mass on the reference's best); part 15 (2026-11-01): the self-play searches' memory limit — part 1's run records the default 10 and logs every side's trees with none collected; the control, a one-step run at 1 MB and 200 simulations, records 1 and its dwarfs' searches collect, their largest tree at the limit and `considered=1,4 gumbel_scale=0` (the candidates named by the count; the control, the two counts' measures differ); since 2026-10-30 `gumbel_sims=0,12` (the names with the budget; the control, the budgets' measures differ) and `targetN` in range, and the search's signals per position in range, their effective moves equal to the summary's for the visits (the same root, computed apart); since 2026-11-12 `uct_cs=` (at the run's own `uct_c` the candidates are the visits and the target exactly; the control, at 0.25 the visits differ) and `ref_uct_c=0.25` (the references alone change: the searches' signals and spread alike, the comparisons not); since 2026-11-14 the teacher's best-scored moves (`teacher_best`: in range, the lines per side the positions' means); since 2026-11-16 their moves and each policy's top moves (`best_actions`, `tops`: as many as counted, and every top_in recomputed from them — the control, MeetBest's own path); since 2026-11-16 part 21, `az_reuse_targets` (each position's eight searches as specified, the noise paired by move, the clean priors plain, the references' simulations, `reuse_targets.py` reading it; controls: the reset cuts visits somewhere, the noise moves the fresh target somewhere, and with noise 0 every noisy search is its clean one, move for move); since 2026-11-21 part 22, the surprise search in the trainer (part 1's run records it off and logs no `deep_share`; a one-step run with it, tree reuse on, exits 0, records it in config.json and every step, both sides a `deep_share` in [0, 1] and one above 0, the deepened more surprised than the others, the reuse's tail logged, the actor log naming it; controls: with the Gumbel search, with playout caps, or a deep budget not above the side's own it stops at its start), and part 23, `az_relabel`'s chains (part 1's run copied with reuse on, arms low, rand and surp, one thread unbatched: the buffers read back, low deepening nothing, rand and surp some of each side, surp exactly the positions at or above their threshold; every target before an arm's first deepening in a game low's exactly — the arms seeded alike; controls: deepening changes targets after it, low's and surp's buffers differ at the bytes), and part 24, `az_teacher_vs_search`'s `judge_depths` (a judge line for every position, the searches' top moves the probe's; at the run's own depths the judge's best moves are the probe's; at deeper depths those a probe at those depths alone finds, position for position; `teacher_absorbed.py judge` reads the pair; controls: the deeper best moves differ somewhere, `judge_depths` without `judge_out` stops at its start); part 25 (2026-11-23), late sampling in the trainer (recorded off by default; a run with 0.5 to ply 40 exits 0, records it in config.json and every step's config, the actor log names it; controls: a drop not above `temperature_drop`, or the Gumbel search, stops it at its start); part 26 (2026-11-26), the quiet-turn counter's reading (false — the turns left — in config.json and every step, read as off by the run scripts, the actor log naming it; the control, `--counter_game_limit=true` recorded and named); part 27 (2026-11-26), the value head's offline test on a smoke buffer (a 4 x 32 head on the frozen trunk and policy head, the run's own head trained on, ReDo at 0.9: each exits 0 with its fatal copy, ReDo and freeze tests, keeps the best by the held-out value loss — the new head's below its batch-0 loss — writes its held-out positions; controls: `freeze=not_value` without `copy=all`, `redo=` without `freeze=not_value`, refused; **flaky**: the new head's improvement on its batch-0 loss in 30 batches failed once in four runs at 0.001 (2026-11-27, then 0.0005) and once again at 0.0005 on 2026-12-13 — the next run passed, and on that run's buffer all of 12 seeds, some narrowly (0.3099 → 0.3001); the buffer differs every run, its actors seeded from the clock; to be made robust — more batches, or the test on a fixed buffer) | the tools' own fatal tests (az_teacher_vs_search's comparison on hand-made distributions, which caught its own wrong expectation on its first run, and since 2026-11-14 `MeetBest` on them — a top move inside, outside, tied across the edge; in part 9 the best-scored groups' share must be what `az_teacher_stats` finds on the same positions at each side's depth (the control that they are the teacher's; test-side fix, 2026-11-14: the first control, the teacher's own top move always among them, failed on its first run and was wrong — with its ties shared, a large group of slightly worse moves can lift one of them above the best group's, as on R8_785 in 5 of 40 dwarf positions), and the uniform policy meet them by their share; in part 9 the even spread must agree 1/legal — ties shared — and spread over exactly the legal moves) (az_grow's control among them; `optimizer=source`'s: a fresh optimizer's step must differ; the dormant probe's killed channel must be found and its values equal Inference's; the plasticity test's wider fresh network must fit better; `copy=none`'s first outputs must differ from the source's; with `learner_threads` 0 the learner must report OMP_NUM_THREADS's 2, part 3); part 17 (2026-11-06): `az_teacher_vs_search` and `az_relabel` on part 1's run copied with the finer settings — they log them, the teacher's policy, the target and az_relabel's bytes differ from the plain run's while the search's visits are alike (the control that only the teacher changed); part 9's control, a mix at the other side's weight unlike the target, moved to part 17 (with part 1's `kickstart_ties=search` an all-tied position's teacher is the visits, so every mix is the target there); part 18 (2026-11-07): `--alphabeta_finer` end to end — runs with it and without exit 0, config.json records it, the actors log it (control: the plain run's do not), every game against the opponent followed by its choices' line; controls: with the search mode, or the teacher's finer evaluation off, the trainer stops at its start (checked in its `main`, for a config.json too); `az_opponent_probe` on the runs' games (also sanitized): the plain draw even, the finer one's within its ties and unlike the plain one somewhere — control: with the finer evaluation off both settings choose alike; a test-side fix (2026-11-07): part 9's Gumbel controls (the counts' and the budgets' measures differ somewhere) on 6 positions a side, not 3 — they once found every position alike in `run_tests.sh --full` (the run's games drawn afresh each time since the actors' seeding fix), passing alone just before; again on 2026-11-14 (the second of three runs that day, the code it tests unchanged between them: still flaky at 6 positions a side — plausibly the untrained network's near-flat values leaving the counts' targets alike at the printed precision, not checked; again on 2026-12-03, in the pre-commit of a change to `elo_ratings.py` alone); and a test-side fix (2026-11-14): `KEEP=1` (keep the test's folder) reached `bench_trainer.sh`, whose own `KEEP` keeps the settings' buffers that part 8 forbids — part 8 failed under `KEEP=1` alone; its calls now clear it (checked with `KEEP=1` around the call, the control the earlier call's kept buffer) **Gap (2026-11-24):** part 9's `az_teacher_stats` sample can hold no troll capture; that line is now `null` for an empty mean (it was `nan`, which failed the part at random) — the empty case tested by hand on R8's logs, not in the part Test-side fix (2026-11-27): part 27's new head trains at 0.0005, as its other two heads — at the default 0.001 it failed to improve once in four runs (a fresh head can collapse there, as variant C did at the 1045 stop); the rerun unchanged passed. Part 28 (2026-12-02): the tactical planes' switch as R8 makes it — the run widened (`az_widen_run`), the originals moved, the trainer resuming on the 62 planes; `az_restructure input_planes=2 optimizer=source`'s learning-step test; controls: a run on the 62 refused, a source never stepped failing the optimizer's test. Part 29 (2026-12-18, [the capacity probe](#plan-capacity-probe)): `az_absorption` searching (K = 4) and `reference=` with its own targets giving the same CE per position, another network's differing (the control); `az_restructure lr_decay= lr_decays= data_share=` — half the positions, the rate lowered twice at its plateau lines; refused: an odd K, targets_out with reference, a time after every game, lr_decays with keep=every, data_share 0 and 1.5. Its first runs before the commit (2026-12-18) found a bug and a test-side error: `reference=` stopped on a target of 1 on a single move (written `1` by `%g`, read back as an integer; the reader now takes both — part 2's measuring step would have stopped the same way), and the data-share count's check rounded 296.5 to 296 (Python's `round`, halves to even) where the program's `llround` gives 297 (now halves up). Part 27's strict check (the fresh head's best below its batch-0 loss, at 0.0005) failed once more in the same runs and passed on the rerun: still flaky, left as it is. |
  | `az_match_test.sh` (new) | full, 97 s | `az_match`: reproducible; the record (openings, sides, the summary's arithmetic); `noise=`, `sample_plies=` and players without a network (alpha-beta, MCTS, hexparrot, since 2026-10-25 the teacher as a player, `teacher:DEPTH`) the same whichever thread; `devices=`; `teacher_mix_a=`; since 2026-10-29 (part 8) Gumbel searches, `gumbel_a=`, `gumbel_b=`: the same whichever thread in both paths, and with one action considered and no noise the same battles at 4 and 12 simulations (every simulation on the prior's best: the Gumbel way, not PUCT's); gumbel_b against a player without a network refused; since 2026-10-30 (part 7) budgets per network, `side_sims_a=`, `side_sims_b=`: 4,4 for both plays the battles of sims=4; since 2026-11-11 (part 10) each network's exploration weight and untried-move reduction, `uct_c_a=`, `uct_c_b=`, `reduction_a=`, `reduction_b=` (`uct_c=`, `reduction=` for both): the defaults given play the default's battles, in both paths, and the summary records nothing for them; (part 11, 2026-11-11) each network's inference layout, `layout_a=`, `layout_b=`: channels-last for both plays the default's battles, the summary records it, folded channels-last with noise runs; (part 12, 2026-11-14) the teacher's depth a side, `teacher:D,T`: 2,2 plays teacher:2's battles, 2,3 its battles where the teacher has the dwarfs, 3,2 those where it has the trolls; (part 13, 2026-11-24) root noise's ε per player, `noise_epsilon=D,T`: 0.25,0.25 plays one value's battles, 0.25,0 those of `noise=1,0`, 0,0.25 those of `noise=0,1`; late sampling, `late_temperature=`, `late_plies=`: at 1 to ply 200 the battles of `sample_plies=200`, the same whichever thread, the first `sample_plies` plies those without it, the summary records it | each option must change the games; 0.25,0.1 must play other battles than 0.25,0.25 (the trolls' value reaches their searches), late sampling other battles than `sample_plies` alone and 0.25 others than 1, and late plies not above `sample_plies`, or with a Gumbel search, be refused; `uct_c_a=0.5` and `reduction_a=0.6` must play other battles in both paths and the summary record them, `uct_c=0.5` for both others than A alone; an unknown layout must be refused; 2,3's battles where the teacher has the trolls and 3,2's where it has the dwarfs must differ from teacher:2's (the depth reaches the side it names), and malformed specs be refused with the usage (`std::stoi` had read `teacher:5,6` as 5); A alone at 6,2 must differ from sims=4 and from both at 6,2, and the summary record it; another seed too (for `teacher:2` the control that its ties are drawn by the seed); the summary must record the devices, and `gumbel_a`; for Gumbel: scale 0 must differ from 1, gumbel_b from gumbel_a, and 4 considered at 4 and 12 simulations must differ; part 14 (2026-11-26), the quiet-turn counter's reading: `counter=turns_left` the default's battles, unrecorded; at a limit of 100 `game_limit` plays its battles — the controls: at 200 `counter=game_limit` and `counter_a=game_limit` each play other battles (than the default and than each other), recorded; an unknown reading refused. **Gap:** the move played, the halving's winner (`GumbelAction`, tested in `gumbel_search_test`), is not told apart from the most visited child here |
  | `frontier_bound_test` (new, 2026-11-27; also sanitized, `quick`: depth 4 on every 15th position, no depth 5) | full, 126 s (quick 40 s) | the search's bound one ply above the frontier (#plan-alphabeta-speed, (iii)): every root move's score with it as without it (the search as before, tested against references in `teacher_identity_test` and `threat_search_test`) at depths 3-5, the threat term off, `kScan` 0.25,0.25, `kCaptures` 0.25,0 and 0.5,0.5, without a table and with one shared, on 127 positions with copies near both limits and a boxed-in dwarf; at margin 1 the root window's promise in both (the best score the same, a move less than a point below it exact and the same, the others at most best − 1) | the bound must end nodes where it can act (depth 4 at margin 1, depth 5 at both: at depth 3, and at margin 0 below depth 5, alpha is −∞ two plies up, so nothing may change there — checked: the same nodes); with a threat term the guard must decline it somewhere (22,730 times: frontier sides with too few pieces free) | — |
  | `search_features_test` (new, 2026-11-27; also sanitized, `quick`: depth 3 and 4 on every 15th position, enhanced transposition cutoffs from depth 3) | full, ~15 min | the search's other exact switches (#plan-alphabeta-speed): `staged`, and on it each of PVS, the history heuristic, countermoves, the exchange order, iterative deepening, enhanced transposition cutoffs from depth 4, the lazy frontier (also with `scan` 0.25,0.25), all of them, and the automatic rules — against the search with none of them, every root move's score equal at depths 3-5 (margin 0), the root window's promise at margin 1, the threat term off and the run's `captures`, with and without a table | `staged` must visit the same nodes (it keeps the order); every other switch must change the nodes somewhere (else it proves nothing); enhanced transposition cutoffs must end nodes; the lazy frontier must spare the scan somewhere with a threat term and visit the same nodes without one. **Test-side fix** (2026-11-27): in `quick` the cutoffs from depth 4 never acted below a depth-4 root, so their controls failed there (the full run passed): from depth 3 in `quick` | — |
  | `threat_search_test` (new, 2026-11-04; also sanitized, `quick`: depth 2) | full, 17 s (35 s sanitized) | `MaterialSearch`'s threat term (*The teacher's finer evaluation*): `kOff` today's search, scores and nodes, also after a threat setting and back; `kScan` and `kCaptures` equal a reference written in the test — plain negamax, no table, its frontier by brute force from `LegalActions` and `Captures` and the same board with the other side to move — at depths 2 and 3 (98,000 moves), three weights, with and without a table, on 124 positions with copies 1-3 turns short of the no-capture limit and 1-2 of the turn limit; the root window at margin 1; `deep`: depth 4 | coverage required: threatened frontier nodes, threats where a quiet move ends the battle, capture lines recaptured, frontier sides without a quiet move (a boxed-in dwarf); `kScan` with weights and `kCaptures` at 0 must change scores; the battle's end ignored is caught |
  | `teacher_terms_test` (new, 2026-11-04; also sanitized) | quick, 0.1 s | `teacher_terms.h`'s two terms on the hand-built positions of `teacher_terms_test.py`, both sides to move; `PositionalScore` | (the cross test) |
  | `teacher_terms_py_test` (`teacher_terms_test.py`, new) | quick, 0.1 s | the fit's six terms on hand-built positions worked out by hand, the start's values, pyspiel's text parsed | the reach from one square, or the distance in steps, is caught |
  | `teacher_terms_cross_test` (new) | quick, 0.2 s | the two terms in C++ against the Python fit's, 400 random positions | coverage required: 50+ positions with a reach, 4+ troll-pair counts |
  | `terms_fit_test` (new) | quick, 6 s | `terms_fit.py` on data of known weights: recovery, the intervals resampling games, the held-out comparison, the replay's own check | resampling positions one by one narrows the intervals (and is caught); a term of no effect covers 0 |
  | `teacher_absorbed_test` (new, 2026-11-16) | quick, 0.6 s | `teacher_absorbed.py` on lines made in `az_teacher_vs_search`'s format: `absorbed`'s null (the prior's top moves the reference's: every difference 0) and controls each way (+0.5 above 0, −0.5 below), ties shared; `judge` by hand (cleared 1 and 0 against the control 2/15, kept 1), a file against itself; the pairing — the searches may differ between the files (they do not repeat exactly from run to run), another legal count, prior top move or a missing position refused | the controls each way must be detected; the shallow file's top moves must be the ones used |
  | `sanitized` (in `run_tests.sh`) | full, 10 s | `replay_buffer_test`, `features_test`, `az_buffer_truncate` under AddressSanitizer and UBSan | the binaries must carry ASan's instrumentation (and ASan was seen catching a heap overflow here) |

  **Faster tests** (the user, 2026-10-15/16): done, no weaker — `kickstart_test` (its cost
  timing behind `cost=1`) and `conv_policy_test` (stops once the loss halves); done,
  barely weaker — `legal_policy_test` reports its search comparison on 20 positions
  (required parts unchanged; 50 s → 18 s), `az_match_test` at 4 simulations (128 s → 55 s).
  **Tried and reverted:** `untried_move_test` with its position-supplying game at 25
  simulations — the positions do matter to it: upstream's rule then visited a median of 87
  dwarf moves, below its 90, and lowering the threshold would weaken it (my claim that it
  would lose nothing was wrong). `identity_test` unchanged (the user).

  **Not covered by any test** (the gaps, to be kept current):

  - *The probes and analysis programs* (`az_blunder_probe`, `az_dwarf_value_probe`,
    `az_risk_probe`, `az_long_capture_probe`, `az_feature_probe`, `az_input_plane_trace`,
    `az_capture_targets`, `az_teacher_stats`, `az_search_cost`, `az_target_quality`,
    `az_head_probe`, `az_noise_probe`, `az_forgetting`, `az_merge_buffers`,
    `az_precision_probe` — whose empty sets' quantiles printed as `nan`, not JSON, until
    2026-10-21, found when its control agreed in all 600 positions and the gates could not
    read R231's file; now `null`): measurements
    with their own placebos or controls where they have one, but no unit test of their
    helpers (e.g. the blunder probe's safe-move rule) — the value probe's position edits
    are tested (`position_edits_test`), since the taper's condition (d) acts on that probe.
  - *The Python tools*: `watch_run.py`, `analyse_games.py`, the night queues — tested by
    hand once each, no tests (`ladder.py`, whose ratings decide promotions, has
    `ladder_test.py`).
  - *`az_match` options outside `az_match_test`*: `capture_floor_a`, `share=1`,
    `progress`, `cache`, `inference_threads`, `untried_a`/`untried_b`,
    `temperature_a`/`temperature_b`, `sims_a`/`sims_b`; `SelfPlayChooser`'s sampling only
    end to end. Its default path to `hexparrot_player.py` is found from the binary's folder
    and is right only for `build-shared/` (the test passes it explicitly).
  - *Moving a build folder* breaks its incremental build: each object's dependency file
    names it by its full path, so after the rename `build-checks/` → `build-tests/`
    (2026-10-15) nine objects had no header dependencies left and were never rebuilt —
    harmless until a header changed a class's layout (`VPNetModel`'s new member,
    2026-10-17): `pruning_test` crashed and `trainer_test` aborted, both linked with a stale
    `alpha_zero.o`, and the pre-commit hook stopped the commit. Fixed by a clean rebuild of
    `build-tests/obj/`; after moving a build folder, delete its objects.
  - *The trainer's batch norms* (2026-10-17): until the fix no test pinned the mode its
    learning steps ran in — on one device the inference threads decided it
    (*Upstreaming*, candidate 4). Now `trainer_test` requires each step's batch norms to
    count exactly its batches, with two copies and with one, and `batch_norm_test` has
    upstream's class as the control.
  - *The trainer*: its evaluators (`trainer_test` runs none), `explicit_learning`,
    resignation (`cutoff_probability`, off in our runs), `inference_cache` sizes, the
    learner's statistics' numbers (tested once by hand, 2026-10-03).
  - *Sanitizers on the LibTorch programs*: only the three tests without LibTorch run
    sanitized; ThreadSanitizer was never run on the trainer's or az_match's threads.
  - *CUDA*: nothing here (no GPU); the device code runs with CPU copies only. The setup
    script's smoke test (step 8) covers it on the machine.
  - *The setup script* (`thud/setup_machine.sh`): run on a fresh clone here (2026-10-15,
    every step passed); never on x86, with apt, or with a CUDA wheel. *`transfer_run.sh` over ssh*: untested (no second
    machine; between local folders it is tested).
  - *The warnings*: `-Wno-everything` remains in `build.sh`, `tests.mk` and `programs.mk` (to be narrowed,
    CLAUDE.md); without it the game's header warns once — `ThudState`'s defaulted copy
    assignment is deleted, as in 25 upstream games: harmless, left as upstream writes it.
  - `az_restructure` into another width or depth stops by design (the checklist above).
  - *Stage-1 programs on upstream's AlphaZero* (`az_layout_probe`, `az_throughput`,
    `az_reuse`, `az_buffer_stats`) are not in the suite.

  **Where a test, not the code, had to change** (the user asked that this be noted): no
  test needed a change in the game or in our AlphaZero code. `pruning_test` and
  `untried_move_test` were written for trained networks: on untrained ones their
  controls fail (a near-uniform prior binds no forced playouts; values near 0 spread no
  search), so `make_test_network` gives the networks a trained one's shape
  (`policy_scale=5`, `value_bias=-1`) — the tests themselves unchanged, `untried_move_test`
  run on 1 game instead of 6 (a whole game of 800 plies at 100 simulations each). Fixed in
  the new tests while writing them: `az_match_test` compared the games files byte for
  byte, but battles are written as they finish (sorted now); `trainer_test` tested
  `az_restructure` into 12 x 2 (now a new head, after the finding above); `grow_test`
  left LibTorch unseeded (its controls then varied from 5e-4 to 7e-3 between runs; seeded,
  each control must exceed 10x the tolerance); the sanitized test's control tripped over
  `pipefail`; `trainer_test` required a game against alpha-beta in 2 steps at a share of
  0.3, which fails 4% of the time (0.7^9; now 0.5 over 3 steps, 1 in 2,000). Refactored for the tests, each shown to change nothing: the growth into
  `net2net.h` (byte-identical checkpoints), `TeacherMixEvaluator` into
  `thud/experiments/teacher_mix.h` (identical games and summary). Found on the way: the
  playthrough instruction in CLAUDE.md and Phase 4 (regenerate and diff) could never pass —
  a new playthrough plays new random moves; corrected to upstream's replay. Later the
  same day, with the GPU checklist's features: `learning_settings_test` first compared
  outputs after a step at rate 0, which move through the batch norms' running statistics
  at any rate (now the parameters); `watchdog_test`'s killer was too slow to catch a
  checkpoint being written (now a larger network and a tight poll), and its control's
  test was malformed; `transfer_test`'s stand-in trainer exited at once. **The tests
  found four defects in the code** (none in the game): upstream's `json::FromString`
  stops the program on a line that does not parse, so the first tolerant resume died on
  a truncated record (now only whole lines are parsed); the record after a fragment
  joined it and was lost (now the logs' unfinished lines are ended); upstream's
  `LoadBuffer` loads a cut-off file without an error (ours now refuses it); `az_grow`'s
  default learning rate was the optimizer's, which a schedule scales (now vpnet.pb's).

  **How we tune the algorithm settings** (group 3; decided with the user, 2026-10-05: on
  the GPU, not here): (1) a cheap filter first, search only — a fixed strong network
  (e.g. G''s latest) against itself with different search settings (`uct_c` 1 / 2 / 4,
  the untried-move reduction 0.1 / 0.2 / 0.4, …), 40 pairs each: minutes on a GPU; it
  shows which settings make a trained network *play* better, not which make it *learn*
  better, so it only prunes the candidates; (2) training branches from a common
  checkpoint (as run D branched from C), each candidate ~10 steps, **2-3 runs per
  value** — branching is far cheaper than training from scratch and tests the setting
  where training stands (early-training effects are not covered); (3) evaluated by the
  ladder (each branch against the 2-3 nearest anchors, 40 pairs; adopted only if its
  rating beats the baseline's across the runs) and by the trainer's statistics per side
  (losses, the dwarfs' prior, self-play margins — catching a setting that helps one side
  and stalls the other, or a drift like run W's); (4) one or two settings at a time:
  `uct_c` with the untried-move reduction (both shape exploration), then root noise α
  (perhaps per side; and ε — with tree reuse on, if it is by then: reuse leaves the noise a
  smaller share of the root's visits, so the two are tuned together — the user, 2026-11-16, who
  would raise the noise there if reuse halves its effect), then the temperature's drop. At the GPU's speed a 10-step branch
  takes ~15-30 minutes: 3 values x 3 runs, a few hours per setting. The evaluation
  watcher (*Instrumentation*, item 5) shows early when a branch falls behind, so it can
  be stopped, and the game analyser (item 6) how its play differs. (5) **Not once** (the
  user, 2026-11-11): the best search settings move with the network — once it predicts more
  accurately, a deeper, narrower search pays — and with the budget and the network's size;
  so the filter for `uct_c` (with the untried-move reduction) is run again on the newest
  network whenever its strength, its size or the simulations change (here at a stop, ~1.6
  hours for three values; Claude's proposal for the trigger of strength alone: every ~100
  steps, five stops, or when the ladder shows a clear gain).

  <a id="plan-gpu-sweeps"></a>**The training sweeps on the GPU, the detailed plan** (the user, 2026-12-16:
  build the sweep code now, so that paid hours compute; *the machine switch*, H9). For the settings that
  shape the training data — root noise (α, ε per side), the temperature and its drop, late sampling —
  which a match between searches cannot test (they act only in self-play), so training branches, step (2)
  of the method above. **What the 10-05 sketch missed, worked out 2026-12-16:** R8's buffer holds 458,752
  positions and a step adds ~3,121 (64 batches of 1,024, each position used 21 times), so it turns over in
  ~147 steps: after a 10-step branch 93% of what it learns from is still the base's data, after 20 86%,
  after 40 73%. A data setting's effect is diluted accordingly, and R8's own gain is now ~0.3 points a
  segment. So the branches must be long — **at least 40 steps (a quarter of the buffer new), better ~75
  (half)** — and only the GPU's speed (the speed test's trainer benchmark, and how many branches it runs
  at once, part `branches`) says whether that is hours or days; L is fixed then, in this plan, before
  any branch runs. (A smaller buffer for the branches would turn them over sooner but changes the recipe
  being tested; not done.)
  - **The design, per setting**: from one base (R8's state at a stop: its checkpoint, optimizer and
    buffer), V arms — the control (R8's value) and two others, one each side of it — times S seeds (S = 3
    by default; the actors seed from the clock, so seeds differ), each trained L steps with R8's recipe
    but the one setting. Then a round robin of every branch's final network against every other's and
    against the base network (40 pairs each, the stops' match settings: 400/200, `uct_c` 0.5, bfloat16):
    for V = 3, S = 3, 10 players, 45 matches.
  - **The reading, fixed here before any branch:** each player's rating from the pair margins by least
    squares (margin(i, j) ≈ r_i − r_j, the ratings summing to 0); an arm's effect = the mean rating of its
    branches minus the control branches'; its uncertainty from the branches themselves — how far each
    branch lies from its arm's mean (the residual variance, N − V degrees of freedom, N the branches), so
    that the training noise between seeds, which the control's own seeds show, counts, not only the
    matches' noise. **An arm is a candidate if its effect's 95% interval (Student's t) lies above 0**;
    several: the largest effect. The base's rating against the control's shows what L steps gained at all.
    A candidate is a recipe change: the user decides (and on a confirmation first).
  - **The settings and values, proposed (the user's to change before the first sweep)**, in order: (1)
    the dwarfs' root noise ε 0.1 / **0.25** / 0.4 (the weaker side, where the room is); (2) the
    temperature's drop (the plies sampled at temperature 1) 5 / **10** / 20; (3) the trolls' ε 0 / **0.1**
    / 0.25; (4) α 0.05 / **0.1** / 0.2 (both sides); (5) late sampling's temperature 0 / **0.5** / 1 (to ply
    40). R8's values in bold; each sweep from the base its predecessor's candidate leaves (one change at a
    time, as SPACING).
  - **What runs where**: on the GPU machine, R8 paused (or R8 there as one more branch-sized trainer, if
    the speed test shows room); the branches k at once by part `branches`'s figure; the round robin's
    matches as many at once as part `match` found best; everything pulled home (`pull_results.sh`), the
    report read here.
  - **Built 2026-12-16**: `thud/sweep.py SPEC prepare|train|evaluate|report|run` — the spec (a JSON file:
    base, step, steps L, seeds, arms with their config overrides, the trainer's and the matches' settings,
    how many at once) and every stage resumable (a branch trained to its last step, a match with its
    summary, skipped); `thud/sweep_test.sh` (its test, below in *Tests*: a tiny sweep end to end, 2 arms x
    2 seeds, the trainer's own record of each branch's settings, the reading on stand-in ratings with a
    candidate as the positive control; passed). Part `branches` of the speed test
    (`thud/gpu_speed_test.sh`, after `bench`): the trainer benchmark run 2 (and 4) times at once, each
    with that share of the fastest setting's actors (its batch at most that) and inference threads (at
    least 1), against one alone — `branches.txt`: each copy's period, the states/s and branch-steps an
    hour in all against one trainer's, and how much the copies' timed steps overlapped (a short overlap:
    they took turns, and the sum overstates); a count whose copies did not all finish is redone, all
    together. In the dry run on this CPU (tiny network, beside R8) 2 at once gave 1.26x the branch-steps
    an hour of one, the timed steps overlapping 57% — a test of the part, not a figure for the GPU.

**Margins as the value target** (checked 2026-09-25). Thud's returns are the final margin
over 32 (`THUD_RULES.md` §7), which is the objective we want: a match is won on the
combined margin (the match question is in *Deferred decisions*).

- Learning handles it. Every position's value target is player 0's actual return, a real
  number (`alpha_zero.cc:363-369`), learned with squared error (`model.cc:353`) through a
  `tanh` output (`:204`), so the value head learns the **expected margin**. The code
  assumes only two players and zero-sum (`vpnet.cc:120-124`). Only monitoring statistics
  count by sign: wins and draws (`alpha_zero.cc:364`), and "value accuracy" as "predicted
  the winner" (`:378-379`). Evaluation averages are mean margins, so report the share of
  games won and the mean margin, per side.
- The search's `uct_c` scales only the exploration term (`mcts.cc:103-111`), so it absorbs
  the scale of the values; like every game, Thud needs it tuned, margins or not. What it
  cannot absorb is their level: **a move not yet tried counts as 0**, an even game
  (`mcts.cc:108`). An untried move with prior P scores `c * P * sqrt(N)`; a tried one its
  value v plus `c * P * sqrt(N) / (1 + n)`. So, from the formula (a hypothesis until
  measured), with 50 simulations and `uct_c` 2 (`c * sqrt(N)` ≈ 14):
  - The side that is **losing** (v near −0.8) keeps a tried move only while its bonus
    `14 * P / (1 + n)` exceeds about 0.8, and otherwise tries a new one. With a flat prior
    (an untrained network: P ≈ 0.002 over the dwarfs' ~450 moves) that means a new move
    every time, never deeper, and a near-flat policy target. A sharper prior mitigates
    this: a move with P = 0.3 is kept for about 5 visits. So this side mostly suffers
    early in training — when the dwarfs lose everything (smoke test).
  - The side that is **ahead** (v near +0.8) tries a new move only if `14 * P` exceeds v,
    here P above about 0.057: below the root, where no Dirichlet noise reaches, it follows
    its prior. **That is AlphaZero's own design**, and more strongly so: AlphaZero counts
    a move not yet tried as a **loss**. Its pseudocode gives an unvisited node the value 0
    on a 0-to-1 scale (`Node.value`, and `backpropagate` adds `1 - value` for the other
    side); Leela Chess Zero's reading is "AlphaZero just considered unvisited nodes as
    lost", −1 in their terms (lczero.org blog, 2018-12). MuZero's official pseudocode
    likewise gives an untried move the lowest value seen (`ucb_score`, `MinMaxStats`;
    arXiv 1911.08265, ancillary `pseudocode.py`). Exploration beyond the prior comes from
    the root noise, and the policy learns from the root's visit counts. Not a flaw.
  So what is OpenSpiel's own is the losing side's burst of breadth, from counting untried
  moves as even games; with AlphaZero's choice the losing side would also follow its prior
  (at v = −0.8 an untried move needs `14 * P` above 0.2, P above about 0.014). Other
  choices: KataGo uses the parent's value minus `0.2 * sqrt(prior mass of the moves already
  tried)` (arXiv 1902.10565, section 2); Leela Chess Zero offers a fixed value (default −1)
  or the parent's value minus a reduction. **Measured** (below, and in stage 1): the
  dwarfs' searches spread one visit per move once the network judges them lost, at 100
  and at 400 simulations. No flag in upstream changes it. **Done in our copy** (stage
  3a, 2026-09-27): three rules behind `--untried_move_value`, defaulting to the siblings'
  mean minus a reduction (user) — see the roadmap.

**Measured 2026-09-26: at 100 simulations the dwarfs' searches are pure breadth.** From
the replay buffer of the clean 64 x 4 trainer run (100 simulations, 11 small learning
steps; `thud/experiments/az_buffer_stats.cc`, which reads the visit counts every position
stores as its policy target):

| Per search (median) | Dwarfs | Trolls |
|---|---|---|
| Legal moves | 265 | 48 |
| Moves that got any visit | 99 of 100 simulations | 5 |
| The most visited move's share | 1% | 44% |
| Effective number of moves, exp(entropy) | 99 | 3.5 |

Every simulation of a dwarf search goes to a new move — never a second look — so the
dwarfs' policy targets are nearly flat, while the trolls' searches stay on their prior's
favourites. As predicted from the formula: the dwarfs' values are below 0 (their mean
return target was −0.125, losing by 4 points), so every untried move, counted as an even
game, outranks every tried one. A slightly trained network at 100 simulations. **Stage 1
showed it persists** (a watcher recorded these statistics after every learning step):
through all 16 steps of run A the dwarfs' searches visited 95-99 of 100 moves, and in run
B (400 simulations) 62 moves while untrained, 220 once the network judged the dwarfs lost.
The trolls' searches narrowed to 2-3 moves while they won easily and widened when games
were close.

**Settings to determine empirically** (user asked, 2026-09-25). `alpha_zero_torch_example`
defaults in brackets; the ones Thud makes most uncertain first:

1. `--uct_c` (2): the balance between the values and the exploration bonus — every game
   needs it tuned.
2. Root noise `--policy_alpha` (1) and `--policy_epsilon` (0.25, as AlphaZero's
   `root_exploration_fraction`). AlphaZero: "Dirichlet noise Dir(α) was added to the prior
   probabilities in the root node; this was scaled in inverse proportion to the
   approximate number of legal moves in a typical position, to a value of
   α={0.3,0.15,0.03} for chess, shogi and Go respectively" (arXiv 1712.01815,
   *Configuration*; checked 2026-09-25). Scaled the same way from chess (α times the move
   count constant, with chess's typical ~35 legal moves — a common estimate, not checked
   here), Thud's two very different counts — the dwarfs' median 330-470 and the trolls'
   26-39 (Phase 5) — give α about 0.02-0.03 for the dwarfs and 0.3-0.4 for the trolls,
   but the C++
   bot applies one α to whichever side is at the root (`alpha_zero.cc:178-179`,
   `mcts.cc:284-290`). α·n sets roughly how many moves the noise lands on: AlphaZero's ~10
   is a handful; the default α = 1 gives the dwarfs ~400, noise spread evenly like 25%
   uniform. **Chosen: α = 0.1** (user, 2026-09-25), the geometric-mean compromise — α·n
   about 40 for the dwarfs and 3 for the trolls, 4x and 3x off AlphaZero's rule.
   **Follow-up:** once `uct_c` and the simulations are chosen, compare 0.1 with 0.03 and
   0.3 in short runs, read per side; if the mismatch between the sides turns out to
   matter (for example, one side's policy collapses onto a few moves), the clean fix is
   an option to set α = k / (number of legal moves) per position — the paper's rule, for
   any game, and a candidate upstream PR, but an upstream change, so ask first.
3. `--max_simulations` (300): strength against cost; with 450 dwarf moves, few
   simulations cannot cover the moves. AlphaZero used 800 a move; KataGo recorded only
   searches of 600-1,000; "AlphaZero can fail to improve its policy network, if not
   visiting all actions at the root" (Danihelka et al., ICLR 2022, Gumbel AlphaZero).
   **100 for now** (user, 2026-09-27): it beat 400 at equal machine time early in
   training (stage 1); not assumed good enough later — revisit with playout caps (3b).
4. `--temperature_drop` (10 moves sampled before playing the best; AlphaZero's
   pseudocode has `num_sampling_moves = 30`, as mirrored on GitHub by mikolajblaz): Thud
   always starts from the same position, and games here last 100-450 moves, so this and
   the noise are what make games differ.
5. Resignation, `--cutoff_probability` (0.8) and `--cutoff_value` (0.95): **leave it off**
   (`--cutoff_probability=0`; discussed with the user 2026-09-25). It is **on by default**:
   each self-play game draws a uniform number in [0, 1) and may resign if it is below
   `cutoff_probability`, otherwise its threshold is `MaxUtility() + 1` = 2, which no value
   reaches (`alpha_zero.cc:202-203`); so 0 turns it off completely, and every run so far
   passed it. Evaluation games never resign (`:293`). With margins, 0.95 means
   an expected win by more than 30 of 32 points, so it would rarely fire anyway. Resigning
   also fits margins badly: a resigned game records the search's estimate as its result
   (`alpha_zero.cc:155-157`), and cuts off exactly what margins reward, playing a decided
   battle to the best score. Decided battles instead run into the end-of-battle limits
   (200 turns without a capture, 800 in all; `THUD_RULES.md` §6), whose results are real
   margins. The cost is self-play time spent in dead tails; measure the share of such
   turns in self-play (*Deferred decisions*, end-of-battle limits) — if it is large,
   lower the no-capture cap rather than resign. Off by default for us, without an
   upstream change, through our flagfile (below).
6. Network size, `--nn_width` (128) and `--nn_depth` (10): capacity against speed.
   **Chosen to start: 64 x 4** (user, 2026-09-26). 32 x 2 recognised hurls (97.9% in the
   layout control) but its convolutions see only 11 x 11 squares, 64 x 4's 19 x 19;
   AlphaZero used 19 residual blocks of 256 filters, KataGo grew from 6 x 96 to 20 x 256.
   Growing ours later: *Notes for later*, below.
7. Training: `--learning_rate` (1e-4), `--weight_decay` (1e-4), `--train_batch_size`
   (1,024), `--replay_buffer_size` (65,536) and `--replay_buffer_reuse` (3), the ratio of
   training to self-play. **Option C of Step 2** (2026-09-30) separates what upstream
   ties together — a learning step every `replay_buffer_size / replay_buffer_reuse` new
   positions, each training `replay_buffer_size / train_batch_size` batches — by fixing
   the batches per learning step, so it adds a setting and changes what the others mean:
   the buffer size becomes only the memory (how many past positions the network keeps
   learning from), the batches per step the amount of training, and together with the
   cadence they set how often each position is trained on. Step 2 picks values only to
   test forgetting (a 4x memory, C's cadence and C's 64 batches); **the values themselves
   are to be revisited later** (user, 2026-09-30) — the memory, the training per step
   and the times each position is trained on — once learning is stable, and again before
   growing the network or moving to the GPU. **The reference for the memory** (user asked
   about an even bigger buffer, 2026-09-30): KataGo samples "uniformly from a growing
   moving window of the most recent data, with window size beginning at 250,000 samples
   and increasing to about 22 million by the end of the main run" — N_window = c(1 +
   β((N_total/c)^α − 1)/α), c = 250,000, α = 0.75, β = 0.4, sublinear in the positions
   generated so far (arXiv 1902.10565, section 3 and appendix C); an ablation "showed
   major overfitting due to lack of data" until its buffer (its "window") was doubled. At our scale it
   gives ~280,000 positions at C's step 15 and ~390,000 at step 29: run D's 262,144 (4x)
   is in line, our former 65,536 a quarter of KataGo's smallest buffer. A larger fixed
   buffer costs no training time with `learner_batches` (64 batches whatever the size;
   saving it each step took ~16 s at 4x), but memory: the trainer used 5.3 GB at 4x, ~8 GB
   at 8x, plus the buffer watcher's copy — WSL's 15 GB allow ~8x at most, 16x needs more of
   the host's 31.6 GB. And a longer memory learns from older, weaker games, which is why
   KataGo grows it sublinearly. So, for long runs (the GPU): a growing buffer in our copy
   — sample only from the most recent N_buffer positions — rather than a bigger fixed
   buffer. KataGo's 22 million came after ~225 million positions (the buffer then 10% of
   all data); by its rule our buffer should be ~4.3x the former 65,536 after 330,000
   positions (85% of all data), ~5.9x after 640,000, ~7.5x after 1 million, ~21x after 5
   million. Sizes need not be powers of two (65,536 is only upstream's default; the
   buffer indexes with `% max_size`): 6x = 393,216 with `replay_buffer_reuse` 18, or 7x =
   458,752 with 21, keeps C's cadence; at ~9,700 bytes a position the trainer needs ~6.5
   GB at 6x and ~7.1 GB at 7x, the buffer watcher's copy ~3.8 or ~4.4 GB more at its peak
   (2026-09-30, estimated; measured on run G''s trainer, 2026-10-05: ~9.9 GB once its
   inference cache was full, 7.4 GB in its first hour).

Speed only, not what is learned: `--actors`, `--inference_batch_size`,
`--inference_threads`, `--inference_cache`, `OMP_NUM_THREADS`. Measurement only:
`--eval_levels`, `--evaluation_window` — but mind the cost: level n plays MCTS with
random rollouts and the solver at `max_simulations * 10^(n/2)` simulations
(`alpha_zero.cc:270-286`), so the default 7 levels at 300 simulations reach 300,000
per move, far too slow for Thud; use fewer levels. Not flags: the value of untried moves (above) and
the game's end-of-battle limits (*Deferred decisions*). There is not budget to tune all of
these: set 2 and 4 from the game's numbers (2 is set to 0.1, 5 stays off), then compare
short runs on the most sensitive (1, 3, 6) at equal cost, read per side against a fixed
opponent. So far 3 is 100 and 6 is 64 x 4 to start (stage 1).

**Our defaults live in `thud/experiments/az_thud.flags`**, passed with `--flagfile` (Abseil
flags, no upstream change): `--game=thud`, `--cutoff_probability=0`, `--policy_alpha=0.1`.
The last value of a flag wins, so flags after `--flagfile` override it; each run's
`config.json` records what it used (checked 2026-09-25, including that `#` comment lines
are ignored). `OMP_NUM_THREADS=1` is an environment variable and goes on the command line.
Add each setting here as it is decided.

**Instrumentation** (the user asked, 2026-10-02: what can we see in our logs, would we
see overfitting, what should we add to judge runs faster?).

*What we have.* The trainer's `learner.jsonl`, per step: throughput (positions and
games a second, inference batch sizes, cache hits); game length (mean, histogram);
wins per side (nearly useless while the trolls win almost every game); the training
losses (policy, value, L2), averaged over both sides; since 2026-10-02 the losses on
new against already trained positions before each step (both sides mixed);
`value_accuracy` (whether the search's value had the winner's sign) and
`value_prediction` (its size, i.e. confidence) at 7 points of each game; the built-in
evaluator against MCTS with random rollouts (a moving average per level, both sides
mixed, a weak opponent). The text logs hold more: each actor logs **every self-play game
with its returns and full move list**, the evaluator every game against MCTS (its side
recoverable from the returns line). Saved on disk: a checkpoint per step and the final
replay buffer — for runs with a 7x buffer through step 16 that is every position of
the run, otherwise only the last ~3 steps (run C had an archive besides; run E's
archive folder is empty). Our
tools work from these after the fact: `az_buffer_stats` (search breadth per side),
`az_forgetting` (a network's fit to older positions), `az_target_quality` (targets
against deeper searches), `az_match` (strength as trained, per side), `az_head_probe`.

*Can we see overfitting?* Partly. The new-against-trained measure shows a generalisation
gap, but (1) it mixes the sides, whose policy losses differ (~5 against ~3 nats), so
a dwarf-only problem can hide; (2) new positions come from the current network's own
play, so they flatter it (in run C' new positions often had the lower loss); (3) it
compares against self-play targets that change as the network does, so losses are not
comparable across steps or runs. What would show it cleanly is a **fixed validation
set**: a few thousand positions never trained on, from varied games, each with a deep
search's visit counts as the policy target and its game's final margin, evaluated by
every checkpoint, per side. Its losses are comparable across steps and across runs
(C, C', G, G' on the same positions), and they measure what we want — closeness to a
deep search — rather than fit to the run's own targets. It would have shown C''s
dwarf weakness during the run.

*What we wanted in the past, and the signal that would have shown it early:* run A's
dwarf collapse — the dwarfs' search breadth per step (99 moves visited); C29's
narrowing — the dwarf policy's entropy falling and its top move matching the search
more often (88%); C''s weak dwarfs — the dwarfs' mean final margin in self-play per
step, a validation loss per side, an early match against the anchor; throughput and
pauses — already logged (the scripts' clock logs).

*Proposed, in order of value for effort* — **items 1-4 decided** (the user, 2026-10-02:
"I think this will benefit us in the future"), **to build after runs G and G'**, as
roadmap stage 5c; items 1-3 built 2026-10-03, item 4 shelved the same day (the pilot);
items 5 and 6 built 2026-10-05 (the user: "if that's helpful for our GPU work we should
implement it now" — the tuning's branches are judged by them); item 7 only if training
turns unstable:

1. **Per-side splits** of everything now mixed: the training losses, the
   new-against-trained measure, `value_accuracy` and `value_prediction`. The learner has
   each position's side to move. Small change in our copy.
2. **Self-play results as margins, per step**: the dwarfs' mean final margin and its
   spread, and how games ended (all of one side captured, no legal move, the 200- or
   800-turn limit). Wins alone say nothing while one side wins everything.
3. **Search statistics per step and side**, from the new positions: moves visited,
   the most visited move's share, effective moves (what `az_buffer_stats` computes
   after the fact); plus, with the root's prior kept in the trajectory, the prior's
   entropy, how far the search moved the policy (KL divergence of the visit counts
   from the prior) and how often the prior's top move is the search's. A search that
   no longer changes the prior teaches the network nothing; one that overrides it
   every time shows a weak policy.
4. **The fixed validation set** above (built once with `az_target_quality`'s
   references; evaluated each step, or afterwards from the checkpoints).
5. **An evaluation watcher** beside the trainer: every few checkpoints a short match
   as trained against the ladder's anchors nearest its strength, rated on the ladder,
   overall and per side, at a priority that leaves the trainer its CPU — a strength
   curve during the run (C' would have shown its dwarfs at −17 at step 8, 3.5 hours
   before its training ended). Harmless for equal-steps comparisons. (Proposed against
   the anchor and E44 at nice 19; built as described below.)
6. **After-the-fact tools**: a game analyser over the actors' logs (margins, captures,
   hurls and shoves per side, how games ended, how varied the openings are), and a
   per-step slicing of a 7x run's buffer for the statistics above (not built: item 3
   logs them per step since 2026-10-03; only older runs would need it).
7. Lower: gradient and weight norms, batch-norm statistics — only if training turns
   unstable.

Runs G and G' (from 2026-10-02) need none of this to be judged: their final buffers
hold every position, with checkpoints for every step and the actors' game logs, so
items 2, 3 (without the prior: it can be recomputed from the checkpoints), 4 and 6
can be computed afterwards.

**Items 1-3 built and checked** (2026-10-03, our copy's trainer; no switch, they only
log): `learner.jsonl` gains `loss_by_side` (each side's policy and value loss and
positions; the model now also returns each position's losses, detached), the
new-against-trained measure's `new_by_side` / `trained_by_side`, `selfplay` (player 0's
return — in Thud the dwarfs' — with a histogram of 21 buckets of 0.1, and the counts of
each `endings` category) and `by_side` (per side: positions, median legal moves, moves
visited, top share, effective moves, the prior's median effective moves, the mean KL
divergence of the visit counts from the prior, how often the prior's top move is the
most visited, and the values' sign accuracy and size at 7 points of the side's own
turns); the learner's text log a line of losses by side, and each actor's game line
its ending. **Tests:** `identity_test` 12 of 12 (one learning step equal to
upstream's: the losses unchanged); in a 3-step smoke run (32 x 2, 20 simulations,
augmentation on) the two sides' losses weighted by their positions reproduce the mixed
ones to ~1e-7 (training losses and both halves of the new-against-trained measure); all
32 logged games replayed in `pyspiel` give the logged ending and return, the margin
matching the pieces left; the per-step search statistics match `az_buffer_stats` on the
same 6,736 positions; `instrumentation_test` (new) plays one hand-built position to
each of the five endings (each with a control one move earlier) plus a cut-off game
and another game's end, 12 of 12, and catches a planted error (the turn limit's `>=`
as `>`); `conv_policy_test` and `augmentation_test` still pass. The prior statistics
are plausible on the smoke run's untrained network (its prior near uniform: 269.7
effective moves of 270) but were not recomputed independently. **First real use:** run
G' continued from 2026-10-03 (`~/thud-runs/stage5b_Gaug_continue.sh`).

**Items 5 and 6 built and checked** (2026-10-05, Python beside our programs; neither
changes training):

- **5. The evaluation watcher**, `thud/experiments/watch_run.py RUN_DIR`. Every 4 steps
  (`--every`) it plays the run's newest complete checkpoint (the trainer writes the
  network, then the optimizer: complete once `checkpoint-N-optimizer.pt` exists) as
  trained against the 2 ladder anchors nearest its last rating (`--nearest`; the first
  checkpoint against the weakest, or the anchors nearest `--guess`), 20 pairs each
  (`--pairs`), each run's rule for untried moves from its `config.json`. Then it refits
  the ladder (`ladder.py`, whose fit is now a function, `fit()`, its output unchanged)
  and appends the checkpoint's rating with its standard error and its dwarf and troll
  strengths, against E44, to `RUN_DIR/watch.jsonl` and to the progress log. Its matches
  join the ladder (`~/thud-runs/stage1_matches/watch_RUN_stepN_vs_ANCHOR.jsonl`). When
  several checkpoints are due it takes the newest, so it falls behind gracefully; it
  stops once `command.txt` has a "finished" line (or at `--until`), and resumes where
  `watch.jsonl` ends; `--all` (2026-10-06) evaluates every due checkpoint, oldest first,
  for a stopped or finished run after the fact. It must not slow or endanger the run. Its matches run in the
  idle scheduling class (SCHED_IDLE, `chrt --idle 0`, allowed unprivileged), not at
  nice 19, which competes as an equal with our trainers (themselves at nice 19); but
  the idle class is not "leftovers only": it weighs 3 against a nice-19 task's 15 (the
  kernel's `WEIGHT_IDLEPRIO`, `sched_prio_to_weight`), so it still gets ~1/6 of a core
  the two contend for — in a first measurement (two 20-second blocks each way, beside G''s
  trainer) the trainer used ~6.0 cores with two idle-class matches running and ~7.3
  with them paused. Whether that costs the trainer speed is the **load test** below.
  `--nice` runs the matches at nice 19 instead. And only with memory to spare: its
  matches keep a cache of 32,768 evaluations (`az_match`'s default, 262,144, took a
  match to 1.4 GB; a cache changes no game, and in matches it answers only ~5% of the
  value requests), which levels off at ~0.76 GB a match (20 threads); with 1.0 GB per
  match plus 1.5 GB available they run at once (OMP 1, a thread per pair, as
  `CLAUDE.md` advises), else one at a time, else it waits — G''s trainer levels off at
  ~9.9 GB of WSL's 15 (7.4 GB in its first hour, its cache still filling), and the
  out-of-memory killer would pick the largest process. (Both numbers were first
  measured too early, at 0.6 and 7.4 GB: on 2026-10-05 the first test's two matches
  grew to 1.4 GB each, swap reached 2.9 of 4 GB and 0.8 GB stayed available before the
  test was stopped.) It only reports: stopping a run stays a decision. **Test:** the
  first test (W24 against C16 and C29, 6 pairs each; expected near W16/W29's −16) was
  stopped for memory before a pair finished; to redo once the machine is free. Its
  first real use was the load test: G'46 against G'44 (20 pairs, finished) and A14
  (stopped with G' at 19:16).
- **The load test** (the user asked, 2026-10-05: does the evaluation watcher slow the
  trainer, e.g. through shared memory bandwidth?), running the night of 2026-10-05/06
  beside G''s trainer (`~/thud-runs/stage5b_load_test.sh`): the evaluation watcher on
  G' every 2 steps from 46 (so it always has matches to play) is the load, and
  `thud/experiments/load_toggle.py` pauses it (SIGSTOP; a match plays the same games
  however it is timed) in one random block of each pair of 20-minute blocks, until
  07:45, logging per block the trainer's and the load's CPU time.
  `load_test_analysis.py` then compares the trainer's self-play speed: the seconds per
  position of the games played entirely inside a block (an actor's game starts where
  its previous one ended), corrected for overlap with learning phases (a full overlap
  costs ~65%), paired within each pair, with a 95% interval. A per-step comparison
  would not do: G''s throughput varies 12-13% from step to step, and spreading games
  over blocks would smear the contrast; on quiet nights (runs E and G) the
  per-block measure varies 2-5%, on W's night (the user on the laptop) 15-17%.
  **Tests:** on G''s and E's old logs with made-up blocks, a planted 5% slowdown is
  found (+6.0%, +2.6 to +9.4; +7.2%, +3.1 to +11.2) and nothing planted reads as
  nothing (19 of 20 random schedules' intervals contain 0); the toggler's 20-second
  test had the load at 0.0 CPU seconds when paused, and resumed it at the end. With
  the CPU time per block it can tell a lost CPU share (the trainer gets less CPU)
  from lost efficiency (the same CPU, less done: memory bandwidth or caches; the test
  does not tell those two apart). If the watcher does slow the trainer, the likely fix
  is the trainer at nice 10 (weight 110, so the idle class gets under 3%, while the
  user's programs at nice 0, weight 1,024, still come first).
  **First result** (5 pairs, 15:48-19:16, until G' was stopped for the buffer fix):
  with the load, self-play was slower in every pair — 34-45% a position in 4 pairs (the
  games inside a block; the fifth +227% on only 6 games), and 13-51%, mean 25%, counting
  every position spread over its game's duration (a measure that smears the contrast,
  so it can only underestimate) — while the trainer's CPU fell only from 7.4-8.0 to
  6.6-7.0 cores (~10%). **So the evaluation watcher is not harmless beside training on
  this machine: it costs ~1/4-1/3 of self-play, mostly in efficiency, not CPU share** —
  the matches' two networks and 20 threads compete with the trainer for the shared
  caches and memory bandwidth (the trainer gets as much CPU but does less with it). The
  trainer at nice 10 would not fix that (it addresses the CPU share only). The second
  half (on the fixed trainer, from step 56) was not run (the user: leave G' alone — the
  answer is clear, and it would have cost G' ~3-4 steps). Consequences: on this
  machine, evaluate between runs, or with far fewer match threads; on the GPU machine,
  measure again (its trainer's inference runs on the GPU).
- **6. The game analyser**, `thud/experiments/analyse_games.py RUN_DIR [--by 4]
  [--jsonl FILE]`. It replays the actors' logged games in `pyspiel` (~2 s for 700
  games) and reports per group of steps: the dwarfs' margin and how games ended; per
  side the captures — hurls (and long ones, 2+ squares), the trolls' capture steps and
  shoves, dwarfs taken per troll capture; the median turn of each side's first capture;
  and the openings' variety (distinct sequences of the first 2, 4, 8 and 16 moves, as
  a share of the games). A game belongs to step k when it was logged between the
  learner's "Step: k−1" and "Step: k" lines — the same games the trainer's own per-step
  statistics count. Two limits of the logs: upstream logs only the first 20 actors (with
  our 32, ~62% of the games), and each resume starts the actor logs anew (they hold the
  latest segment only: G''s steps 1-44 are gone). **Done at the next trainer build**
  (2026-10-05, the buffer fix below): the actor and evaluator logs now append, as the
  learner's does, so a resumed run keeps its games (G' from its resume at 19:56).
  **Tests:** every replay of W's
  698 logged games reproduces its logged returns, and its ending, computed from the
  replay by the trainer's rules, matches the logged one (698 of 698, 4 of them at the
  no-capture limit); the captures counted move by move add up to the pieces missing;
  the per-step margins match the trainer's `selfplay` statistics within sampling noise
  (W steps 17-29, ~62% of each step's games: step 19 −18.66 against −18.60, step 20
  −15.82 against −15.25 — an assignment off by one step would show there); three
  corrupted logs are caught (returns −0.25 for −0.125, a wrong ending, a dropped move).
  It shows known events: **run A's dwarf collapse** at steps 17-18 (the dwarfs' margin
  −8.4 → −22.9, hurls per game 5.6 → 2.3); **run C's narrowing** (65-68% of 2-move
  openings distinct at steps 26-31, against 97-100% in E, G, C' and W before step 25);
  **C''s dwarfs not learning** (~1 hurl per game through step 16, G 6.1 at steps
  13-16). And one new: **W's trolls give pieces away early** — from step 25 the
  dwarfs' first hurl comes at turn 4 (the median; E 24-30, G 31-32 at steps 13-17), before the
  trolls' first capture (turn 7-9), and only 79-80% of W's 2-move openings are distinct
  — consistent with its trolls' drift on the ladder.
- **The buffer's memory, and copies a move would save** (2026-10-05; the memory log
  beside G' found its trainer growing, 9.75 GB at 15:39 to 10.62 GB at 19:16, 6.1-6.4 GB
  of it in the main heap, where the learner writes the buffer). Two causes in upstream's
  buffer (`open_spiel/utils/circular_buffer.h`, `serializable_circular_buffer.h`), shown
  by `thud/az/replay_buffer_test.cc` on positions shaped like ours: (1) once full,
  `Add` copy-assigns a position into the oldest slot, and a copy-assigned `std::vector`
  keeps its storage when that is large enough, so each slot keeps the largest position
  it ever held — a slot that held a dwarf position (median ~240 legal moves, 24 bytes
  each in the legal moves and the policy target) keeps that size when a troll position
  (~16-22) replaces it: +72% over what the positions need after 3 turnovers; (2)
  `LoadBuffer` (libnop reads each vector element by element) leaves spare capacity in
  every vector: +45% right after a resume — for G''s 7x buffer (4.66 GB on disk) ~6.8
  GB. **Fixed in our copy, no upstream change** (`thud/az/replay_buffer.h`,
  `ReplayBuffer`): `Add` moves the position into its slot (the learner takes its
  reservoir sample's copy first), and `LoadBuffer` replaces every element by a copy of
  itself, which holds exactly its size. **Tests:** the same contents, samples and saved
  file as upstream's buffer, and exactly the bytes the positions need after loading and
  after 3 turnovers (upstream's +45% and +72% are the controls); a smoke run of the
  trainer, fresh to step 2 and resumed to 3 (8 actors, 20 simulations, 32 x 2, a buffer
  of 1,024 overwritten every step). **The audit of our other C++** (the user asked: what
  else would a move improve?): the game code has nothing worth changing; the learner
  copies each sampled batch (per step, negligible) and upstream's trajectory queue
  copies each finished game twice (~2.5 MB, once a game: small); the hot spot is the
  batching evaluator, where a simulation's inputs (~7 KB) go through upstream's
  `ThreadedQueue`, which copies in `Push` and again in `Pop` under its lock, and the
  results are copied into the outputs (`vpnet.cc`) and into the promises (and the
  cache's results: upstream's `LRUCache::Get` returns a copy, two of ~4 KB per hit). We
  passed them by pointer and moved them, checked that, and **reverted it** (the user,
  2026-10-05: they save neither compute nor RAM, and similarity to upstream helps).
  **Tests:** a match plays the
  same games before and after (4 pairs, identical); the CPU study's batching benchmark:
  12,025 / 12,275 → 12,293 / 12,459 simulations a second at 32 threads, 24,287 / 24,472
  → 24,277 / 24,571 at 64 — **no measurable gain**: these copies are not what caps the
  batching path (its ~140 µs a simulation lie elsewhere, most likely the thread
  handoffs), and they hold no memory (freed within microseconds), so they save no RAM.
  Both changes ran under AddressSanitizer and
  UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`; a match and the smoke run,
  no report) — which needed `-DNDEBUG_SANITIZER`: with AddressSanitizer, abseil adds
  generation fields to its hash tables unless that is defined (`raw_hash_set.h`), so
  our sanitized code and the uninstrumented abseil in `libopen_spiel.so` disagreed on
  the layout, giving two false reports (a null load in the cache's map, a new-delete
  size mismatch in the flag registry) until it was set. **Run G' resumed on the fixed
  trainer** from step 54 at 19:56 (stopped at 19:16 right after its checkpoint, the
  user allowed it); its memory: the memory log. Freed spare capacity mostly stays with
  the process as reusable space, so the fix should show as no further growth rather
  than a drop (`malloc_trim` after loading would return it; not built).

*Design of items 1-4* (Claude, 2026-10-02; each behind no switch — they only log — but
each with a test that it measures what it claims, as every change here):

- **1. Per-side splits.** The side to move is in every stored position: the
  observation's "trolls to move" plane (`thud::kTrollsToMovePlane`, plane 3 counting
  from 0, one value over the whole plane; `thud.h`), so no format change. The model's loss function gets a variant returning per-position
  policy and value losses (the trainer's means are their averages), and the learner
  averages them per side: the training losses, the new-against-trained measure, and
  `value_accuracy` / `value_prediction` (from each state's `current_player`). Test:
  the two sides' averages, weighted by their counts, reproduce today's mixed numbers.
- **2. Self-play results as margins.** Per step: the dwarfs' mean final margin, its
  spread and a histogram (the trajectories' returns), and how each game ended — all
  dwarfs or all trolls captured, no legal move, the 200-turn no-capture limit, the
  800-turn limit — read from the final state in the actor and carried in the
  trajectory. Test: on a few logged games, replayed from their move lists, the same
  margins and endings.
- **3. Search statistics per side.** Per step, from the new positions' targets: moves
  visited, the most visited move's share, effective moves (exp of the entropy), as
  `az_buffer_stats` computes them (test: equal on a saved buffer). And from each
  root, recorded by the actor as three numbers per position: the network's prior's
  entropy (its own prior, before root noise: the evaluator's cached one, no extra
  network call), the KL divergence of the visit counts from it (how far the search
  moved the policy), and whether the prior's top move is the most visited.
- **4. A fixed validation set** — **shelved 2026-10-03** (the user; *How we evaluate
  networks*, the pilot's result; kept here for reference). Built by a new tool (from `az_target_quality`):
  positions from self-play games of several networks (the untrained anchor, A14, C16,
  D29, E44: varied play, both sides), every 7th position, ~4,000 (~2,000 per side:
  top-move agreement to about ±2 points); each searched without root noise by the
  **reference chosen by a pilot** (*How we evaluate networks*, below; the candidates
  A14 at 8,000 simulations with upstream's rule, pure MCTS, E44) — its visit counts the
  policy target, its root value and the game's final margin the value targets. Stored
  **versioned**: the positions in one file, each version's targets in another (the
  replay buffer's format, so our tools read it), with a note of how the targets were
  made. Never in any training buffer (its games are its own). Scored per checkpoint
  and side: policy loss against the reference visits, top-move agreement, distance (as
  `az_target_quality`), value error. Two ways to use it: the trainer loads it
  (`--validation_set=PATH`) and logs the scores before each learning step (~4,000
  inferences, a few seconds), and an offline tool scores any run's saved checkpoints
  — so runs A, C, C', D, E, G and G' can be compared on the same positions
  retroactively. Tests: the untrained network scores worst; the set ranks our
  networks as the matches did (G'16 above G16, C16 above C'16, E44 above D29 above
  C29); a second build with another seed gives the same ranking. The reference
  network itself is excluded from judging (its own score is inflated).

**How we evaluate networks** (decided with the user, 2026-10-03 — the reasoning, to
keep for the rest of the project):

- **Two jobs, two tools.** (1) *Strength*, by matches. Playing every new network
  against every past one costs quadratically; instead a **ladder of fixed anchors**:
  each new network plays the 2-3 anchors nearest its strength (as trained, pairs with
  the sides swapped, read per side), and one rating fitted to all ladder results
  (Elo-like, e.g. Bradley-Terry on the margins) places it — linear cost. **Built
  2026-10-03: `thud/experiments/ladder.py`** — every game's margin fitted by least
  squares, a player having a dwarf strength D and a troll strength T, a battle with x
  as the dwarfs and y as the trolls expected to end at 32 tanh((D_x − T_y) / 32) (the
  margin's ceiling of ±32; fits better than linear: 42 against 40 of 53 matches
  inside their intervals with every match in); a player is a network as it searched
  (another rule is another player); rating R = D + T, the expected margin per pair
  against the anchor, **E44**, with standard errors and a goodness of fit against every
  match. **The untrained network does not belong on the ladder**: with its matches in,
  the misfits were exactly those — A14, which beats our strong networks, beats it by
  only +26.1 where C16 searching broadly beats it by +46.4: beating a near-random
  opponent does not predict strength between strong ones. So its matches are left out
  (they stay per-side diagnostics). **First ratings** (17 matches between trained
  networks, 13 within their intervals; as trained, against E44): A14 +1.7 ± 2.1, E44 0,
  D29 −5.4 ± 2.1, C29 −10.3 ± 2.5, G'16 −10.5 ± 5.2, C16 −13.3 ± 2.2, G16 −21.4 ± 3.9,
  C'16 −21.5 ± 3.3 — the order of every head-to-head we have (G'16 above G16 by 10.9,
  observed 10.2; C16 above C'16); per side, C''s trolls +7.4 against E44's (its dwarfs
  −28.9), A14's +12.4 (its dwarfs −10.6). **Anchors:** M102 (the top anchor, promoted
  2026-10-12: the convolutional head and the 50 input planes; as trained), K83
  (promoted 2026-10-10; as trained, with its run's dwarf temperature 1.5), H83 (promoted
  2026-10-07 evening; as trained, likewise), G'64 (promoted
  2026-10-07 morning), G'44 (promoted 2026-10-04), A14, E44, D29, C29, C16 (as trained). **Promotion rule** (decided by the user,
  2026-10-04; **tightened 2026-10-06**): a network joins the anchors when (1) it beats
  the top anchor head-to-head in at least 40 pairs with the 95% interval of its pair
  margin above 0 — about 97.5% one-sided confidence, as Leela Zero's gate (55% of 400
  games, ~2 standard errors above 50%); the margin carries more information per game
  than a win, so fewer games suffice — **and (2) its ladder rating is above the top
  anchor's with the 95% interval of the difference above 0** (`ladder.py --compare
  NEW,TOP`, from the fit's covariance, which accounts for the two ratings sharing
  opponents). Test (2) was added after G'73 met (1) by exploiting G'44's dwarfs (+4.7,
  +1.9 to +7.5) while rating no higher (+0.4, −2.0 to +2.8): head-to-head alone can
  reward a network that beats the top anchor in particular (a non-transitive result);
  the ladder weighs every opponent. **(3) The regression gates** (decided by the user
  2026-10-13, refined the same day after the design's third review,
  `thud/DESIGN_dwarf_signal.md` §7; to be set up before the next promotion): tests (1)
  and (2) ask whether a network is better, the gates whether it lost a skill, against
  the top anchor — our dwarfs against alpha-beta depth 1 and our trolls against depth 2's
  dwarfs (40 battles each); blunders against hexparrot (the standard error clustered by
  battle); the trolls our dwarfs kill a battle against hexparrot and alpha-beta depth 1;
  the long-capture probe's built 2-3-square hurls; the trolls' captures (the prior's top
  move a capture where one exists) — each failing if worse than the anchor's by more than
  2 standard errors (analytic or bootstrap; the blunders: ≥ 4 percentage points); long
  hurls (4+ squares) monitored, never a gate. Each gate with a positive control (a
  network known to be worse must fail it: K83 the short-hurl gate, G'64 the blunder
  gate). Together the gates trip on an unchanged network in up to ~15% of evaluations, so
  a failed gate stops the promotion — and a step of D1's taper — until looked into (first
  a rerun of that measure with more battles), not automatically. **R8's teacher:5 dwarfs' gate against
  R8_665 fails often for the anchor's sake** (2026-12-13): at the stops' openings (seed 1) R8_665's dwarfs
  scored −2.20, on 80 fresh ones (seed 2) −4.49, so every network starts ~2.3 points behind it there; it
  failed at 1265, 1365, 1385 and 1425 and passed on fresh openings each time (`t5_gate_rerun_*.sh`,
  `watch_rerun_2026-12-12.sh`). `r8_run_2026-12-13.sh` (from the 1465 stop, started 2026-12-15) reruns it within the stop. Unlike Leela Zero's gate, ours does not choose
  which network generates the training games — it only adds a reference point — so a
  wrong promotion costs little. **G'44 promoted** (2026-10-04: beat A14 by +3.2, +0.7
  to +5.8, 60 pairs); **G'73 not promoted** (2026-10-06; the user: keep G'44 for the
  moment); **G'64 promoted** (2026-10-07, the user: beat G'44 by +8.60, +5.87 to +11.33,
  40 pairs; ladder difference +5.8, +3.7 to +7.9); **H83 promoted** (2026-10-07
  evening, the user: beat G'64 by +11.75, +9.0 to +14.5, 37 of 40 pairs; ladder
  difference +12.2, +8.7 to +15.6 — though it lost every pair to hexparrot's AI the same
  evening, as G'64 did: the ladder compares our networks only). Each new network plays the 2-3 anchors nearest its rating, 40 pairs each.
  When a network passes both tests, a frozen copy joins the ladder. Rating against fixed opponents is, as far
  as we know, the usual practice in AlphaZero-style projects (cite a source before
  relying on details). (2) *Training health*, by the **validation set**: minutes, every
  step, per side, comparable across steps and runs — whether a run still learns and
  where (plateaus, overfitting, one side falling behind). It need not measure absolute
  strength, and stays informative while our networks are clearly below its reference.
- **Outside opponents: players without a network** (2026-10-07; the user asked to look
  for other Thud AIs, expecting them to be stronger for now — rightly). No strong Thud
  engine is published. Those with a computer player: hexparrot/thudgame (hand-written
  rules — greedy captures, blocks against troll lines, an influence map; its
  "lookahead" plays its own rules forward, for the dwarfs only), Saucistophe/Thud
  (alpha-beta, depth 3, material plus troll clustering and mobility with a genetic
  algorithm's weights; there a troll step captures exactly one dwarf, not all or
  none), Schkliba/thud-game (alpha-beta on material), dstu/thud (UCT with random
  playouts), THFlowers/Thud-CLI (one random playout per root move); a Code Golf
  contest (AJFaraday/Thud) got no entries; nothing in Ludii or Zillions of Games.
  `az_match` plays three kinds as side B: `b=hexparrot:LOOKAHEAD` (its own AI, through
  `thud/experiments/hexparrot_player.py`; positions cross, not moves, so a move our
  rules do not allow stops the match), `b=alphabeta:DEPTH` (OpenSpiel's
  `AlphaBetaSearch`, in plies, scoring by material as the battle is scored, plus a
  random tie-break below a quarter point), `b=mcts:SIMS` (OpenSpiel's MCTS with random
  rollouts, as the trainer's evaluator plays it); `games=PATH` logs every move. Checked:
  matches between networks play the same games as the previous binary (3 pairs; the
  control, another seed, differs); reruns against hexparrot repeat their games. **First
  pairs (one each, G'64 at 100 simulations): hexparrot −57 and −53, alpha-beta depth 2
  −46, depth 1 −44 (1 ms a move against G'64's 1.8 s), MCTS-300 +20.** G'64's dwarfs
  step next to a troll to threaten a hurl; hexparrot's and alpha-beta's trolls take that
  dwarf every time (27 of 27, 29 of 29) — all 32 dwarfs gone in 70-80 moves. In G''s
  own self-play the trolls take such a dwarf at once in 23% of cases (1,690 in 60
  games), MCTS-300's in 27% (7 of 26): neither self-play nor the evaluator against MCTS
  ever punished it. Its trolls walk into hurling range (hexparrot's dwarfs hurled 7 of
  8). **The ladder rated our networks only against each other and could not see
  this.** Full matches against hexparrot (2026-10-07 evening): G'64 −55.4 a pair (−56.8
  to −54.0, 40 pairs), H83 −51.6 (−53.5 to −49.8, 40), G'44 −56.4 (20), E44 −55.7 (20)
  — none won a pair; as dwarfs −31.4 to −31.6 (nearly every dwarf lost in every
  battle), as trolls −20.2 to −24.8; our networks thought ~2.4 s a move, hexparrot
  ~0.03 s. **The night's answers** (2026-10-07 16:28 to 2026-10-08 02:47, all against
  the same seeded openings; a match killed by mistake replayed its 9 finished pairs
  exactly): (1) **every run has the blind spot** — D29 −55.0, C16 −56.6, and A14 −47.3
  (its dwarfs −31.2 like all; only its trolls better, −16.1), so upstream's rule for
  untried moves is not the cause: it is self-play co-adaptation throughout; (2) **more
  search does not fix it** — G'64 at 800 simulations −53.9 against hexparrot (−55.4 at
  100), −49.5 against depth 2 (−49.5): the network misjudges these positions; (3) the
  alpha-beta rungs, G'64 / H83: depth 1 −28.1 / −25.2 (H83 won 1 of 20 pairs; as trolls
  only −4.5 / −3.4), depth 2 −49.5 / −49.2, depth 3 −56.4 / −55.0 — **depth 3 thinks
  1.3-1.6 s a move, as long as our networks (1.5-1.65 s): at equal time we lose by 55**.
  Deferred: MCTS-10,000/-100,000 and depth 4. The night of 2026-10-07 (`~/thud-runs/outside_2026-10-07.py`, 21 matches,
  seed 1 for all; **reordered at 17:15 with the user** — `night2_2026-10-07.py`: the
  informative ones below up to depth 3, then run I and its evaluation; MCTS-10,000 and
  -100,000 and depth 4 deferred until our networks beat the lower rungs): hexparrot against G'64 and H83 (40 pairs) and G'44, E44, D29, C16,
  A14 (20 — is the weakness common to every run, A14's upstream rule for untried moves
  included?); alpha-beta depths 1 and 2; G'64 at 800 simulations against hexparrot and
  depth 2 (does more search fix it?); depth 3, MCTS-10,000, depth 4, MCTS-100,000
  (measured: depth 3 0.08-0.9 s a move, depth 4 4-12 s; MCTS 10,000 2-4 s and ~12 MB
  of tree, 100,000 35-49 s and up to 1.03 GB). Each side's seconds per move are recorded, for
  **equal-time comparisons** later (the user), with an alpha-beta of our own that
  deepens iteratively under a deadline — OpenSpiel's has none, and a ply costs 10-140x
  more here — checked against `AlphaBetaSearch`'s values at fixed depths. **Proposed,
  to decide with the night's results:** the trainer's evaluator against alpha-beta
  depths 1-2, not only MCTS; hexparrot and alpha-beta as ladder anchors.
- **Training against alpha-beta** (decided by the user, 2026-10-07). The user asked
  whether to use alpha-beta in training while our network is weak — giving up learning
  from rules alone at first — since our dwarfs lack the essentials. The evidence: in
  every pairing we have where one player plays both sides, the dwarfs come out ahead
  (hexparrot's AI 85% of 3,000 games, MCTS-5,000 19 of 20 at +17.7, MCTS-1,000 7 of
  10), while in our networks' self-play the trolls do (G''s dwarfs −1.9 to −9.3, run
  H's −1 to −2); only random play favours the trolls. **Decided:** (1) a share of the
  training positions comes from games of **our network against OpenSpiel's alpha-beta
  at depth 2** (~2 ms a move), alpha-beta playing the trolls in half and the dwarfs in
  the other half — a share of positions, not of games (below); **only
  our network's positions enter the replay buffer**, with its own search's targets and
  the outcome — alpha-beta only punishes, nothing imitates it (imitation first was
  rejected: a copy of a 2-ply material player learns its blind spots; AlphaGo Zero's
  from-scratch run overtook the one started from human games within about a day). The
  rest stays self-play, so the network still finds its own strategy. (2) The first
  test: **a constant 30% of the positions**, as **run I**: G'64 with run H's settings
  plus these games, against run H's own steps 65-83 from the same start — one run
  instead of two (Claude's proposal, 2026-10-07; the user: "sounds all great"), judged
  per side against hexparrot and alpha-beta depths 1-3 and on the ladder;
  if it fixes the blunders, a fresh run with it (do the dwarfs learn early?). (3) In
  long runs, **taper by results, per side, to a floor of ~10%**: once a side clearly
  beats alpha-beta in the trainer's evaluation, its share falls and the opponent gets
  stronger (depth 3, hexparrot); the floor keeps new co-adapted habits punished (as
  AlphaStar's league keeps its exploiters). In reserve, if that is not enough:
  kickstarting (Schmitt et al., 2018) — pulling the policy toward alpha-beta's move
  values (built 2026-10-08 as a mix of the policy targets, which changes neither the
  buffer's format nor the loss; below). The night's results could still change the
  lever: if G'64 at 800 simulations stopped blundering, search depth would be part of
  it; if A14 (upstream's rule for untried moves) blundered alike, it would be self-play
  co-adaptation throughout — both lost as badly (above): co-adaptation. **Built 2026-10-07** (our
  copy, off by default): `--alphabeta_share` and `--alphabeta_depth`; the opponent is
  `thud/az/alphabeta_player.h`, which `az_match`'s `b=alphabeta:N` now shares (its
  games byte-identical to before, network matches identical to the old binary); each
  actor alternates the side alpha-beta plays, and the actor's log line says so
  ("Opponent: alphabeta:2 as trolls;", which `analyse_games.py` reads and leaves out of
  its self-play statistics); the learner adds these games' positions to the buffer but
  reports them apart (`vs_alphabeta` in `learner.jsonl`: our network's return as each
  side, the positions), the self-play statistics staying self-play's. Checked by
  `thud/az/alphabeta_training_test.cc` (all pass at the first run): only the
  network's positions recorded, one per its move, the returns the final position's;
  every alpha-beta move the player's choice with the game's seed (control: another seed
  differs); self-play still records both sides; the log lines; depth 1 takes a free
  capture, depth 2 never steps a lone dwarf next to a troll over 40 seeds (control:
  depth 1 does on 2); the configuration round-trips and older configs load. A 3-step
  trainer run (16 x 1 network, 20 simulations, share 0.3): 29% of 59 games against
  alpha-beta (8 and 9 per side), and per step self-play plus these games add up
  exactly to the learner's games and positions. **A share of games is not a share of
  positions**: alpha-beta routs a weak network fast, and only our half of the moves is
  recorded, so there the games gave 1-10% of the positions; for stronger networks
  (G'64's battles against alpha-beta 66-256 moves) perhaps ~15%. **So the share is one
  of positions** (the user asked to raise it, as it is tapered anyway; Claude: change
  the unit — it is the share of the training data that carries the punishment, and
  of the actors' time): each actor plays alpha-beta whenever the positions its games
  against it recorded fall short of the share of all it recorded. For a network like
  G'64 (~400 positions a self-play game, ~70 against alpha-beta) 30% of the positions
  is ~70% of the games and ~30% of the actors' time; it stays where it is set as the
  network survives longer against alpha-beta, and tapering is lowering it. Checked by a
  second 3-step trainer run (share 0.3 of positions): 0.31, 0.32 and 0.24 per step,
  **0.29 over all** (3,697 of 12,803 positions), 64-74% of the games; each actor near
  the target (17-20 of 24-28 games); the sides 36 and 37; the books balanced at every
  step; `alphabeta_training_test` passes again.
  **Run I** (2026-10-07 19:29 to 2026-10-08 02:08, steps 65-83, mains, no pause;
  `~/thud-runs/runI_Gaug64_T15_AB30`: G'64 with run H's settings plus 30% of the
  positions against alpha-beta depth 2; its control run H's steps 65-83): **its trolls
  learnt to punish, its dwarfs learnt nothing against punishing opponents.** 24-37% of
  each step's positions came from alpha-beta games. In its self-play the trolls take a
  dwarf left next to them 46% of the time (run H 23.5%, G' 24.1%, its last 40 games
  each), its dwarfs offer 15.0 such moves a game (H 17.4, G' 26.4); its dwarfs'
  self-play margin fell from +1.2 to −11..−14 (the trolls punishing). Against players
  without a network, I83 / H83: hexparrot −52.7 / −51.6 (dwarfs −31.6 / −31.4, trolls
  −21.1 / −20.2), alpha-beta depth 1 −20.8 / −25.2 (**trolls +2.8 / −3.4**, dwarfs −23.6
  / −21.9), depth 2 −49.6 / −49.2, depth 3 −52.8 / −55.0 (trolls −21.2 / −23.6). On the
  ladder (58 matches): I68-I83 +24.4 to +28.1 (I80 the highest yet), H83 +22.6 (refitted);
  the gain is the trolls' (I +12.6 to +17.1, H +3.3 to +7.0), the dwarfs equal (~+11).
  I83 against H83 +2.73 a pair (−0.55 to +6.00), 28 of 40 pairs; ladder difference +2.8
  (−0.6 to +6.1): **the promotion rule is not met**; H83 stays the top anchor. **Why
  the dwarfs did not learn: their games against alpha-beta carried no signal.** Our
  dwarfs lost every dwarf in every training game against depth 2 (−32 at every step;
  in the evaluation 19 of 20 games), and the value target is the final result, so every
  dwarf position of those games got the same target and nothing told a blunder from a
  good move; the trolls' games ended between −27 and −7. Against depth 1 our dwarfs end
  between −32 and −7 (its trolls take every dwarf left next to them but walk into hurls
  themselves). **Decided** (the user, 2026-10-08): **run J**, run I with alpha-beta's
  depth per side — 1 when it plays the trolls, 2 when it plays the dwarfs
  (`--alphabeta_depth=2,1`) — against run I from the same start; the trolls' depth to
  rise as our dwarfs improve (the tapering by results). Further levers if that is not
  enough: value targets that see a blunder directly (material a few moves ahead,
  n-step returns), kickstarting. **Built 2026-10-08:** `alphabeta_depth` is a per-player
  list ("2,1"; one value for both; a number in older configs loads as that number),
  `AlphaBetaDepth` in our copy; `alphabeta_training_test` parts 7-8 (all pass); a
  2-step trainer run played 24 games against depth-1 trolls and 23 against depth-2
  dwarfs; a malformed list stops the trainer at its start. Run J's folder
  (`~/thud-runs/runJ_Gaug64_T15_AB30_d21`) is run I's start, its config differing only
  in the depth; `~/thud-runs/runJ_2026-10-08.py` (dry-run with fakes) waits for mains
  power, trains to step 83, then evaluates as run I was, plus J83 against I83.
  **Run J** (2026-10-08 07:19-14:44 on mains, no pause; its evaluation to 19:26, paused
  59 minutes when the laptop lost power and slept, results unaffected): **no gain for
  the dwarfs.** Its dwarfs' training games against depth-1 trolls stayed at −26.3 (step
  65) to −26.5 (75); in self-play they offered 16.7 dwarfs a game (run I 13.4), its
  trolls took 38.8% at once (I 42.1%). Against players without a network J83 / I83:
  hexparrot −52.5 / −52.7 (dwarfs −31.8 / −31.6), depth 1 −18.1 / −20.8 (dwarfs −22.8 /
  −23.6, trolls +4.8 / +2.8), depth 2 −50.4 / −49.6, depth 3 −54.9 / −52.8. **Against
  depth 1 every margin of our dwarfs is a multiple of 4** (−32 to −16): they lose every
  dwarf in every game, and the result varies only with the trolls they killed first —
  so the variation carried a signal about hurling, none about keeping dwarfs alive.
  J83 against I83 **−10.20 a pair (−14.48 to −5.92)**, 7 of 40 pairs, as dwarfs −12.12
  (against I83's punishing trolls), as trolls +1.93; ladder J68 +16.9, J72 +14.1, J76
  +25.9, J80 +20.8, J83 +13.0 (its dwarfs −0.2 ± 4.0, against I83 alone); J83 − I83
  −10.8 (−14.4 to −7.3). Run I stays the better branch. **The dwarfs need a signal
  that registers a dwarf lost soon after the move that lost it**, not 40 moves later:
  short-term value targets (KataGo trains auxiliary heads on discounted future values a
  few turns ahead) or kickstarting their policy from alpha-beta's scores of each move —
  to choose after a diagnosis on the blunder positions (is it the dwarfs' prior, the
  trolls' prior inside the dwarfs' search, or the value of the position after the
  capture?). **The diagnosis** (2026-10-08, `thud/experiments/az_blunder_probe.cc` on
  the games against hexparrot, 150 blunders each of G'64 and I83, searched again as
  played): a blunder is a non-capturing dwarf move next to a troll taken at once —
  **82% of G'64's dwarf moves, 50% of I83's**. (1) The dwarfs' prior favours them: such
  moves hold 39% (G'64) / 50% (I83) of the prior's mass against 18-19% of the legal
  moves, the blunder its top move 47% / 53% of the time. (2) **The trolls' prior inside
  the dwarfs' search hardly sees the capture**: its prior median 0.006 / 0.008 (below
  0.02 in 72% / 75% of cases), visited at all in 22% / 19% of the searches at 100
  simulations (28% / 30% at 800), 4% of that node's visits — so the dwarfs' search
  takes the troll's reply to be harmless: the co-adaptation sits inside the search. At
  800 simulations the search drops the blunder in 56% / 62% of these positions, still
  leaving far too many (G'64 at 800 lost as badly). (3) The value head registers
  material at about a third of its face value for both sides — a dwarf lost −0.023 /
  −0.011 (its material 0.031), a troll removed +0.054 / +0.039 (0.125): compressed,
  not blind to dwarfs. So the cause is the priors — above all the trolls' — not the
  value: kickstarting both sides' policies from alpha-beta's move scores fits,
  short-term value targets less.
- <a id="plan-opponent-taper"></a>**The training opponent's taper** (the detailed plan, 2026-11-22; the
  user: taper it out completely, both sides — first the trolls' share alone at the back of R8's
  queue, then, the cut measured to be slower, **no cut of the trolls alone: both sides together, once
  a cut is indicated for both**; a probe of the dwarfs' captures first). **Where it stands:** never
  tapered — the 2026-10-07 decision's taper by results per side to a ~10% floor was never built; R8
  trains with `--alphabeta_share` 0.3 (of the positions, both sides together), the opponent the
  finer teacher at depth 5 as the dwarfs and 6 as the trolls.
  **What a position costs** (measured 2026-11-22 from R8's actor logs, 05:00-20:20, steps ~946-964,
  `~/thud-runs/opponent_cost_2026-11-22.py`: each game's actor time since the actor's previous game
  ended): self-play 500 recorded positions an actor-hour (576 games of 161 moves, every move
  recorded); our trolls against the opponent 580 (211 games of 215 moves, half recorded: a troll
  position is one 200-simulation search, the opponent's depth-5 dwarf move ~0.4 s); our dwarfs
  against it 248 (220 games of 169 moves: a 400-simulation search and the opponent's depth-6 troll
  move, ~1.6 s). The dwarfs' games against it take 25% of the actors' time for 14% of the positions,
  the trolls' 13% for 17%. Estimated from these costs (each kind's cost as measured; a side's share
  as a fraction of its own positions): both sides 0.3 → 0.1 make a step ~7% faster, the sides' parts
  of the positions staying ~50/50; both at 0 ~10%; the trolls' alone ~2-3% slower (their positions
  against it are cheaper than self-play's, which include the dwarfs' 400-simulation searches) and
  their part ~51% → ~44%; the dwarfs' alone ~9% faster (their part ~48% → ~43%).
  **When a cut is indicated** (Claude's rule, 2026-11-22, the margin's 1 point the user's; the
  2026-10-07 plan's "by results per side"): for a side, at two stops in a row, its margin against the
  opponent over the segment's games (`learner.jsonl`'s `vs_alphabeta`) **at least 1 point better**
  than its margin in self-play (`selfplay`'s returns) — the opponent then easier than our own
  network — and its capture probe (step 2) no worse than its baseline. The margins by segment, in points of 32, our
  dwarfs against its trolls / in self-play: 865 −0.8 / −5.9 (its trolls at depth 5 until then), 885
  −6.5 / −6.0, 905 −6.1 / −5.6, 925 −6.2 / −5.7, 945 −6.0 / −6.9, 965 −5.8 / −7.6 (~670 and ~1,900
  games a segment); our trolls against its dwarfs +28.3 to +28.6 at every stop, in self-play +5.6 to
  +7.6. **By the margins the trolls' cut has been indicated throughout; the dwarfs' met at 965 (+1.8
  better against the opponent: since tree reuse our own trolls are the harder ones), not at 945
  (+0.9)** — so the 985 stop decides the dwarfs' margin part; the capture probes' part is missing,
  the dwarfs' probe not built then (the user, 2026-11-22: not now; to be ready by the 1005 stop) — built on 2026-11-23, step 1.
  **The steps:**
  1. **The dwarfs' capture probe** (the user, 2026-11-22: needed — do our dwarfs capture what they
     should?): `az_capture_choice` for the dwarfs — positions with a hurl capture among the dwarfs'
     legal moves, the network's top move scored with every legal move by the teacher's material
     search at depths 4-6 from the dwarfs' side, a random non-capture a position as the control.
     Open: how many such positions the logs hold (hurls are rarer than troll captures: more games may
     be needed), a fixed set frozen once from R8's own games so that every network sees the same
     ones, and the search's move beside the prior's top move. **Built 2026-11-23** (the user: do
     our dwarfs capture what a 6-ply alpha-beta would?): `az_capture_choice side=dwarfs`, `sims=N`
     (the search's move as the network plays: no root noise, a fresh tree, `uct_c` 0.75),
     `positions_out=`/`positions=` (the frozen set, read whole), and per depth the positions split
     by the teacher's verdict — a capture needed (the best capture above every non-capture), tied,
     or losing — with each chooser's capture share, its share among the best and its points below
     the best: the prior's top move, the search's, and a uniformly drawn legal move (exact). The
     trolls' readings unchanged (R8_685 on N161's 200 positions at depth 4: the old summary lines
     identical). Controls: an untrained network of R8's shape (`make_test_network`, 56 planes)
     captures in 0 of 16 test positions, by prior and search, where R8_983 captures in 16; the
     uniform chooser 0.4%. **The frozen set:** 264 dwarf positions with a hurl available, every one
     in the last 6 self-play games of R8's 20 logged actors (120 games, steps ~978-983),
     `~/thud-runs/runR8_eval/capture_choice_dwarfs_2026-11-23/positions.txt`; depth 6 1-10 s a
     position. Readings (2026-11-23): at depth 6, 214 of the 264 positions need the capture, 41 tie, 9 lose it;
     where it is needed **R8_983 captures in 99.5% by its prior, 98.6% by its search** (3 misses: 1, 1 and 5
     points below the best within 6 plies; in the 5-point one its prior's top move was the capture), R8_945 100%
     / 99.5%, R8_845 and R8_745 100% / 100% (3 misses against 0-1 of 214: within the noise, Fisher p ~0.25,
     but in the direction of the dwarfs' teacher's end at 946 — read again at later stops); among the teacher's
     best 95.8-97.2%, 0.03-0.06 points below it on average; the uniform control 0.4%. Where the capture loses
     at depth 6 (9 positions) every network still captures in 6 of 9 (its search; its own judgment or a
     fault, not decided by a 6-ply judge). At depth 5 alike (192 needed: R8_983 100% / 99.0%). **Our dwarfs
     take the captures a 6-ply alpha-beta would** (both sides: `thud/PROGRESS.md`, 2026-11-23).
  2. **Both probes' baselines and readings:** `az_capture_choice` for the trolls (N161's 200
     positions, as on 11-09 and 11-10: R8_685 none of its 29 non-captures below the best capture at
     depth 6) and the dwarfs' probe on the last network before the cut, as the baselines, then at
     every stop after it, read beside each side's teacher:5 gate — readings, not gates (2026-11-09: a
     6-ply judge can turn wrong once the network is past it). **Both at every stop since the 985 stop**
     (2026-11-23, `r8_run_2026-11-23c.sh` `capture_probes`; the trolls' 200 frozen in
     `~/thud-runs/runR8_eval/capture_choice_trolls_2026-11-23/positions.txt`, the selection of 11-09 and
     11-10, at depths 4 and 6 and 200 simulations; the dwarfs' at depth 6 and 400, an alert below 97% of the
     needed captures by the search): the last reading before the cut is the baseline. What they watch: a side forgetting how
     to punish weaker play (the opponent was added in run I for the trolls: an adjacent dwarf taken
     46% of the time against 23.5%). No full collapse expected (every collapse so far was the
     dwarfs'), and no gain a stop could show.
  3. **Both sides 0.3 → 0.1 in one gated step** (`--alphabeta_share` 0.1: no share per side needed
     while the sides move together), at the back of R8's queue once indicated for both — after the
     trolls' teacher at depth 5 has trained its segment (on at 986), so from 1006 at the earliest
     (superseded 2026-11-24: nothing was set at 986 but late sampling, and recipe changes are now 40 steps
     apart — **at 1026 if E1 shows neither selection** (the user, 2026-11-24; `r8_run_2026-11-24b.sh`:
     the trolls' teacher at depth 5 after it), else its slot decided when the queue is re-ranked at the
     1025 stop; superseded 2026-11-25: **the dwarfs' root noise first** ([#plan-dwarf-noise](#plan-dwarf-noise)),
     so the taper at 1066 if E1 shows neither selection, else at 1106 after the noise at 1066, the trolls'
     teacher at depth 5 after it — `r8_run_2026-11-25.sh` `queue_after_e1`; **E1 showed the surprise
     search, so the taper at 1106**); at 0.1 the tripwire's margin against the opponent rests on a third of the games;
     **indicated for both sides at the 985 stop**: the dwarfs −6.0 against the opponent, −9.3 in
     self-play, after +1.8 at 965; the trolls +28.2 against +9.3; the 985 probes the baselines).
     The run script's queue (`next_step` in `~/thud-runs/r8_run_2026-11-21.sh`) is extended once the
     dwarfs' probe exists, swapped in while the script only waits.
  4. **Then 0.1 → 0**, by the same rule read again after the cut's segment (the user, 2026-11-22:
     taper it out completely). **Indicated at the 1145 stop** (2026-12-02), the rule met at 1125 and
     1145, the first two stops at 0.1: the dwarfs −7.0 and −6.7 against the opponent, −13.1 and −12.6
     in self-play; the trolls +28.8 and +28.9 against +13.1 and +12.6; the dwarfs' probe 100%/99.5%
     both times, the trolls' prior 93.3%/91.8% and 89.9%/89.7%, search 84.9%/81.4% and 85.7%/82.5% at
     depths 4/6 (985's baseline 90.8/91.8%, 84.0/80.4%: within two positions). **Queued for the 1185
     stop, from step 1186** (the user, 2026-12-02, Claude's recommendation: the cut ready apart from the
     tripwire, the planes not yet built — the planes to 1226): `~/thud-runs/r8_run_2026-12-02b.sh`,
     `queue_after_e1`'s next branch `alphabeta_share=0`, gated as every step (SPACING after 1146), and
     once set the tripwire rebaselined on steps 1166-1185 with `--margin selfplay` (its tests' margin the
     dwarfs' self-play one — no games against the opponent at share 0; `PLAN.md`, the tripwire);
     refused by its gates, it comes up again at the next stop. Swapped in at 16:54 on 12-02 while the
     trainer ran step 1146; tested on stand-ins (set: the old tripwire ended, the new one watching from
     1186 on the self-play margin, its arguments in `collapse_tripwire_R8.args`; refused: the tripwire
     kept, the step again at the next stop; the start-up block starting the tripwire from that file).
     **With it the searches' memory limit 128 → 256 MB** (the user, 2026-12-03: since `uct_c` 0.5 the
     trees grew, the dwarfs' largest at the limit at step 1168, the trolls pruning in 0.02% of their
     searches): in the same gated step, so one change for the spacing, neither set if the gates refuse
     (`~/thud-runs/r8_run_2026-12-03.sh`, then `r8_run_2026-12-03b.sh` and `-03c.sh`).
  *Dropped* (2026-11-22): the trolls' share alone 0.3 → 0.1 (the user, after the measurement above),
  and with it the share per side (`--player_alphabeta_share`), not needed while the sides move
  together.
- **Input features from the rules** (proposed by the user, 2026-10-08; after the
  capture measurement below, kickstarting first and the features as their own experiment
  later; **superseded on 2026-10-11 by *the input planes, as decided* — 50 planes,
  below**). Extra input planes that state facts the rules decide
  at once — what can be taken next move, what can be hurled or shoved and how far —
  so that the network need not learn to compute them. The user: not much expert
  knowledge, "still fairly obvious game knowledge", the network still learning the
  game from the ground up. **Precedent:** AlphaGo (Silver et al., *Nature* 2016) fed
  rule-derived features (liberties, capture size, ladders); AlphaGo Zero dropped them
  with far more compute; KataGo (Wu, arXiv 1902.10565) put such features back
  (liberties, ladder status, pass-alive areas) and measured that they speed learning
  up considerably. **The planes** (all computed from the board and the side to move):
  - direction-free: (1) dwarfs a troll move could take next turn; (2) trolls a hurl
    could take next turn; (3) **squares where a dwarf would be taken if it stood there**
    (the diagnosed blunder, as a map); (4) squares a hurl could land on;
  - per direction, 8 planes each (the layout of our actions, square × direction ×
    distance): for each dwarf, how far it can be hurled in that direction (k/7, 0 if
    not), and for each troll how far it can be shoved — a piece that can go several
    ways lights several planes; optionally whether that hurl or shove captures.
  **Where, and the buffer's memory:** not in the game's observation (it stays as
  upstream-facing code keeps it, with its playthrough), and not stored in the replay
  buffer: 20+ more planes would make a position ~4x larger, the 7x buffer ~10 GB —
  beyond this machine. Instead the network's input is built inside our copy
  (`thud/az`, the model's input for inference and learning alike) from the stored
  6-plane observation, which holds the whole board. Computed after symmetry
  augmentation, the per-direction planes come out right for the turned board by
  themselves. **Starting from a trained network** (a function-preserving start, the
  principle of Net2Net — Chen, Goodfellow and Shlens, ICLR 2016, arXiv 1511.05641; an
  earlier version of this line said KataGo and Leela do this when adding features,
  which no source checked on 2026-10-09 confirmed): I83's or H83's weights with the new
  input channels' weights set to zero, so that it first plays exactly as before — the
  first mode of *a tool to restructure a network*, below. **Tests:** each
  plane against the move generator on random and tangled positions (a plane says
  "can be taken" iff a legal capture takes it — with a planted error as the control);
  the zero-weight network's outputs identical to the original's; the planes of a
  turned board equal to the turned planes. **Test:** a branch with the features
  against the same branch without, equal steps, judged per side against hexparrot,
  alpha-beta depths 1-3 and on the ladder. **Relation to the diagnosis:** the blunders
  come from the priors, above all the trolls' prior on captures inside the dwarfs'
  search (median 0.006-0.008). Features help there if the network *cannot easily
  represent* "this troll move captures" — the linear policy head must assemble that
  from the trunk for each action, which fits run I's trolls finding captures at their
  own root (46%) while their prior stays tiny; a conv policy head (stage 5's, whose
  trolls learnt faster) points the same way. Kickstarting helps if the network has
  simply not been *told*. One measurement separates the two: in run I's self-play, troll
  positions with a capture available — the search's visits on captures (the policy
  target) against the network's prior on them; a large gap that training does not
  close says representation (features first), little visit mass says the targets
  never asked for it (kickstarting first). **The measurement** (2026-10-08,
  `thud/experiments/az_capture_targets.cc`: 200 troll positions with a capture
  available from run I's last self-play games, searched as self-play does, root noise
  on): G'64's prior gives captures 0.123 of its mass — their uniform share (12.4% of
  the legal moves) — and its search 0.125 (the capture the most visited move in 18%);
  I83's prior 0.169, its search 0.220 (43%). **The prior follows the targets** (run
  I's alpha-beta games raised both), so the network can represent "this troll move
  captures"; **the targets ask for it too weakly**: kickstarting first, the features
  as their own experiment later. **The features are built and checked** (2026-10-08;
  these 20 planes were replaced on 2026-10-11 by the 50 below, and `features_test`
  rewritten for them): `thud/az/thud_features.h` computes the 20 planes from the
  6-plane observation;
  `thud/az/features_test.cc` (all pass at the first run, 5 s): on 2,385 positions
  (979 from run I's self-play) the exact planes match the move generator with no
  difference (7,472 takeable dwarfs, 2,351 takeable trolls), the danger maps disagree
  with a placed piece on 3 of 333,730 squares (dwarfs; the placed dwarf blocking a
  shove's path) and 0 of 222,551 (trolls), the planes of turned boards are the turned
  planes, and both planted errors are caught. Not yet wired into the network.
- **Kickstarting** (Schmitt et al., "Kickstarting deep reinforcement learning", 2018;
  chosen by the capture measurement above; built 2026-10-08). `--kickstart_weight` w,
  `--kickstart_depth`, `--kickstart_temperature` T (points): every recorded position's
  policy target becomes (1 − w) × the search's visits + w × the teacher's policy, the
  softmax over each legal move's material score (`AlphaBetaPlayer::Scores`: the
  material after the move and the opponent's best reply to depth − 1, no tie-break)
  over T points; the move played is still the search's, and w = 0 is upstream's
  target. (Mixing the targets is the same as adding w × the cross-entropy to the
  teacher, kickstarting's distillation term.) Checked by `thud/az/kickstart_test.cc`
  (all pass at the first run): a capture scores one point above every other troll move
  at depth 1; a lone dwarf's three steps next to a troll one point below the rest at
  depth 2, and alike at depth 1 (the control); the teacher's policy; weight 0 records
  exactly the old targets, weight 0.3 plays the same moves and records exactly the
  mix (control: they differ); the settings round-trip. **The teacher's cost:** depth 2
  ~21 ms a position for either side (~4% of a self-play move); **depth 3 3.8 s for a
  dwarf position, 0.5 s for a troll's** (until 2026-10-23: since then 21x faster at depth 2,
  the GPU checklist's item 3) — with OpenSpiel's unordered alpha-beta not
  affordable for both sides (the user asked), for the trolls alone at ~20-35% of the
  trainer's throughput (below); an alpha-beta of our own with captures searched first
  and a table of positions would make it so, the same search the equal-time matches
  need. Also built for the confirmation: `MCTSBot::SetPriorFloors` / `ApplyPriorFloor`
  (`search_settings_test` part 5, all pass: hand-worked numbers, floors 0 change no
  search, the trolls' roots get the floored prior, the floor reaches inside dwarf
  searches) and `az_match capture_floor_a=LIST`.
  **Depth 2 for both sides** (the user, 2026-10-08). Depth 3 would be affordable for
  the trolls alone (0.5 s a troll position, half the recorded positions, against ~0.46
  core-seconds a position in run I's trainer, 17-18 positions/s on ~8 cores: ~20-35%
  slower), but what the diagnosis found — the trolls' capture, which depth 1 sees, and
  the dwarfs' safety, which depth 2 sees from their side — lies within depth 2; and odd
  depths have their own blind spot (a capture on the last ply goes unanswered: a troll
  move setting up a capture that a hurl then punishes scores +1, not −3; even depths
  miss the reply to a hurl) — a capture search at the leaves, in an alpha-beta of our
  own, removes both. **What the teacher asks for** (`thud/experiments/az_teacher_stats.cc`,
  depth 2, 200 positions a side from run I's last self-play games, ~1 core-minute; at
  T = 0.25 / 0.5 / 1 / 2): the dwarfs have 255 legal moves on average, 39% of them tied
  for the best score, which get 91 / 73 / 53 / 45% of the teacher's mass; the blunder
  probe's unsafe moves (15% of the legal moves, 11% of them tied for the best) get
  5.9 / 7.8 / 11.3 / 13.2%. The trolls have 32.5, 36% tied for the best (92 / 70 / 54 /
  45%); at the 138 positions with a capture available, captures are 11% of the legal
  moves (74% of them tied for the best, the rest captures that a hurl punishes) and get
  89 / 61 / 39 / 25% — against G'64's prior on them 0.123 and its search's 0.125 (the
  capture measurement). **Decided for run K** (proposed by Claude, adopted by the user,
  2026-10-08): **T = 0.25** — the
  teacher decisive about material (at 0.5 it still puts over a quarter of its mass on
  worse moves); **w = 0.3** — the captures' share of the trolls' targets rises from
  ~0.125 (G'64's search) to ~0.35, enough for a capture to be the troll prior's top
  move, while 70% of each target stays the search's: the teacher is uniform over the
  ~100 dwarf moves tied for the best, so a larger weight flattens the dwarfs' policy
  among quiet moves, where it knows nothing. **Prepared** (2026-10-08 evening): run K's
  folder (`~/thud-runs/runK_Gaug64_T15_AB30_ks`: run I's start, its config differing
  only in the three settings; the step-64 buffer rebuilt when the run starts); the
  trainer rebuilt with kickstarting, each actor logging "Kickstarting: weight W, depth
  D, temperature T" (the previous binary kept as `build-shared/az_trainer_before_kickstart`);
  `~/thud-runs/night3_2026-10-08.py` (dry-run with fakes, a failing and a passing
  measurement): tests of `az_match_next` and a kickstarting smoke run, then the
  capture-floor confirmation, run K and its evaluation as run J's.
  **The capture-floor confirmation** (2026-10-09 11:51-12:27, `~/thud-runs/night3_2026-10-08/`;
  the prediction: if the trolls' prior inside the dwarfs' search causes the blunders,
  they mostly vanish): G'64 with `capture_floor_a=0,0.5` — the trolls' captures get at
  least half the prior at every troll node of its searches — against hexparrot:3 and
  alpha-beta depths 1 and 2, 20 pairs each, the same seeds as its matches of
  2026-10-07, compared pair by pair. **Its trolls transform:** as trolls −24.8 → −4.4
  against hexparrot (+20.5 ± 4.0), −4.6 → **+27.0** against depth 1 (+31.6 ± 6.0),
  −17.8 → −1.4 against depth 2 (+16.4 ± 5.4). **Its dwarfs' results do not move**
  (−31.8 → −31.6, −23.6 → −23.2, −31.8 → −31.8): they still lose nearly every dwarf.
  But they lose them more slowly: counted from the games (a non-capturing dwarf move
  ending next to a troll, that dwarf taken by the very next move; the games with G'64
  as the dwarfs), the blunders fall from 76% to 52% of their moves against hexparrot,
  50% → 25% against depth 1, 76% → 41% against depth 2, the games lasting 70 → 104,
  84 → 139 and 74 → 133 plies — with about as many blunders a game (27, 21 → 18, 28 →
  27), since a game ends when the dwarfs run out. **So the mechanism is half
  confirmed**: the trolls' prior inside the dwarfs' search accounts for about half of
  the blunders a move; the rest come from the dwarfs' own prior (39% of its mass on
  unsafe moves) and from values that register a lost dwarf at a third of its worth.
  And **the trolls' prior on captures is our trolls' main weakness**, more than their
  search. For kickstarting this is the case for both teachers: the trolls' teacher
  raises that prior (in their play and inside the dwarfs' searches), the dwarfs' own
  teacher is needed for the other half. The choice stands (kickstarting first): the
  input features would raise the same prior.
  **Run K** (2026-10-09 12:30-20:02, steps 65-83; its evaluation 20:08-20:55 and,
  paused at the user's request overnight, 10:06-12:45 on 2026-10-10): **kickstarting
  works — K83 against I83 +30.0 a pair (+27.6 to +32.5), all 40 pairs won**, as dwarfs
  +2.6, as trolls +27.4. Against players without a network K83 / I83: hexparrot −36.9
  / −52.7, alpha-beta depth 1 **+8.7** / −20.8 (the first win of any network against an
  outside opponent; +5.9 to +11.4), depth 2 −33.7 / −49.6, mostly the trolls (against
  depth 1 as trolls +25.2 / +2.8, as dwarfs −16.6 / −23.6). Ladder (against E44): K68
  +31.9, K72 +40.8, K76 +57.9, K80 +65.9, **K83 +67.8 ± 9.9** (dwarfs +15.4, trolls
  +52.4), against I83 +24.2 and the top anchor H83 +21.5. **The promotion tests**
  (2026-10-10 16:34-17:27, `~/thud-runs/promoteK_2026-10-10.sh`): **K83 against H83
  +30.57 a pair (+27.28 to +33.87), all 40 pairs won** (as dwarfs +4.6, as trolls
  +26.0); ladder difference **K83 − H83 +42.9 (+37.2 to +48.6)** (refitted: K83 +64.3 ±
  6.3, H83 +21.4 ± 2.7) — both tests passed: **K83 promoted to top anchor** (the user,
  2026-10-10; H83 stays an anchor; `watch_run.py` lists K83 first). Run K averaged ~13%
  slower than run I (15.6 against 17.9 positions/s), its first steps slowest, cause
  unknown (`PROGRESS.md`, 2026-10-09).
- **Do we need the input features? The diagnostics** (the user, 2026-10-09, asked for
  experiments that tell; run on the night of 2026-10-09 by `~/thud-runs/night4_2026-10-09.py`
  into `~/thud-runs/probe_2026-10-09/`). (1) *Does the prior now follow targets that
  ask strongly for captures?* Run K's targets put ~0.3 x the teacher's ~0.9 plus 0.7 x
  the search's visits on captures: `az_capture_targets` with K83, I83 and G'64 on run
  K's troll positions, and `az_teacher_stats` on run K's positions. If K83's prior
  matches its targets, the network can represent captures and the planes would mainly
  save capacity; if it lags far behind after 19 steps of such targets, representation
  (or the 2-number policy head) is the bottleneck. (2) *The blunder diagnosis of K83*
  (`az_blunder_probe` on its games against hexparrot), against G'64's and I83's: the
  dwarfs' prior on unsafe moves, the trolls' prior on the capture inside the dwarfs'
  search. (3) **The feature probe** (`thud/experiments/az_feature_probe.cc`, new):
  linear probes (Alain and Bengio, arXiv 1610.01644; McGrath et al., "Acquisition of
  chess knowledge in AlphaZero", PNAS 2022, who probed AlphaZero's layers against an
  untrained network's) read each feature plane's fact at a square — from the trunk's
  output there (what the network computes) and from the policy head's 2 planes in the
  5 x 5 squares around it (what reaches the linear policy layer nearby; a lower bound,
  as that layer reads every square) — trained on two thirds of the games' positions,
  scored by AUC on the rest, for K83, I83, G'64 and an untrained network of the same
  shape. Our copy's model gained `ModelImpl::Activations` / `VPNetModel::Activations`
  (one pass returning the trunk's output, the policy head's planes and the outputs;
  the probe checks the outputs equal `Inference`'s — exactly, difference 0 — so the
  activations are the ones that make them). Controls: a dwarf on the square (an
  untrained trunk 1.000; K83's 0.959 at 100 optimiser steps, 0.984 at 400 — so 1,000
  steps tonight) and the danger plane with shuffled training labels (5 shuffles, mean
  0.52, range 0.48-0.59: one shuffle alone strays, a random direction in a space where
  the fact is encoded). **A first look** (the program's test, 300 positions only, ±0.05
  for the troll facts' ~30 positives): random features already make several facts
  readable (an untrained trunk: dwarf danger 0.88, troll captures per direction
  0.71-0.92), and K83's trunk seemed to read the troll captures worse than an untrained
  one (0.70-0.86) — **not confirmed** on 4,000 positions (below: equal).
  **Results** (2026-10-10 09:25-10:07, after the laptop slept on battery 02:31-09:24;
  `~/thud-runs/probe_2026-10-09/`):
  - *The trolls' captures — a matter of targets, now largely fixed.* At run K's troll
    positions with a capture (200 of 1,287; captures 10.4% of the legal moves): K83's
    prior puts **0.460** on captures (I83 0.148, G'64 0.091), its search 0.531; the
    prior's top move is a capture in **100%** of them (I83 38%, G'64 22%). Its targets
    asked for ~0.64 (0.7 x the search's ~0.53 plus 0.3 x the teacher's 0.886 —
    `az_teacher_stats` on run K's positions), so the prior follows them, a little
    behind after 19 steps. The network can represent "capture here" well enough.
  - *The dwarfs — half fixed, and the rest looks like the signal.* Against hexparrot
    K83's dwarfs blunder in **36%** of their moves (577 of 1,609; I83 50%, G'64 82%).
    The trolls' prior on the capture inside the dwarfs' search: median **0.069** (I83
    0.008), the capture visited in 89% of the searches (I83 19%). But the dwarfs' own
    prior still puts 0.337 on unsafe moves (I83 0.498, G'64 0.389) against their 18.9%
    of the legal moves, the blunder its top move 51% of the time; and the value head
    still registers a lost dwarf at ~1/3 of its material (v_captured − v_before
    −0.011, its material 0.031; a troll removed +0.034 of 0.125) — plausibly because in
    self-play the dwarfs lose every dwarf anyway (saturated outcomes), so a dwarf lost
    now barely changes the final result the value is trained on.
  - *The probe* (4,000 positions, 1,000 optimiser steps; AUC on held-out games, troll
    facts with 295-536 positives a direction). **Torso** — K83 / I83 / G'64 / untrained:
    dwarf takeable 0.88 / 0.90 / 0.91 / 0.77, dwarf danger 0.93 / 0.93 / 0.93 / 0.86
    (learnt: better than random features); troll takeable 0.93 / 0.94 / 0.91 / 0.93,
    troll danger 0.98 / 0.98 / 0.95 / 0.98, hurls (mean of 8 directions) 0.98 / 0.98 /
    0.99 / 0.98, **troll captures (mean of 8) 0.865 / 0.858 / 0.862 / 0.867** — no
    better than random features, at the troll's square. **Policy planes** (5 x 5
    around): troll captures 0.76 / 0.76 / 0.70 / 0.75, dwarf danger 0.89 / 0.88 / 0.89 /
    0.75 — the 2-number head keeps less than the trunk, as expected. Controls: a dwarf
    on the square 0.99 / 0.99 / 0.99 / 1.00 (torso); the shuffled-label control's means
    0.61 / 0.59 / 0.47 / 0.53 over 5 shuffles, single shuffles ranging 0.12-0.82 — far
    noisier than at 300 positions, since in a trained trunk the danger fact lies along
    a dominant direction that a noise-fitted probe catches by chance; consistent with
    no leak, but too noisy to check a single probe.
  **Reading:** the trunk does not encode "this troll captures in direction d" at the
  troll's square better than random features — yet K83's prior finds a capture as its
  top move every time, so the network encodes capture chances some other way (likely at
  the landing squares, which the linear policy layer can read for any troll move). The
  dwarfs' danger map is learnt (0.93 against 0.86 untrained). **So these diagnostics
  make no case for the input planes now**: the trolls' failure was the targets
  (kickstarting fixed most of it), and the dwarfs' remaining blunders point to their
  training signal — the saturated outcome behind the compressed value, and a teacher
  weight of 0.3 against search targets that still favour unsafe moves — not to a fact
  the network cannot compute. Caveats: a linear probe measures what is linearly
  readable at one square, not what the network could learn; AUC 0.86-0.93 is not
  certainty, and exact planes would make the facts certain (the capacity argument
  stands, unmeasured); only an A/B run decides. (Refined the same day by the
  long-capture probe, next: a real gap, in the policy head more than the inputs.)
  **The long-capture probe** (the user, 2026-10-10: do the networks see a capture at
  the end of a long hurl or shove, across the board, in every direction?
  `thud/experiments/az_long_capture_probe.cc`, `~/thud-runs/probe_2026-10-10/`).
  *Built* positions in minimal pairs: a line of k dwarfs (k trolls) whose k-square hurl
  (shove) is the side to move's one capture, k = 1-7 (7, the longest the board allows),
  8 directions, up to 12 places x 4 random surroundings (3,744 positions; checked by eye
  on printed samples), and its twin with the line one piece short; *real* positions:
  every capture in run K's last 10 self-play games of each logged actor (36,124). The
  move's probability against a blind prior's (1 / legal moves), its rank, and in the
  built pairs how much more the network likes it when it captures; K83, I83, H83, G'64
  and an untrained network (the control: exactly 1.00x, no gain). **Results** (K83):
  real troll steps 4.4x (rank median 3; I83 1.4x, H83 and G'64 below 1); real 1-square
  hurls 42x (rank 3; the others 23-30x) — **but real 2- and 3-square hurls 1.1x and
  0.9x, never the top move (I83, H83, G'64 0.5-1.0x), although kickstarting's teacher
  rates them the best move 99% and 91% of the time** (308 and 122 of them; 4 at 4
  squares); built hurls of 2-7 squares 0.40-0.58x (below blind) in every direction,
  the twins showing no gain beyond the control's, the value moving +0.01-0.02 (a troll
  is 0.125). Shoves: real 2-4 squares 4.0-4.8x (rank 2-3, top 22-37%; I83, H83, G'64
  0.1-1.4x) — kickstarting taught them — though the teacher rates only 60% / 44% / 38%
  of them the best move; built shoves 1.8x at 2 squares, ~1x at 3-7 (the built
  positions, emptier and more evenly spread than real ones, damp what the network does
  in real ones: real shoves of 3-4 4.6x, built ~1x). **Reading:** the networks do not
  act on multi-square hurls at all — in real games, where they are the best move and
  run K's targets asked for them, and built, at every distance and direction — while
  the trunk holds the fact ("a capturing hurl in direction d", AUC ~0.98 at the dwarf's
  square, the feature probe). So the gap lies between the trunk and the move logits:
  the linear policy head, which reads 2 numbers a square, cannot say "this dwarf, this
  direction, this distance" for many dwarfs at once; the trolls, 8 pieces, get their
  shoves through it. This fits the head probe (the linear head learnt the dwarfs'
  hurls to 75-78% of their policy mass, the convolutional head 99%) and AlphaZero's
  chess and shogi heads (a convolutional policy of 73 planes a square for moves by
  direction and distance). **Next, to confirm cheaply** (done the same day: convK83,
  next): K83's trunk with a
  convolutional policy head trained on run K's buffer (*a tool to restructure a
  network*, mode 2), then this probe on it — if it then prefers the multi-square hurls,
  the head is the bottleneck, and the trained head is the start of a run with it; the
  input planes (per direction) could follow, as they suit a per-direction head.
  (Also seen: built 1-square hurls range 0.6x-6.2x by direction, east and west far
  above north and south — unexplained; in real games they are 42x.)
  **The confirmation: the same trunk with a convolutional head** (convK83: K83's trunk
  and value head frozen, a convolutional policy head trained on run K's buffer by
  `az_restructure`; the same probe, 2026-10-10). Against K83: real 1-square hurls
  **89x** (top move 55%; K83 42x, 23%), **real 2-square hurls 53x, the top move 81%
  of the time (K83 1.1x, never)**, real 3-square hurls 2.5x (rank 9; K83 0.9x, rank
  43); built hurls 63x at 1 square, **54x at 2** (top 76%; K83 0.6x), 1.6x at 3, and
  still 0.4-0.6x at 4-7 squares (K83 0.4-0.5x); built shoves **2.4-4.0x at every
  distance 2-7** (top 27-81%; K83 ~1x); real shoves 4.1-5.4x (K83 4.1-4.8x); steps 4.7x
  (4.4x); the hurl gain in the built pairs now positive at 2-3 squares (+0.15; K83
  −0.06). Every direction gains (built hurls of 2-7: 8.3-18.6x by direction, the
  diagonals highest). **Reading:** with the trunk unchanged, the head alone turns
  2-square hurls from ignored into the top move and makes shoves visible at every
  distance — **the linear policy head was the bottleneck** for these. Hurls of 3
  squares improve only a little and of 4-7 not at all: the facts must span 2k squares
  of a 4-block trunk, and run K's games hold almost none to learn from (122 real
  3-square hurls in 200 games, 4 of 4 squares). That is where the input planes (a
  capturing hurl per direction, with its distance, at the dwarf's square — exactly what
  a per-square, per-direction head reads) would help: long-range facts the trunk
  rarely needs and cannot easily compute. **And it plays better**: convK83 against
  K83 **+16.8 a pair (+14.1 to +19.5), 39 of 40 pairs** (2026-10-10 23:24-00:11;
  convK83 as dwarfs −9.6, as trolls +26.4) — with the trunk and value head unchanged.
  **Decided** (the user, 2026-10-11: this order, and a clean evaluation): **run L** —
  convK83 trained on as a whole with run K's recipe, steps 84-102 — against **run K
  continued** from K83 over the same steps (the head's test), both started by
  `~/thud-runs/night5_2026-10-11.py` (dry-run with fakes) from 00:20, then evaluated as
  run K was plus L102 against K102; then **run M**, run L's start plus the input planes
  (net surgery, the tool's mode 1, built meanwhile), against run L (the planes' test).
  Run L's folder (`~/thud-runs/runL_K83_conv`): run K's config with
  `nn_model=resnet_conv_policy` and max_steps 102; vpnet.pb the convolutional structure
  at run K's learning rate 0.0001; convK83's weights with a fresh optimizer
  (`thud/az/az_fresh_optimizer.cc`, new: az_restructure's optimizer had trained at
  0.001, and LibTorch may restore that with the optimizer's state; checked: the saved
  checkpoint gives convK83's outputs exactly on 200 positions, at rate 0.0001); run K's
  learner.jsonl to step 83 and a copy of its final buffer. Run K continued
  (`~/thud-runs/runK_Gaug64_T15_AB30_ks_cont`): run K's checkpoint 83 with its
  optimizer, the same learner.jsonl and buffer, max_steps 102. Both use run K's trainer
  binary. **Results** (run L 2026-10-11 00:20-08:00, run K continued 08:00-16:06, the
  evaluation to 22:29): **the convolutional head wins in training too — L102 against
  K102 +10.72 a pair (+7.81 to +13.64), 34 of 40 pairs won, 2 lost** (L102 as dwarfs
  −19.4, as trolls +30.1). Against players without a network L102 / K102 / K83:
  hexparrot **−21.4** / −37.1 / −36.9 (L102's dwarfs −21.9 against K102's −29.1, its
  trolls +0.6 against −8.0), alpha-beta depth 1 **+19.3** / +12.4 / +8.7, depth 2
  **−20.6** / −28.6 / −33.7 (L102's trolls +10.6), depth 3 **−37.9** / −46.5 / −45.7.
  Ladder (against E44): L88 +89.1, L92 +92.3, L96 +87.6, L100 +95.3; K88 +63.1, K92
  +69.3, K96 +75.5, K100 +64.7 (K83 +59.2 refitted). L102 and K102 have so far played
  only each other, so the ladder rates their difference (+33.5, +13.6 to +53.4) but not
  their level. In training, L's trolls ended at +19.6 against alpha-beta's depth-2
  dwarfs (K continued +1.9 at step 90); both runs' dwarfs still lost every dwarf to
  alpha-beta's trolls (−32 throughout).
- **The input planes, as decided** (the user, 2026-10-11, after the long-capture
  probe; replacing the 20 planes built on 2026-10-08, never wired in): **50 planes**
  (`thud/az/thud_features.h`, whose comments give each plane's meaning in full),
  computed inside our copy's model from the stored 6-plane observation (the buffer
  unchanged; computed after symmetry augmentation, so they turn with the board), for
  both sides at once whoever is to move, all values 0 or positive.
  - **48 move planes** — direction d (8) x distance k — **at the moving piece's
    square**, where the convolutional head scores the move (s, d, k): on a dwarf, 1 if
    its hurl of k squares in direction d captures a troll (at most one k a direction);
    on a troll, the dwarfs its move of k squares takes, over 8 (k = 1 a capturing step,
    2 and more a shove; several k a direction possible). **Distances 1-7 straight, 1-5
    diagonal:** a capture of k squares needs 2k squares in a straight line (k pieces, k
    − 1 empty squares, the target or landing square); the longest straight lines (rows
    and columns 5, 6, 8, 9) hold 15 squares, the longest diagonals 10 (such as (5,0) to
    (14,9) — the cut-off corners shorten every diagonal, the Thudstone cuts the central
    ones), so k ≤ 7 straight and k ≤ 5 diagonal, in every position (other pieces only
    take squares away). **The 8 diagonal planes of 6 and 7 squares, always zero, are
    left out** (the user, 2026-10-11: no benefit in a uniform layout — a convolution
    does not care about its channels' order, and the index needs only an offset per
    direction; AlphaZero's output keeps impossible moves because a move impossible from
    one square is possible from another, ours are impossible from every square).
    **Shared by both sides**: a square holds one piece, and the board planes say which
    (AlphaZero separates its players' pieces because both own the same kinds — Silver
    et al., *Science* 2018: the player's and the opponent's planes, "oriented to the
    perspective of the current player"; in Thud the kind says whose); the network tells
    a hurl from a troll's move by the piece on that square, one channel over. The
    trolls' capturing step has its own action id (the head's 8 extra planes), its input
    still in plane (d, 1).
  - **2 maps, at the affected squares**: "a troll could land next to here" (a step or
    a shove geometrically open — the path empty, the troll line long enough — whether
    or not it captures now): on a dwarf, takeable now; on an empty square, danger for a
    dwarf moving there. "A hurl could land here": on a troll, takeable now; on an empty
    square, danger for a troll moving there. (The 20 planes' separate takeable and
    danger planes were one fact each on different squares — takeable is the map and
    the piece plane — so they are merged; the user.)
  - **Precedent for the count**: AlphaZero's inputs had 17 planes for Go, 119 for chess
    and 362 for shogi; Leela Chess Zero's 112; AlphaGo's policy network 48, among them
    "capture size", how many stones a move at a point would capture, one-hot over 8
    planes — the move-aligned idea — and all 48 predicted expert moves better (57.0%)
    than the raw position and history alone (55.7%; Silver et al., *Nature* 2016).
    Extra planes enlarge only the first layer (64 x 56 x 9 against ~300,000 trunk
    weights), and the planes are almost all zeros.
  - **Tests, before the code** (the user: many): hand-built positions with hand-worked
    expected planes — the longest hurl and shove in each direction, lines one short,
    blocked paths, the Thudstone and the cut-off corners in the way, a troll capturing
    at several distances, several captures at once; every plane against the move
    generator on random and real positions (exact for the move planes; the maps against
    placing a piece); **rotating the board then computing the planes equals computing
    then rotating** (the direction planes permuted), on all 7 non-identity symmetries,
    hand-built positions included, with a wrong direction map as the control; the
    model's input (the 6 planes then the 50, at inference and in training, after the
    augmentation; one input channel weighted, the network moved only where that plane
    is nonzero, a zero plane the control); the surgery (the new channels zero: outputs
    exactly convK83's).
    **Built and passed at the first run** (2026-10-11): `thud/az/features_test.cc`
    (rewritten; 12 hand-built positions — the longest hurl and shove, 7 east, the
    longest diagonal hurl, 5, a line one short, a dwarf and the Thudstone in the path,
    two trolls in a path, a lone dwarf next to a troll, a troll line shoving at three
    distances, two captures at once, the two maps by hand — each plane exact, a wrong
    one failing; 96 positions with one capture of every kind, direction and distance
    the board has room for, from `thud/az/capture_patterns.h`; on 2,360 positions the
    move planes exactly the move generator's 18,658 captures, none longer than allowed;
    the maps exact on all 44,022 pieces, against a placed piece wrong on 3 of 333,841
    empty squares (a dwarf blocking a shove's path) and 0 of 227,089; rotating then
    computing equals computing then rotating on all 7 symmetries, 0 squares differ; the
    board has room for exactly the kept distances and none of the dropped; the planted
    errors caught) and `thud/az/input_planes_test.cc` (new; for the convolutional and
    the linear head: after the surgery the outputs exactly the original's on 2,708
    positions; weight on one plane's channel moves the outputs exactly where that plane
    is nonzero, for all 50 planes, the next plane's positions as the control failing;
    one learning step moves the weights of all 39 planes present in its batch and of
    none of the 11 absent). `VPNetModel` (our copy) builds the input with
    `ModelInput`, widens the first layer in `CopyParametersFrom`, and `Parameter` reads a
    weight by name; `CreateGraphDef` takes extra input planes; `az_restructure` does the
    surgery (`input_planes=1 copy=all max_batches=0`, its test: outputs exactly the
    source's). Run M's start made so (`~/thud-runs/runM_K83_conv_planes`, 56 input
    planes, outputs exactly convK83's on 200 positions).
  - **Learning, over many steps** (the user): one backward pass gives every plane
    present a nonzero gradient; over the offline training and over run M's 19
    checkpoints, the new weights grow and differ across filters and planes, the held-out
    loss is no worse than without the planes, the old weights stay in range, and zeroing
    the planes changes the outputs more and more — a small tool reading the checkpoints,
    no change to the trainer.
  - **The offline measurement** (2026-10-12 01:44-03:25, after the user's pause;
    `~/thud-runs/probe_2026-10-11/`): convK83 trained on as a whole on run K's buffer,
    without the planes (A) and with them (B), learning rate 0.0001. **Both overfit at
    once** — the training loss falls, the held-out loss rises from the first report (A:
    3.653 → 3.665 → 3.681 → 3.683 → 3.704 at 0-1,000 batches; the value loss 0.057 →
    0.087): K83's network already fits these positions, and a fixed buffer cannot teach
    it more, so this offline setting is no test of the planes' worth; self-play (run M)
    is. **Even so the planes help**: B stays ~0.014 below A at every report (3.651 at
    250 batches, its best, against A's 3.665), its value loss lower too (0.061 against
    0.067). **The zero-initialised weights learn and do not collapse** (the user's
    question): their size per plane grows steadily (median 0.065 → 0.177, largest 0.12
    → 0.46 over 1,250 batches), they spread apart across filters (0.002 → 0.008), and
    the network leans on them more and more (zeroing them moves the policy by 0.071 →
    0.092 of its mass, the value by 0.11 → 0.19). The long-capture probe on B (250
    batches): real 2-square hurls 60x (top 87%; convK83 53x, 81%), 3-square 3.0x (2.5x);
    4-7 squares still below blind; shoves lower than convK83's (real 2.8-4.0x against
    4.1-5.4x — the overfitting, likely). **Reading: the long hurls are now a matter of
    examples.** Each direction and distance has its own input plane and its own output
    plane in the head, and a weight learns only from examples: in 200 of run K's
    self-play games there are 122 hurls of 3 squares and 4 of 4. The symmetries share
    examples across directions, not distances. If long hurls come to matter, the remedy
    is examples — built positions with long captures mixed into training, the teacher
    giving their targets — not another input design. **Deferred** (the user,
    2026-10-12: not a major problem yet — stronger dwarfs will form longer lines, so the
    examples should come with strength). The caveat: self-play can also keep them rare
    (dwarfs that do not see long hurls do not set them up, trolls do not learn to avoid
    them — the co-adaptation of the dwarfs' blunders again), leaving a blind spot an
    outside opponent could use. **Monitor:** the hurls by length in each run's
    self-play (the actors' logs) and in the games against hexparrot and alpha-beta,
    above all theirs against us; and **the long-capture probe**
    (`thud/experiments/az_long_capture_probe.cc`: built minimal pairs at every distance
    and direction, and every capture in the run's own last self-play games; ~3 minutes a
    network on 4 threads) on each run's final network and on every network promoted to
    an anchor, with the previous main line beside it (so far G'64, H83, I83, K83,
    convK83 and the offline B — `~/thud-runs/probe_2026-10-10/`, `probe_2026-10-11/`;
    next L102 and M102, once run M is evaluated); it tells whether the prior
    picks up long hurls as they become more common. **M102 and L102** (2026-10-12, on run
    M's last games): real 3-square hurls M102 13.9x (top 50%) against L102 4.8x (14%) —
    14 cases; built 7.4x against 2.4x — the planes help where examples exist (their
    weights for distance 3 grew most); 4-7 still below blind for both; built shoves of
    5-7 squares now 4.6-5.4x (top 77-94%) for both (K83 ~1x); real 2-square hurls
    ~140-150x, the top move 95% of the time. **Revisit if** long hurls (4+
    squares) grow common in self-play while the probe still finds them ignored by the
    prior (below a blind prior's probability, built or real), or show up in our losses
    to outside opponents. The dwarfs' training signal stays the larger problem (they lose every
    dwarf in self-play and to alpha-beta's trolls in training; *the dwarfs' training
    signal*, below).
  - **Run M** (2026-10-12 03:25-12:43, steps 84-102, no pause; its evaluation to
    16:37): **a tie with run L — M102 against L102 +0.65 a pair (−1.63 to +2.93), 14
    won, 9 drawn, 17 lost**; ladder M88 +87.8, M92 +82.0, M96 +98.8, M100 +114.2 ± 74
    (L88-L100 +86 to +94; the ladder saturating at the top: L and M beat its anchors
    almost always); against players without a network M102 / L102 hexparrot −22.1 /
    −21.4, alpha-beta depth 1 +14.8 / +19.3, depth 2 −18.1 / −20.6, depth 3 −29.6 /
    −37.9 — pair by pair on the same seeds M − L +8.3 (+0.3 to +16.2) at depth 3, all
    of it the trolls, −4.6 (−9.3 to +0.2) at depth 1 through the dwarfs, the others
    within noise (one of four comparisons barely clearing zero: suggestive only).
    **Decided** (the user, 2026-10-12): **M is the main line** — the planes kept, as
    they may help later (longer dwarf lines, long hurls) and the network uses them.
    **The weights over run M's 19 checkpoints** (`thud/experiments/az_input_plane_trace.cc`,
    new; the user asked to see the learning over many steps): from zero they grow every step
    (median 0.026 at step 84 → 0.170 at 102, the largest 0.04 → 0.62, still rising), by
    distance as captures occur in the games (distances 1-3 0.28 / 0.34 / 0.50, 4 0.09, 5
    ~0.005, 6-7 exactly 0 — no such capture in run M's games, so no gradient), the maps
    0.13 and 0.13; the filters grow apart (spread 0.0006 → 0.009); and the network leans
    on the planes more and more (zeroing them moves 1.4% → 16.5% of the policy's mass,
    the value by 0.03 → 0.3-0.5). No collapse. As M is no stronger than L, the network
    seems to route facts it already computed through the planes rather than to gain new
    ones.
  - **Re-evaluate the destination risk** (the user, 2026-10-11): a move's risk lies at
    its destination — for a dwarf, which moves like a queen, up to 14 squares from the
    origin where the move is scored (13 already in the opening, (0,5)-(13,5)) — and only
    the danger map holds it, there. **When:** after run M, with the blunder diagnosis
    (`az_blunder_probe`) on M's games against hexparrot, and a probe of risks by distance
    built like the long-capture probe (minimal pairs: a dwarf move of k squares onto a
    danger square or a safe one; does the prior avoid the first at every k?). **Gap if**
    the dwarfs' prior still favours unsafe moves (K83: 0.337 of its mass on 18.9% of the
    legal moves) or blunders stay above ~20% of the dwarfs' moves, and the long moves'
    risks are missed more than the short ones'. **Then:** risk planes at the origin
    ("this move lands in danger", per direction and distance — 8 x 14 for dwarfs), or a
    head scoring each move from both its ends (Leela Chess Zero's attention policy reads
    the origin and the destination squares). **First reading** (2026-10-12, after run
    M; `~/thud-runs/probe_2026-10-12/`): the blunder diagnosis on the games against
    hexparrot — blunders M102 25.4% of the dwarfs' moves (647 of 2,544), L102 25.6%
    (K83 35.9%, I83 50.2%, G'64 82.2%); the dwarfs' prior on unsafe moves 0.256 / 0.254
    against their 18.8% / 17.9% of the legal moves (K83 0.337); the trolls' prior on
    the capture inside the dwarfs' search 0.117 / 0.121 (K83 0.069), the capture
    visited in 95% / 96% of those searches; the value's change when the blunder's dwarf
    is taken −0.002 / −0.007 (its worth 0.031; K83 −0.011), a troll removed +0.045 /
    +0.059 (0.125) — **corrected 2026-10-13** (`thud/DESIGN_dwarf_signal.md` §1.4): each
    network had been measured on its own games; on the same 150 positions every line
    registers a lost dwarf at about −0.01 (I83, K83) or −0.006 (K102, L102, M100), only
    M102 at −0.002 ± 0.003, and L102 and M102 blunder alike — at this size the value
    does not drive the blunders. **Two of the three conditions hold** (blunders above
    20%, the prior still favouring unsafe moves); the third — long moves' risks missed
    more than short ones' — needs the probe of risks by distance. The dwarfs' larger
    problem is their training signal (*the dwarfs' training signal*, below). **The probe
    of risks by distance** (`thud/experiments/az_risk_probe.cc`, new; 600 dwarf positions
    of run M's last self-play games, 181,937 non-capturing dwarf moves): per distance,
    in each position, the prior's mean probability on the "bad" moves of that distance
    over that on the good ones, the geometric mean over positions (below 1: avoided; an
    untrained network gives 1.00 at every distance). Judged first by "a troll can take
    the moved dwarf next move" — too blunt: 56% of the moves, and a dwarf stepping next
    to a troll may be the better move, threatening a hurl worth 4 (M102 then 0.93 at 1
    square and 1.49 at 4) — then by **the teacher (depth 2) scoring the move below the
    best**: M102 0.68 at 1 square, **0.59 at 2-3, 0.58-0.69 at 5-9, 0.73-0.76 at 10-11,
    0.87-0.91 at 12-14** (L102 a little weaker at every distance, 0.64-0.93; K83
    0.85-1.02, and 1.19 at 1 square — it preferred them). **Long moves' risks are missed
    more** (12-14 squares; few positions: 206, 94, 15) — the third condition, weakly
    met. **Distance 4 is an anomaly for every network** (M102 1.00, L102 1.02, K83
    1.42): the "losing" moves of 4 squares get as much as the best, likely a confound —
    the teacher's 2-ply horizon counts as losing a dwarf the trolls can take even when
    a hurl then wins a troll (a bait), and 4-square moves may often be such (unchecked:
    to look at examples; baits proved rare since — after a blunder the dwarfs take a
    troll next move 0.7% of the time, against 3.6% for any dwarf move,
    `thud/DESIGN_dwarf_signal.md` §1.3 — so likely another cause). Reading: the prior
    learnt destination risk well at short and middle distances (M102 better than L102,
    perhaps the danger map), less at the longest — modest, compared with the dwarfs'
    training signal.
- **The dwarfs' training signal** (the user, 2026-10-12, asked for a design comparing
  approaches — upsides, downsides, costs of development, training and running, validation
  — reviewed adversarially by a reviewer agent: **`thud/DESIGN_dwarf_signal.md`**; revised
  2026-10-13 with the results of its measurements). **Findings:** outcome saturation — 98-100% of
  self-play games since run K's step ~77 end with every dwarf gone (M102: 162 of 162) —
  came with training against alpha-beta (run I saturated without kickstarting, 80-95% at
  steps 70-83; run H, without alpha-beta, 41-67%). **Losing every dwarf is not forced by
  the game; it is how our network plays the dwarfs**: alpha-beta at depth 2 playing the
  dwarfs keeps dwarfs alive against M102's trolls in 20 of 20 battles (−13.2) and in all
  236 logged training games against our trolls (−16.2); our dwarfs lose every one
  (self-play −25.2). **The measurements** (the night of 2026-10-13, `~/thud-runs/night7_2026-10-13.py`,
  results in `~/thud-runs/checks_2026-10-13/`; matches only):
  - **Measurement 4, the value by side to move** (`az_dwarf_value_probe`, new): a far dwarf
    removed costs the value clearly with the trolls to move (M102 +0.021, K83 +0.050; a
    dwarf 0.031) but hardly with the dwarfs to move (M102 +0.002 to +0.011); H83 (the
    clean control: run I's steps without its alpha-beta games) and G'64 have no such gap
    — it came with those games, because the only positions from games in which dwarfs
    survive are our trolls' against alpha-beta's dwarfs, all trolls to move.
  - **Measurement 1, the value at the blunders** (`az_blunder_probe`, extended): one ply down
    (trolls to move) the value prefers the teacher's safe move by a third of a dwarf. (Its
    comparison of the search's Q is biased by selection — the positions are moves the
    search chose — and shows nothing; the third review.) In self-play's conditions two
    thirds of the blunders come from the noise.
  - **Measurement 2, the teacher in the dwarfs' search at play time** (`az_match
    teacher_mix_a`, new; no noise): the dwarf side gains +7.6 / +10.6 / +15.9 points a
    battle against L102's trolls at mixes 0.3 / 0.5 / 0.7, +5.5 / +9.8 / +12.8 against
    K83's; 37-40 of 40 battles keep dwarfs; the dwarfs kill as many trolls or more; our
    trolls unchanged within the noise. **But the dwarfs survive by stalling** (38 of 40
    battles at 0.7 end at the no-capture limit, after 435 plies on average).
  - **Measurement 3, self-play's root noise** (`az_match noise=… sample_plies=10`, new; the
    noisy cell reproduces the trainer's self-play, 91 plies and −25.9): the dwarfs' own
    noise costs them 6.3 dwarfs by ply 60 and ~1.8 points a battle (its rule for C3 met),
    but without it outcomes stay saturated (1% of battles keep a dwarf); either side's
    noise breaks the stalls in which dwarfs survive without noise (26% → 0-1%).
  - **Measurement 5, older trolls under noise**: M102's dwarfs keep dwarfs in 9 of 40 battles
    against K83's trolls, margin −9.4 — all nine by killing every troll.
  - **Also found** (the third review, rerun): self-play slides within every run — run
    M's blunders 8.6% → 14.9% → 23.2% of the dwarfs' moves by thirds of the run — so a
    control run will slide too: test runs are compared with M102 as well.
  **Decided** (the user, 2026-10-13; the decision log): test runs from M102, a control
  and **D1** (the dwarfs' kickstarting weight 0.7, the trolls at 0.3); its taper slow
  and gated; **regression gates** in the promotion rule (above). **Built 2026-10-13**:
  `--player_kickstart_weight` (D1; `kickstart_test` extended, all pass) and
  `--player_policy_epsilon` / `--player_policy_alpha` (C3, the root noise per player;
  `search_settings_test` extended, all pass), both off unless set, in
  `build-shared/az_trainer_d1` for both runs; the run folders from M102's state,
  `~/thud-runs/runM_K83_conv_planes_cont` (the control, "M continued") and
  `~/thud-runs/runN_M102_d1` (run N: D1), to step 121; the runner
  `~/thud-runs/night8_2026-10-13.py control|d1`. D1's weight is capped at 0.7 (the user;
  if it is not enough, the teacher stays on longer). The win rule settled (the user,
  2026-10-14).
  **Measurement 2b** (2026-10-13 18:22-20:12; the 0.7 mix in M102's dwarf prior against plain
  M102 in self-play's conditions): under the trainer's noise no battle keeps a dwarf (0
  of 40; the dwarfs lose dwarfs more slowly, −22.0 against −25.9), with the dwarfs' roots
  noise-free 28 of 40 do (no mix: 1 of 80), mostly in stalls of ~620 plies — by its rule,
  **the test run is D1 together with C3** (run N's config: `player_kickstart_weight`
  "0.7", `player_policy_epsilon` "0,0.25"). **The test runs** (the control 2026-10-13
  20:13 to 10-14 05:29; run N 05:30 to 16:55, cut off by a Windows update and resumed;
  the design's §10): **run N wins by the rule** — N121 against C121 +5.50 a pair (+1.91
  to +9.09); the dwarf side against hexparrot −10.2 against −19.6, against alpha-beta 1
  −9.5 against −13.2; the trolls not worse; blunders against hexparrot 9.8% against
  21.6%; N121 against M102 +12.62. The value's side-to-move gap not yet closed (the gain
  is the policy's). **The replication** (run N2, a rerun of run N only — the user —
  2026-10-15 01:56-10:13, evaluated 10:16-12:33; the design's §10): **it meets the rule
  too** — N2121 against C121 +6.10 (+3.09 to +9.11), the per-side measures as N121's
  (hexparrot +8.9 ± 2.4 against the control), blunders 13.1%; N2121 against N121 +0.95
  (−2.04 to +3.94): the gain replicates. **Decided** (the user, 2026-10-15): a longer
  D1 + C3 run first — run N continued from N121, 40 steps (`~/thud-runs/runN_d1_cont`,
  from 14:30), measurement 4 every 10 steps beside the survival share. **Next:** its segments
  and evaluation; the regression gates and the promotion tests of N121 or N2121.
- **A tool to restructure a network** (the user, 2026-10-09: "I feel like we are going
  to need that repeatedly"; designed now, built when run K's results pick the first
  change of structure). **Uses:** the input features (more input channels); the
  convolutional or hybrid policy head (a new head — the linear head reads only 2
  numbers a square before its 450 x 19,800 layer, `thud/az/model.cc:406-411`, so
  per-direction facts reach the move logits poorly: likely why it learnt the dwarfs'
  hurls to 75-78% where the convolutional head reached 99%, and why the per-direction
  feature planes may pay most with a convolutional or hybrid head); a larger network
  (wider or deeper, likely on the GPU). **Precedent:** Leela Zero trained bootstrap
  networks on existing self-play games (a 128 x 10 net on 600,000 games, a 64 x 6 and a
  128 x 10 on 1.5 million; github.com/leela-zero/leela-zero issue #1197); Leela Chess
  Zero's 15 x 192 and 20 x 256 networks were bootstrapped from existing data
  (lczero.org, *Project history*); KataGo trained each larger size on the same data
  (*Notes for later*). **One program, two modes** (sharing the loading and saving):
  1. *Copy weights* — function-preserving (Net2Net, above): build the new network from
     its configuration, copy every tensor whose name and shape still fit; for the input
     layer copy the old channels and set the new channels' weights to zero, so it
     computes exactly the old network's outputs; the zero weights still learn, since
     a weight's update is its input times the error and the new planes hold real data.
     Enough for the input features. A wider trunk: Net2Net's widening (a new filter
     copies an existing one, and both get half the original's outgoing weights, plus a
     little noise so that they can drift apart) — or new filters with random incoming
     and zero outgoing weights; never zero both ways, which leaves a unit no learning
     signal. A deeper one: a new residual block whose last batch norm starts at scale and
     shift zero adds nothing to the block's input, which is already past a ReLU, so the
     network is unchanged. A new head: mode 2. **Test:** outputs identical to the old
     network's on held-out positions; the control: one planted nonzero weight on a new
     channel changes them.
  2. *Train from a replay buffer* — for what cannot be copied: load a saved buffer
     (`replay_buffer.data`), hold out a share of it (in blocks, as positions of one game
     are alike), train the new network with the trainer's loss, learning rate and
     symmetry augmentation (optionally only its new parts first, the copied ones frozen,
     then all), report the held-out loss per side every few hundred batches, stop when
     it stops falling (the overfitting measure's logic). **Tests:** the trained network
     fits held-out positions better than the untrained one (the positive control) and
     better than one trained on shuffled targets (the negative one).
  **Output:** a run folder — `config.json` with the new structure, `vpnet.pb`, the
  checkpoint as the branch's step, the buffer — that the trainer resumes like any
  branch (checked by one learning step). The buffer stores only the 6-plane
  observation and the feature planes are computed from it (`thud/az/thud_features.h`),
  so every saved buffer serves every structure. **Caveats:** mode 2 learns the old
  searches' targets — a warm start at about the old network's level, then self-play
  has to carry it further; and an offline comparison of two structures on the same
  buffer is a filter, not a verdict (the stage-5 head probe favoured the convolutional
  head, run C' then lost to run C). Its time on this CPU is measured when built.
  **Mode 2 built 2026-10-10** (the user: build it, after the long-capture probe):
  `thud/az/az_restructure.cc`, with `VPNetModel::CopyParametersFrom` (by name and
  shape) and `VPNetModel::Freeze` (no gradient; frozen leaf modules kept in evaluation
  mode while learning, so a frozen batch norm neither uses batch statistics nor
  updates its running ones) in our copy. It copies every tensor without "policy" in
  its name (the trunk and the value head, named alike in both output blocks), freezes
  them with freeze=copied, trains the new head on a saved buffer with Thud's 8
  symmetries, every 20th block of 1,024 positions held out, keeps the best by held-out
  policy loss. Tests built in, fatal on failure: the new network's values equal the
  source's before training (the copy) and after it when frozen (the freeze). Tested on
  the 4,096-position smoke buffer (16 x 1 network): 32 tensors copied, 20 parameters
  frozen, both tests exactly 0, the held-out policy loss falling 4.25 → 4.17 in 200
  batches (the source's linear head 4.24) while the held-out value loss stayed 0.7805.
  Mode 1 (net surgery for new input channels) built 2026-10-11 (`input_planes=1
  copy=all`; *the input planes, as decided*). The first use queued
  on 2026-10-10 (`~/thud-runs/convK83_2026-10-10.sh`, after K83's promotion match): a
  convolutional policy head on K83's frozen trunk, trained on run K's final buffer,
  then the long-capture probe on it and on K83. **Done** (2026-10-10 17:27-19:19,
  `~/thud-runs/convK83_2026-10-10/`, outputs in `~/thud-runs/probe_2026-10-10/`): 74
  tensors copied, 44 parameters frozen, both tests exactly 0; best at 5,500 batches
  (~1 s a batch; stopped at 6,500 by patience): held-out policy loss **3.653** (dwarfs
  4.518, trolls 2.973) against K83's linear head 3.665 (4.573, 2.952) — K83's on
  positions it trained on, so the comparison favours it — the value loss 0.0570
  unchanged (frozen). Results under the long-capture probe, below.
- **The reference and its bias.** Any target made by a search carries the bias of what
  guides the search; the search corrects the network only partly (the user: it
  "partially eliminates" the network's effect, not wholly) — moves with a low prior get
  few visits, and the value head judges every leaf. Considered:
  - *A network's deep search, e.g. E44's*: favours its own lineage (E44's targets
    favour C, D and E) and inflates its own score.
  - *Pure MCTS* (random rollouts, no network): network-free, but shallow — with ~260
    dwarf moves even 100,000 simulations reach 2-3 plies, below which random play
    decides, while battles last ~300 moves — and blind to hurls (0.2-0.4% of the
    dwarfs' moves, so rollouts almost never play one: it misjudges dwarf threats; Phase
    5). As our networks improve, their agreement with it could fall: a metric that
    stops tracking strength. Cost ~0.3 ms a simulation on one core: 100,000
    simulations ~30 s a position, 4,000 positions ~3.5 hours on 10 cores; a million
    ~35 hours. How many it needs is unknown (likely 100,000 or more for its top move to
    settle) — bias, not budget, is the problem.
  - *A14's deep search* (8,000 simulations): the strongest network by the matches (E44
    loses to it by −3.5), outside every lineage now compared (C, C', D, E, G, G' descend
    from other runs), and under upstream's rule, as A trained, a losing side's search —
    usually the dwarfs' — tries every move before concentrating, so at high budgets its
    root depends much less on its prior; the bias left is mainly its value head. ~5
    hours for 4,000 positions (2.5 at 4,000 simulations, 10 at 16,000).
  - **Chosen by a pilot**: A14 at 2,000 / 4,000 / 8,000 / 16,000 (upstream's rule),
    pure MCTS at 25,000 / 100,000, E44 and G'16 at 4,000 (the default rule) — each one's
    stability (agreement with itself at double the budget), the agreement between them
    (where they agree, the target depends on no single network) and the cost. Expected:
    A14 at ~8,000 as the reference, pure MCTS as a network-free cross-check.
    **Result** (2026-10-03 12:17-13:41, `thud/experiments/az_reference_pilot.cc` and
    `.py`, `~/thud-runs/reference_pilot/pilot.jsonl`; 161 positions from E44's and
    G'16's self-play, 80 dwarf and 81 troll; intervals ±1.96 standard errors):

    | | Dwarfs: same top move | Dwarfs: distance | Trolls: same top move | Trolls: distance |
    |---|---|---|---|---|
    | A14 2,000 vs 4,000 | 69% ±10 | 0.15 | 75% ±9 | 0.12 |
    | A14 4,000 vs 8,000 | 65% ±11 | 0.14 | 77% ±9 | 0.11 |
    | A14 8,000 vs 16,000 | 71% ±10 | 0.15 | 85% ±8 | 0.11 |
    | pure MCTS 25,000 vs 100,000 | 25% ±10 | 0.013 | 17% ±8 | 0.013 |
    | A14 8,000 vs E44 4,000 | 19% ±9 | 0.69 | 21% ±9 | 0.42 |
    | A14 8,000 vs G'16 4,000 | 20% ±9 | 0.47 | 31% ±10 | 0.39 |
    | E44 4,000 vs G'16 4,000 | 23% ±9 | 0.60 | 19% ±9 | 0.39 |
    | A14 16,000 vs pure MCTS 100,000 | 21% ±9 | 0.53 | 15% ±8 | 0.41 |

    - **Pure MCTS is unusable**: at 100,000 simulations its visits are almost uniform
      (0.013 from its own 25,000), its top move a near-random pick among ties — random
      rollouts barely tell moves apart.
    - **A14's deep search is moderately stable** (71% / 85% from 8,000 to 16,000), less
      than E44's (88% / 81% from 2,000 to 4,000, *Is 2,000 a stable reference?*) —
      upstream's rule spreads its visits over every legal move (median 204.5 of 204.5
      for the dwarfs; E44 visits 96).
    - **Strong searches disagree on the best move** — ~20% agreement between any two of
      A14, E44 and G'16 — **but agree on who is winning** (root values correlate
      0.89-0.94). A single reference's top move is mostly its style; part of it is that
      many moves are nearly equal, which "same top move" punishes.
    - Cost: A14 at 8,000 ~165 s a search with 32 at once (~1,550 simulations a second
      in all: 4,000 positions ~5.7 hours); pure MCTS at 100,000 12 s with 6 at once.
    - **Proposed instead** (Claude, 2026-10-03; for the user to decide): values as the
      primary signal — error against the consensus of several deep searches' root
      values (A14, E44, G'16: they agree); for the policy, **regret** instead of
      agreement — how much value the network's preferred move gives up against the
      best move by a deep search's per-move values, so that equally good moves cost
      nothing (A14's search, visiting every move, estimates each one; the pilot tool
      would also record each move's mean value); and before trusting either, calibrate
      on known match results (G'16 > G16, C16 > C'16, E44 > D29 > C29). A set of ~1,000
      positions with all three references costs ~2.5 hours — after run G''s matches.
  - **Decided instead (the user, 2026-10-03): no validation set — the ladder for
    strength, the trainer's statistics (items 1-3) for training health**, as Leela Zero
    (a new network promoted only if it beats the best in matches: 400 games, 55%) and
    Leela Chess Zero (matches, plus a held-out tenth of its own self-play data as a test
    set — no external reference) do. Why: items 1-3 already show training health per
    step and side (they would have shown C''s dwarf policy stuck near uniform during the
    run), and the new-against-trained measure, now per side, is in effect Leela Chess
    Zero's held-out test loss; the set's unique promise — comparability across runs, a
    cheap stand-in for strength — is what the pilot undermined (the policy targets are
    a reference's style), and the ladder gives both by measuring strength itself. A
    value-only set (the consensus of several deep searches' root values, cheap: A14's
    values settle by 2,000 simulations) was judged of low value: it cannot see the
    policy, our recurring weak point (C''s value head was decent). The pilot tool and
    these results stay, should a specific need arise.
- **Every reference is outgrown; the first set is version 1.** Signals that a version
  is outdated:
  1. *No headroom*: when building it, record the reference's agreement with itself at
     double the budget (e.g. A14 at 8,000 against 16,000, perhaps ~85-90%) — the
     ceiling. When our best networks' raw policies come near it, the set has nothing
     left to measure.
  2. *Decoupling*: at every promotion to the ladder, check that the set ranks the new
     anchor above the older ones; when its ranking stops following the ratings, it is
     outdated. Free.
  3. *Direct* (rare, ~8 hours on this CPU): when a network clearly tops the ladder,
     play it at the reference's budget against the reference searcher; if ours wins,
     rebuild.
- **Rebuilding is cheap**: re-search the *same positions* with the then-best network at
  a high budget (hours here, minutes on a GPU) as a new version; score the last few
  networks on both versions to chain the scales; refresh the positions themselves now
  and then — future networks play different games (distribution shift).

**Notes for later** (user, 2026-09-26):

- **Grow the network once improvement flattens** — "this will almost certainly be needed"
  (user). KataGo "began with small nets and progressively increased their size,
  concurrently training the next larger size on the same data and switching when its
  average loss caught up to the smaller size" (6 x 96 to 20 x 256; trained on the data,
  not initialised from the smaller network's weights; arXiv 1902.10565, section 2).
  Feasible without changing any upstream code: on resuming, the trainer takes the
  network's shape from the run's `vpnet.pb` and reloads its checkpoint and replay buffer
  (`alpha_zero.cc:321-322`, `:533-536`, `:592`; the buffer's format is the header-only
  `utils/serializable_circular_buffer.h`). So: stop the run; a program of ours on the
  shared-library route trains the larger network on the saved buffer and writes the new
  `vpnet.pb` and checkpoint; resume. Needs one end-to-end test first. (Designed
  2026-10-09 as *a tool to restructure a network*, under *How we evaluate networks*.)
- **Replay buffer: reconsider later** (user, 2026-09-28: leave it for now). Run A2 (2x)
  alone learned more slowly and had not collapsed by 351,000 positions; every position
  is archived from A2 on. The triggers for a retest come in two kinds (user, 2026-09-28:
  some happen in healthy training too, so they need caveats):

  **Event triggers** — a change we make; act when it happens, nothing to misread:
  - **Before training a bigger network from a smaller one's games** (user): the new
    network learns from stored positions, so how many, and from how many network
    versions, matters (the archive keeps them all).
  - **Much faster self-play**, e.g. a GPU: the same number of positions then covers far
    less playing time and fewer network versions; rescale the buffer to keep its span.
  - **Playout caps** (stage 3b): only full-search positions are recorded, so the same
    buffer spans more games.
  - **A change of reuse, learning rate or batch size**: in OpenSpiel these are tied to the
    buffer (a learning step every `buffer / reuse` new positions).

  **Signal triggers** — measurements that also move in healthy training; each counts
  only if the effect is **pronounced and persistent**, measured against a fixed
  reference (the anchor, or a ladder of past checkpoints) with intervals, over several
  learning steps — never one match or one step:
  - **Learning stalls** (user): plateaus come and go in healthy training. Counts if
    several consecutive checkpoints show no gain head-to-head against earlier ones, and
    after ruling out other causes (learning rate, capacity, the search).
  - **A newer network loses to an older one** (user's caveat): happens in healthy
    training — noise, and cycling between strategies, as AlphaGo Zero's gating assumed.
    Counts if the drop is large (the interval well clear of 0) and lasts, several
    checkpoints below an earlier peak; run A's collapse (+26.1 at step 14 against the
    anchor, +3.9 at step 16) was large, though seen over only two steps.
  - **Swinging self-play results**: win shares swing naturally, as one side's
    improvement shifts them until the other adapts. Counts if large swings recur without
    net progress against the fixed reference.
  - **The value loss on fresh games pulling away from the training loss**: some gap is
    normal (the training loss is on seen positions). Counts if the gap grows steadily
    over several steps while the fresh-game loss rises. **Our trainer reports it since
    2026-10-02** (user asked): before each learning step, the losses on 2,048 of the
    positions new since the last step and on 2,048 it trained on, taken right after that
    step — the same network in the same mode as it plays (`log-learner.txt`, "Before
    learning"; `learner.jsonl`, `loss_before_learning`). Part of a gap is the newer
    network's play, not memorising. Control (2026-10-02): a 256-position buffer trained
    on 150 batches a step shows it plainly — policy loss 7.12 on new positions, 3.76 on
    trained ones — where an ordinary short run showed none (4.53 and 4.66).
  - **Game length changing a lot**: lengths fluctuate with style from step to step (run
    A: 143-310 moves). Counts if the change is large (say a third) and lasts, since the
    buffer then holds correspondingly more or fewer games.

- **Replay buffer size: to be increased** (user, 2026-09-27; first kept at the default
  65,536 positions, ~240 games). Run A's step 8 beat its final network, one of the
  triggers below — though regressions are a known part of self-play: AlphaGo Zero let a
  new network generate games only after it won "by a margin of 55%", while AlphaZero
  "simply maintains a single neural network that is updated continually", as OpenSpiel
  does (arXiv 1712.01815). Two jobs to keep apart: the **replay buffer** (what the
  running network learns from; run A2 tests 2x, 131,072 positions at reuse 3 — a learning
  step every ~43 minutes, the learner's CPU share unchanged) and a **data archive** for
  growing the network or training another head later, which must learn from far more
  than the last ~240 games: the trainer rewrites its buffer file each step and replaces
  the whole buffer every `reuse` steps, so copying the file every `reuse` steps keeps
  every position once (~10 KB each, ~15 GB a day at 64 x 4). **Run A2 (2x) result,
  2026-09-28**: it learned more slowly per position (half as many learning steps) and had
  not collapsed by 351,000 positions, where run A did — weak evidence, one run each; the
  untried-move rule changed far more (run C). The notes from when the default was kept:
  OpenSpiel learns once every `buffer / reuse` new positions (`alpha_zero.cc:324`) and
  rewrites the buffer file each time (`:403`, ~10.3 KB a position), so 3 GB (~290,000
  positions) would update the network only every ~70 minutes at 100 simulations, ~4.7
  hours at 400. Revisit it when: the value loss on new games, measured before they enter
  the buffer, pulls away from the training loss (memorising a few hundred games); or a
  newer network loses to an older checkpoint head-to-head (forgetting); or the evaluation
  oscillates. OpenSpiel reports neither of the first two; a program of ours can compute
  them from checkpoints and the saved buffer. Enlarging is a flag, but slows the updates
  unless reuse rises — and resuming with another size fails: `LoadBuffer` refuses a file
  saved with a different maximum size (`utils/serializable_circular_buffer.h`), so a
  program of ours must rewrite the file's recorded size first (easy on the
  shared-library route).

**Changes to the search and trainer** (found 2026-09-26; each needs changed code, so each
goes into our own copy, decided 2026-09-26 — stages 3 and 5 of the roadmap, one at a time):

- **Playout cap randomisation** (KataGo): on a random 25% of turns a full search (e.g.
  400-600), recorded for training; quick searches (e.g. 100) on the rest, not recorded.
  KataGo measured it as 1.37x training efficiency, better than every fixed cap from 100
  to 600 (arXiv 1902.10565, Table 2). Changes the trainer (`alpha_zero.cc`). With
  separate settings per side (user, 2026-09-26), the dwarfs, with 4-9x the trolls' legal
  moves in run C's self-play (medians 156-273 against 18-64), can get full searches more
  often, or larger ones; since only full searches become
  training targets, that also gives the dwarfs more targets. Caution: whatever changes
  the sides' playing strength in self-play tilts its results, and so the value targets.
  KataGo also turns root noise off in quick searches: "For fast searches, we also disable
  Dirichlet noise and other explorative settings, maximizing strength" (section 3.1;
  checked 2026-09-28; it says nothing on how moves are chosen after each kind, nor on its
  tree reuse in this context).
  **Proposal for stage 3b** (Claude, 2026-09-28, to decide with the user):
  1. Each move, with probability `p` for the side to move, a full search of `N`
     simulations, recorded for training (policy and value target, as now); otherwise a
     quick search of `n` simulations, not recorded, without root noise. Moves chosen as
     now after either (sampled from the visits for the first 10 moves, then the most
     visited), keeping the openings varied.
  2. Settings per side in the code (two values instead of one), but **equal to start**:
     `p` 0.25 for both, `N` 400 and `n` 100 — KataGo's `p` and `n`, `N` below its 600
     for this CPU. About 1.75x run C's simulations per move, so ~57% of its games an
     hour, and 25% of positions recorded. A cheaper variant: `N` 300, `n` 50 (~1.1x).
     First proposed with the dwarfs' `p` at 0.5 (~2.1x, ~38% recorded); changed
     2026-09-28, because the reason for it has gone. The dwarfs needed more simulations
     under upstream's rule, which spread their searches over every move; since 3a their
     searches are about as focused as the trolls' (run C after step 22: a median 17 moves
     visited, the most visited holding 0.18; the trolls 14 and 0.19). But focus is not
     search quality: the dwarfs' 17 are ~11% of their 156 legal moves, the trolls' 14 are
     ~64% of their 22. A good dwarf move the network overlooks is rarely found at 100
     simulations, so more simulations may still help the dwarfs more. **The uneven
     match** measures it (`~/thud-runs/night_2026-09-28.sh`; parked 2026-09-29 — per-side
     settings become a setting to tune later): C's final network at 400 simulations against
     itself at 100 (pairs with sides swapped; `az_match`'s `sims_a` and `sims_b`), then
     100 against 100 on the same 100 openings, both with the new rule.
     `thud/experiments/az_sims_gain.py` takes per opening the dwarfs' gain (their
     margin with 400 minus the baseline's) and the trolls', with 95% t intervals on
     each and on their difference; battles in C's new-rule match spread ~5 points, so
     that interval should be about ±2.5 points or narrower. The dwarfs get a larger `p`
     only if their gain is clearly larger.
  3. A switch, off by default (every search full and recorded: today's behaviour), like
     the roadmap's rule — unless the user prefers otherwise, as for 3a.
  4. Budget semantics: without tree reuse a search's budget is its new simulations; when
     3c comes, "top up to `N` visits" (KataGo stops "when the tree reaches a cap of N
     nodes") fits the caps and saves compute — decided then.
  5. Learning steps count recorded positions only, so they come less often per game.
  6. Judged against run C at equal machine time (C's first 6 hours: step 16),
     head-to-head in 100 pairs with the new rule for untried moves in both searches, plus
     the search statistics per side.
  7. Tests: the switch off reproduces today's trainer (the tic-tac-toe control, and the
     share of recorded positions = 1); on, the share of full searches per side ≈ `p`,
     only they are recorded, quick ones have no root noise.
  **The cost at our scale** (2026-10-01, the user asked why it is so large): two factors
  multiply — a move costs 0.25 × 400 + 0.75 × 100 = 175 simulations instead of 100
  (1.75x fewer moves an hour), and only the full-search quarter is recorded (4x fewer
  training positions per move): **7x fewer training positions an hour** than run E
  (1.4 instead of 10 per 1,000 simulations; the cheaper variant 300/50 4.5x fewer, 50%
  full searches of 200 with quick ones of 100 3x fewer). With a learning step every
  21,845 recorded positions, 6 hours give run F ~2 steps against E's ~14, and its buffer
  stays ~90% old positions — too little for a comparison. KataGo could afford it: its
  baseline was the expensive search, its runs days of GPU time; our stage 1 found 100
  simulations better than 400 at equal time early on, when data is scarce. **The cheap
  hint first** (the user chose it): `thud/experiments/az_target_quality.cc` measures how
  much better the targets of a deeper search are, without training — self-play positions
  of D29 as the trainer plays them (root noise, the first 10 moves sampled, every 7th
  position, both sides; the program refuses an even step), each searched with root noise
  at 100, 400 and 1,000 simulations and once without noise at 2,000 as the reference; per
  side, how often each search's most visited move is the reference's, the share of its
  visits on the reference's best move, and the total variation distance of its visit
  distribution from the reference's (½ Σ|p − q|, the share of visits that would have to
  move; 1 minus it is their overlap — bounded, unlike the cross-entropy, which is
  infinite wherever the reference visits a move the target never tried); 400 against 100
  paired per position; control: 1,000 should come closer still. Queued after run E
  (`~/thud-runs/target_quality.sh`, ~30 minutes). If 400's targets are far closer, a
  longer comparison or the GPU decides; if barely, playout caps are not worth 7x less data
  at our scale.
  **Result** (2026-10-01 22:00-22:22, 864 positions from 16 games, 427 dwarf and 437 troll
  positions, medians of 165 and 26 legal moves; `~/thud-runs/stage1_matches/
  target_quality_D29.jsonl`; 95% intervals):

  | | 100 | 400 | 1,000 (control) | 400 minus 100 |
  |---|---|---|---|---|
  | Dwarfs: top move = the reference's | 51.8% | 57.4% | 62.5% | +5.6 points (+1.8 to +9.4) |
  | Dwarfs: distance to the reference | 0.525 | 0.464 | 0.395 | −0.061 (−0.071 to −0.051) |
  | Trolls: top move = the reference's | 24.9% | 27.5% | 35.2% | +2.5 (−2.9 to +8.0) |
  | Trolls: distance to the reference | 0.280 | 0.226 | 0.199 | −0.053 (−0.059 to −0.048) |

  The control holds (1,000 closer than 400 on every measure, both sides); the share of
  visits on the reference's best move stays at 12-13% throughout and says little. So
  400-simulation targets are better, but moderately: the distance shrinks by ~12%
  (dwarfs) and ~19% (trolls), the dwarfs' top move agrees ~5 points more often — not
  worth 7x fewer training positions an hour at our scale, consistent with stage 1 (100
  simulations beat 400 at equal time). **Recommendation (for the user to decide): no run
  F on this CPU; playout caps on the GPU**, where data is not the bottleneck. Also: the
  dwarfs' 100-simulation targets agree with a deep search only about half the time — a
  noisy training signal, consistent with their move probabilities being the weak point.
  **Is 2,000 a stable reference?** (the user asked, 2026-10-02): every simulation starts
  at the root and adds one leaf, evaluated by the network — no random playouts, and the
  priors concentrate the search on a few moves, so 2,000 such simulations go much further
  than 2,000 classical MCTS playouts (AlphaZero trained with 800). But the reference's
  stability was never checked: if 2,000 is still unsettled, every distance has a floor and
  the gain from 100 to 400 is understated. So `target_quality2.sh` (2026-10-02 03:28-04:02,
  after run E's evaluation; the program now takes `refs=2000,4000` and compares each
  deeper reference with the first — control: two identical references agree fully at
  distance 0; `target_quality_D29_refs.jsonl`, 400 dwarf and 409 troll positions) measured
  it. **Result: 2,000 is stable enough, and the conclusion stands.** 2,000 and 4,000
  agree on the top move in 87.7% of dwarf positions (84.5-91.0) and 80.9% of troll ones,
  at a distance of 0.126 and 0.069 — a quarter of 100 simulations' distance to either
  (dwarfs 0.53 and 0.56, trolls 0.27 and 0.31). Against the deeper reference the gain from
  100 to 400 is the same: dwarfs' top move +6.2 points (+2.5 to +10.0; against 2,000 in
  this run +5.8), distance −13% (−12%); trolls' distance −16% (−17%). 1,000 stays closer
  than 400 against both (the control). The recommendation above is no longer
  provisional.
- <a id="plan-tree-reuse"></a>**Tree reuse** (the detailed plan): the played move's subtree, with its statistics, becomes the next root
  (AlphaGo Zero did this; OpenSpiel builds a fresh tree each move, `mcts.cc:356`, and
  `RestartAt` does nothing, `mcts.h:173`). The dwarfs would profit through the trolls'
  search (user): the trolls' few moves concentrate visits, and under the chosen one the
  trolls' search has already explored the dwarfs' replies — so one tree shared by both
  sides, not one per side as OpenSpiel's self-play has. The potential can be measured
  with unchanged code first: the share of root visits in the move played, per side.
  Root noise must be re-applied to the reused root. Changes the search and the trainer.
  Expected (user, 2026-09-28): the share grows as the policy sharpens (seen once: run A's
  trolls held 57-77% while winning easily; run C held 13-17% through step 16, then
  18-20% by step 23 in its continuation); with
  per-side budgets (3b) the dwarfs' extra simulations also serve the trolls' next search
  (their subtree holds the dwarfs' exploration of the trolls' replies: at 300 dwarf
  simulations and 14%, ~42 inherited); with equal budgets, the side whose search is more
  focused helps the other. A design choice decides what reuse buys: "N new simulations
  per search" adds visits, "top up to N visits" (AlphaGo Zero's style) saves compute.
  **Where it is likely useful** (the user asked, 2026-10-27): not in today's self-play (~7%
  more visits a search, its network calls mostly spared by the cache already — the speed
  levers), but in actual play — matches, gating, against people: the most visited move
  played, no root noise to weaken, longer searches, where KataGo reuses (below); with many
  more simulations a move or a sharper network, as the visits concentrate; and on a GPU,
  where a re-visit answered by the cache still costs the CPU its observation and its hash.
  A deeper teacher changes nothing here: it is a separate search, outside the tree. **So it
  is built, tested and tried in a real run here before renting a GPU** (the user,
  2026-10-27; the GPU checklist, item 8), where debugging it would cost money.
  **Measured 2026-09-26** (`thud/experiments/az_reuse.cc`, 64 x 4, fresh and slightly
  trained networks, 100 / 400 / 1,000 simulations): a side's own tree two plies later
  would inherit almost nothing (0.0-0.4% of its visits in every configuration), so only a
  tree shared by both sides is worth building. The program's absolute shares for the
  shared tree (dwarfs 5-29%, trolls 8-14%, falling with more simulations) come from
  positions after up to 200 random moves, and do not match self-play: there the dwarfs'
  searches spread their visits one per move. The trainer's own buffers are the right
  source — after the first 10 moves the played move is the most visited, so its share is
  what the next search, by the other side, would inherit: in the clean 64 x 4 run's buffer
  (100 simulations) the trolls' played move held a median 44% of the visits (what the
  dwarfs would inherit, as the user expected), the dwarfs' 1% (the trolls would inherit
  nothing). Stage 1's watcher records this after every learning step.
  **The sources re-read** (user asked, 2026-09-29) — AlphaGo Zero reused the tree, its
  successors do not in self-play, because of root noise:
  - *AlphaGo Zero* (Nature 2017, Methods, *Play*; UCL author manuscript): "The search
    tree is reused at subsequent time-steps: the child node corresponding to the played
    action becomes the new root node; the subtree below this child is retained along with
    all its statistics, while the remainder of the tree is discarded." Root noise: "adding
    Dirichlet noise to the prior probabilities in the root node s0 ... this noise ensures
    that all moves may be tried". It does not say how noise reaches a reused root, whether
    its 1,600 simulations per move are new or a total, nor whether the training target
    counts the inherited visits. (Its 40-block run also used a transposition table.)
  - *AlphaZero*: the official pseudocode builds a fresh root for every move
    (`run_mcts`: `root = Node(0)`, then `add_exploration_noise`, then the simulations) —
    no reuse.
  - *KataGo*: its self-play clears the tree before every search — `play.cpp`, when both
    sides are the same bot: "Also in self-play this makes sure root noise is effective on
    each new search"; the paper enables reuse only for gating matches, with noise off
    (arXiv 1902.10565, appendix on gating).
  - *Leela Zero* (issue #538, open since 2018): with reuse plus 1,600 new playouts, a
    forced sequence (a ladder) left 12,257 inherited visits at the root: "Only the
    additional 1600 playouts will have Dirichlet noise, making it impossible for the noise
    to change the move selected"; proposals: normalise the reused first-level visits
    (their PR 315), or count inherited visits as zero for choosing the move.
  - *Leela Chess Zero* (issue #775, closed 2020 as unfeasible): noise was not applied at
    a root made by reuse (the trap of re-applying it only when a node is expanded; ours
    is `mcts.cc:339`); their self-play trims the tree at the new root instead, and a
    maintainer: the network's evaluation cache can replace reuse in training. Also found:
    a reused terminal child made the new root terminal, so its children got no visits.
  **The evaluation cache** (`vpevaluator.cc:93-121`): the key is a hash of the legal
  moves and the observation — the position as the network sees it, including the side
  to move and both counters (Thud's planes 4 and 5: turns without capture, turns in
  all), so the same board at a later turn is a different entry; the entry is the
  network's whole output, the value and the move probabilities. 262,144 entries
  (`--inference_cache`, default `1 << 18`), least recently used out, shared by all actors,
  cleared after every learning step (`alpha_zero.cc:491`: the network changed). Run C's
  last steps hit it in 52-53% of the requests, but much of that is structural: the
  search asks for a position's value on its first visit (`mcts.cc:439`) and for its move
  probabilities when it expands it on a later visit (`mcts.cc:338`), and the network
  computes both at once, so the second request always hits. About 141 requests per move
  (3.09 million per learning step of 21,845 moves) suggest ~100 first requests (one per
  simulation) and ~41 expansions. **Measured** since 2026-09-29 (the evaluator's request
  counts, *First training runs*, the match program): in run D's self-play (steps 16-25)
  13-22% of the value requests hit — positions an earlier search of either side, or a
  transposition, had already evaluated — and all move-probability requests; in a
  noise-free match of C step 29 against itself with one shared evaluator 40-45%, since
  without root noise consecutive searches overlap more. The cache's 262,144 entries hold
  the positions of dozens of moves of every actor, so the repeats are not lost to
  eviction: the searches simply revisit that little. A larger cache adds nothing: 4x
  gave no gain (an apparent +42% came from replayed battles), and the turn counter in the
  key rules out exact repeats later in a game (it would cost ~0.5 GB per 262,144 entries
  at ~2 KB each, the move probabilities of ~100-150 legal moves).
  **The tree's memory limit**: the trainer caps each search at 10 MB
  (`alpha_zero.cc:182`, upstream's value; evaluation searches 1,000 MB), converted to a
  node count (`mcts.cc:266`: ~131,000 nodes of 80 bytes). When a search exceeds it, it
  prunes the children of rarely visited nodes and continues (`mcts.cc:501-520`) — no
  hard stop. Each expansion allocates all legal moves, so a 100-simulation search holds
  ~15,000 nodes (~1.2 MB), a 400-simulation one ~60,000 (~5 MB); pruning would start
  around 850 simulations. Irrelevant today; to raise (to 50-100 MB, a cap, not an
  allocation) together with bigger full searches (3b) or tree reuse.
  **Postponed** (user, 2026-09-29), because: (1) AlphaZero's pseudocode, KataGo and
  Leela Chess Zero do not reuse the tree in self-play, since reuse weakens root noise,
  and Leela Zero, which followed AlphaGo Zero, has an open issue about it; (2) what it
  would add is modest: the inherited visits — ~15-30% more visits a search at 100
  simulations (the buffer statistics; the dwarfs' most visited move reached 30% at C
  step 29), at almost no extra compute, less with the reset below. The cache spares the
  network calls when a search re-traverses positions the previous one evaluated, but not
  the simulations: in self-play 13-22% of the value requests are such repeats, about the
  inherited share, so each search spends roughly a fifth of its budget rebuilding
  statistics that reuse would keep. (Corrected 2026-09-30: this first said the cache
  makes re-searching free and that reuse adds mainly the visits' information, from a
  noise-free match with 40-45% repeats; the self-play counts show the cache saves the
  network calls only, so reuse's gain is the whole inherited share — still modest.) What
  ~20-30% more simulations a search are worth to learning is not measured yet: the
  parked uneven match (400 against 100 simulations, per side, *Changes to the search and
  trainer*, playout caps) would measure it. (3) The risk weighs most on the dwarfs:
  reuse weakens root noise, the exploration their move probabilities need — the
  forgetting measurement (2026-09-30) found exactly those narrowing onto a small repertoire —
  and weakening it now would also confound Step 2's test of the buffer. Revisit once the collapse is solved and playout caps are
  in, if the dwarfs' most visited move keeps more than ~30% of the visits (the watcher's
  statistics — the reusable share, which grows as the policy sharpens), or on the GPU if
  the search becomes the bottleneck.
  **Status (2026-11-16):** built — steps 1-4 and 6-9 (`--tree_reuse`, `tree_reuse_test`;
  step 8's limit is R8's 32 MB since step 526, the inherited share logged as
  `mean_reused_share`); **step 5, the reset, not built** (overlooked when building, found by
  the user the same day) — whether it is needed is for test 6 to show (`ResetRootVisits`, in
  `mcts.h` since the same evening, for the probe). Tests 1-3 done; 4 only
  with the reset; 5 once reuse is on (the trainer's `mean_reused_share` against `az_tree_reuse`,
  which measured one search at a time in games without reuse, so without compounding); **6 built the same evening** (`az_reuse_targets`,
  `reuse_targets.py`; below), **to run before reuse goes on** — **run 2026-11-20 on R8_905: full reuse** (its targets closer to the 4,000 reference than fresh's by 0.013 for the dwarfs and 0.033 for the trolls, as much as the control's; the noise's effect kept, 1.09 and 1.00 of fresh's; the reset a third of the gain; `thud/PROGRESS.md`, 2026-11-20) — on R8_905 before step 906, by `~/thud-runs/r8_run_2026-11-17.sh` (no trainer running then), its rule's verdict logged for the user; 7 the gated step — at 926 if the user approves the verdict by the 925 stop, else at the stop after the approval (`next_step` in that script; the approval `~/thud-runs/tree_reuse_approved_R8.txt`, its first line the settings, written only at the user's word), before the trolls' teacher (the decision log, 2026-11-17) and the dwarfs' teacher's step to 0 (2026-11-18). **The user's point on step 5** (2026-11-16): at
  the root PUCT keeps the visited moves' scores nearly equal, so noise that raises a move's prior
  still draws new simulations to it, to about its share in a fresh search, as long as the new
  budget can pay for it; full reuse loses only what the budget cannot pay — a lead larger than
  the budget (the move played) and the visits of moves the noise lowers. Leela Zero's case was
  compounding along a forced line: each search passed nearly all its visits on, until 12,257
  inherited stood against 1,600 new, and a raised move's share in a total that large needs far
  more than 1,600 visits. Measured on R8_825 one search at a time, the trolls inherit 0.6x their
  budget on average and more than the budget in 14% of their searches (at most 2x).
  **How to build it:**
  1. In our copy's search (`mcts.{h,cc}`): keep the tree between searches and continue
     from the played move's child (upstream's `RestartAt` does nothing, `mcts.h:173`);
     free the rest, and keep the node count used for the memory limit right.
  2. In the trainer's self-play (`alpha_zero.cc`, `PlayGame`): one tree for both sides —
     the next search starts from the child of the move just played, whoever played it.
  3. A switch, off by default, with which self-play is exactly today's.
  4. **Root noise:** at the start of every search on a reused root, mix fresh noise into
     the priors of every child, before the first new simulation. The new root was an
     ordinary node, so its children carry the network's plain priors (no double noise).
     A root never expanded gets its noise at expansion, as now. This is Leela Chess Zero's
     bug: noise only at expansion never reaches a reused root.
  5. **The reset** (Leela Zero's proposal, their PR 315, "normalizing the visits/evals of
     a reused subtree's first level children nodes to one"): when a child becomes the
     root, give each of its visited children one visit carrying its mean value, and keep
     everything below unchanged. The noise then steers the new simulations, the training
     target (the root's visit counts) is almost only new visits, and the subtrees keep
     their statistics: only the root-level counts are reset, so most of the inherited
     information stays (every visit below the root's children). How much of reuse's gain
     that keeps is for test 6 below to measure. A few lines on top of steps 1-2; the alternative, counting
     inherited visits as zero only for choosing the move, needs separate counters.
  6. Budget: N new simulations (with the reset, inherited visits at the root are at most
     one per child, so they cannot swamp the noise; without it, they can — Leela Zero's
     ladder, 12,257 against 1,600). Decide together with playout caps.
  7. No terminal or solved flag may pass into a new root (Leela Chess Zero's second bug;
     our self-play runs without the solver, `alpha_zero.cc:183`).
  8. Raise the memory limit (above); log per move the share of the root's visits that
     were inherited. **The limit: 64 MB from 926, with reuse** (the user, 2026-11-20: raise it if the trees come anywhere
     near it): test 6's reused searches reached 1,335 visits (dwarfs) and 1,432 (trolls) with no collection at
     32 MB, but at the fresh trees' ~20 KB a visit (7.9 MB at 400) that is ~26-28 MB, and the trolls' rarest
     inheritance, 7.75x their budget, would pass 32. **Watched by `~/thud-runs/tree_memory_watch.py`** (2026-11-20,
     the user: the pruning's logs checked routinely; detached, from step 906): per step from `learner.jsonl`, an
     ALERT on any pruning (`collected_share` > 0) or a tree at 75% of the limit or more — the limit then raised at
     the next stop; a REUSE line at the first step with reuse on; a SUMMARY at each segment's end. The run script
     after `r8_run_2026-11-17.sh` starts it if it is not running, as the collapse tripwire.
  9. Matches: no gain (a player's own tree two plies later holds almost nothing), leave
     it off.
  **How to test it** (no training run needed for the search itself):
  1. Switched off: identical searches and games to today's (as `identity_test.cc`).
  2. The handover: after a move, the new root's subtree equals the played child's
     subtree before (counts and values); the node count stays consistent.
  3. Noise: fresh noise on every child of a reused root, mixed into plain priors, before
     the first new simulation; control: without the explicit step the priors stay
     noise-free (catches Leela Chess Zero's bug).
  4. The reset: each visited child of the new root has one visit and its mean value;
     every node below is unchanged.
  5. Reuse logs from self-play games, per side: the inherited share should match the
     buffer statistics (dwarfs ~21-30%, trolls ~18-20% for C step 29).
  6. Search quality offline — **built 2026-11-16 as `thud/experiments/az_reuse_targets.cc`,
     read by `reuse_targets.py`** (the user: full reuse or the reset, measured first). Games of
     R8's newest network with reuse on (so that compounding shows: the inherited visits'
     distribution, its 99th percentile, the share above the budget and where the inherited
     lead exceeds the budget), 300 sampled positions a side, root noise ε 0.1 on both sides
     (as after 886). Each position searched eight ways with one seed: fresh (the budget),
     full reuse (the budget on top), the reset (`ResetRootVisits`, the budget on top), the
     control (fresh with the budget plus the inherited visits), each with and without the
     noise — the same draw by move in every noisy variant (`MCTSBot::SetRootNoise`: a fresh
     root's moves are shuffled after the draw, so a shared seed would not pair them);
     references at 4,000 and 8,000 simulations without noise. Logged per root move: the plain
     prior, the prior with noise, the visits held at the start and at the end, the mean
     value, the exploration term and the PUCT score (the user: enough to answer later
     questions), and per variant whether the noise changed the most visited move. Read per
     side: each target's total variation distance from both references (paired, minus
     fresh's), the noise's effect (how far it moves the target; its ratio to fresh's), the
     most visited move changed by the noise, the share it buys the move it favours most, the
     mass outside the prior's top three; the references' own stability, 4,000 against 8,000.
     **The rule, fixed beforehand** (the threshold ½ the user's, 2026-11-16: the noise's
     strength can be tuned later): full reuse if on both sides it is not farther from either
     reference and keeps at least ½ of the fresh search's noise effect (the ratio's interval
     at or above it), and is closer on one side under both; else the reset on the same terms;
     hold for the user when an unclear noise reading decides; else no reuse — and nothing
     decided unless the control comes out closer (the probe sees a gain of that size).
     Distance alone would favour full reuse unfairly: the references search without noise,
     as the inherited visits were made — hence the noise condition. ~1.5-3 hours (Claude's estimate,
     revised 2026-11-17: ~15 million simulations at the CPU's limit), run on R8_905 before step 906. The original wording: on
     self-play positions of a C network, with root noise,
     searches of 100 new simulations without reuse, with full reuse and with the reset,
     against a 2,000-simulation reference without noise: how often the chosen move
     agrees with the reference's, how close the visit distribution is to the reference's
     (a better training target), and how much exploration is left (visits outside the
     network's top moves). Paired on the same positions, several hundred to a thousand;
     controls: a fresh 130-simulation search must beat a fresh 100 (the test can see a
     gain this size), and reuse should match a fresh search with the same total visits.
  7. Then no worse in the next training run (the per-side health measurement against the
     anchor), or on the GPU.
- <a id="plan-surprise-search"></a>**The surprise search** (the detailed plan, 2026-11-21; the user: plan and
  build it, tests first; measure again what it and 800/400 gain under today's recipe, once every planned step
  has landed and run 20 steps; the kinds of selective deeper search against each other, e.g. random against
  surprise; the surprise search first, 800/400 on top of it later). After self-play's ordinary search, a
  share of the network's searches is continued to a deeper budget; the move, the recorded target and the
  root's value then come from the deeper tree. **The evidence:** test A (2026-10-31, the playout cap row; at
  200/100 and `uct_c` 2, 40 pairs: every target deep +2.80, the most surprised quarter deep +1.43, a random
  quarter +0.97) and its redo (2026-11-17, at 400/200 and 0.75, 160 pairs: all deep +1.45, +0.55 to +2.35;
  the surprised quarter +0.96, +0.14 to +1.77; a random quarter +0.39, −0.50 to +1.28; the surprise
  search shown by its rule) — both on targets alone, the games unchanged, without tree reuse; and the
  offline measurement of 2026-10-30: of the normal search's cheap signals only the surprise, KL(visits ‖
  prior), predicts where 800 simulations improve the target (rank correlation +0.41 dwarfs, +0.36 trolls;
  its top quarter 49% and 40% of the gain). **Why measure again:** since 926 tree reuse gives the trolls'
  searches about as many inherited visits as they run (95-102% at 926-930) and the dwarfs' 26-28%; it
  moved their targets toward the long search by about half (trolls, −0.033) and a third (dwarfs, −0.013) of
  what a fresh 800-simulation search does (−0.060, −0.036 at the 925 stop; different networks and
  positions, so rough), so part of deepening's gain is had already.
  **Status (2026-11-21):** built — steps 1-5 (`MCTSBot::ContinueSearch`; `--deep_search`,
  `--deep_search_share`, `--deep_search_simulations`, `--deep_search_window`; `SurpriseWindows`, `SelectDeep`,
  `RootSurprise`, `MaybeDeepen`, `DeepSearchSettings` in `alpha_zero.{h,cc}`; the logs), tests 1-5
  (`search_continuation_test`, also sanitized; `deep_search_test`; `trainer_test.sh` part 22), and the
  experiments' tool (`az_relabel`'s chains, `armN=`; `trainer_test.sh` part 23). Changed from the plan: a
  continuation stops where the search would have (a solved root, a single move), so that it equals the longer
  search exactly; E1 runs once — a selection step not set (a loss, a failed gate) comes up again at later stops
  from E1's saved decision; the chains also set the run's inference layout (test A's relabelling did not). Step
  6 (the memory limit) goes with the step itself. The run script after `r8_run_2026-11-17.sh` is
  `~/thud-runs/r8_run_2026-11-21.sh` (planned to start after the 985 stop; **since 2026-11-22 from the 965 stop**,
  started by hand while `r8_run_2026-11-17.sh`'s trainer ran steps 946-965 — the user: the deepening before the trolls'
  teacher at depth 5): the queue's taper steps as before, then, with deep search off, E1 when due and its selection's
  step — the trolls' teacher at depth 5 instead if E1 shows neither — and with deep search trained, E2 when due, then
  the trolls' teacher at depth 5; E2 runs once (2026-11-22: the first version would have rerun E2, hours with R8
  held, at every stop after its report; found while reordering, the stand-in test showing it on the old copy); the rebuilt trainer's new keys added to
  config.json at their defaults first, as `recipe_step_2026-11-16.py` sets only keys config.json holds; its
  decisions tested on stand-in readings (each branch of the rule, waiting, the step again at a later stop
  without E1 again — a check that failed on the first version, which would have rerun E1, ~8 hours, at every
  stop the step was not set).
  **How to build it:**
  1. The search (`mcts.{h,cc}`): `MCTSBot::ContinueSearch(state, root, simulations)` — more simulations
     on the root the bot's last search returned, exactly as if that search had run them all: no root noise
     mixed in again (the root's priors keep theirs), the garbage collection's limit and the node count
     carried on, the tree's peak and collections added to the search's; fatal with the Gumbel search (its
     schedule fixes the budget at the start) and with a wall-clock limit. A continued search costs the
     deep budget, not low plus deep (test A's relabelling searched the deep one separately).
  2. The trainer (`alpha_zero.{h,cc}`, `PlayGame`): `--deep_search=off|surprise|random` (off by
     default: self-play exactly as before, no random number drawn), `--deep_search_share` (the share of
     the network's searches deepened, one value or one a side, "0.25"), `--deep_search_simulations` (the
     deepened search's whole budget a side, "800,400": it continues by the difference to the side's own),
     `--deep_search_window` (4,000). After the ordinary search (from the reused tree, if on) the
     selection decides; a deepened search continues; then the move, the recorded target (the teacher
     mixed in as before), the root's value and the instrumentation come from the deepened tree, and the
     next search reuses the deepened tree.
  3. **Surprise:** KL(visits ‖ prior) at the ordinary search's root — its visits, inherited ones included;
     the network's prior before root noise, the evaluator's cached one (the trainer's
     `mean_kl_visits_prior`, test A's signal); deepened if it reaches the (1 − share) quantile of the side's
     latest `deep_search_window` surprises, every actor's (one window a side, under a lock: ~a third of a
     step's searches); while a window holds less than a tenth of its size (at each trainer start), random
     at the share. **Random:** a draw from the game's generator below the share. Every position is
     recorded whatever the selection (unlike playout caps), so no importance weights are needed.
  4. Not with playout caps or the Gumbel search (fatal at the start). In games against the training
     opponent the network's searches are deepened alike.
  5. Logged: per recorded position whether its search was deepened, its surprise at the selection and the
     threshold; per step and side in `learner.jsonl`'s `by_side`: `deep_share`, `mean_deep_threshold`,
     `mean_surprise_deepened`, `mean_surprise_other`; each step's `config` the settings. Added 2026-11-21 (the
     user, from the probes' review): the deepening's movement — how far the continuation moved the root's visit
     distribution (total variation) and whether its most visited move changed, `mean_deep_change` and
     `deep_top_changed_share` over the deepened searches, in `tree_memory_watch.py`'s summary at each stop: whether
     deepening still changes the targets as the network improves (a cue to measure it again); not whether surprise
     picks better than random would (the searches not deepened are never seen deepened: E1's question). For tree reuse
     (the user, 2026-11-21: its share in the routine probes) also `p90_reused_share` and
     `over_budget_share` (given more visits than it ran) beside the mean and median. Added 2026-11-22 (the user:
     the extra simulations should benefit more than the current move): how far the deepening's extra visits carry
     with tree reuse — per deepened search the visits the continuation added at the root (`mean_deep_extra`), the
     share of them lying under the move played when the next search, the opponent's, is given that subtree
     (`deep_reused_next_share`; not where alpha-beta moves next) and the share under the reply after it, passed on
     toward the side's own next search (`deep_reused_own_share`), both ratios of sums over the step's deepened
     searches (`DeepCarried`: `MaybeDeepen` keeps each child's and grandchild's visits before the continuation, by
     action); in `tree_memory_watch.py`'s summary at each stop. Built and tested in a worktree, merged at 17:10 on
     11-22, so on from step 966; `az_relabel`'s chains (E1) do not log it (the snapshot leaves every search as it was).
  6. The memory limit raised to 128 MB with the step: deepened trees are larger and reuse carries them
     on (the largest 19-26 MB at 400/200 with reuse, steps 926-930); `tree_memory_watch.py` watches.
  **How to test it** (tests first; `deep_search_test`):
  1. The continuation: a search of N₁ + N₂ simulations and one of N₁ continued by N₂, the same seed —
     identical trees (every node's visits, value and prior), on a fresh root, on a reused root and with
     garbage collection at a small memory limit; the root's priors unchanged by the continuation; control:
     another seed gives a different tree.
  2. The selection: share 0 deepens nothing and draws no number, share 1 everything; random at 0.25 deepens
     25% ± 1 point of 20,000; surprise with a full window deepens exactly the values at or above its
     quantile (a hand-made window), 25% ± 1 point of an independent stream, and the sides apart; during the
     warm-up random at the share.
  3. Self-play (`PlayGame`): off and on at share 0 play the same game bit for bit (the control); at random
     share 1 every recorded root holds its side's deep budget plus what it inherited; with surprise each
     recorded position deepened exactly when its surprise reached its threshold; with reuse the next search
     inherits the deepened tree.
  4. The trainer end to end (`trainer_test.sh`): a one-step run with `--deep_search=surprise` exits 0,
     config.json and every step's config record it, `deep_share` logged per side; with playout caps or the
     Gumbel search it stops at its start (the control).
  5. The continuation under the sanitizers (it touches the tree's memory).
  **How much it gains** (the experiments):
  - **E1, the kinds of selection:** `az_relabel` with `armN=` — each held-in game replayed as the trainer
    plays it, its logged moves, the tree reused as the run's config says, one chain of searches an arm, so
    that a deepened search's tree reaches the next search as in the trainer (test A searched each position
    alone); arms `low` (the trainer's recipe) and `surp` (the surprise quarter to 800/400), each game's
    searches seeded alike in both. The network trained 128 batches on each buffer as in test A; **surp
    against low at 400/200 and `uct_c` 0.75 in three matches of 160 pairs at once, seeds 3-5, pooled: 480
    pairs** (~6.3 hours, R8 held). Still targets alone: the moves are the logged ones. **The rule, fixed
    beforehand:** the surprise search is shown if the pooled 480 pairs' 95% interval lies above 0 — then
    switched on at the next step (share 0.25, 800/400, the memory limit 128 MB), gated as every step; not
    shown: nothing switched on, the trolls' teacher at depth 5 at that step instead. **Design (b), the
    user, 2026-11-22**, replacing the first design (arms `low`, `rand` and `surp`, 160 pairs each, three
    matches — surp and rand each against low, surp against rand — a selection shown if its interval against
    low lay above 0): at test A's intervals (±0.82 for 160 pairs) that design showed a gain of test A's
    size (+0.96) only ~64% of the time and half of it ~21%, and the random arm's difference from surp
    (+0.39 against +0.96) would need ~2,600 pairs; 480 pairs on the one comparison give ±0.47 — ~98% and
    ~52% — for about the same time (~6.3 against ~7 hours; the matches most of it). Weighed against it
    (Claude's design (c), not taken): 240 pairs pooled with test A's 160, ~3.7 hours, but ~20% false
    positives if tree reuse had taken the whole gain. The trained networks' priors are no faster
    criterion: in test A they came within ±0.003 of each other while the matches separated them.
  - **When:** at the 965 stop (the user, 2026-11-22; until then planned for the 985 stop, after the trolls'
    teacher at depth 5): the first stop after the dwarfs' teacher went to 0 at 946 and ran 20 steps; its
    selection on at 966; **skipped there by a bug in the run script** (`r8_run_2026-11-21.sh`: with
    `nullglob`, `ls GLOB` without a match lists the current folder and succeeds, so E1 counted as done and
    nothing was set at 966), so at the 985 stop (`r8_run_2026-11-23.sh`, fixed; steps 966-985 on the 946
    recipe); **since 2026-11-23 17:28 at the 1005 stop** (the user: [the headroom test](#plan-headroom) at
    the 985 stop in its place, E1's form — both sides or the dwarfs alone — decided on it;
    `r8_run_2026-11-23b.sh`, nothing set at 986); **since 2026-11-24 at the 1025 stop** (the user: recipe
    changes 40 steps apart — late sampling from 986 trains to 1025 — so E1 runs right before the slot it
    decides; its form as designed, both sides: the headroom test's reading, the dwarfs gaining least from
    search; `r8_run_2026-11-24.sh`, `SPACING`), its selection on at 1026, everything after it 40 steps later (since 2026-11-25 the queue after E1 — the dwarfs'
    root noise, the taper, the trolls' teacher at depth 5 — from 1066, or from 1026 if E1 shows neither; the trolls' teacher at depth 5
    is no longer next after the selection), E2 at the stop 20 steps after the selection's step (1045), which the spacing leaves without a change.
    **Read 2026-11-26** (the 1025 stop, R8_1025): surp against low +2.26, +2.17, +2.75 at seeds 3-5, pooled
    **+2.39 (+1.54 to +3.24)** over 480 pairs — shown by the rule; the trained networks' priors against the
    long search alike (the probe, context only: the dwarfs' distance surp − low +0.002, −0.003 to +0.006);
    **the surprise search on in R8 from step 1026** (`deep_search=surprise`, share 0.25, 800/400,
    `max_memory_mb` 128; step 1026 deepened 17.5% and 16.6% of the dwarfs' and the trolls' searches). Asked
    by the user (2026-11-26) whether the same ~25% spread evenly (500/250 on every move) would gain more:
    not measured; Claude's estimate from test A's redo — ~+0.5-0.6, between the random quarter's +0.39 and
    the surprised quarter's +0.96 (every position gets a third to two-fifths of doubling's gain from 25%
    more) — a direct probe offered (500/250 in the stop's teacher-against-search pass). E1 so measures the deepening with the trolls' teacher at
    depth 4: its three arms share the teacher and differ only in the search, so the interaction is
    expected small; the depth-5 step is then gated on top of the deepening.
  - **E2, 800/400 on top:** once, 20 steps after E1's step (the 1045 stop since E1 moved to 1025; until 2026-11-25 the run script would have skipped it there, the spacing returning before it), `az_relabel` arms `now` (400/200, the selection to
    800/400) and `double` (800/400, the selection to 1600/800), the network trained on each, 162 pairs
    (three matches of 54 at once); reported to the user, who decides (it doubles a step's time: ~27 hours
    a segment here). **Read at the 1045 stop:** double against now, 162 pairs, **+2.77 (+1.22 to
    +4.32)**, each seed above 0 (+2.46, +2.50, +3.35) — deeper targets pay at equal steps; the chains
    12,207 s, the stop ~6 hours for E2. **800/400 waits** (the user, 2026-11-27): E2 is a controlled
    comparison (both arms from R8_1045, the same games, the same training), so the run's climb does not
    confound it; but it compares at equal steps, not equal compute — 800/400 doubles a step while
    400/200 still gains ~+5 a segment against the previous network, so it pays only if it more than
    doubles the gain a step; per compute the surprise search's quarter (E1: +2.39 for ~25% more search)
    is far ahead of doubling everything (+2.77 for 100%). **E2 again at the plateau** (Claude's rule,
    the user agreed): once R8_END against R8_(END − 20) shows no clear gain (its interval's low end at or
    below 0) at two stops in a row, E2 runs again at the stop that completes it, once
    (`~/thud-runs/r8_run_2026-11-27.sh`, `e2_again`), and the user decides on 800/400 then. **Read at the 1105 stop** (the plateau: no clear
    gain at 1085 and 1105; the matches 05:04 on 11-30, after the night's pause): double against now, 162
    pairs, **+0.65 (−0.77 to +2.06)**, the seeds −0.13, +0.94, +1.13 — no clear gain even at equal steps
    (+2.77 at 1045). **800/400 not adopted** (the user, 2026-11-30, leaning no, as Claude: it doubles a step's
    time and gains nothing clear even at equal steps at the plateau; open to be raised again). **E2 on the
    Elo chart** (the user, 2026-11-27: a dot of its own, ~15-20 minutes judged fine): E2's matches were
    double against now at 400/200, which the fit (100 simulations a side, rated networks) cannot place,
    so at the 1065 stop E2's 800/400 network plays R8_1045 at the stops' protocol, 40 pairs
    (`~/thud-runs/r8_run_2026-11-27b.sh`, `e2_elo`); `elo_ratings.py` names it `E2_double_1045`, a side
    network at step 1046, and the chart draws it as a square of its own, joined to nothing. **Read at
    the 1065 stop:** E2's network against R8_1045 −0.33 (−3.56 to +2.91), 19-2-19 — level with the
    network both arms were trained from; Elo 1107 (±222; R8_1045@0.75 1113). **At the 1085 stop**
    R8_1085 against R8_1065 +2.20 (−1.34 to +5.74, 23-5-12): the first stop since 1005 without a clear
    gain, so a second at 1105 (the plateau rule) runs E2 again at the 1105 stop.
- <a id="plan-alphabeta-speed"></a>**The alpha-beta search, faster and exact** (the detailed plan, 2026-11-27; the user:
  go ahead — if the gain is large, a deeper training opponent or a deeper fixed reference may become
  affordable). **Where it costs** (estimates): the training opponent ~9% of a step (~2,900 of its moves a
  step at ~0.46 s as the dwarfs at depth 5, ~1.1 s as the trolls at 6; falling with the taper from
  1106); the trolls' teacher at depth 5 (the queue, 1146) ~15-20% of a step; at the stops the finer
  teacher at 6,6 ~110 minutes, over the 60-minute limit (5,6 ~30). **Kept exact**: the teacher's
  target is a softmax over every root move's score and the stops' gates compare with old readings, so
  every step must return the same scores, bit for bit (`teacher_identity_test`), and is judged by node
  counts (the same on any machine) before its time is measured at a stop. **Steps**, each tried on
  its own, in a worktree (`~/thud-dev`, branch `speed-planes`; merged only tested; **merged into
  `thud` on 2026-11-28**, every step built so far, the lazy frontier included, while R8 trained step 1069, so that the run
  takes them at the 1085 stop's build; there, once each, the match against the finer teacher at depth 6 for both
  sides — its time logged, for the user's decision whether it runs at every stop — and the trolls' capture probe at
  depth 7, at most 2 hours: `~/thud-runs/r8_run_2026-11-28.sh`, `TEACHER6_ONCE_ENDS`, `CAPTURE7_ENDS`; **read at
  the 1085 stop**: the 6,6 match took 24 minutes beside the judge, against the 110 estimated on 11-13 — affordable;
  R8_1085 +19.85, its dwarfs −8.25, its trolls +28.10, swept 40-0, so nothing to the Elo fit; the 5,6 match
  repeats the others game for game — its 40 games with R8 as the dwarfs (against the teacher's trolls at 6) the
  6,6 match's, its 40 with R8 as the trolls (against the dwarfs at 5) teacher:5's, so 6,6 in place of 5,6 at
  every stop adds only the deeper dwarfs' half, ~5 minutes — **6,6 in place of 5,6 from the 1105 stop** (the user,
  2026-11-29; `~/thud-runs/r8_run_2026-11-29.sh`); the trolls' probe at
  depth 7 in 102 s, its verdict a ply on as at 6: 101 positions need the capture, the prior 91.1%, the search
  84.2%; **the teacher's trolls at depth 7 once at the 1105 stop** (Claude, 2026-11-29, flagged; the user
  asked whether depth 7 is feasible as a fixed reference, R8 being far above teacher:5): the trolls at 7
  cost 2.2x depth 6 (1.53 s a move against 0.70, 3.6 M nodes against 1.7 M, on the same 16 of R8's
  self-play positions, in the idle class beside the trainer), so a 6,7 match fits (~35-50 minutes,
  from 6,6's 24); the teacher's dwarfs at 7 (~12.7 s a move, 60x depth 6) do not, and would add little —
  the teacher's dwarfs from 5 to 6 moved R8's trolls by −0.52 (+28.62 → +28.10), its trolls from 5 to 6
  moved R8's dwarfs by −5.00 (−3.25 → −8.25); `~/thud-runs/r8_run_2026-11-29c.sh`,
  `TEACHER67_ONCE_ENDS`, its time logged for the user's decision whether it runs at every stop. Against
  any affordable teacher the pair margin stays a sweep (R8's trolls' half ~+28 of at most 32), so
  nothing to the Elo fit: its reading is the dwarfs' half): (1) a profile
  (`perf`) and a node-count baseline on R8's positions, both sides at the depths in use, with a counter
  of the cut-offs made by the first move tried (the ordering's headroom; strong chess programs ~90%) —
  minutes of one core in the idle class beside the trainer, a flagged exception; (2a) a move buffer a
  depth (the move list today a fresh vector a node, ~1.4 KB for the dwarfs' ~180 moves, above glibc's
  per-thread cache of 1,032 bytes) — if the profile shows the allocation; (2b) **the bound one ply
  above the frontier**: with the material evaluation a node two plies from the leaves is worth at most
  its material plus its own best capture (the opponent's reply at the frontier only takes material),
  with the threat term's most w x T added, so a node whose bound is at or below alpha fails low
  without generating its moves (as futility pruning, Heinz 1998, but exact here); (2c) the move order:
  the history heuristic for quiet moves (Schaeffer 1989; shelved 2026-10-27, "not tried"), iterative
  deepening (the table filled with good moves first), exchange-aware troll captures (a capture landing
  where the troll is hurled at once after the safe ones: the exchange fact, Thud's static exchange
  evaluation), the countermove heuristic; (2d) enhanced transposition cutoffs (Plaat et al., 1996: the
  children looked up in the table for a cut-off before any is searched); (3) principal-variation
  search again, after the ordering (dropped 2026-10-27 when it searched more nodes, +14% for the
  dwarfs at depth 4 — the sign of an order whose first move is often not the best; inside the subtrees
  only, every root move needing its exact score). Then the build-level levers only if the profile
  points there (an allocator by `LD_PRELOAD`, profile-guided optimisation). **Not in this plan**:
  inexact pruning (null-move, late-move reductions, ProbCut) — it changes the scores: never for the
  stops' existing references (their readings are compared from stop to stop); for training a recipe
  change of its own, a pruned deeper trolls' teacher against the exact one judged by a deeper exact
  search, after these steps. **Shelved** (the user, 2026-11-27): a new reference need only be frozen
  and reproducible, not exact, so an inexact alpha-beta (late-move reductions, null-move pruning — with
  care: Thud has no pass, and positions where every move hurts may occur — and a quiescence search, the
  captures followed past the frontier) could be a stronger teacher or reference, and the only way to the
  dwarfs at depth 7 or beyond (exactly ~20 s a move, the re-profile below); not built now; worth taking
  up only if shown significantly stronger — a match against the exact teacher at equal time a move. **What it buys**, decided when
  measured: the opponent and the trolls' teacher cheaper; the finer teacher at 6,6 at the stops if a
  40-pair match fits the 60 minutes; a deeper training opponent.
  - **Step 1 read** (2026-11-27; `az_teacher_stats` with `measure=1`, `threat=`, `side=`, the search's
    `Measures` — counted only, the nodes the same with and without, checked; 16 of R8's self-play
    positions a side, the threat term `captures` 0.25,0 as the run's): the trolls' teacher at depth 4
    19 ms a position, its first move cutting off 88%, nothing failing low two plies up (every root
    move gets a full window, so alpha is −∞ there); the trolls at depth 5 (the 1146 step) 604 ms, 91%,
    **the bound firing at 56% of the nodes two plies up** (61% fail low; 292 moves each: the dwarfs to
    move there, the trolls at the frontier); the opponent's dwarfs at depth 5 (margin 1) 155 ms, 86%,
    the bound 1.4%; the opponent's trolls at depth 6 (margin 1) 1,647 ms, 88%, the bound 0.1%; the
    bound never broken. **The profile** (`perf`, the dwarfs and trolls at depth 5): `BestCaptureFor`
    50% (the threat term's scan at every frontier node), `CaptureActions` 6.5%, `llround` 4.6% (the
    penalty), move generation and ordering ~10%, `free` ~1%. **So, changed:** the move order is
    already good (86-91% of cut-offs by the first move; Claude had read PVS's 10-27 result as weak
    ordering — wrong), so the history heuristic, iterative deepening and PVS go last; the move buffer
    dropped (allocation ~1%). **The new order:** (i) `BestCaptureFor` faster (the dwarfs next to each
    landing counted by bit masks); (ii) the scan skipped where the frontier side's weight is 0 (the
    trolls', so at the trolls' teacher at depth 5); (iii) the bound one ply above the frontier, with a
    guard for the one case where it could break (the frontier side without a quiet move); (iv) the
    penalty from a table (no `llround`), staged move generation (the table's move, captures, killers
    before the quiet moves); then the order's items. **Per setting** (profiles of each alone): the
    trolls at depth 5 `BestCaptureFor` 55% (the frontier side the trolls, the cheap hurl scan, but at
    every frontier node, and its weight 0); the opponent's trolls at depth 6 `CaptureActions` 32%,
    `AddTrollMoves` 16%, `BestCaptureFor` 13%; the opponent's dwarfs at depth 5 `CaptureActions` 31%,
    `BestCaptureFor` 21% — the dwarfs' captures listed at every frontier node by a walk from each of
    ~30 dwarfs. **Built (i'), (ii) and the table** (2026-11-27, `~/thud-dev`): the dwarfs' captures
    found from the trolls' side (at most 8 trolls, as `BestCaptureFor` does) and sorted into
    `LegalActions`' order; the penalty's scan skipped at weight 0; the penalty from a table built by the
    same expression. On 16 frozen positions a setting (R8's logs copied at 15:55, since the logs grow
    as the run plays — a first comparison on live logs differed for that reason): **the nodes the same
    at every setting** (exact, the order kept), the time — beside the trainer, rough — 2.8x for the
    trolls at depth 5 (1,172 → 413 ms), 2.3x for the opponent's dwarfs (563 → 249), 1.3x for the
    opponent's trolls at depth 6 (3,134 → 2,489), the trolls at depth 4 within the noise (12-16 ms
    in three reruns of 64 positions); `thud_test` passes (its check of `CaptureActions` against
    `LegalActions` filtered, in order, on its diagrams and 16 random games). Merged after the 1065
    stop's build, so that the run takes it at the 1085 stop's (not at 1066, the dwarfs' noise).
    **Built (iii), the bound** (2026-11-27): at a node two plies above the leaves, its material plus
    its best capture plus the threat term's slack (the frontier side's largest penalty: its weight
    times 7 dwarfs or 1 troll) at or below alpha ends the node, fail-soft with that bound — first
    without the capture scan where even the largest capture cannot lift it above alpha; the guard
    (only with a threat term, where the frontier side's captures can leave it below its material
    less its penalty when it has no quiet move): two trolls, or eight dwarfs, with two empty squares
    next to each (`ThudState::PiecesWithEmptyNeighbors`, new, tested in `thud_test` against a count
    from the board's text) — after any one move the frontier side keeps a quiet move.
    `SetFrontierBound`, on by default; off the search as before. Where it acts: at margin 0 every
    root move gets a full window, so alpha is −∞ two plies up below depth 5; at margin 1 from depth
    4. `frontier_bound_test` (above, *Tests*); `threat_search_test` and `teacher_identity_test` pass
    with it on. **Measured** on the frozen positions (the nodes firm; the times rough, the CPU's
    limit 69-71%): the trolls at depth 5 0.31 of the nodes, 1,172 → 129 ms with (i') and (ii) (~9x);
    the opponent's dwarfs at depth 5 0.92, 563 → 192 ms (~2.9x); the opponent's trolls at depth 6
    0.98, 3,134 → 1,472 ms (~2x); the trolls at depth 4 the same nodes, within the noise; the dwarfs
    at depth 6 (margin 1, the teacher's 6,6) 204 ms a move on 8 positions — against 7,216 ms timed on
    other positions on 11-13 — so **the finer teacher at 6,6 likely fits the stops' 60 minutes**
    (estimated 110 then): to time again at a stop after the merge, and a match against it for the user
    to decide. The trolls' teacher at depth 5 (1146) then costs a few percent of a step, not 15-20%.
  - **Every other exact idea tried** (2026-11-27; the user: try all of them), each behind a switch of
    `MaterialSearch::Features`, measured on the frozen positions by `ab.sh` in the scratchpad (A and
    B alternated three times a setting, the medians: the machine's drift on both; the CPU's limit
    69-77%) and checked by `search_features_test` (new: every switch alone, all together and the
    automatic rules, against the search with none, the scores equal at margin 0 and the root window's
    promise at margin 1; `staged` the same nodes; every other switch changing the nodes somewhere;
    enhanced transposition cutoffs ending nodes). The game's helpers: `LegalActionsInto`,
    `CaptureActionsInto` (a buffer a depth, no vector a node), `IsLegalAction` (a table move or
    killer checked by its piece's own moves), `DwarfsCanHurlOnto`, each tested in `thud_test`.
    Against `staged` (trolls at depth 4 / trolls at depth 5, margin 0 / dwarfs at depth 5, margin 1 /
    trolls at depth 6, margin 1): **staged** generation (Order's order, each stage listed only when
    needed) against today's 1.53x / 1.02x / 1.38x / 1.18x, the same nodes; **PVS** 0.92x / **1.84x**
    (0.13 of the nodes: its null windows give the bound a finite alpha at margin 0) / 1.01x / 1.24x;
    the **history heuristic** 1.34x / 0.93x / 0.96x / 1.06x (2-7% fewer nodes, its sort eating them);
    **countermoves** 1.05x / 0.94x / 1.16x / 1.04x; the **exchange order** 0.73x / 0.91x / 0.90x /
    0.78x (3-16% fewer nodes, its check dearer); **iterative deepening** 0.90x / **1.82x** (0.23) /
    0.84x / 0.97x; **enhanced transposition cutoffs** from depth 4 ~1.0x everywhere (0-7% fewer
    nodes); combined, PVS + iterative + countermoves 0.66x / **1.97x** (0.12) / 0.79x / 1.12x, PVS +
    countermoves 1.15x / 1.63x / 1.10x / 0.98x. The trolls at depth 7, margin 1 (a 2^22 table, 4
    positions): today 7.5 s a move, staged 4.9, staged + PVS + countermoves **4.4 s (1.69x)**, with
    iterative deepening 7.4. **The neighbouring dwarfs by bit masks** (`DwarfsNextTo` by three masks
    instead of eight cells; exact): ~12% slower at depth 6 (five paired rounds, the same binary
    against the library before) — reverted. **The rules, the default** (`Features::automatic`,
    `MaterialSearch::Automatic`): staged and countermoves always; PVS for exact scores from depth 5
    and with a margin from depth 6; iterative deepening for exact scores from depth 5; the history
    heuristic, the exchange order and enhanced transposition cutoffs off (kept as switches).
    `AlphaBetaPlayer::SetTableBits` and `az_match teacher_table_bits=`: the stops' deep teachers'
    tables larger (the scores the same). With these, a 40-pair match against the finer teacher at
    5,7 is estimated at ~40 minutes (65 at the bound's step, /1.69) — within the stops' 60.
  - **The re-profile** (2026-11-27, the user: the aim a deeper fixed reference, not training's
    speed; the merged search, `perf` on the frozen positions, margin 1 as the teacher plays, a 2^22
    table, one core in the idle class beside the trainer, the CPU's limit 70-73%): **the capture
    scans are most of the time** — `BestCaptureFor` + `CaptureActionsInto` 54% for the dwarfs at depth
    7, 42% for the trolls at 7, 45% for the dwarfs at 6, 68% for the trolls at 6; `BestCaptureFor`
    almost all from `ThreatFrontier` (the threat term's scan, one a frontier node: 46% of the dwarfs
    at 7, whose frontier side is their own), `CaptureActionsInto` from the staged captures and from
    `ThreatFrontier`'s `CaptureActions()` (a vector a call: `new` and `free` ~2-2.5%); making and
    unmaking moves (`State::ApplyAction`, `DoApplyAction`, `UndoAction`, all calls into
    `libopen_spiel.so`) 7-8% for the dwarfs, 7% for the trolls at 6, 20% for the trolls at 7; move
    generation 3-7%. **Times** (without `perf`, 8 positions): the dwarfs at depth 7 19.9 s a move
    (20 M nodes; the first 2 positions alone 1.3 s — the positions vary by 15x), the trolls at 7
    1.2 s (8.1 M nodes; 4.4-4.9 s on the first 4), the dwarfs at 6 0.2 s. So a reference with the
    dwarfs at depth 7 is out of reach exactly (a 40-pair match some hours); 6,6 and 6,7 fit. **The
    exact levers left, by the profile:** the threat scan skipped where the window decides (alpha
    passed to `ThreatFrontier`: captures first, a quiet value at most the material, so no scan when
    the material is at or below alpha; to count first); the capture scans faster in the game (a
    count of the dwarfs next to each square kept by making and unmaking moves); `CaptureActions()`
    into a buffer; making and unmaking inline in `thud.h`, without the history (inlining across
    `libopen_spiel.so` is impossible: the library is bound at load time, after compiling);
    profile-guided optimisation. Together perhaps 1.5-2x, for the dwarfs at 7 2-2.5x (estimates; the
    first built, 1.32-1.85x, the second tried and dropped — below).
  - **Built: the lazy frontier** (2026-11-27, `Features::lazy_threat`, on in the automatic rules;
    `ThreatFrontier` given alpha): the threat scan only where the window needs it (the value
    without the penalty an upper bound, enough at or below alpha; the quiet value less the largest
    penalty a lower bound, enough at or above beta), the captures not listed where the material plus
    the most one move takes (a troll, or 7 dwarfs) cannot beat both alpha and the best so far, and a
    capture's recapture scan skipped where the material after it cannot (never fired on the frozen
    positions: a hurl always lifts the value above alpha); `ThreatFrontier`'s captures into a buffer.
    Counted first (`az_teacher_stats measure=1`: `frontier_low_share`, `frontier_high_share`,
    `frontier_skipped_share`, `frontier_loops_spared_share`): where the dwarfs are the frontier side
    with their weight 0.25 (the trolls at depth 6, the dwarfs at 7) the window decided 89-97% of the
    frontier nodes, and 74% of the frontier's capture lists were spared at the dwarfs' depth 7;
    where the trolls are the frontier side (weight 0) nothing to spare. The first form (the penalty's
    scan alone) gained only 1.09x at the dwarfs' depth 7: most of the scan's time was the recapture
    scan after each capture. **Measured** (`lazy_ab.sh`, A and B alternated, the medians; the CPU's
    limit 71%; the nodes the same within 0.4%): the trolls at depth 5 (margin 0) 1.85x, the dwarfs at
    depth 5 (margin 1) 1.48x, the trolls at depth 6 1.32x, the dwarfs at depth 7 1.43x (18.2 → 12.7 s
    a move on the 8 positions; 1.81x on 3 others). `search_features_test` (a variant and its
    controls: the scan spared somewhere with a threat term, the same nodes without one; kScan
    0.25,0.25 for it too), `frontier_bound_test`, `threat_search_test` and `teacher_identity_test`
    pass. After it the dwarfs at depth 7 spend ~41-54% in `CaptureActionsInto` at interior nodes (the
    trolls' captures, each landing's eight neighbours counted).
  - **Tried and dropped: the dwarfs next to each cell kept as a count** (2026-11-27; `ThudState`
    updated by every move, `DwarfsNextTo` one read): exact, the nodes the same, but by setting (A and
    B alternated, the medians, a matched program and library without it) the trolls at depth 5 0.91x,
    the dwarfs at 5 1.07x, the trolls at 6 1.06x, the dwarfs at 6 1.18x, **the trolls at 7 0.85x**,
    the dwarfs at 7 1.20x — every dwarf move updates 16 counts (making and unmaking 18% → 33% of the
    trolls' depth-7 time) and the trolls' capture list hardly shrank (41% → 36% at the dwarfs'
    depth 7): its cost is the branchy walk over each troll's eight directions, not the eight reads
    a landing. A 6,7 reference, the trolls' depth 7 its cost, would be slower with it. Faster capture
    lists would need the board as bit sets (the landings next to a dwarf by shifts of the dwarfs'
    set, no branch a direction) — a rewrite of the game's move generation, not planned. **Left:**
    making and unmaking inline in `thud.h` without the history (7-20%, more at the trolls' depth 7),
    profile-guided optimisation.
- <a id="plan-headroom"></a>**The headroom test: does more search help R8's dwarfs or its trolls?** (the detailed plan,
  2026-11-23; the user, after the dwarfs' losses were read — `thud/experiments/dwarf_losses.py`: ~12 of
  their 15-19 dwarfs lost in the first 40 plies against every opponent, their hurls taken when offered but
  strong trolls offering few — asked how to train the dwarfs more; Claude proposed this test first, the user
  agreed and moved E1 behind it). **The question:** how much each side gains from 4x its search at play
  time. A large gain for the dwarfs: their searches find what their prior misses, so more or deeper
  searches for them (their own budget, the surprise search for the dwarfs alone) are the lever; a small
  one: they are near what this network sees, and the levers are the network (capacity, inputs on hurl
  threats) or the openings' exploration. It also sets E1's form. **Prior evidence:** R7_456's budget
  experiment (2026-10-30, `~/thud-runs/runR7_eval/gumbel_456/`), split by side: the dwarfs +3.3 points at
  2x, +5.9 at 4x; the trolls +8.4 and +12.7 (its control's sides 8 points apart: noisy).
  - **Arms:** R8_END at 1,600/800 (4x; `az_match side_sims_a`) and at 400/200 (1x), each against b =
    R8_END itself and R7_565 at 400/200: four matches of 40 pairs, seed 7 (a pair's opening the same in
    both arms), `uct_c` 0.75, the trainer's temperatures, bfloat16, the games ending at 100 quiet turns as
    self-play's (`game=thud(max_turns_without_capture=100)`: the stall after it holds next to no captures,
    *Deferred decisions*, the end-of-battle limits, 2026-11-23). Three at once (the two 4x matches, the two
    1x ones in turn), `threads=40 batch=16 inference_threads=2`, OMP 1; ~27.5 M simulations, ~2.3 hours
    estimated, no trainer running.
  - **Reading:** per opponent and side, the 4x match's margin less the 1x match's, paired by pair, with
    its 95% interval; pooled over the two opponents, 80 pairs a side. A game's margin varied by 3.4 points
    as the dwarfs and 7-9 as the trolls in the 965 stop's matches, so the pooled intervals come to about
    ±1 and ±2.5 at most (pairing by opening helps a little). **No rule:** reported to the user, who decides
    E1's form and whether the dwarfs get more simulations.
  - **When:** the 985 stop, after its matches and probes, in E1's place (`~/thud-runs/r8_run_2026-11-23b.sh`,
    `headroom()`, `HEADROOM_ENDS`); E1 (since 2026-11-24 at the 1025 stop) as designed unless its form is changed before then. E1 for
    the dwarfs alone would need `az_relabel` to take an arm with one side not deepened (it requires DEEP
    above BASE on both sides; the trainer's `--deep_search_share` takes one value a side already).
  - **Built** as planned (smoke-tested at 2 pairs and a few simulations: the per-side budgets applied, the
    games ending at 100 quiet turns, the report read).
- <a id="plan-late-sampling"></a>**Late sampling: the moves after ply 10 drawn too** (the detailed plan, 2026-11-23;
  the user asked whether "sampled only in the first 10 plies" should change; Claude proposed this, the
  user: "let's try that"). **Today:** `temperature` 1 to `temperature_drop` 10 (5 moves a side), the
  most-visited move after; the root noise (α 0.1, ε 0.1, both sides) perturbs every search; the
  training opponent's draw among its tied best (~17 effective moves, 30% of the games) is the main
  variety after ply 10 — and the opponent's cut removes it. The dwarfs' game is decided by ply ~40
  (*Deferred decisions*, the end-of-battle limits; `dwarf_losses.py`). **Practice:** AlphaZero's
  pseudocode samples the first 30 plies at 1 (`num_sampling_moves`), KataGo's self-play the whole game
  at a decaying temperature (~0.5 early, ~0.1 late, a half-life of 19 moves on 19x19; its configs).
  **The cost, measured** (tree reuse's test 6, R8_905, 300 positions a side with every root move's
  visits and values): at plies 10-40 a temperature of 1 plays another move than the most-visited in
  50% of the dwarfs' moves at 0.16 points a move by the search's own values (~2.4 a game), 0.5 in 31%
  at 0.04 (~0.6 a game), 0.25 in 17% at ~0; the trolls alike (0.17, 0.06, 0.02). **Benefits:** varied
  positions in the decisive plies, so the value head learns the positions off the main line that the
  search must judge; the dwarfs face varied troll attacks; perhaps a slower narrowing of the dwarfs'
  prior (7 effective moves at 984, 20% of the baseline); the variety kept when the opponent goes.
  **Risks:** noisier value targets (~0.6 points a game at 0.5); the trolls learn against slightly
  weaker dwarfs; tree reuse carries less after a sampled move; the self-play margins shift a little
  (the tripwire reads the margin against the opponent since 11-23; the taper's margin rule compares
  the two and shifts with them).
  - **The setting:** temperature 0.5 from ply 10 to ply 40, both sides (the dwarfs learn from the
    trolls' varied attacks too), the most-visited move after; the recorded target unchanged (the
    visits at `temperature`). `--late_temperature`, `--late_temperature_drop` (`thud/az/alpha_zero.cc`,
    `PlayGame`; config.json, every step's `config`; the actor log's "Late sampling" line); 0, the
    default, the most-visited move from `temperature_drop` on, no random number drawn — the games as
    before. Not with the Gumbel search; the drop must lie above `temperature_drop`.
  - **Tests:** `late_sampling_test` (off: the same moves as before and every move from ply 10 a
    most-visited one; on: the first 10 moves as off, every move from ply 40 a most-visited one, some in
    between not (the positive control) and fewer at 0.5 than at 1; the targets the visits — n/N for
    integer visits — with the squared visits as the control that fails); `trainer_test.sh` part 25
    (recorded off by default; a run with it exits 0, records it, logs it; a drop not above
    `temperature_drop` or the Gumbel search stops it at its start).
  - **When:** a gated step at the 985 stop, on from 986 (Claude, for the user's veto: the segment
    986-1005 had no change while E1 waits for 1005, and it comes before the opponent's cut) —
    `~/thud-runs/r8_run_2026-11-23c.sh`, once `~/thud-runs/late_sampling_approved_R8.txt` holds
    `late_temperature=0.5 late_temperature_drop=40`; gated as every step (no loss against the
    previous network, the teacher:5 gates). E1 (since 2026-11-24 at the 1025 stop) then measures with it (40 steps on).
  - **Built** 2026-11-23 as planned; also tried by hand: a one-step run with it, then resumed from its
    config.json at 0.25 to ply 30 — the actor log and step 2's `config` carry the file's values.
- <a id="plan-dwarf-noise"></a>**The dwarfs' root noise: its cost in play first** (the detailed plan,
  2026-11-24; the user, 2026-11-23: more root noise for the dwarfs than for the trolls; 2026-11-24:
  measure it first). **Where it stands:** α 0.1 and ε 0.1 on both sides (the trolls' ε 0.25 → 0.1 at
  497, the dwarfs' 0 → 0.1 at 886). **Prior evidence:** the dwarfs' ε 0.25 on 2026-10-13, on a broad
  prior (110-140 effective moves): no self-play game kept a dwarf (set to 0 then); the trolls' ε 0.25
  cost them ~12 points a game in self-play's conditions (2026-10-30), 0.1 no strength (R7_516); after
  the dwarfs' 0.1 at 886 the narrowing of their prior paused (its effective moves, 10-step means, 22.3,
  22.5, 22.9 over 881-910), then went on with their teacher's taper (906, 946) and tree reuse (926) to
  6.8 at 991-995, no strength lost at 905. Today's prior is far sharper (6.8 of ~158 legal moves), and
  since 986 late sampling plays, in plies 10-40, the visits the noise draws — so the cost may be larger
  than in October's terms.
  - **The measurement:** R8_1005 against itself in self-play's conditions — 400/200 (`side_sims=400,200`),
    `uct_c` 0.75, the first 10 plies sampled at 1 (`sample_plies=10`), late sampling at 0.5 to ply 40
    (`late_temperature=0.5 late_plies=40`, new in `az_match`), root noise at every root (α 0.1,
    `noise=1,1`), the trolls' ε 0.1 and the dwarfs' 0, 0.1 and 0.25 (`noise_epsilon=E,0.1`, a value per
    player since 2026-11-24), the games ending at 100 quiet turns, bfloat16; unlike self-play, no tree
    reuse (`az_match` has none) and no training opponent. Three matches of 40 pairs, seed 11 in each,
    three at once (`threads=40 batch=16 inference_threads=2`, OMP 1; ~45-60 minutes).
  - **Reading:** per arm the dwarfs' mean margin over its 80 battles (both networks' dwarfs: the same
    network and settings on both sides), the battles in which every dwarf is captured, their length;
    0.1 − 0 and 0.25 − 0.1 paired by battle, with 95% intervals (a battle's margin varies by ~8 points in
    self-play: ±2.5 for a difference). **No rule:** reported to the user, who decides whether the dwarfs'
    ε goes up and at which slot (1066 at the earliest, the changes 40 steps apart). Its benefit — broader
    targets, a slower narrowing — shows only in training (the trainer's per-side breadth).
  - **When:** the 1005 stop, after its probes (`noise_cost`, `NOISE_ENDS`, `~/thud-runs/r8_run_2026-11-24.sh`).
  - **Read 2026-11-25** (the 1005 stop): the dwarfs' margin at ε 0 −12.89 (−14.67 to −11.10), 0.1 −13.45
    (−15.26 to −11.64), 0.25 −12.94 (−14.80 to −11.07); every dwarf captured in 7, 6 and 7 of 80 battles;
    199, 206 and 196 plies. Paired by battle: 0.1 − 0 −0.56 (−3.22 to +2.10), 0.25 − 0.1 +0.51 (−1.93 to
    +2.95) — no cost measured, one beyond ~2 points a battle excluded at 0.25 (the trainer's own games
    over 1001-1005, ε 0.1 with tree reuse: −14.23). **Decided** (the user, 2026-11-25, Claude's proposal):
    **the dwarfs' ε 0.1 → 0.25, the trolls' 0.1 kept** (`player_policy_epsilon=0.25,0.1`), first in the
    queue after E1 — **at 1026 if E1 shows neither selection** (in the taper's place, which follows at
    1066), **else at 1066** after the selection's step at 1026 (**at 1066**: E1 showed the surprise
    search, on from 1026). **On from step 1066** (set at 08:35 on 11-28 after the 1065 stop's gate:
    R8_1065 against R8_1045 +5.85, the teacher:5 gates passed; the dwarfs' targets 4.5 → 5.5-6.0
    effective moves at 1066-1068, their prior 5.7-6.5). **Its first segment** (to 1085): the dwarfs'
    prior 6-11 effective moves (the tripwire's two-step mean 17% of the baseline at 1066, 31% at
    1085), their targets 5.5 → 7.2, games 238-253 plies, the self-play margin −14.7 (−16.2 in the
    segment before), against the opponent −6.8 (−6.4); R8_1085 against R8_1065 +2.20 (−1.34 to
    +5.74), not a clear gain, its dwarfs −8.25 against the teachers' trolls at 6 (the three before
    −7.65, −6.95, −8.03). Why first: the dwarfs' prior's breadth
    nears the tripwire's stop (21% of its baseline at 983, 18% at 1001, 17% at 1016; the stop below 15%
    — on the trend at ~1045-1070), the noise the one queued change aimed at it, and the taper works
    against it (most of the opponent's games, a source of the dwarfs' variety, gone).
    `~/thud-runs/r8_run_2026-11-25.sh` `queue_after_e1`, gated as every step.
- <a id="plan-new-planes"></a>**New input planes: measured before built** (the detailed plan, 2026-11-24;
  the user asked which new planes, thoroughly, and agreed to measure first). **What the network sees:**
  the 6 board planes (the quiet-turn counter over the game's limit among them) and the 50 rule planes
  (every one-move capture by piece, direction and distance, at the moving piece's square; where a troll
  could land, where a hurl could). **What decides:** the 50 planes tied in their A/B (run M against run
  L, 2026-10-12: +0.65, −1.63 to +2.93) — the trunk computes the one-move facts itself (the feature
  probe, 2026-10-10: AUC 0.93-0.98). So a new plane needs a fact that matters to the dwarfs' choices,
  that 4 blocks of 3x3 convolutions cannot easily compute, and that the rules give exactly and cheaply.
  The dwarfs' tactics are fine (the capture probe 99.5%, blunders in 3.1% of their moves against
  hexparrot); 11-14 of their 15-19 losses fall in the first 40 plies, ~3.5 of them the dwarf just moved
  (`dwarf_losses.py`); and 4x their search gains them only +2.2 ([the headroom test](#plan-headroom)) — a
  tactical plane gives roughly what a little more search would, so that bounds it for the dwarfs.
  - **Candidates**, best first: (1) **exchanges** — for each troll capture on offer, whether the capturing
    troll can be hurled at once (a map at the landing squares: safe attacks against costly ones; a
    two-move fact the network sees only in parts); (2) **trapped trolls** — a troll a hurl threatens whose
    every step square is threatened too or blocked (a threatened troll almost always steps away); (3)
    **hurl set-ups** — squares where one dwarf move makes a capturing hurl possible (with (2) only); (4)
    **a long move's landing safety** — per direction, the safe landing squares along the ray, at the
    dwarf's square, where the policy head scores the move (the fact otherwise carried up to 13 squares
    by the trunk); (5) not: history planes (no repetition rule; double the input). **Not a full-width
    alpha-beta in a plane** (the user, 2026-11-24, depth 5 or 6): a plane is input to every position
    the search evaluates, and the finer teacher's depth-5 search costs the dwarfs 214-565 ms a position
    against ~2.5 ms of a core for a network evaluation (~100-200x); narrow searches such as (1) and (2)
    are what KataGo's ladder feature is.
  - **Steps:** (a) the dwarfs' losses in R8_985's games classified by (1)-(4) (`dwarf_losses.py`
    extended) — stop if few would have been flagged; (b) R8_985's trunk probed for the facts left
    (`az_feature_probe`, against an untrained network); (c) for facts that matter and are not encoded:
    the planes (`thud_features.h`, exact tests in `features_test`; computed from the observation alone,
    so stored positions stay valid), their speed, a copy of R8 with zero weights on them (computing as R8
    does at the start); (d) an A/B branch of 40 steps. (a) and (b) offline, no slot; (c)-(d) compete for a slot.
  - **Step (a) read** (2026-11-24, `thud/experiments/dwarf_loss_facts.py`, new: R8_985's games as the
    dwarfs, 40 a source — the headroom test's 1x self-play-like match, the 985 stop's matches against
    R8_965, teacher:5,6 finer, R7_565, R6_366, hexparrot:3; its troll-capture and hurl generators equal to
    the game's legal captures in all 17,851 positions, `--check`, and a generator without shoves caught in
    exactly the 518 positions with a shove capture on offer): the dwarfs lose 15-19 a game against strong
    trolls, 72-86% in the first 40 plies; **81-87% of them to safe attacks** (no hurl onto the capturing
    troll at once) — the costly ones they hurl back 97-100% of the time; 76-81% to a capture already on
    offer before their move, 89-95% of those with two or more on offer (on average 4-5 captures threatening
    2.6-3.4 dwarfs at once); the dwarf just moved taken at once 3.6-5.4 times a game, 24-43% of them trades
    (hurled back); long moves (5+ squares) 11-13% of their quiet moves (22% in the self-play-like match)
    but 24-31% of those taken at once (2.2-2.7x; ~1-1.6 dwarfs a game). **The exchange fact is new to the
    network:** today's hurl map (`kHurlLands`) is 1 on the landing square of every troll capture on offer
    (a capture lands next to a dwarf, and a lone dwarf may hurl one square), but the capture removes those
    dwarfs — truly costly were 28% (self-play-like), 46% (against R8_965) and 55% (teacher:5,6) of the
    offers; the trolls choose safe ones (81-87% of their captures). So candidate (1) passes (a): most
    losses are to safe attacks, and no input tells safe from costly; (4) passes modestly. **The traps**
    (`--traps 40`, 20 games a source, the first 40 plies): positions with no hurl on offer where a quiet
    dwarf move left a hurl capture after every troll reply — 15 of 364 (self-play-like), 24 of 369
    (against R8_965), 12 of 299 (hexparrot:3), 4-6.5%; the dwarfs played one in 11, 12 and 6 of them,
    so ~0.2-0.6 missed a game, at most 0.8-2.4 points (a troll each; an upper bound — the trolls' captures
    in reply not counted): (2)-(3) pass modestly, like (4). **Next, (b):** the trunk probed for the
    exchange fact first (does R8 compute "safe or costly" for each attack without the plane?), then the
    long-move and trap facts; `az_feature_probe` to extend, at a stop. **Step (b)'s exchange fact
    built 2026-11-26** (`az_feature_probe`): at each landing square of a troll capture on offer (the
    trolls' legal captures if they moved now, the game's own moves, the side set through the
    position's text) costly if every capture landing there leaves the troll to an immediate hurl, as
    `dwarf_loss_facts.py` counts it; probed in the torso and policy places against an untrained
    network, with the labels shuffled as the control, and — new — against the input itself (the 56
    planes in the 5 x 5 squares around), the baseline the trunk must beat; `self_test=1` checks the
    map on hand-made positions (a costly landing, three safe ones, the control with the line one
    dwarf short; the same map with the dwarfs to move), in `run_tests.sh` as
    `feature_probe_exchange_test`. **Found and fixed the same day** (the run script's steps tried on a
    small run): `ModelImpl::Activations` existed for the linear head alone, so the probe could not
    read R8 (`resnet_conv_policy`) at all; now for the convolutional head its `policy` place is the
    head's hidden layer, its rectified first convolution, at the square (64 numbers; a 5 x 5 window
    would take ~6 GB) — the activations' outputs equal Inference's to 5e-9 on both networks of the
    small run. Run at the 1045 stop (`planes_probe`, R8_1045 and an untrained network on the
    segment's self-play games); the long-move and trap facts later. **Read at the 1045 stop** (the
    segment's 60 self-play games, 4,000 positions probed, 7,108 landing squares, 20.5% of them costly):
    AUC from the input itself 0.865, from R8_1045's torso 0.972 and its policy place 0.973, from an
    untrained network's 0.732 and 0.714; the shuffled labels 0.50-0.56; the controls a dwarf on the
    square 0.970 (untrained 1.000) and the troll danger 0.948 (1.000). **The trunk computes the exchange
    fact** — well above the input's linear readout and the untrained network's — so by step (c)'s rule
    (facts not encoded) no plane is needed; with step (a)'s bound (at most 0.8-2.4 points) and the 50
    planes' precedent (encoded at 0.93-0.98, their A/B tied: +0.65, −1.63 to +2.93).
    **Built all the same** (the user, 2026-11-27: cheap, makes sure the network has the fact, and may
    free trunk capacity for other features — as the 50 planes were kept, 2026-10-18; Claude agreed, the
    effect expected small and slow — the plane's weights start at zero and R8's plasticity is low, 2.50
    against a fresh network's 0.60 — too small to measure): (1) the plane computed from the observation
    as the 50 are (`thud_features.h`), tested exactly against `az_feature_probe`'s map (the game's own
    moves) on many positions, its speed measured (expected a few microseconds a position: ~1.8 troll
    captures on offer a position, each a hurl test along 8 lines into the landing square), R8's copy
    with the plane's weights at zero (computing as R8 does, tested bit for bit) — built in a separate
    git worktree, since the run script builds the checkout before every segment; (2) the long-move and
    trap facts probed at a stop first (step (b)'s rest), so that every plane warranted goes in together
    — one network change, one slot; (3) a gated step at the queue's next free slot, **1186** (after the
    dwarfs' noise at 1066, the taper at 1106, the trolls' teacher at depth 5 at 1146; earlier only by
    swapping with 1146, the user's call) — **1226 since 2026-12-02** (the user: the opponent's cut to 0,
    indicated at 1145 and ready, at 1186; the planes not built then); no A/B branch (step (d): it could not resolve an effect this
    small). **A fresh start's paired design** (the user, 2026-11-27: a fresh network frees capacity too,
    but its gain could not then be told from the planes'): when R8 is next trained from scratch, two
    fresh networks offline on the same buffer, settings and seed, one with the new planes and one
    without (`az_restructure copy=none`); with against without measures the planes (their freed
    capacity included), without against R8 the fresh start alone; one pair resolves ~2 points, less
    needs a second seed an arm. **Step (b)'s rest, defined before it is built** (2026-11-27; in
    `az_feature_probe`, the game's own moves as for the exchange fact, at the 1085 stop on R8_1085):
    (2) **trapped trolls** — at each troll a hurl could take now (the dwarfs' legal captures if they
    moved), trapped if every legal move of that troll (its steps and, changed from the candidate's
    "step squares", its shoves and capturing moves too — they are escapes as well) leaves it to a hurl at
    once, or it has none; probed at the troll's square among the threatened trolls; (4) **a long move's
    landing safety** — per direction d, at each dwarf with a legal quiet move of 5 or more squares in d
    (step (a)'s long moves), whether the longest such move lands where no troll capture takes that
    dwarf at once (each of the trolls' legal captures after the move applied); probed at the dwarf's
    square, where the policy head scores the move, one fact a direction (eight probes: one linear
    readout cannot tell the directions apart), reported each and as their mean. Both against the
    untrained network and the input itself in the 5 x 5 squares around (the long move's landing lies
    outside that window: the baseline should be near chance, the test the trunk's), with the
    shuffled-label control; `self_test=1` extended with hand positions for each (a trapped troll and an
    escaping one; a safe and an unsafe long landing). (3) hurl set-ups not probed: only with (2), if
    (2) shows a gap. Decides as the exchange fact: a fact not encoded (near the untrained network's
    AUC) is a plane candidate for the 1186 slot. **Built 2026-11-27** (in `~/thud-dev`, then the main
    checkout; `TrapMap`, `LongSafeMaps`, an input baseline for every fact, an AUC without a positive
    printed as null; at the 1085 stop by `~/thud-runs/r8_run_2026-11-28.sh`, `planes_probe_c`). **A
    trial** on 500 of R8's self-play positions (R8_1045 and an untrained network, 200 iterations;
    ~400 test squares a direction, so ±~0.05): the trap fact did not occur — 37 trolls a hurl could
    take, none trapped (they escape: trapped trolls are not a fact of R8's games, so (2) cannot be
    probed and (3) falls with it); the long-move facts **not encoded**: R8_1045's torso 0.58-0.72 by
    direction, the untrained network's 0.58-0.70, the input's 0.58-0.70 (the controls 0.48-0.52; the
    exchange fact in the same trial 0.954 against 0.692 and 0.698) — a plane candidate, to be read at
    1085 on 4,000 positions. **Read at the 1085 stop** (R8_1085 and an untrained network, the segment's
    self-play games): the trap fact again absent — 268 trolls a hurl could take, 2 trapped (0.7%), 1 of
    76 probed — so (2) is not probed and (3) falls; **the long-move safety not encoded** — R8_1085's torso
    0.645 (0.614-0.672 by direction), its policy place 0.640, the untrained network's 0.612 and 0.601, the
    input's 0.604 (the shuffled control 0.48-0.50): **a plane candidate for the 1186 slot, with the
    exchange plane** — in (the user, 2026-11-29), its encoding to design; the exchange fact encoded as at 1045 (the torso 0.975, the policy place 0.979, the
    input 0.886, untrained 0.766 and 0.728). No fresh start is planned (Claude, 2026-11-27: R8 still gains every
    stop; its plasticity flat at 2.2-2.8 since ~905, R7 was reset at 3.61; F565 restored plasticity but
    only drew with R7_565, F805 came out weaker): one when R8 plateaus and the queue does not lift it,
    with plasticity or the dormant units worsening again, or with a new network shape.
  - **Two more facts probed, defined before built** (the user, 2026-11-29, from Claude's list of plane
    ideas: "please probe them"; in `az_feature_probe` with the game's own moves, on the network of the
    stop it runs at and an untrained one, against the input in the 5 x 5 squares around, with
    shuffled-label controls, as step (b)): **(12) threats a move ahead** — at each dwarf that no troll
    capture takes now (the trolls' legal captures if they moved now, as for the exchange fact):
    `dwarf_threat_next`, whether some quiet troll move (a step capturing nothing; shoves always capture)
    leaves a troll capture on offer that takes it; `dwarf_threat_next_shove`, whether such a capture can
    be a shove (2 or more squares: the far-reaching part, a step that lines trolls up behind one);
    `dwarf_fork_next`, whether such a quiet move newly threatens two or more dwarfs that no one capture
    takes together (a fork: step (a)'s losses were 89-95% to captures with two or more on offer at
    once). **(13) group size** — at each dwarf, whether its group (dwarfs joined through their 8
    neighbours) has at least 3, 6 or 12 dwarfs (`dwarf_group_ge3`, `_ge6`, `_ge12`: from a fact inside
    the input's window to one beyond it; connectivity is what stacked 3x3 convolutions compute worst,
    which is why AlphaGo's input held the liberties of each string). Controls: `control_threat_shuffled`
    (`dwarf_threat_next`'s labels) and `control_group_shuffled` (`_ge6`'s); `self_test=1` extended with
    hand positions: a step threat beside a dwarf out of reach; a shove threat from a step that makes a
    line of three, and none without the third troll; a fork from one step between two dwarfs, and its
    control with one dwarf a square further off (each threatened by a different step: no fork); the
    group sizes of a hand board. Decides as step (b): a fact near the untrained network's AUC is a plane
    candidate — for the 1186 slot if it reads by then, the slot not moved for it. **Built 2026-11-29**
    (`ThreatNextMaps`, `GroupMap`; a capture's dwarfs checked against `Captures`; the self-test's ten new
    checks pass, and a mutant without the shove flag and with every move that threatens two dwarfs a
    fork fails exactly the two that should); at the 1105 stop by `~/thud-runs/r8_run_2026-11-29b.sh`,
    `planes_probe_d` (tried first on 300 positions through the stop's own function). **A trial** on 500
    of R8's self-play positions (R8_1085 and an untrained network, 200 iterations; ~1,800 test squares,
    so ±~0.02-0.03), AUC from the input / R8_1085's torso / the untrained network's torso:
    `dwarf_threat_next` 0.925 / 0.801 / 0.872 (32% of the dwarfs no capture takes now), `_shove` 0.864 /
    0.770 / 0.745 (16%), `dwarf_fork_next` 0.890 / 0.808 / 0.865 (9%); `dwarf_group_ge3` 0.979 / 0.956 /
    0.964, `_ge6` 0.961 / 0.922 / 0.921, `_ge12` 0.881 / 0.898 / 0.854; the shuffled controls 0.46-0.49;
    the exchange fact as before (0.765 / 0.908 / 0.600). **Unlike the long-move fact, the input's own
    window reads all of these well** (0.86-0.98, linearly: they are mostly local — a troll within a few
    squares, a dense neighbourhood), so the rule's "near the untrained network" says less here: R8's
    trunk keeps less of the threat facts than random features do, though they lie within the first
    layers' reach. To be read on 4,000 positions at the 1105 stop.
    **Read at the 1105 stop** (4,000 positions; input / R8_1105's torso / untrained): `dwarf_threat_next`
    0.934 / 0.816 / 0.901, `_shove` 0.875 / 0.821 / 0.783, `dwarf_fork_next` 0.876 / 0.815 / 0.809, the groups
    0.988-0.930 / 0.964-0.921 / 0.974-0.911, the controls 0.47-0.52, the exchange fact 0.886 / 0.977 / 0.753.
    **Decided (the user, 2026-11-30, Claude's recommendation): `dwarf_threat_next` and `dwarf_fork_next` into
    the 1186 slot** (1226 since 2026-12-02) with the exchange and long-move planes, one plane each at the dwarf's square — the threat
    fact below the untrained network, the fork fact level with it and the one closest to how dwarfs die
    (step (a): 89-95% of the losses to captures on offer came with two or more on offer at once), not derivable
    from the threat map (two dwarfs threatened by different moves are no fork), from the same enumeration of
    the trolls' quiet steps; **their cost per evaluation measured before they go in** (an incremental
    computation if more than a few percent of a step). Not the shove fact (inside the threat map; the one
    threat fact R8 keeps above random features) nor the group facts (read at 0.92-0.96 already, by the local
    density; no sign in step (a) that group size decides losses). Expected gain small (tactical facts the
    root's search sees; the dwarfs gain +2.2 from 4x search), not measurable alone.
    **Built 2026-12-02** (branch `new-planes` in `~/thud-dev`; the user: "please do that" — the cut at 1186,
    the planes at 1226), **for the 1225 stop**. *The encoding* (Claude's decisions, flagged to the user; confirmed by the user 2026-12-05):
    12 planes after the 50, 0 or 1, from the board alone as the 50 are (`thud/az/thud_features.h`, THE
    TACTICAL PLANES; the counter and the turn limits ignored — the probe's maps differ only where those
    end the game first): the exchange fact **one-hot in two planes** at the landing square
    (`kCaptureSafeLands`, `kCaptureCostlyLands`: the probe's ternary map exactly, as AlphaGo encodes its
    categorical features; one plane "safe" alone would leave costly and none alike), the long-move fact
    **one plane a direction**, 8, at the dwarf's square, its unsafe value alone (`LongUnsafePlane(d)`:
    where the move is legal, 0 says safe, and the policy weighs only legal moves — a one-hot pair would
    take 16), `kThreatNext` and `kForkNext` at the dwarf's square; the network's input 56 → 68 planes.
    *Exact against the probe*: `az_feature_probe planes_test=1` (new) compares every square of every
    plane with the probe's maps from the game's own moves — 0 mismatches on 14,472 random-game positions
    and on 12,803 of R8's self-play positions (the 1145 segment's logs), every plane lit on thousands of
    positions; the controls: a position's planes against the maps a ply later disagree on 93% of them, and
    a mutant that recomputes after a troll step only the moved troll's captures fails 2,193 threat and
    6,574 fork comparisons. *Speed* (`planes_test`'s timing, beside the trainer in the idle class): on R8's
    positions the 50 planes 5.6 µs a position, the 62 50.0 µs (the threats 23, the long moves 16, the
    exchange 2, the captures on offer 3) — after an exact speed-up of the threats (only trolls in line with
    a step's two squares can gain captures: 43 → 23 µs); against a network evaluation's ~3 ms of a core
    ~1.5% of self-play, the learner ~1%: under "a few percent", no incremental computation. *The network*:
    `VPNetModel` reads the planes from its input size (56: the 50; 68: the 62 — `TakesTacticalPlanes`);
    `make_test_network input_planes=2`, `az_restructure input_planes=2`; `az_grow` and `az_plasticity`
    keep the source's planes. *R8's copy* (`az_restructure input_planes=2 copy=all freeze=none
    max_batches=0 optimizer=source`, tried on R8_1145): its values and policies R8_1145's exactly, in
    float32 and at bfloat16 with the folded channels-last layout (0 apart on 200 positions); **the
    optimizer taken over** (`VPNetModel::CopyOptimizerStateFrom`, new: Adam's step counts and moments
    per parameter, the new channels' moments zero — the state those weights would have had, there all
    along without a gradient; a fresh optimizer damages a trained network, 2026-10-17): one learning step
    moves every old weight as R8's own step does (1.9e-9 apart), the new channels by up to 3.2e-4 —
    3.16x the learning rate, as zero moments under a long-run step count make the first step (the
    moments' bias correction ~1: m/√v = 0.1g/√(0.001g²)); with gradients of one sign the factor then
    climbs, to ~6.6x at the 12th batch, before it falls (3.2x at 100, 1.3x at 1,000), so in their first
    1,000 batches (~16 steps of 64) the new weights move up to ~2x as far as under a fresh optimizer's
    steps, less with noisy gradients (corrected 2026-12-03: Claude had given it as 3.16x, shrinking
    over ~1,000 batches; no test beyond one learning step yet) — the control,
    a fresh optimizer, 3.4e-4 apart. *The switch* (`~/thud-runs/r8_run_2026-12-02c.sh`, now `r8_run_2026-12-03c.sh`, `planes_switch`,
    at the 1225 stop, gated as every step — `recipe_step_2026-12-02.py --gate-only`, the planes being
    no key of config.json): R8 keeps every step's checkpoint (582 by 1145) and the stops read earlier
    networks by step from R8's folder (the rungs, the previous network, the probes), while its vpnet.pb
    describes one structure — so **every checkpoint widened** (`az_widen_run`, new: each tested exact in
    float32 and bfloat16 and read back, ~4 s each beside the trainer, ~20-40 minutes at the stop) and the
    originals moved to `~/thud-runs/runR8_56` with their vpnet.pb; the trainer then resumes from
    `checkpoint--1` on the 62 planes; `r8_planes_step.txt` records the step for `since_change`, which no
    config key would show. Tested: `input_planes_test` (a third case: 68 widened from 56 — the outputs
    exact, each of the 12 planes on its own channel and nowhere else, learning moving exactly the planes
    present), `trainer_test.sh` part 28 (a small run widened, the originals moved, the trainer resuming
    on the 62 planes and learning a step, its new checkpoint loading; `az_restructure`'s optimizer test
    on a network with an optimizer state, `make_test_network learn=3`; the controls: `az_widen_run`
    refuses a run on the 62 already, the optimizer's test fails on a source never stepped), and the run
    script's `planes_switch` on stand-ins (the gate passing: everything moved, the step recorded, a second
    switch refused; failing: nothing changed; a broken checkpoint: `az_widen_run` aborting, nothing
    changed, no leftovers; dry: the gates alone; the queue reaching the switch only after the cut).
    **Switched at the 1245 stop, from step 1246** (2026-12-06): at the 1225 stop R8_1225 lost to R8_1205
    (−2.60 at 0.75, −2.23 at 0.5), so not set; it came up again at the next stop, as a step not set does:
    R8_1245 above R8_1225 (+2.62, +0.09 to +5.16), the gates passed — 682 checkpoints widened in 7 minutes,
    0 apart in float32 and bfloat16. The losses ran on unbroken across it. *The cost*: +7% a step over its
    first four steps (2,195 s against 1227-1245's 2,049 at the same CPU limit), but over the segment
    1247-1265 2,163 s at 83.0% against the two segments before, 2,049 s (83.0%) and 2,181 s (82.0%): inside
    their spread, ~2% against their mean — as estimated. A match between a 56-plane and a 68-plane network, which
    no test covered, runs in both orders (`az_match` on test networks, 2026-12-06). *The uptake*
    (2026-12-07, [the gain rate's plan](#plan-plateau-rate)): the 12 planes' weights, 0 at the switch,
    0.088 a plane after its first step (the zero moments' large first steps, above) and 0.140 at 1274;
    the policy moved by the 12 zeroed 2.2% at 1246, 4.0% at 1274, still rising — read at every stop
    from 1285, levelled by the rule there before any growth or shrink and perturb.
    <a id="plan-planes-optimizer"></a>**The optimizer's test, at the 1205 stop** (the user, 2026-12-03:
    the zero moments' first steps, up to ~6.6x the learning rate for the new channels, above, had been
    tested for one learning step only): offline on R8_1205 and its buffer snapshot (`runR8_snap1205`),
    `az_restructure` at the trainer's learning settings (rate 0.0001, batches of 1,024, the symmetries,
    the batch norms in training mode), the held-out losses every 32 batches (`keep=every`), four runs:
    *planes* — R8_1205 widened as the switch does (`input_planes=2 optimizer=source max_batches=0`),
    then trained 192 batches with that optimizer (~3 steps' learning, through the factor's peak at the
    12th batch and down to ~2.4x); *control* — R8_1205 on its 50 planes, its own optimizer, the same
    seed (the same batches); *control2* — the same, another seed: the noise floor; *positive* — the
    widened network with a fresh optimizer, 64 batches (a known disturbance: N161's held-out value loss
    0.031 → 0.16 in 40 batches, 2026-10-17). The rule, fixed beforehand
    (`~/thud-runs/planes_opt_rule_2026-12-03.py`, tested on synthetic reports: ok, a policy or a value
    loss over the floor, the seeds alike, a positive control within the floor, reports missing): the
    floor per loss the largest |control − control2| over the reports; valid only if the floors are above
    0 and the positive control is over a floor at one of its reports; **ok** if planes − control is
    within the floors at every report, **disturbs** if not, **no reading** otherwise. planes − control
    at the last report is logged too (a first offline reading of the planes; not part of the rule).
    `planes_switch` at the 1225 stop then needs "ok" (`decision.txt` of the latest test); on "disturbs"
    or no reading the planes are not set and the user decides (on "disturbs" Claude's proposal: the new
    channels' second moments from their layer's old channels, so that their steps start near the
    learning rate, tested the same way). Two runs at once at 5 threads each, ~45 minutes at the stop.
    **Read at the 1205 stop (2026-12-05): "no reading"** (39 minutes): the floor policy 0.0087, value
    0.0013; planes − control within it at every report (policy at most +0.0017, −0.0023 at 192 batches;
    value at most +0.0006), but the positive control as well (a fresh optimizer: policy +0.0008, value
    +0.0003 at most) — **a flaw of the design**: its "known disturbance" (N161, 2026-10-17) was mostly the
    batch-norm race, fixed since (that day, N161's own optimizer in true training mode also raised its
    value loss, to 0.056). So the switch is not set at 1225 by the script; the user decides (Claude: go —
    any disturbance is below two seeds' difference; a fresh optimizer on every weight shows none either).
    **The positive control again (the user, 2026-12-05, "2b")**: the 1205 test's planes, control and
    control2 kept, only the positive arm run again, at 10x the rate (0.001; everything else as before, fixed
    before it ran, not extended if it fails to show), the rule unchanged
    (`~/thud-runs/planes_opt_positive10x_2026-12-05.sh`, its decision in
    `runR8_eval/planes_opt_R8_1205_lr10x/`, which `planes_switch` at 1225 reads). **Read 2026-12-05: "ok"** —
    the control at 0.001 +0.243 policy and +0.0085 value at 32 batches (28x and 6.5x the floors), planes −
    control inside the floors at every report: the taken-over optimizer kept, the switch at 1225 as planned.
    Built in `~/thud-runs/r8_run_2026-12-03b.sh` (`planes_opt_test`; kept in `-03c.sh`); tested end to end on stand-ins
    (R8_1165's network as step 1205, a 25,600-position buffer, 4 batches of 64: every run's reports, the
    rule's decision — "no reading" there, the seeds' floor above so short a positive control, as it
    should be — a second call doing nothing) and `planes_switch` with each decision (ok: switched; disturbs,
    none: not set). Swapped in at 12:11 on 12-03.
  - **The quiet-turn counter's scale** (found 2026-11-24): the observation divides the counter by the
    game's limit, 100 in self-play and 200 in the stops' matches, so in matches the network reads the
    turns left at half their number. Options for the user: the stops' matches at 100 too (after a
    calibration on one network's matches at both limits — late captures after 100 quiet turns are few,
    17-20 of ~1,100 of our trolls' points against weaker dwarfs, 2026-11-23); or the plane as the turns
    left capped at 100 (identical in self-play, so no retraining; in our feature code, not in the game).
    **Decided: the turns left** (the user, 2026-11-24): the plane as 1 − (the turns left) / 100, at least
    0 — the game's count c and limit L give max(0, c − (L − 100)) / 100, bit for bit today's c / 100 at
    L = 100 — in our copy's input path (the evaluator and the recorded trajectories), with a switch for
    the old reading; tested exactly (L = 100 unchanged; at 200 the values of the table in the session
    log); live in the stops' matches from the 1045 stop (no decision pending there), where one paired
    match — the same network with the old and the new reading — shows its effect; no recipe change.
    **Built 2026-11-26** (the user: tests first): `thud/az/network_observation.h` (`CounterReading`,
    `CounterValue`, `NetworkObservation`; header-only, the game untouched); `VPNetEvaluator::
    SetCounterReading` — its default the old reading, upstream's, so that every probe that searches
    through it reads as before (many load the 200-limit game, some on the run's own positions); the
    trainer's `--counter_game_limit` (default false: the turns left; named for the old reading so that
    its default reads as off to the run scripts' `since_change` — a new key with another value would
    have counted as a recipe change at 1046 and moved the noise from 1066 to 1086), applied to its
    evaluator and to `PlayGame`'s recorded positions (a new argument, its default the old reading);
    `az_match`'s `counter=`, `counter_a=`, `counter_b=` (default `turns_left`; the summary records both
    when either is `game_limit`, and `elo_ratings.py` leaves such matches out as other settings).
    Tests: `counter_reading_test` (also sanitized; the values bit for bit at L = 100 on 300 states up to
    c = 99, at 200 on 600 up to 199 with the worked values of the table, at 50; the control: the
    readings differ at exactly the states with c > 0; another game unchanged), `counter_wiring_test`
    (the evaluator's outputs the network's on the right observation, the control that its prior
    depends on the plane — 1.8e-5 apart on a fresh network, whose value head had every rectifier off
    and gave both readings the same value: the control was moved to the prior; the recorded positions
    in either reading, the default the game's own; the config's round trip and an old config.json),
    `az_match_test.sh` part 14, `trainer_test.sh` part 26, `elo_ratings_test` (the left-out match).
    Changed from the plan: the reading lives in the evaluator, not in a global; the probes keep the
    old reading (only the trainer, identical at 100, and `az_match` switch). **Live in the matches**
    from the 1045 stop's build (`~/thud-runs/r8_run_2026-11-26.sh`, `counter_match`: R8_1045 with the
    old reading against itself with the new, 40 pairs); the gates' anchors (N161 against hexparrot:3,
    R8_665 against teacher:5) and the dwarfs' watch's earlier readings were played with the old
    reading, so from 1045 those comparisons cross the change by the paired match's effect.
    **Read at the 1045 stop:** the old reading against the new, R8_1045 against itself, 40 pairs:
    **−1.30 (−3.32 to +0.72)**, 14 won, 6 drawn, 20 lost — the new reading at most ~1 point better a
    pair, within the noise; R8_1045's gains against the fixed opponents (+1.5 to +1.7 over R8_1025's)
    are of that size, so they may be partly the reading's; the gain against the previous network
    (+5.22, both on the new reading) is not affected.
- <a id="plan-value-head"></a>**The value head: its dead units and its width, tested offline** (the detailed
  plan, 2026-11-24; the user: does a new value head also remove the dead and dormant units? — all four
  variants). **Where it stands:** upstream's head — a 1x1 convolution to 1 channel, batch norm, a linear
  layer of `nn_width` (64) units with ReLU, a linear output with tanh (`thud/az/model.cc`:
  `value_filters` 1, `value_linear_out_features` `nn_width`), as the AlphaZero papers' (1 filter, 256
  units), narrower than Leela Chess Zero's (32 filters, 128 units). In R8_985 16 of its 64 units are dead
  and 30 dormant at τ 0.1 (a fresh network 0 and 5; 16 dead at every stop since at least 885); the
  policy head and the trunk have none. Whether they cost anything is open: the ~34 units left may do.
  - **The test** (offline, at the 1045 stop): R8_1045's trunk and policy head frozen, four value heads
    trained on its replay buffer (the trainer's loss, Thud's symmetries, every 20th block held out, the
    best by the held-out value loss kept, stopping after `patience` reports without a better one): (A)
    **the control** — R8_1045's own head trained on (offline training alone lowers the held-out loss);
    (B) **a fresh head of the same size** (a reset: tells a reset from a wider head); (C) **a fresh wider
    head**, 32 filters and 128 units; (D) **ReDo** (Sokar et al., ICML 2023) — R8_1045's head with its
    dormant units at τ 0.1 given fresh incoming weights and zero outgoing ones (the network's outputs
    unchanged at that moment), trained on. ~1 hour each at ~1.2 s a batch (the convolutional head on a
    frozen trunk, 2026-10-10: 5,500 batches in 112 minutes), two at once (OMP 5 each): ~3.5-4 hours,
    the stop ~6-7 hours, the trainer waiting.
  - **Reading:** per variant its held-out value loss per side against the control's (paired by
    position, 95% intervals), its dead and dormant units after training (`az_dormant_probe`); then, if one
    fits clearly better (its interval below the control's on either side), R8_1045 with that head
    against R8_1045, 40 pairs at the stops' setting (~30 minutes). **No rule:** for the user, who decides
    whether it takes a slot (1106 at the earliest; since 2026-11-26 the queue's slots are 1066 the
    dwarfs' noise, 1106 the taper, 1146 the trolls' teacher at depth 5, so a value head would be
    ranked among them).
  - **To build** (2026-11-25, while 1006-1025 trains; the run script compiles the working tree before
    each segment, so it must compile then): the head's filters and units as model options (`value_filters`,
    `value_units`; the defaults today's, so every network loads as before), carried in vpnet.pb;
    `az_restructure copy=not_value` — everything but the value head copied and frozen, the value head
    new (or the source's, for the control and ReDo), kept by the held-out value loss; a ReDo tool
    (`az_redo`: the dormant hidden units re-initialised, the outputs tested equal to the source's on
    held-out positions); tests with controls (the copies exact; ReDo exact with its units changed; a wider
    head on a smoke buffer lowering its loss); the test as a step of the run script at the 1045 stop.
  - **Built 2026-11-26** (the user: tests first): `ModelConfig`'s `value_filters` and `value_units`
    (0: `nn_width`), in vpnet.pb as " value_head F U" only when they differ — so every earlier file and
    network is as before (`value_head_test`: the default line upstream's exactly, the wider head's
    shapes, its checkpoint bit for bit, folded channels-last within 1.5e-8 of plain, its learning, the
    control at a learning rate of 0); `CreateGraphDef`'s two new arguments; `az_restructure`'s
    `copy=not_value` (the trunk and policy head copied and frozen, a new head), `freeze=not_value`
    (with `copy=all`: the control A, and ReDo's D), `value_filters=`/`value_units=`, the best kept by
    the held-out value loss when only the value head learns, the copy and freeze tests then on the
    policies, the held-out value per side in every report, `positions_out=` (each held-out position's
    value, to pair the variants); `value_head_report.py` (each variant against A per side, paired by
    position, 95% intervals resampling chunks of 256 consecutive positions; "clearly better" if an
    interval lies below 0; `value_head_report_test`). `trainer_test.sh` part 27 runs the three modes
    on a smoke buffer. **Changed from the plan:** ReDo is `az_restructure`'s `redo=TAU` (the buffer and
    held-out positions are loaded there), not a tool `az_redo`; and its outputs are **not** the
    source's — zeroing a dormant unit's outgoing weights removes its small contribution (exactly
    nothing only for the dead units) — so its fatal test is that only the dormant units' incoming rows
    changed, their outgoing weights are zero, every other tensor is the source's bit for bit, and the
    outputs equal the source's with only those outgoing weights zeroed (no dormant unit: a note, the
    network unchanged). Learning rate 0.001 for all four (az_restructure's default; a fresh optimizer
    at the trainer's rate first damaged N161's head, 2026-10-17, and the best by the held-out loss
    keeps A at least R8's own), at most 4,000 batches, a report every 250, patience 4. At the 1045
    stop by `~/thud-runs/r8_run_2026-11-26.sh` (`value_head`: A and B at once, then C and D, the
    variants' dead and dormant units, the report, and the match if one fits clearly better).
  - **Read at the 1045 stop** (R8_1045 on `runR8_snap1045`, 435,200 positions to train on, 23,552 held
    out): R8's own head 0.00820 held out (dwarfs 0.00945, trolls 0.00722); **A**, its own head trained
    on, 0.00740 (0.00786, 0.00700) at 3,500 batches — the head fits 10% better (the dwarfs' 17%) just by
    training longer; **B**, a fresh head of the same size, 0.00830, clearly worse than A on both sides
    (+0.00086, +0.00047 to +0.00123; +0.00097, +0.00054 to +0.00154); **D**, ReDo at τ 0.1 (41 of 64
    hidden units re-initialised), 0.00750, level with A (+0.00001, −0.00023 to +0.00024; +0.00013,
    −0.00009 to +0.00036); **C**, the wide head, **collapsed** at 0.001 — its value constant from the
    first report (0.2597 held out, 250 batches; 67 of its 128 units dead), so it says nothing. The units
    die again whatever is done: 21 dead of 64 in A, 30 in B and 33 in D after training (a fresh head 0).
    No variant fits clearly better; the head's size is not what limits the fit as far as A, B and D
    show. **The wide head again** (the user agreed, 2026-11-27): at the 1065 stop A and C at 0.0003 and
    at 0.0001, compared within each rate (`~/thud-runs/r8_run_2026-11-27.sh`, `value_head_lr`; four runs
    at most 4,000 batches each, two at once, ~3 hours; their dead units, the report per rate, the match
    if C fits clearly better at either).
  - **Read at the 1065 stop** (R8_1065 on `runR8_snap1065`; R8's own head 0.00600 held out, dwarfs
    0.00631, trolls 0.00568): **at 0.0003 C collapsed again** (0.25140 held out, its best after 250
    batches; 77 of its 128 units dead), A 0.00560 (0.00628, 0.00498) at 1,500 batches; **at 0.0001 C
    level with A** — C 0.00570 at 3,500 batches against A's 0.00560 at 500, C − A dwarfs +0.00023
    (−0.00022 to +0.00071), trolls +0.00009 (−0.00021 to +0.00040) — and 81 of its 128 units dead (A's
    64: 16 dead, as R8's own). **C fits clearly better at neither rate: no match, no value-head slot**
    (Claude's call, 2026-11-28, flagged to the user): the wide head gains nothing where it trains at
    all, and the head trained on (A) again fits ~7% better than R8's own just by training longer.
- <a id="plan-uct-resweep"></a>**`uct_c` swept again, on R8_1105** (the detailed plan, 2026-11-29; the user
  asked for a new sweep "soon": at the stops 2 and 0.75 never differed beyond the noise, 765-925, and on
  the Elo chart R8_945 at 2 and at 0.75 overlap, 376 ± 164 against 459 ± 99 — read through other
  opponents, not head to head). **Why:** 0.75 was chosen on R8_705 (the 725 stop's sweep, *Search
  settings never tuned*), 400 steps ago; the best weight moves as the network grows (the user,
  2026-11-11). **When:** at the 1105 stop, after E2, before the segment to 1125, R8 held:
  `r8_run_2026-11-29c.sh` ends there through its stop file (`~/thud-runs/r8_run.stop`, read before
  each segment), and `~/thud-runs/swap_1105_2026-11-29.sh`, once it has, removes the file and starts
  `r8_run_2026-11-29d.sh`, which runs the sweep (`uct_sweep`) and then the segments from 1125. No
  sweep beside training (its cost to the trainer, CLAUDE.md). **What:**
  1. *Batch 1*, three matches at once at the stops' match setting (threads 40, batches of 16, 2
     inference threads, `OMP_NUM_THREADS=1`, bfloat16, 40 pairs, seed 3): R8_1105 against itself at
     the trainer's budget (`side_sims=400,200`), A at `uct_c` 0.5, 1 and 2, B at the run's 0.75 — the
     first pass's protocol (R8_705, 400/200, 40 pairs) with B at the run's own weight.
  2. *The targets offline* (as at the 725 stop): `az_teacher_vs_search` on R8_1105 and the run's last
     two steps' games, `uct_cs=0.35,0.5,1,1.5,2,3` — the trainer's own search and target at each
     weight — against the long search at 0.75 (4,000 simulations; 8,000 its stability); if batch 1's
     best weight (the highest pair margin) beat 0.75 (above 0), again against the long search at that
     weight, since each reference favours the candidates that search as it does.
  3. *Batch 2*, only if batch 1's best weight beat 0.75: that weight again at seed 4 (80 pairs pooled)
     and the next weight beyond it at seed 3 (0.35 beyond 0.5, 1.5 beyond 1, 3 beyond 2); beside them
     *the bridge* — R8_1105 at 2 against itself at 0.75 at the stops' protocol (100 simulations a side),
     the two weights head to head at the chart's budget, the match by which the chart rates R8_1105 at 2.
     Without batch 2, the bridge alone (~10 minutes).
  **The rule, fixed beforehand:** a weight is a candidate to replace 0.75 if over 80 pairs the pair
  margin's 95% interval lies above 0 and its target is no worse than 0.75's against every reference
  run — neither paired difference, the agreement or the mass on the reference's best, with its 95%
  interval wholly below 0; otherwise 0.75 stays. A candidate is a recipe change: the user decides, and
  where — the queue's next free slot is 1226 (1146 the trolls' teacher at depth 5, 1186 the planes) or
  in place of one of those. **Limits:** `az_match` searches each move afresh — no tree reuse and no
  surprise search, both on in the trainer — so the matches measure the weight at the nominal budget;
  and the result holds at 400/200: should 800/400 (E2) come in, the weight is due again. **Cost:** batch
  1 ~70-85 minutes (the 725 stop's three at once took 85; E2's matches at 1105 ran ~1,350 simulations/s
  each), the probe ~10-20, batch 2 with the bridge ~70: R8 held ~1.5 hours if 0.75 holds, ~3 if not. **Read 2026-11-30** (`r8_run_2026-11-29d.sh`; batch 1
  05:04-12:14, the standby 05:21-10:59 included; batch 2 and the bridge 12:28-14:47, 139 minutes at a CPU
  limit of ~40%): against 0.75, pair margins, **0.5 +3.65 (+0.86 to +6.44) at seed 3, +0.97 (−1.44 to
  +3.39) at seed 4, pooled +2.31 (+0.48 to +4.14) over 80 pairs**; 0.35 −0.05 (−2.69 to +2.59); 1 −5.67
  (−7.97 to −3.38); 2 −13.50 (−15.92 to −11.08), 1-1-38; the bridge (2 against 0.75 at 100 simulations)
  −9.80 (−12.72 to −6.88), 4-3-33 — head to head 2 is clearly worse at both budgets, whatever the chart's
  overlap. The targets at 0.5 (100 positions a side): against the long search at 0.75 the dwarfs agree
  0.755 against 0.785 (−0.030 ± 0.068), mass on its best +0.014 ± 0.015, the trolls' target agrees +0.007 ±
  0.087, mass +0.010 ± 0.016; against the long search at 0.5 the dwarfs +0.030 and +0.032, the trolls
  +0.070 and +0.018 — none wholly below 0; sharper (the dwarfs 6.8 → 5.8 effective moves, the trolls'
  target 18.3 → 16.4). **By the rule: 0.5 a candidate** — the user decides whether and where (Claude: yes,
  at 1226, the next free slot: in play the optimum still near 0.5, as on R8_705, but the gain small, ~2
  points a pair; what it does to learning only training shows, as the switch from 2 to 0.75 did at 765).
  R8 went on at 14:47 with 0.75.
  **4. The budget check** (the user, 2026-11-30, asking whether the result holds at the trainer's
  budget): the matches search every move afresh, while the trainer's searches start from the reused
  tree and some are deepened — at step 1105 the trolls' searches began with 1.40x their budget already
  in the tree on average (median 0.85x), the dwarfs' 0.42x (median 0.10x), and 13% and 22% of them
  were deepened — so the trainer's trees are ~1.5-2.5x the nominal 400/200. **What:** R8_1105 at 0.5
  against itself at 0.75 at `side_sims=800,400`, roughly the trainer's tree size, 80 pairs — seeds 3
  and 4, the openings of the 400/200 matches, so the budgets compare opening by opening — two matches
  at once at the stops' match setting. **When:** at the 1125 stop, after its reads, R8 held: the stop
  file ends `r8_run_2026-11-29d.sh` before the segment to 1145, and `swap_1125_2026-11-30.sh` then
  starts `r8_run_2026-11-30.sh`, which runs the check (`uct_budget`) and then the segments from 1145.
  ~2-2.5 hours at a CPU limit of 60-100%, ~4-5 at today's ~40%. **The rule, fixed beforehand**
  (Claude, flagged to the user): 0.5 stays a candidate, and Claude's recommendation yes at 1226, if
  the 80 pairs' mean margin at 800/400 is above 0 — the gain does not turn toward 0.75 at the
  trainer's tree size; at or below 0 the recommendation turns to no, 0.75 staying (a gain of ~2
  points that vanishes with a larger tree is not worth a recipe change); either way the user
  decides. Reported beside it: the change from 400/200 to 800/400 on the same openings, its 95%
  interval. **Read 2026-12-01** (19:15-21:34, two matches at once, 139 minutes at a CPU limit of
  ~70-100%): 0.5 against 0.75 at 800/400 **+1.77 (−0.03 to +3.58) over 80 pairs** (seed 3 +2.70, 24-5-11;
  seed 4 +0.85, 23-1-16); at 400/200 +2.31 (+0.48 to +4.14); the change on the same openings −0.54
  (−3.22 to +2.15), no sign of the gain shrinking with the tree. **By the rule 0.5 stays a candidate**:
  the switch at 1226 goes in as the user decided (step 5 (b)).
  **5. The switch: 0.5 from step 1146** (the user, 2026-12-01: "let's put 0.5 in at step 1226"; 2026-12-02,
  asked whether earlier made sense — Claude: yes, at 1146 in place of the trolls' teacher at depth 5,
  which no probe ever showed a gain for, while 0.5 has a measured one, and R8 level for three stops —
  "Lets do it"). **Built 2026-12-02** in `~/thud-runs/r8_run_2026-12-02.sh` (generated from
  `r8_run_2026-11-30.sh`, tested on stand-ins, swapped in at 01:31 while the trainer ran step 1130).
  **Set at the 1145 stop** (16:42 on 12-02: R8_1145 +2.33, −0.18 to +4.83, against R8_1125 at 0.75,
  the teacher:5 gates passed; the tripwire rebaselined, 13 effective moves and 221 plies on 1126-1145;
  R8's steps 1146-1165 the first at 0.5).
  **6. Swept again on R8_1465** (the detailed plan, 2026-12-15; the user agreed to Claude's proposal after
  the plateau tests found no gain — the weight last swept 360 steps and the tactical planes ago, while
  step 5's rule re-sweeps after every clear gain, ~100 steps — and asked to retest slightly larger
  weights too, "just to be safe"). **When:** at the 1465 stop, after its reads, before the segment to
  1485, R8 held: `~/thud-runs/swap_1465_2026-12-15.sh` creates the stop file, so that
  `r8_run_2026-12-13.sh` ends before the segment to 1485, then removes it and starts
  `r8_run_2026-12-15.sh` (START 1465, ENDS 1485-1565), which runs the sweep (`resweep`) and then the
  segments. **What:** (1) *batch 1*, four matches at once at the stops' match setting (40 pairs, seed 3,
  `side_sims=400,200`): R8_1465 at `uct_c` **0.25, 0.35, 0.65 and 0.75** (A) against itself at the run's
  0.5 (B); (2) *the targets offline*: `az_teacher_vs_search` on R8_1465 and the run's last two steps'
  games, `uct_cs=0.15,0.25,0.35,0.5,0.65,0.75,1`, against the long search at 0.5 (4,000 simulations; 8,000
  its stability), and if batch 1's best beat 0.5 (its mean above 0) again against the long search at that
  weight; (3) *batch 2*, only then: the best at seed 4 (80 pairs pooled), and beside it the next weight
  beyond it when the best is an end of the range (0.15 beyond 0.25, 1 beyond 0.75); no bridge (the stops
  have been at 0.5 alone since 1245). **The rule, fixed beforehand**, as before with 0.5 as the base: a
  weight is a candidate if over 80 pairs the pair margin's 95% interval lies above 0 and its target is no
  worse than 0.5's against every reference run (neither paired difference, the agreement or the mass on
  the reference's best, wholly below 0, for either side); otherwise 0.5 stays. (4) *The budget check*,
  only for a candidate (the best by its margin if several), at once as step 4 did: it against 0.5 at
  `side_sims=800,400`, seeds 3 and 4, two matches at once — it stays a candidate if the 80 pairs' mean
  is above 0. A candidate is a recipe change: the user decides (SPACING: the last change at 1286).
  **Cost:** batch 1 ~100-120 minutes (three at once took 70-85 at 1105), the probe ~15-25: R8 held ~2-2.5
  hours if 0.5 stays; with batch 2 (~70) and the budget check (~140) ~5-6. **Limits** as step 1's: the
  matches search each move afresh (no tree reuse, no surprise search; step 4 for the tree's size).
  **Built as planned, 2026-12-15** (`resweep` in `r8_run_2026-12-15.sh`, its functions the 1105 sweep's
  with the base and the weights as parameters; nothing left out): tested on the 1105 sweep's own files at
  base 0.75 (the points, the rule's report — candidate 0.5 — and the budget check's report reproduced
  exactly) and with stand-ins for the matches and the probe — no weight beating 0.5 (no batch 2, "0.5
  stays"), a gain at 0.35 (batch 2 at seed 4, the probe at 0.35, a candidate, the budget check), at 0.75
  (1 beyond it too), a gain whose dwarf target is worse (no candidate, the note), and a rerun (nothing
  repeated); `swap_1465_2026-12-15.sh` tested on dummy copies (the swap; the copy ending without its
  stop-file line starts nothing). Started 16:10 on 12-15, the stop file set.
  **Result (2026-12-16, R8 held 04:05-07:36):** against 0.5, pair margins — 0.25 −0.33 (−2.56 to +1.91,
  40 pairs), **0.35 +1.20 (−0.01 to +2.41, 80 pairs**: batch 1's best at +0.83, then seed 4), 0.65 −2.80
  (−4.86 to −0.74), 0.75 −2.58 (−4.14 to −1.00); 0.35's targets no worse than 0.5's under both references,
  the trolls' closer (paired, 100 positions a side — against the long search at 0.5: the dwarfs' agreement
  +0.000 ± 0.039, mass on its best +0.017 ± 0.012; the trolls' target +0.060 ± 0.067 and +0.038 ± 0.015; at
  0.35: the dwarfs +0.025 ± 0.045 and +0.019 ± 0.012, the trolls +0.055 ± 0.065 and +0.024 ± 0.009; corrected
  2026-12-16 — first written here as "no closer", a misreading of the run's own lines). **By the rule 0.5
  stays** (0.35's interval touches 0; its targets would have passed); the larger weights are clearly worse,
  0.25 level — the optimum still near 0.5, perhaps a little below it. No budget check (no candidate).

  **7. The 0.35 confirmation** (the user, 2026-12-16: be more certain whether 0.35 beats 0.5, on more pairs
  than first proposed). **When:** at the 1485 stop, after its reads, before the segment to 1505, R8 held:
  `~/thud-runs/swap_1485_2026-12-16.sh` (started 12:57 on 12-16) sets the stop file, so that
  `r8_run_2026-12-15.sh` ends before the segment to 1505, then starts `r8_run_2026-12-16.sh` (START 1485,
  ENDS 1505-1585), whose `confirm` runs it and then the segments. **What:** R8_1465 (the re-sweep's network,
  so that its pairs pool) at 0.35 (A) against itself at 0.5 (B), 400/200, 40 pairs at each of seeds 5-12 —
  **320 fresh pairs**, four matches at once (~4.5 hours). **The rule, fixed beforehand:** 0.35 is a
  candidate if the pooled 400 pairs (these and the re-sweep's at seeds 3 and 4) have their 95% interval
  above 0 **and** the fresh 320's mean is above 0 (0.35 was picked as the best of four at seed 3: the fresh
  pairs carry no selection); its targets passed at step 6. At 400 pairs the interval is about ±0.55 (the
  pairs' spread ~5.5): a true gain of one point passes ~95% of the time, of 0.7 ~70%. Then, for a
  candidate, **the budget check** as step 4's (it against 0.5 at 800/400, seeds 3 and 4, 80 pairs, ~2.3
  hours; a candidate still if their mean is above 0). A candidate is a recipe change: the user decides
  (SPACING: the last change at 1286). R8 held ~4.5 hours, ~7 with the budget check. **Built 2026-12-16**
  (`confirm` and `confirm_report` in `r8_run_2026-12-16.sh`; `mains()` there also true where no Windows is,
  A2): tested on stand-in matches — a clear gain (a candidate, the budget check run), none (0.5 stays, no
  budget check), a failed match (no reading), a rerun (nothing repeated), the pooled interval above 0 with
  the fresh mean below it (0.5 stays: the fresh condition alone), and the re-sweep's own 80 pairs read as
  +1.20 (−0.01 to +2.41), as at step 6; the swap tested on dummy copies (the swap; the old copy ending
  without its stop-file line starts nothing). **Result (2026-12-17, R8 held 00:07-05:55): 0.5 stays.** At
  400/200 0.35 passed: the fresh 320 +0.77 (+0.07 to +1.47; seeds 5-12 +0.72, +2.45, −0.55, +1.18, −0.15,
  +1.32, +0.93, +0.28), pooled with the re-sweep's 80 +0.86 (+0.25 to +1.47) — a candidate. **The budget
  check failed**: at 800/400 −0.15 (−1.58 to +1.28; seed 3 −1.60, seed 4 +1.30), the change from 400/200 on
  the same openings −1.35 (−3.01 to +0.31) — the gain does not hold at the trainer's tree size (its trees,
  with tree reuse, larger than 400/200's), so by the rule 0.5 stays. 0.35 plays slightly better than 0.5 in
  small searches only; worth sweeping again on the GPU, where training arms test what a weight does to
  learning (#plan-gpu-sweeps).
  (a) **The step:** the 1145 stop's queue (`queue_after_e1`, after the taper's branch, SPACING after
  1106) sets `uct_c=0.5` in config.json, gated as every step (`recipe_step_2026-11-16.py`: no loss
  against R8_1125 at 0.75, the teacher:5 gates); R8's steps 1146 on train at it; nothing else in the
  recipe changes with it. Refused by its gates, it comes up again at the next stop. (b) **The budget
  check was the test** (read 2026-12-01, step 4: +1.77 at 800/400, above 0), so it goes in as decided.
  (c) **The stops at both weights — built smaller than first planned:** at a stop whose network
  trained at 0.5 (learner.jsonl's config; from 1165), after the 0.75 round, `uct05_round`: the same
  network matches at 0.5 — the previous network and the ladder's two rungs of the 0.75 round, seed 3,
  so the two weights compare opening by opening — and **the bridge**, R8_END at 0.5 against itself at
  0.75, which joins the players at 0.5 to the chart; four at once (~45 minutes); then the teacher
  against the search with its long search at 0.5 (`_ref0.5`, ~7 minutes). Not at 0.5: hexparrot:3 and
  the finer teacher:5 and 6 (40-0 sweeps, nothing for the fit; their gates compare against N161's
  games at 0.75). The 0.75 round stays the gates', the ladder's, the plateau rule's and the recipe
  steps' (`EVAL_UCT_C`) through the 1225 stop — the user, 2026-12-03: 0.5 alone from the 1245 stop, (g). (d) **The Elo fit** takes 0.5 since 2026-12-02 (`WEIGHTS`; a
  network at 0.5 the player `NAME@0.5`; `elo_ratings_test` case 6, failing on the old fit); the
  chart page (its code the database document `files/index.html`) draws 0.5 as a series of its own
  since 2026-12-02 (version 6; before, every weight but 2 was one series, so 0.5 would have joined
  the 0.75 line). (e) **The tripwire's
  baseline**: 0.5 narrows the dwarfs' targets on purpose (6.8 → 5.8 effective moves at R8_1105), and
  the tripwire stops the trainer at a breadth below 15% of its baseline (36 moves, R8's steps 786-805,
  at 0.75; 11-15 at steps 1106-1125) or below 35% with the margin 5 points down — rebaselined when the
  step is set (`tripwire_rebaseline`: the running one ended by PID, a new one watching from 1146 with
  its breadth and length baselines steps 1126-1145, the margin's still 926-945), so that the intended
  narrowing does not read as a collapse while a real one still does. The run scripts' start-up block
  still starts it with the old baseline when none runs: the next copy's to change. (f) **What to
  watch** (the switch from 2 to 0.75 showed its effect on learning only in training, at 765): the
  match against the previous network at 1165 and 1185 at both weights, the dwarfs' prior breadth and
  their margin against the opponent, the targets' KL against the teacher. **The queue after it:**
  the opponent's cut 0.1 → 0 at 1186 with the memory limit 256 MB, the planes' optimizer test at the 1205 stop and the
  planes at 1226 on its "ok" (`r8_run_2026-12-03b.sh`, [#plan-planes-optimizer](#plan-planes-optimizer)), the stops at 0.5 alone from 1245 ((g), `r8_run_2026-12-03c.sh`); the trolls' teacher at depth 5 out of the queue, parked (the user,
  2026-12-02: kept for later, not dropped; its cost now ~1-3% of a step after the alpha-beta speed-ups, against
  15-20% before; no gain in three probes); the opponent's taper 0.1 → 0, its rule met at 1125 and 1145 —
  queued at 1186 ([#plan-opponent-taper](#plan-opponent-taper), step 4).
  (g) **The stops at 0.5 alone from the 1245 stop** (the user, 2026-12-03: "we can switch to 0.5
  only" — the 1225 stop the last at both weights; so far one stop at both, 1165: +0.57 at 0.75,
  −1.10 at 0.5, within each other's noise). As the move from 2 to 0.75 at 1005: every match at 0.5 —
  the previous network, the ladder's rungs, hexparrot:3, the finer teacher:5 and the deeper teachers —
  the gates (`recipe_step --uct 0.5`, its 0.5 match through `--match-file`; the regression gates
  against N161's games at 0.5, the teacher:5 gates against R8_665's and the previous network's at 0.5),
  the ladder, the plateau rule and the teacher against the search's reference (the judge's too) at
  0.5; no round at 0.75, no bridge. The anchors replayed at 0.5 once, before the 1245 stop's round
  (`anchors_05`, two at once: N161 against hexparrot:3, R8_665 then R8_1225 against the finer
  teacher:5, seed 1 — R8_1225's own teacher:5 match was at 0.75). Not moved: the capture probes
  (their own settings, `az_capture_choice`'s `uct_c` 0.75 — a series); the dwarfs' watch compares the
  1245 reading at 0.5 with the median of three at 0.75, as it mixed 2 and 0.75 at 965. The Elo chart
  goes on with the 0.5 players, joined by the bridges of 1165-1225. Built in
  `~/thud-runs/r8_run_2026-12-03c.sh` (`EVAL05_FROM`, `eval_weight`, `anchors_05`; the judge also
  reads the probe's reference at 0.5), tested on stand-ins (`eval_weight` with its control; the 1225
  stop's round at 0.75 with the round at 0.5 after it, the 1245 stop's at 0.5 alone with the anchors
  first, once — the control, an anchor's file removed, plays them again; `recipe_step` and its
  gate-only copy read the 0.5 match with `--uct 0.5`, the 0.75 one with `--uct 0.75` — on the 1165
  stop's files, read-only; the judge's long search at the stop's weight), swapped in at 16:41 while
  the trainer ran step 1177.
- <a id="plan-mcts-equal-time"></a>**Pure MCTS at equal compute** (the user, 2026-11-30: how does our
  search compare with plain UCT given the same CPU — perhaps a baseline stronger than the fixed ones?).
  **The exchange rate:** our search at the trainer's setting 3,359 simulations/s on the whole machine
  (64 searches at once, 2026-11-11, R8_705, the same 64x4 network), ~336 a core; OpenSpiel's MCTS with
  random rollouts ~3,500 a core (Phase 5), ~35,000 on 10 cores (10 games at once kept ~3,570 each) —
  ~10x, ~9x at equal CPU limits. Both are machine-wide rates with many games at once: a search of
  ours is one of 64 sharing the machine, not one search on every core, so 400 of our simulations
  (~1.2 core-seconds) buy ~4,000 of plain UCT's (~1.1), not 40,000. **What:** R8_1105 at 400/200 and
  `uct_c` 0.75 against `mcts:4000` (`az_match`, OpenSpiel's MCTSBot as the trainer's evaluator set it
  up: UCT at 2, one rollout, the solver), 40 pairs, seed 1, threads 40, 2 inference threads,
  `OMP_NUM_THREADS=1` — equal CPU against our dwarfs, twice ours against our trolls (one budget for
  both of its sides): generous to it. Alone, so that each side's seconds a move (wall clock, logged
  per pair) roughly compare. Left out of the Elo fit (it skips `side_sims`). **When:** at the 1125
  stop's hold, after the budget check (`mcts_baseline` in `r8_run_2026-11-30.sh`), ~30-40 minutes at a
  CPU limit near 100%, ~70-90 at ~40%. **Expected (Claude):** a rout — R8 beats the finer teacher:6 by
  +21 and hexparrot:3 by ~+49, while in October G'64, which lost to alpha-beta at depth 1 by −28, won
  its one pair against MCTS-300 by +20; plain UCT spends ~10 visits on each of the dwarfs' 330-470
  moves at 4,000 and its rollouts almost never hurl (Phase 5). No decision rides on it: a data point;
  `mcts:40000` (~10x the CPU, ~3-8 hours, ~200-400 MB of tree a thread) only if 4,000 comes close. **On the
  Elo chart** (the user, 2026-11-30): an isolated dot, outside the fit (which skips `side_sims`) —
  R8_1105@0.75's rating minus the match's gap, 400·log10 of the pairs' odds (a drawn pair half each;
  after a 40-0 sweep only a bound, the gap at least ~444 at 95%), marked as such. R8 played at 400/200,
  the chart rates it at 100, so the dot sits too low by R8's gain from 100 to 400/200, not measured. **And at
  the chart's protocol** (the user, 2026-11-30, Claude's proposal): R8_1105 at 100 simulations and 0.75
  against `mcts:1000` — equal compute for both sides — 40 pairs, seed 1, alone after the 400/200 match
  (~10 minutes near 100%, ~25 at ~40%); the Elo fit takes it in as it does hexparrot (tested: a stand-in
  of it used, the 400/200 one skipped), a proper dot, joined to R8_1105@0.75.
  **Read 2026-12-01** (`r8_run_2026-11-30.sh`, after the budget check): at 400/200 against `mcts:4000`
  **R8_1105 +60.88 a pair (+60.29 to +61.46), 40-0-0**, as the dwarfs +29.07, as the trolls +31.80, in 18
  minutes; at 100 against `mcts:1000` **+61.15 (+60.45 to +61.85), 40-0-0**, +29.23 and +31.93, in 6 —
  both near the largest margin a game allows, so the budget made no difference to the outcome. The
  match's seconds a move (R8 6.03 and 2.27, MCTS 0.58 and 0.15) are wall clock, not compute: R8's 40
  searches queued for a network with 2 inference threads at `OMP_NUM_THREADS=1`, the machine 20-67%
  busy (`cpu_limit.log`). Counted in CPU, roughly (the use sampled once a minute): MCTS ~0.58
  core-seconds a move (one thread a search, the machine never full), R8 ~0.4-0.5 (~1,800 simulations/s
  on ~2-2.5 cores) — so MCTS had at least R8's compute, not less; its rollouts ran ~6,900 simulations/s
  a core in these games (short: R8's trolls cleared the board early), against the ~3,500 of the
  opening the exchange rate assumed. On the Elo chart (v14, 2026-12-02): `mcts:1000` −913 ± 1,963 —
  after a sweep its place is the prior's, the data saying only "far below R8_1105@0.75" (one-sided,
  at least ~440); the 400/200 match an isolated row beside it at the same gap (`mcts:4000 (against
  R8_1105 at 400/200; outside the fit)`), as both are 40-0 sweeps. **Not drawn at first:** the page draws
  no reference players (hexparrot is a note under the chart), so neither row showed; since 2026-12-02
  (page version 6) one marker at step 1105 on the chart's bottom edge, "pure MCTS, 40–0, far below",
  and a note under the chart with the bound and the prior's value.
- <a id="plan-plateau-rate"></a>**The gain rate: has R8 plateaued?** (the detailed plan, 2026-12-07; the
  user asked whether R8 had plateaued, how we measure it and whether a probe exists). **Why:** the
  plateau rule (above, *the plateau rule*) asks whether one 40-pair match against the previous network
  shows a clear gain; its 95% interval is ~±3 points a pair, so it sees gains of ~3 a segment and
  more, and "no clear gain" is not "clearly no gain" — from 1085 to 1265 it read no clear gain at
  nearly every stop while R8 gained +12.5 over R8_1065 (at 0.5). **The measurement**
  (`thud/experiments/plateau_rate.py`, tested by `plateau_rate_test.py`): every match between two of
  the run's networks at one `uct_c` (the previous network's and the ladder's rungs') in one weighted
  least-squares fit — the networks of the last 100 steps on a line, rate x (step − END) / 20, each
  rung outside the window its own free rating; each match weighted by 1/SE² (its interval's
  half-width over Student's t, as `az_match` computes it); the SE scaled up by √(χ²/dof) when the
  matches scatter more than their SEs say; Student's t on the fit's degrees of freedom. **Verdicts:**
  *climbing*, the interval's low end above 0; *flat*, its high end below +0.5 a segment (a gain worth
  having: an equivalence test); else *unclear*. The test: the rate exact without noise; at the stops'
  noise (SE 1.4 a match) the interval covering a rate of 1 in 96.8% of 400 fits; at rate 0
  *climbing* in 0.3%, at rate 2 in 100%; at rate 0 *flat* in 52% of fits at the stops' noise (so a
  true plateau takes a stop or two to read flat), in 98.5% at SE 0.1; one network 5 points off the line
  raising χ²/dof to 3.3 and the SE 1.8x. Caveat: the stops' matches share their openings (seed 1), so
  their errors are not quite independent. **First readings** (2026-12-07): at 0.5 to 1265 **+0.80 a
  segment (+0.38 to +1.23): climbing**; at 0.75 the rate fell steadily — +6.43 to 1065, +2.83 to 1105,
  +1.74 to 1145, +0.99 to 1165, +0.68 / +0.83 to 1185 / 1205, +0.49 (−0.02 to +0.99) to 1225; a 60-step
  window too noisy (SE ~0.76). **At every stop from 1285** (`~/thud-runs/r8_run_2026-12-07b.sh`,
  `rate_and_planes`): logged, the fit in `runR8_eval/plateau_rate_R8_END.json`. The plateau rule's
  match against the previous network stays (it alone runs E2 again, which has run its two times).
  **The tactical planes' uptake, beside it** (the user, 2026-12-07: before a drastic change — growth,
  shrink and perturb — let enough steps pass that the 12 planes have surely taken effect; Claude: at
  least 60 steps, to the 1305 stop, then by a measurement): `az_input_plane_trace` (extended
  2026-12-07: the 12 planes' weights apart from the 50's, and the outputs' movement with the 12 alone
  zeroed; controls — at 1245, widened exactly, the 12 read 0 and the 50's readings equal the original
  56-input network's in `runR8_56`) on R8_END−40, R8_END−20 and R8_END on the same positions (the
  segment's last games), appended to `runR8_eval/plane_trace_R8.jsonl`. **The rule** (fixed
  2026-12-07): **levelled when the 12 planes' policy effect rose by less than 10% over each of the last
  two segments**; growth or shrink and perturb not before the 1305 stop, and then only once levelled —
  at the latest decided at the 1345 stop (100 steps), since nothing promises it flattens — **changed
  2026-12-10** (the user: wait with growth until sustained stagnation): no deadline; growth, shrink and
  perturb wait for **sustained stagnation — the gain rate's estimate below +0.5 a segment and not
  *climbing*, at three stops in a row (60 steps)** (Claude's reading, for the user's veto: at a true
  plateau each stop meets it ~97% of the time, at today's +0.93 almost never) — and for the uptake to
  level; read at every stop from the logged rates. **Changed 2026-12-12** (the user: wait longer before
  counting the planes as levelled, "maybe 3 or 4 stops under 10%"; Claude chose 3, for the user's veto —
  the gain rate's three stops, so both conditions span the same 60 steps): **levelled when each stop's
  latest rise (END−20 → END, on its own positions) is below 10% at three stops in a row** — the first
  such stop 1385 (+4%), so 1425 at the earliest; one or two readings say little, as the rises jump around
  (the stops' latest rises from 1285: +35%, +23%, +10%, +3%, +16%, +4% — 1345's +3% was followed by
  1365's +16%). **At 1425 the planes count as levelled** (the latest rises +4%, +5%, +2% at 1385,
  1405, 1425) and the gain rate meets stagnation at two stops in a row (+0.32, −0.18 to +0.82, unclear, at
  1405; −0.12, −0.52 to +0.27, flat, at 1425; +0.72 climbing at 1385): **at 1445 +0.02 (−0.38
  to +0.41), flat, and the planes' latest rise −1%: both of growth's conditions hold** (2026-12-14) — the
  user decides on growth, with [the plateau tests](#plan-plateau-tests)' capacity test — **which found no
  gain** (2026-12-15: 64 x 6 level with the plain network, 96 x 4 below it).
  `r8_run_2026-12-11.sh`, which makes the 1445 stop, logs the old rule's word ("LEVELLED (both below
  10%)" when a stop's two rises are both below 10%): Claude reads both conditions from the logged rates.
  The next copy, `r8_run_2026-12-13.sh` (written 2026-12-13, started 2026-12-15 after the plateau tests, from the
  1465 stop), logs the new rule and both conditions on one line, "growth's conditions". Each stop measures the three networks on
  its own positions, so a stop's rises are its own (the 1305 stop read 1285 → 1305 +23%, the 1325 stop
  +20%). **First
  readings** (2026-12-07, on the 882 positions of the actors' last games): the policy moved by the 12
  zeroed 2.2% at 1246, 2.8% at 1256, 3.3% at 1265, 4.0% at 1274 — still rising (the 50 planes' ~60%);
  the value 0.004 → 0.009; the weights' mean size 0.088 → 0.140, the capture-safe landings (0.25), the
  capture-costly ones (0.20) and the fork a move ahead (0.19) fastest.
- <a id="plan-plateau-tests"></a>**The plateau tests in R8's pause after 1445** (the detailed plan, 2026-12-13;
  the user: pause after the 1445 stop and think how R8 goes on; the order theirs — doubling first, shrink
  and perturb second, the extended capacity test third). R8 flat at 1405-1425 (the gain rate +0.32, then
  −0.12; three level matches against the previous network), the planes levelled; R8_1425 fits random
  targets ~3.4x worse than a fresh network (2.02 against 0.59), 22 dead channels in the heads; 800/400 gave
  no clear gain at the 1105 plateau. Three causes, three fixes: the targets (the search) — doubling; lost
  plasticity — shrink and perturb, free in step time; too small a network — growth, 1.3-1.9x a step. One
  queue, `~/thud-runs/plateau_tests_2026-12-13.sh`, started detached, waiting for `r8_run_2026-12-11.sh`
  to end after the 1445 stop; nothing else runs meanwhile.
  1. **Doubling: E2 again** on R8_1445 ([E2](#plan-surprise-search), as at 1045 and 1105): `az_relabel`
     chains `now` (400/200, the surprise selection to 800/400) and `double` (800/400, to 1600/800) on 150
     of the segment's games, R8_1445 trained on each (128 batches, its own optimizer), 162 pairs in three
     matches of 54 (seeds 3-5) at 400/200 — at `uct_c` 0.5, the run's weight (E2's matches were at 0.75,
     then the run's). Read: double against now, its 95% interval; above 0 — 800/400 gains at equal steps,
     which at a plateau (400/200 gaining ~0) is progress at twice a step's time (~25 hours a segment
     here): the user decides. ~6 hours.
  2. **Shrink and perturb** on R8_1425 (Ash and Adams, "On warm-starting neural network training",
     NeurIPS 2020: the weights shrunk, noise added; here in the form later deep-RL work uses, every
     parameter interpolated toward a fresh initialisation, θ ← α θ + (1 − α) θ₀, the batch norms'
     running statistics kept — training mode renews them): `az_grow shrink=α` (built 2026-12-13: a fresh
     network of the source's or the grown size, seeded, as θ₀; on R8_1425 at α 0.8, 50 parameters
     interpolated, 33 buffers kept, the same seed the same network, another seed another;
     `trainer_test.sh` 3b). Its outputs in evaluation mode then differ from the source's by up to 0.75 in
     value even at α 0.8 — the batch norms' stored statistics stale (each layer's activations ~α as
     large, compounding through the stored normalisation), not the knowledge: training mode renews them
     within ~30 batches, so the held-out readings at batch 0 mean nothing for the shrunk arms; before a
     shrunk network went into R8's self-play its running statistics would be recomputed first (to be
     built then: `az_batch_norm_convert` keeps the stale function by design). Arms: **plain** (R8_1425), **sp0.8** and
     **sp0.5** (α the share kept: a mild and a strong setting, Claude's choice, accepted by the user with the 640
     batches and the matches' `uct_c` 0.5, 2026-12-13). (a) The plasticity test
     on each before training (`az_plasticity`, 700 batches, as the stops' monitor; a fresh network of
     width 64 the scale): does it fit random targets like a fresh network again? (b) Each trained alike
     from its start on **the 1445 snapshot** — the 1426-1445 positions, which R8_1425 never learnt, what
     the trainer learnt next — with `az_restructure copy=all freeze=none`, learning rate 0.0001 (R8's), a
     fresh Adam for every arm with a warmup of 100 batches (the grown arms cannot keep the source's
     optimizer, so none does; a fresh Adam unwarmed first damages a network, N161 2026-10-17), batches of
     1,024, 640 batches (half a segment's learning), `keep=every` with `eval_every=80`: the held-out
     losses per side (every 20th block of 1,024 positions) along the way. (c) Each trained arm against
     the trained plain one, 80 pairs at 400/200, `uct_c` 0.5, seed 6. **Read, fixed now**: an arm *learns
     better* when its held-out policy loss at 640 batches is below plain's by more than 0.005 (about twice
     the seeds' spread of the 2026-10-29 buffer test, 0.0027) or its match's interval lies above 0; the
     best arm by the match (the held-out loss on a tie) goes to test 3. ~3 hours.
  3. **The extended capacity test** (agreed 2026-11-13, Grow the network, *Levers still open*, with test
     2's arms reused): R8_1425 grown by `az_grow` to **64 x 6** and **96 x 4** (noise 0.01 on the new
     channels, so that copies part), trained exactly as in test 2 (b), each against the trained plain
     arm and the best shrink-and-perturb arm, 80 pairs at 400/200, seed 6. Read as test 2, and per
     compute: a grown network's gain must outweigh its step cost (64 x 6 ~1.3x, 96 x 4 ~1.9x) — the user
     decides. ~2-3 hours.
  **Reading the three together** (the user decides on each change; one at a time, 40 steps apart):
  doubling gains, the network tests not — 800/400; a network test gains, doubling not — that fix, and
  doubling perhaps again on the fixed network; both — one at a time; neither — the targets themselves
  are the limit, and the exploiter's trigger is met (*Deferred decisions*, 2026-11-14). The tests run
  offline on fixed buffers: they cannot show self-play's loop, and equal simulations ignore a larger
  network's slower search — a filter for the next segment's recipe, not its verdict.
  **Built as planned, 2026-12-13** (every step above, nothing left out), and tested at smoke size
  (`SMOKE=1 SMOKE_OUT=DIR`: R8_1425 and its own snapshot, 2 games, 4 batches, 1 pair a match, beside R8
  in the idle class). The smoke's first pass found five faults, all fixed before the start: the
  arms' trainings and the plasticity test refused the snapshot at the smoke's smaller `buffer_size`
  (the file's own size needed, 458,752); a log line's quoting broke in Python; the matches' and
  trainings' exit statuses were logged wrong (`$?` read after a `$(basename ...)` in the same line —
  a crashed match logged "exit 0"); and at smoke size the chains' 184 positions all fell into
  `az_restructure`'s held-out block, which then crashed on an empty training set (exit 139; at full
  size ~30,000 positions — the smoke now trains E2's arms on the snapshot instead; the crash itself, a
  missing check in `az_restructure`, to be fixed). **Memory**: one arm trained on the full snapshot
  peaks at 3.4 GB, so test 2's three at once need ~10.3 GB (the guard waits for 11,000 MB available;
  ~13,400 with R8 stopped) and test 3's two ~8 GB (9,000); at smoke size, beside R8's trainer, every
  training runs alone. E2's chains peaked at 4.4-4.8 GB at 1045 and 1105.
  **Results** (11:12 on 12-14 to 11:42 on 12-15, 1,470 minutes with the user's pause and two standbys;
  pair margins, 95% intervals, 400/200, `uct_c` 0.5): **1. doubling**: double against now −0.14 (−1.21
  to +0.93, 162 pairs), no gain (the chains 3.2 hours, 5.1 GB at most). **2. shrink and perturb**: sp0.8
  against plain −4.19 (−5.58 to −2.79), sp0.5 −16.66 (−18.23 to −15.10); held out at 640 batches, the
  policy loss plain 2.1800, sp0.8 2.2064, sp0.5 2.3808; the plasticity test before training plain 1.849,
  sp0.8 2.031, sp0.5 2.225 (a fresh 64 x 4 0.612) — the perturbation did not restore plasticity; neither
  learns better. **3. capacity**: 64 x 6 against plain +0.69 (−0.64 to +2.02), against sp0.8 +3.31 (+1.78
  to +4.85); 96 x 4 against plain −1.84 (−3.24 to −0.44), against sp0.8 +2.24 (+0.82 to +3.66); held out,
  64 x 6 2.1805, 96 x 4 2.1898 against plain's 2.1800 — neither learns better, and neither earns its
  step cost (1.3x, 1.9x). **Together: neither doubling nor a network test gains** — by the joint
  reading, the targets themselves are the limit. The exploiter's trigger (a) (*Deferred decisions*,
  2026-11-14: three stops in a row without a significant gain over the previous network, after the
  capacity test) is not met to the letter: 1405 and 1425 were level, but R8_1445 beat R8_1425 (+2.15,
  +0.21 to +4.09); the gain rate, the better measure, is flat (+0.02 at 1445). The limits as planned:
  640 batches on a fixed buffer (a larger network may need longer to use its room), equal simulations.
  **R8 resumed unchanged at 12:42 on 12-15** (Claude, the user's veto open; nothing tested beat the
  recipe): `r8_run_2026-12-13.sh`, START 1445, ENDS 1465-1545; how it goes on is the user's decision.
  **The exploiter deferred to the end of R8's training** (the user, 2026-12-15; the decision log).
- <a id="plan-trolls-taper"></a>**The trolls' teacher's taper** (the detailed plan, 2026-12-07; the user
  asked when it tapers; agreed beforehand: a step at the 40-step spacing if the probe supports it,
  not drastic). **Where it stands:** the trolls' teacher at weight 0.3 (depth 4) from step 666 to 1285; the
  dwarfs' at 0 since 946 (their taper's rules: `~/thud-runs/taper_845_2026-11-16.py`,
  `taper_check_2026-11-18.py`, in *The teacher's taper* row). **The readings** (the stops' teacher
  against the search, the long search at the stop's `uct_c`, the trolls' rows): the target at 0.3
  closer to the long search than the visits alone at every stop since 1105 (by 0.018-0.056) — the
  teacher still helps; the closest of 0.1-0.4 against 4,000 simulations 0.3 at 1165, 1205 and 1245,
  0.2 by a hair at 1265 (0.3003 against 0.3034); against 8,000 0.3 at 1165 and 1205, 0.2 at 1225 and
  1265 (0.3517 against 0.3560), level at 1245 — the closest weight drifting from 0.3 to 0.2. **The
  rule** (`~/thud-runs/trolls_taper_check_2026-12-07.py`, fixed before 1285's reading, the 11-18
  rule's shape): at stop END the step W → W − 0.1 if (1) the target at W − 0.1 (the visits alone for
  the step to 0) comes at least as close to the long search as today's at both references (4,000 and
  8,000) at this stop and the one before — a single reading's edge, ~0.003-0.004, is inside what the
  stops scatter; (2) the trolls' prior no sharper than their targets at the stop; (3) the trolls'
  self-play margin less than 5 points below the tripwire's baseline (the dwarfs' less than 5 above);
  the step gated as every step (no loss against the previous network, the teacher:5 gates), SPACING
  (40) after the last change. Tested 2026-12-07: on the real readings at 1265 not all four (1245
  favoured 0.3); with 1265's readings as both stops (the control) the step; a stop not read, no step;
  the step to 0 at W = 0.1 compares the visits. **In the queue** (`r8_run_2026-12-07b.sh`,
  `queue_after_e1`, after the planes): asked at every stop while the trolls' weight is above 0 — the
  first at 1285 (from 1286 if it holds), each later step 40 steps on at the earliest. **At 1285 all
  three held: 0.3 → 0.2 from step 1286** (2026-12-08; the edge at 1285 tiny, 0.0003 and 0.0007 — the
  rule asks for no margin, as the dwarfs' did). **At 1305 kept**: R8_1305 above R8_1285 (+1.73, +0.07 to
  +3.38); 0.1 farther than 0.2 at both references (0.2688 against 0.2656, 0.3184 against 0.3129), so no
  step at 1325; 1345 at the earliest. **At 1325 no step**: 0.1 closer at 4,000 (0.2418 against 0.2434) but
  not at 8,000 (0.2818 against 0.2808), and the rule asks for two stops in a row — so 1365 at the
  earliest (1345 and 1365 both). **At 1345 no step** again: closer at 4,000 (0.2720 against 0.2733), not at
  8,000 (0.3150 against 0.3085) — 1385 at the earliest. The trolls' capture probe at 1305-1345 the
  lowest since 1105 (the prior at depth 6 85.6%, 86.6%, 82.5% against 86.6-91.8% at 1105-1285, the same
  97 frozen positions): watched; not one of the rule's conditions. **At 1365 no step**: 0.1 farther at both
  references (0.2795 against 0.2791, 0.3351 against 0.3314) — 1405 at the earliest; the capture probe
  back inside the earlier range (the prior 88.2% at depth 4, 85.6% at depth 6). **At 1385 no step**: 0.1
  farther at both references again (0.2342 against 0.2318, 0.2836 against 0.2783), the trolls' prior no
  sharper than their targets (2.6055 against 2.4188 nats) — 1425 at the earliest (1405 and 1425 both); the
  capture probe 86.6% and 84.5% (the prior, depths 4 and 6). **At 1405 no step**: 0.1 closer at both
  references on R8_1405's targets (0.2544 against 0.2605, 0.3030 against 0.3050), but not at 1385. **At
  1425 no step**: closer at 4,000 (0.2524 against 0.2557), not at 8,000 (0.2929 against 0.2889) — 1465 at
  the earliest (1445 and 1465 both). The capture probe 86.6%/85.6% (1405), 87.4%/85.6% (1425).
- <a id="plan-references"></a>**The stops' references, revised** (the detailed plan, 2026-12-17; the user
  asked whether they still give signal, and agreed to the four changes). The readings since 1225, pair
  margins: R8 gained ~7 points against R8_1165 from 1225 to 1345 (+0.60 to +7.28; against R8_1225 +2.62 to
  +5.80) and has been flat since (+5.8 to +7.4), the plateau; over the same 1225-1345 the finer teacher
  stayed flat (+25.2 to +25.6 at depth 5, +21.6 to +21.9 at depth 6; since then +24.2 to +26.7 and +19.7 to
  +22.2) — R8's trolls score 29-30 of the 32 points against it, its dwarfs −3 to −5 (depth 5) and −8 to −10
  (depth 6) within the noise — and hexparrot:3 every pair, +46.7 to +48.2. So **the rungs are the progress
  measure; the teachers and hexparrot are regression alarms** (a collapse would show there), no longer
  progress measures. The match against the previous network is informative but noisy (±2), and the fit
  of all of them is not transitive (the gain rate's chi2/dof 2.35; R8_1485 lost to R8_1465 by −4.22 and
  beat both rungs by more than R8_1465 did). The teacher:5 dwarfs' gate against R8_665 failed at five stops
  of fourteen (1265, 1365, 1385, 1425, 1485), each a false alarm on 80 fresh openings: R8_665's reading on
  the stops' 40 openings (seed 1) was lucky — −2.20, against −4.49 on 80 fresh ones (seed 2) — and is
  reused at every stop, so its luck is a fixed bias, not fresh noise: the six networks played on both
  seeds scored +0.1 to +2.3 better on seed 2 (mean +0.87; five of them rerun because seed 1 had failed, so
  selected low there), R8_665 2.29 worse. The pairing by opening bought
  little: over the 14 networks the pairs' dwarfs margins correlated +0.16 with R8_665's, the paired
  standard error 0.92 against 0.99 unpaired. The four changes, in `r8_run_2026-12-17.sh`, from the 1525
  stop (the copy takes over after the 1505 stop):
  1. **The gate against R8_665 pooled**: unpaired, R8_665's 120 games on both seeds (mean −3.73) against
     the candidate's 40 (`regression_gates.py --unpaired t5`, files joined with `+`; built and tested
     2026-12-17, `regression_gates_test.py` 9: itself, a shift of 5 passing and of 20 failing — the
     control —, two files pooled to the formula's SE, several files refused without the flag). On every
     stop since 1225 it passes (the dwarfs −1.30 ± 0.78 at worst, 1365 and 1485); it fails ~1.5 points
     below R8_665. A failure's rerun (80 fresh pairs, seed 2) is gated with both of the candidate's seeds
     pooled against R8_665's (160 games against 120). The gate against the previous network stays paired.
  2. **The rungs at 80 pairs** (seed 3; `match`'s `MATCH_PAIRS`): they carry the gain rate's signal; its
     interval narrows by ~30%.
  3. **A third rung, R8_1445**, beside R8_1165 and R8_1225 (or what the 1505 stop leaves of them): the
     ladder in a file of its own, `ladder3_R8.txt`, built from the two-rung file and 1445; a swept rung is
     still dropped, the lowest first, END − 40 added on top.
  4. **The teachers and hexparrot unchanged**, as alarms.
  The cost: the stop's network matches go from 120 pairs to 280, ~40 minutes more a stop (the four at
  once took ~37 minutes at 1485, the network matches' throughput shared), ~4% of R8's time (a segment and its stop ~17 hours).
- <a id="plan-capacity-probe"></a>**Is the network or the data the limit? The capacity probe** (the detailed
  plan, 2026-12-18; the user, 2026-12-17: "Do we know this with high certainty? ... can we write a
  test/probe for this?", then "please build parts 1 and 2 now"). [The plateau tests](#plan-plateau-tests)
  read "the targets are the limit", by their rule; that is weaker than it sounded (Claude said it too
  firmly), for four reasons: (1) each arm trained 640 batches — larger AlphaZero networks reach a strength
  set by their size when trained long enough and learn more per game (Neumann and Gros, arXiv
  2210.00849), so a short test favours the small one; (2) the grown arms started from R8_1425's weights,
  its lost plasticity with them (the random-targets test 1.85, a fresh 64 x 4 0.61); (3) the held-out loss
  against single 400/200 searches is mostly those searches' own noise (plain 2.1800, 64 x 6 2.1805); (4)
  the self-play loop, where a better value makes better searches and so better games, is outside it. And
  each position is learnt ~21 times (`replay_buffer_reuse` 21: ~3,100 new positions a step into 458,752):
  the amount of data may limit as well as its quality.
  - **Part 1, the unabsorbed signal** (`az_absorption`, here; ~1 hour with R8 stopped). The policy chases
    its own search. For a network's prior q at a position, t the target the trainer records there (its
    search's visits — the run's budget, root noise, prior temperatures and untried-move rule per side —
    mixed with the teacher at the side's weight, ties shared as the run shares them) and t̄ its expectation
    over the searches' randomness, the trainer's expected policy loss is CE(t̄, q) = H(t̄) + KL(t̄ ‖ q)
    (the cross-entropy is linear in t): H(t̄), the floor, no network can remove; KL(t̄ ‖ q), the gap, is all
    these targets still have to teach — no network of any size can gain more from them. From K searches a
    position, each its own seed: CE(t̄_K, q) is unbiased, H(t̄_K) is low by about c/K, so the floor
    F = 2 H(t̄_K) − H(t̄_{K/2}) (the two halves' mean: Richardson's extrapolation) and the gap G = CE(t̄_K,
    q) − F. Defaults K = 8, 300 positions a side. Also the value's gap: (v − Q̄)², Q̄ the searches' mean
    value at the root (their children's, weighted by visits), against the searches' own spread (var Q / K).
    - Positions: the run's self-play games (the actors' logs, games against an opponent left out) logged
      after `after=` — none of them in any probed network's training buffer — an even sample a side.
    - Fresh searches at the run's budget; the trainer's own also reuse subtrees (`mean_reused_share` at step
      1512: dwarfs 0.59, trolls 1.96) and deepen a quarter, so its targets come from larger trees: `sims=` a
      second budget, twice the run's, brackets it.
    - Controls: its self test before every run — synthetic targets drawn as visit counts around a known t̄;
      the gap found within ±0.003 nats of the truth for q = t̄ (truth 0) and for q a mixture with the
      uniform policy (a known gap), while the uncorrected KL(t̄_K ‖ q) is ≥ 0.01 too high (so the correction
      matters) — and in the real run the uniform prior's gap beside each network's (the positive control).
    - `targets_out=FILE` writes the positions (each game's moves to it) with the first network's t̄ and Q̄;
      `reference=FILE` reads them back and only measures each network's prior and value against them, no
      search: part 2's yardstick (CE(t̄_ref, q) unbiased, so differences between networks are too).
    - The run (Claude's choice, for the user's veto): R8 at 1105, 1285, 1445 and 1505, and the capacity
      test's arms after 640 batches (plain, 64 x 6, 96 x 4), on the games after 2026-12-17 20:03 (steps
      1506 on, which none of them learnt from), K = 8, at the run's budget, and R8_1505 again at 800/400
      (the bracket); ~1.5 hours, in the pause of the user's trip on 2026-12-18
      (`~/thud-runs/absorption_2026-12-18.sh`, after `trip_stop_2026-12-18.sh`; nothing started after
      08:25 — the rest after the trip).
    - **The reading, per side** (fixed before the run; the thresholds Claude's, for the user's veto — 0.01
      nats is twice the capacity test's step on the held-out loss): **exhausted** — R8_1505's G below 0.01
      nats, its interval's upper end below 0.02: its targets hold almost nothing more for any network, and
      the plateau tests' verdict stands; **unabsorbed** — R8_1505's G above 0.02 (its interval's lower end)
      and not below R8_1285's (their paired difference's interval reaching 0): the targets offer a signal
      R8 does not take in, capacity or plasticity — part 2 tells which; otherwise **unclear**. Beside it,
      the grown arms' G against plain's, paired: a smaller gap after the same 640 batches says the bigger
      network absorbs faster. Limits: R8 learns from a buffer of ~147 steps' targets, older networks', so
      part of G is that lag; and an exhausted policy does not clear the value head, whose quality makes
      the searches — part 2's value losses measure that.
    - **Run 2026-12-18** (06:37-06:46, R8 stopped for the trip; `~/thud-runs/runR8_eval/absorption_2026-12-18/`):
      the dwarfs **unabsorbed** — R8_1505's G 0.223 nats [0.198, 0.248], R8_1285's 0.236 (paired −0.013
      [−0.036, +0.011]); the trolls **unclear** — 0.084 [0.073, 0.094], below R8_1285's 0.117 (paired −0.033
      [−0.043, −0.024]): still absorbing. The grown arms' G not below plain's (64 x 6 +0.003, 96 x 4 +0.006
      on the dwarfs, within noise). So part 2 is needed to tell capacity from plasticity and the buffer's lag.
  - **Part 2, fresh networks to convergence** (`thud/experiments/capacity_probe.sh`, for the first GPU
    session; here ~2-5 days with R8 paused). Fresh networks avoid the plasticity confound, training to
    convergence the short-training one.
    - Data: R8's buffer at a step S (458,752 positions, `az_restructure`'s 5% held out) —
      `capacity_probe.sh snapshot` with the run stopped between steps; the yardstick: part 1's
      `targets_out` of R8_S on the games logged after the buffer's time (K = 8) — `capacity_probe.sh run`
      once the run has played on (an hour of R8 on the GPU gives a few hundred games).
    - Arms: fresh 64 x 4, 64 x 6, 96 x 6 and 128 x 8 on all the data; 64 x 4 and 128 x 8 also on 50% and
      25% (`data_share=`: a contiguous share of the buffer, so fewer games, not fewer positions of each);
      64 x 4 on all of it with a second seed, the seeds' spread.
    - Training (`az_restructure copy=none freeze=none optimizer=fresh input_planes=2`): batches of 1,024,
      0.001 after a warm-up of 200, the held-out losses every 250 batches; on a plateau (4 reports without
      a new best) the rate x0.1, twice (`lr_decay=0.1 lr_decays=2`), then stop; at most 60,000 batches;
      the best by the held-out policy loss kept. (F805's recipe, 6,000 at 0.001 and 500 at 0.0001, came out
      5 points below R8_805: probably short of convergence.)
    - Measures: each arm's CE(t̄, q) against the yardstick per side, paired by position (`az_absorption
      reference=`), its value's error against Q̄; the held-out losses on the buffer's own positions; matches
      at 400/200, `uct_c` 0.5, 80 pairs — each bigger arm against fresh 64 x 4, fresh 64 x 4 against R8_S, the
      base's second seed against it (`capacity_probe_report.py` applies the rules).
    - **The reading** (fixed before the run; more than one can hold): **capacity** — a bigger arm's CE below
      fresh 64 x 4's by more than 0.01 nats on either side (the paired interval excluding 0) and its match
      against fresh 64 x 4 won (the interval above 0): the size limits what the data can teach — grow, on
      the GPU, trained long; **plasticity** — fresh 64 x 4's CE below R8_S's by more than 0.01, or fresh
      64 x 4 beating R8_S: R8's own training lost what a fresh network of its size learns — a fresh network
      or distillation (the shelf); **amount of data** — 64 x 4's CE falling by more than 0.01 from 50% to
      all the data: more games would help — the GPU's games per hour, less reuse; **quality** — none: the
      targets are the limit, the search and the games' variety ([the sweeps](#plan-gpu-sweeps)).
    - Cost here (the capacity test's timings: 64 x 4 3.7 s a batch alone, 64 x 6 ~1.1x, 96 x 4 ~1.3x;
      extrapolated 96 x 6 ~1.6x, 128 x 8 ~2.7x; 6,000-15,000 batches each): ~1.6-4 days for the four sizes,
      ~2-5 with the shares and matches; on the GPU a few hours by Claude's estimate, to be measured.
    - <a id="plan-capacity-probe-cpu"></a>**Run 2026-12-24, slim, on this laptop** (the user, 2026-12-24,
      at R8's plateau: "Sounds good"; `~/thud-runs/capacity_probe_2026-12-24.sh`, out in
      `~/thud-runs/runR8_eval/capacity_probe_2026-12-24/`). Two arms only, fresh **64 x 4** and **96 x 6**, all
      the data, seed 1 — `ARMS="64x4:1:1 96x6:1:1"`, everything else as above (the training rule, K = 8,
      300 positions a side, 80 pairs at 400/200, `uct_c` 0.5, `DEVICE=/cpu:0`, `OMP_TRAIN=8`). The steps:
      (1) the snapshot of R8's buffer at the 1545 stop (the trainer down, the buffer fixed); (2) R8 plays on
      10 steps, 1546-1555 (~28 games a step, ~275 games for the yardstick — part 1 had 475; Claude's choice,
      for the user's veto), and is stopped right after step 1555's log line (the buffer and the checkpoint
      are saved before it, `alpha_zero.cc`; the trip stop's method); (3) **pass 1**, `ARMS="64x4:1:1"`: the
      yardstick, the 64 x 4's training, the measures (R8_1545 and the 64 x 4), its match against R8_1545 —
      the **plasticity** reading, interim (`measure_pass1.jsonl`, `report_pass1.txt`); (4) **pass 2**, both
      arms: the 96 x 6's training, the measures again, its match against the 64 x 4 — the **capacity**
      reading and the final report; (5) R8 restarts by itself (also after a failure). The rules are those
      above, unchanged. What the slim version cannot tell: the **amount of data** (no half-data arm — so a
      "quality" verdict here means only *neither capacity nor plasticity*), the seeds' spread (one seed),
      capacity beyond 96 x 6. Expected (F805's held-out loss would have plateaued at ~4,500 batches at
      0.001, so ~8,000-10,000 batches with the two decays): the 64 x 4 ~8-10 hours at 3.7 s a batch, the
      96 x 6 ~16-23 hours at ~5.9 s, the matches ~1-1.5 hours each — R8 paused ~1.1-1.5 days, the
      plasticity reading ~12 hours after the stop at step 1555.
      **Result (2026-12-27): capacity.** The fresh 96 x 6 against the fresh 64 x 4: the yardstick's CE dwarfs
      −0.041 (−0.062 to −0.021), trolls −0.015 (−0.024 to −0.007), the match +4.20 (+2.68 to +5.72, 80 pairs);
      the fresh 64 x 4 against R8_1545 (pass 1): CE +0.097 and +0.030, the match −6.46 (−8.17 to −4.76) — no
      plasticity reading. Both fresh networks below R8_1545 against the yardstick (R8 learnt from its whole
      history). The timings ran ~2-3x the estimates (the 64 x 4 17 hours, the 96 x 6 47, its match 3.2 hours;
      R8 stood 2.9 days): new bests kept coming at the last rate. The full part 2 (the half-data arm, a second
      seed, sizes beyond 96 x 6) remains for the GPU. **Growth waits for the GPU** (the user, 2026-12-27:
      months here before a gain could show; the decision log).
  - **Built for it** (2026-12-18, all tested — *Tests*): `az_absorption` (its self test every
    run; `trainer_test.sh` 29); `az_restructure lr_decay=F lr_decays=N` and `data_share=S` (also 29);
    `capacity_probe.sh` (part 2's driver; `capacity_probe_test.sh` at SMOKE size) and
    `capacity_probe_report.py` (its rules; `capacity_probe_report_test.py`).
- **A convolutional policy head** — **built 2026-10-02** (user's go-ahead, 2026-10-01),
  behind a switch: `--nn_model=resnet_conv_policy` (default `resnet`, upstream's head).
  120 move planes (8 directions x 14 distances + 8 capture steps) over the board instead
  of the 450 x 19,800 linear layer. Built as AlphaZero's chess and shogi heads ("an
  additional rectified, batch-normalized convolutional layer, followed by a final
  convolution of 73 filters", Silver et al., *Science* 2018, supplementary materials,
  *Architecture*) and Leela Chess Zero's (lczero-training
  `tf/tfprocess.py`: a 3x3 convolution with batch norm and ReLU, then a 3x3 convolution
  with a bias to its 80 planes, then a fixed 0/1 map to its 1,858 moves): here a 3x3
  convolution of the torso's width with batch norm and ReLU, a 3x3 convolution with a
  bias to the 120 planes, then each action's logit taken from its own entry
  (`thud::PolicyPlaneIndex`: plane d x 14 + k − 1 for a line move in direction d over k
  squares, 112 + d for a capture step, at the moving piece's square; the 60 cut-off
  corner cells of each plane are never used). The value head is unchanged. **Weights at
  64 x 4: 420,988 against 9,244,626** (measured; the earlier estimate said ~0.3M — the
  first 3x3 convolution adds ~37k). KataGo's global pooling bias in its policy head is
  not used: neither AlphaZero nor Leela Chess Zero has one; a candidate if the harness
  shows the head missing whole-board context. Code: `ResConvPolicyOutputBlock` in
  `thud/az/model.{h,cc}`; the map comes from the game when a network loads
  (`WithPolicyMap`, `thud/az/vpnet.cc`) and is not saved in checkpoints. **Tests:**
  `thud_test.cc` `TestPolicyPlaneIndex` (all 19,800 actions on distinct entries, each on
  its plane at its square by the test's own decoding, exactly the corner cells unused,
  two entries worked out by hand); `thud/az/conv_policy_test.cc` (each action's logit
  is its plane's entry at its square on random inputs and weights, 39,600 of 39,600,
  control with rows and columns swapped 2,160 — only the 9 diagonal squares; policies
  over exactly the legal moves summing to 1; every weight gets a gradient; both heads fit
  a fixed batch, policy loss 4.8 → 0.023 in 150 steps; a checkpoint reloads exactly,
  control a fresh network differs); `identity_test` still passes 12 of 12 for the old
  head; the trainer runs with it end to end. A planted error in the map, the symmetries
  or the observation transform is caught (four mutations). **Test on the layout-probe
  harness:** `thud/experiments/az_head_probe.cc`, the layout probe's task on our copy,
  evaluating held-out test positions and as many training positions (overfitting);
  run 2026-10-02 04:02-05:16 (`~/thud-runs/head_check.sh`, `~/thud-runs/head_check/`):
  timing, then both heads at 32 x 2 and 64 x 4, seeds 1-3, 1,500 steps of 128. **Result:
  the new head is far better on the harness** (means of 3 seeds, min-max in brackets;
  mirror images: each test position against one of its 7 images, mapped back):

  | | linear 32 x 2 | new 32 x 2 | linear 64 x 4 | new 64 x 4 |
  |---|---|---|---|---|
  | Dwarfs' policy mass on hurls, test | 77.9% (75.8-81.3) | **99.4%** (99.2-99.6) | 75.0% (66.0-82.9) | **98.8%** (97.7-99.4) |
  | the same at step 500 | 47.2% | 96.1% | 42.3% | 97.3% |
  | the same on training positions | 96.3% | 99.4% | 94.3% | 98.8% |
  | Policy loss, test / training | 2.565 / 2.306 | 2.199 / 2.230 | 2.562 / 2.306 | 2.202 / 2.233 |
  | Value accuracy, dwarfs / trolls (test) | 97.9% / 99.0% | 98.1% / 99.2% | 98.1% / 98.7% | 97.4% / 97.2% |
  | Policy distance to the mirror image | 0.189 | 0.055 | 0.177 | 0.056 |
  | Value gap to the mirror image | 0.025 | 0.022 | 0.029 | 0.038 |

  - **Control: the linear head at 32 x 2 reproduces the layout control exactly**
    (77.9%, 75.8-81.3; values 97.9% and 99.0%), so our copy and the port are faithful.
  - **The linear head memorises**: 94-96% on positions it trained on, 75-78% on new
    ones, and a policy-loss gap of 0.26. The new head has no gap (its test loss is even
    slightly lower: the test targets are a little sharper) and reaches 96-97% by step
    500. Sharing weights across squares is what a hurl needs: the linear head has to see
    each square's hurls to learn them.
  - **It is 3x closer to symmetric without augmentation** (policy distance 0.055 against
    0.18-0.19); the value gaps are alike for both heads (0.02-0.04).
  - Values: no consistent difference. Both heads' value losses jump between evaluations
    (constant learning rate); the new head's 97.2% for the trolls at 64 x 4 is one seed's
    last evaluation (step 1,250: 99.5%).
  - **Timing** (`timing.jsonl`, alone on the machine, `OMP_NUM_THREADS` 4; 1 thread in
    brackets): one position 1.35 ms against 3.06 (2.69 against 6.72), but **a batch of 32
    18.9 ms against 17.0** (67.5 against 59.8) and a learning step of 128 positions 514
    ms against 448 (1,844 against 1,537), at 64 x 4. The linear head's 9.2M weights
    dominate small batches; in a full one, the new head's two 3x3 convolutions over 225
    squares cost more. Which is faster in the trainer depends on its batches, which
    average well below their limit of 32: in run C''s first step 8.6 positions (run C's:
    11.8), and C' produced 14.0 positions a second against C's 12.1 in its first step —
    but over the whole run it was 12% slower (below). At 32 x 2 the
    two heads cost about the same.
  - By its gate, **run C' went ahead** (hurl mass 98.8% against 75.0%; started 06:50;
    results below).
  With symmetry augmentation (5b, the 2 x 2): below, *Symmetry augmentation*.
  **Self-play test, run C'** (2026-10-02 06:50-13:38, `~/thud-runs/stage5_conv.sh`,
  `~/thud-runs/stage5_conv_C/`): run C's command with `--nn_model=resnet_conv_policy` the
  only change, from scratch to step 16, at nice 19 (C at normal priority), then each
  network as trained against C's (C's matches from Step 1):

  | Match | Pairs | Per pair (95%) | Won / drawn / lost | As dwarfs / as trolls |
  |---|---|---|---|---|
  | **C'16 vs C16** | 40 | **−8.5** (−12.6 to −4.3) | 10 / 0 / 30 | −16.4 / +7.9 |
  | C'8 vs the anchor | 20 | +10.4 (+5.6 to +15.2) | 14 / 5 / 1 | −17.4 / +27.8 |
  | C8 vs the anchor | 20 | +19.9 (+14.1 to +25.6) | 20 / 0 / 0 | +4.1 / +15.8 |
  | C'12 vs the anchor | 20 | +19.0 (+12.8 to +25.1) | 18 / 1 / 1 | −6.9 / +25.8 |
  | C12 vs the anchor | 20 | +31.0 (+26.9 to +35.0) | 20 / 0 / 0 | +2.4 / +28.6 |
  | C'16 vs the anchor | 20 | +17.1 (+12.1 to +22.1) | 19 / 0 / 1 | −10.3 / +27.4 |
  | C16 vs the anchor | 20 | +36.3 (+31.8 to +40.7) | 20 / 0 / 0 | +9.5 / +26.8 |

  - **C' loses to C at equal steps**: −8.5 a pair, 30 of 40 pairs lost; its dwarfs score
    −16.4 against C's trolls, C's dwarfs −7.9 against its trolls. By the roadmap's
    criterion (no worse in self-play head-to-head) **stage 5 fails in this run**.
  - **The new head learnt the trolls faster and the dwarfs much worse**: against the
    anchor its trolls +27.8 at step 8 (C +15.8, p < 0.001), level with C from step 12;
    its dwarfs −17.4, −6.9, −10.3 at steps 8, 12, 16 (C +4.1, +2.4, +9.5; p < 0.001 at
    8 and 16, 0.006 at 12). The trainer's own
    evaluator against MCTS, which does not go through `az_match`, agrees (step 16:
    −0.04 / −0.16 / −0.49 at its three levels, C −0.01 / −0.00 / −0.29). In self-play the
    trolls won every game at every step and the searches' values stayed confident (their
    size, the trainer's `value_prediction`, 0.8-0.97); in C's the dwarfs won 8 games at
    step 12 and the values' size fell to 0.2-0.5 by step 16.
  - **No overfitting** (the trainer's new measure): before each learning step the new
    positions' policy loss is at or below that of positions already trained on (step 10:
    4.38 against 4.51; step 16: 4.33 against 4.32), the value losses alike after step 3.
  - **Speed**: step 16 after 6.72 hours against C's 5.98, 12% slower (13-16 positions a
    second from step 3 on, C 16-18; the user asleep until ~11:00, nothing else running);
    only step 1, on the untrained network, was faster (14.0 against 12.1). The head
    probe's full-batch timing (~15% slower) was the better guide.
  - Caveats: one run each, and run-to-run variation at this scale is unmeasured; the
    harness tests fitting fixed targets, self-play also what the search does with the
    priors.
  - **Diagnosis from its saved data** (2026-10-02 from 17:20, the user's go-ahead,
    `~/thud-runs/stage5b_G.sh`, part 1). **Search breadth: unchanged** (`az_buffer_stats`
    on its final buffer, steps 14-16, against C's after step 16): the dwarfs' searches
    visit a median 19 moves in both, the most visited holding 14.1% in both, 16.7
    effective moves against 15.9; only the outcome differs, the dwarfs' mean return
    −0.86 against C's −0.47. So the first suspicion — stage 3a's problem, strong trolls
    making the dwarfs' searches spread out over moves judged lost, flattening their
    targets — is ruled out, and so is a sharp wrong prior narrowing them: the searches
    look the same, the dwarfs choose worse moves within them. **Mostly the policy,
    partly the value**: searching broadly (upstream's rule for both sides, every move
    tried once, picked by the values; `Cconv_step16_vs_A_start.jsonl`), C'16's dwarfs
    score +14.6 against the anchor, +24.9 over their −10.3 as trained; C16's rise by
    +12.1 (+21.6 against +9.5). So two thirds of the gap to C16 at the dwarf side (19.8
    as trained, 7.1 broad, p = 0.001) is the policy, one third the value; the trolls
    equal either way. **Why the policy: it barely learnt the dwarfs.** On its own final
    buffer (`az_forgetting`, 4,096 positions; the trainer's logged loss agrees: (5.33 +
    3.36) / 2 = 4.35) C'16's dwarf policy loss is 5.33 against the untrained network's
    5.38, its top move the most visited in 2.9% of dwarf positions (untrained 0.6%) —
    near uniform after 16 steps — while its trolls learnt (4.01 → 3.36, 7.4% → 11.2%).
    Run C learnt its dwarfs late too, but did: C8's dwarf loss on C's archive 9 was 5.36
    (untrained 5.39), C16's on archive 15 5.01, its top move the most visited in 12% of
    them, 59% on the later archives. (On C's archives C''s networks fit the dwarfs like
    an untrained one and the trolls worse than one: each run's trolls learnt their own
    repertoire — C16 fits C''s troll positions worse than uniform too, 4.66 against
    4.06 — and a near-uniform dwarf policy predicts nothing.) **Why the harness
    misled:** its learning rate is 10x the trainer's (1e-3 against 1e-4), and its policy
    target is simple and local (uniform over the capturing moves), where self-play's are
    visit counts over ~263 moves. The validation set (*Instrumentation*, item 4) is the
    better proxy: real deep-search targets. **For revisiting the head:** a higher
    learning rate for it, or a warm start — the head trained first on a finished run's
    buffer (E's 458,752 positions) — would skip the slow start; the slow start may also
    be what the dwarfs' policy needs most generally (C's took ~10 steps to begin).
  - **Ideas raised** (the user, 2026-10-02), each to wait for the diagnosis:
    - *Larger filters (5x5, 7x7) in the head.* The size advantage stays (7x7 in both
      head convolutions: ~0.89M weights against the linear head's 9.2M), the speed
      advantage goes (the head's two convolutions would cost ~130M multiply-adds a
      position against the torso's ~70M, ~5x the 3x3 head's). And it may not reach the
      problem: the torso's nine stacked 3x3 convolutions already see 19 x 19 squares, the
      whole board, from every square; a larger filter adds direct sight of 2-3 squares
      around a piece, while a dwarf moves up to 14. If the policy is to blame for long
      moves, a head that scores each move from the features at both its start and its
      destination square fits better (Leela Chess Zero's later attention policy works
      on start and destination squares; to verify before building on it).
    - *Training the dwarfs more than the trolls* — weighting dwarf positions more in
      the learner's batches; better mixed into every batch than in alternating
      dwarf-only phases, which pull the shared torso and value head back and forth.
      Cheap to build (a sampling weight per side). Each position is now sampled ~3
      times in its life, so doubling the dwarfs' share risks fitting their targets'
      noise; augmentation and the validation set proposed under *Instrumentation*
      would show whether it helps. **Waits for runs G and G'** (the user: augmentation
      may already help the dwarfs).
    - *A convolutional head for the trolls only*, the linear one for the dwarfs (both
      heads, chosen by the side to move). Two cautions: the new head's troll advantage
      was early speed (+27.8 against +15.8 at step 8) — by steps 12-16 C's trolls had
      caught up against the anchor, which is too weak to separate strong trolls; and if
      stronger trolls early hurt the dwarfs' learning in self-play, it would repeat
      that. A cleaner test of the trolls first: C'16 and C16 against the same strong
      dwarfs (each against E44), comparing their troll games. **Result** (2026-10-03
      10:19-11:48, `~/thud-runs/conv_trolls_check.sh`, 40 pairs each, as trained):
      **the new head's trolls are much better** — against E44's dwarfs C'16's trolls
      score +9.8, C16's −8.6 (18.4 better, p < 0.001); against E44's trolls C'16's
      dwarfs score −24.2, C16's −4.5 (19.7 worse, p < 0.001); per pair −14.4 and −13.0,
      the two effects cancelling. At step 16 the new head's trolls beat the best dwarfs
      we have (E44, trained to step 44). The diagnosis above weakens the first caution
      (C''s dwarf searches were as broad as C's; its dwarf policy simply did not
      learn), so **the hybrid — the convolutional head for the trolls, the linear one
      for the dwarfs — is a strong candidate** (for the user to decide; after stage
      5c). Building it: both heads in one network, each position's logits from the
      head of its side to move (`thud::kTrollsToMovePlane`), each head trained only on
      its side's positions; ~9.6M weights (the linear head's 9.2M plus the new head's
      ~0.1M).
  **Compatibility:** a network with this head is a new model type, which unmodified
  OpenSpiel cannot build or load (user asked, 2026-09-26); every other planned change
  leaves the network file as upstream's. If that matters, publish our copy with the
  network, or distil the final network into a standard resnet on our self-play data (the
  machinery of network growing). Two tree levels (move, then capture yes/no) would not
  help: 18,482 actions instead of 19,800, 7% fewer head weights, and an extra network
  call per choice. **Our other programs** (`az_match`, `az_forgetting`,
  `az_target_quality`, ...) compile our copy in: rebuild them before using them on a
  network with this head.
- **Symmetry augmentation** — **built 2026-10-02** (user, 2026-10-01: right after the
  head, as its own change), behind a switch, `--symmetry_augmentation` (default off,
  upstream's behaviour): the learner turns or mirrors each sampled position by a random
  one of the board's symmetries before training on it. AlphaGo Zero did this for Go:
  its "training data was augmented by generating 8 symmetries for each position"; the
  AlphaZero paper (arXiv 1712.01815), quoting that, does not augment for chess and shogi,
  whose rules are not symmetric. One random symmetry per sampled position gives all 8 in
  expectation. AlphaGo Zero also evaluated positions in a randomly chosen symmetry during
  the search (the same paper); not built — a candidate if augmentation helps. **Thud's
  board has 8 symmetries, not the 16 of
  a regular octagon** (user asked, 2026-10-01; checked): the identity, three quarter
  turns and four mirror images. A regular octagon's dihedral group has order 16, but
  Thud's octagon has edges of alternately 5 and 4 squares — an octagon with alternating
  edge lengths keeps only half the symmetry — and a turn by 45 degrees would not take
  squares to squares (rows are up to 15 squares long, diagonals up to 10). The
  transformation, `SymmetricTrainInputs` (`thud/az/vpnet.{h,cc}`), maps the observation
  (`thud::SymmetricObservation`), the legal moves and the policy target's moves
  (`thud::SymmetricAction`); the value stays. **Tests:** `thud_test.cc`
  `TestSymmetryHelpers` (squares, all 19,800 actions under all 8 symmetries against the
  test's own mirroring, each a permutation, all distinct; observations of mirrored
  random-game positions); `thud/az/augmentation_test.cc` against positions mirrored
  independently as text: observations, legal moves, the policy's moves (each leads to the
  mirror image of its child) and values, 1,608 of 1,608; symmetry 0 changes nothing;
  control: untransformed observations differ in 1,379 of 1,407 (the rest: the fully
  symmetric starting position); a planted error in the policy's mapping is caught. The
  harness's `augment=1` does the same, and it measures how differently a network answers
  a position and its mirror image (value gap, policy distance). **Harness result**
  (2026-10-02 05:49-06:45, `~/thud-runs/head_check_augment.sh`: 64 x 4, both heads, seeds
  1-3, with the head probe's unaugmented runs the 2 x 2; means of 3 seeds, min-max in
  brackets):

  | 64 x 4 | linear | linear, augmented | new | new, augmented |
  |---|---|---|---|---|
  | Dwarfs' policy mass on hurls, test | 75.0% (66.0-82.9) | 86.8% (83.7-90.1) | 98.8% (97.7-99.4) | **99.1%** (98.6-99.6) |
  | the same on training positions | 94.3% | 89.8% | 98.8% | 99.1% |
  | Policy loss, test / training | 2.562 / 2.306 | 2.396 / 2.366 | 2.202 / 2.233 | **2.193** / 2.228 |
  | Value loss, test | 0.051 | 0.034 | 0.088 | 0.045 |
  | Value accuracy, dwarfs / trolls (test) | 98.1% / 98.7% | 98.5% / 99.6% | 97.4% / 97.2% | 97.6% / 99.6% |
  | Policy distance to the mirror image | 0.177 | 0.148 | 0.056 | **0.044** |
  | Value gap to the mirror image | 0.029 | 0.013 | 0.038 | 0.025 |
  | Seconds for 1,500 steps (3 runs at once) | 1,514 | 1,462 | 1,708 | 1,674 |

  - **For the linear head augmentation is a strong regulariser**: the policy-loss gap
    between training and held-out positions falls from 0.26 to 0.03, held-out hurl mass
    rises 12 points and was still rising at the end (72%, 78%, 87% at steps 1,000-1,500).
  - **For the new head it adds little**: +0.3 points of hurl mass, a slightly lower loss,
    the policy 20% closer to symmetric — its shared weights already generalise across
    squares. The new head without augmentation is far ahead of the linear head with it.
  - Values: lower losses with augmentation for both heads at the last evaluation, but
    the value numbers jump between evaluations (constant learning rate); no cost in time.
  - **Self-play test: runs G and G'** (the user, 2026-10-02; `~/thud-runs/stage5b_G.sh`,
    `~/thud-runs/stage5b_G_7x/`, `stage5b_Gaug_7x/`): fresh, run C's settings with E's 7x
    memory, to step 16, G' with augmentation the only difference (G 2026-10-02 17:42 to
    00:09, G' to 07:01; mains throughout, no pause). Each position is sampled ~3 times in
    its life there (64 batches of 1,024 a step, ~21 steps in the buffer), against ~10
    passes on the harness. **Results**, each network as trained (C's matches from Step 1):

    | Match | Pairs | Per pair (95%) | Won / drawn / lost | As dwarfs / as trolls |
    |---|---|---|---|---|
    | **G'16 vs G16** | 40 | **+10.2** (+7.0 to +13.4) | 32 / 5 / 3 | −2.0 / +12.3 |
    | **G16 vs C16** | 40 | **−7.9** (−10.8 to −5.0) | 10 / 0 / 30 | −7.9 / +0.0 |
    | G8 / G'8 / C8 vs the anchor | 20 each | +17.8 / +16.2 / +19.9 | | dwarfs −5.2 / +4.0 / +4.1; trolls +23.0 / +12.2 / +15.8 |
    | G12 / G'12 / C12 vs the anchor | 20 each | +25.7 / +36.7 / +31.0 | | dwarfs +0.5 / +13.1 / +2.4; trolls +25.2 / +23.6 / +28.6 |
    | G16 / G'16 / C16 vs the anchor | 20 each | +26.5 / +35.3 / +36.3 | | dwarfs +5.1 / +12.7 / +9.5; trolls +21.4 / +22.6 / +26.8 |

    - **Augmentation helps clearly, through the dwarfs**: G'16 beats G16 by +10.2 (32 of
      40 pairs); against the anchor G''s dwarfs beat G's at every step (+9.2, +12.7,
      +7.7 at steps 8, 12, 16; p = 0.008, 0.001, 0.016); the trolls equal at 12 and 16
      (at step 8 G''s lower, −10.9). In self-play G''s dwarfs won 18 games at step 16 (G
      13, C 0). G' took 6.75 hours to step 16, G 6.32 (G' ran overnight on an idle
      machine, so the ~7% is likely the learner's transformation of 65,536 positions a
      step on one thread).
    - **A 7x memory from step 1 is worse than C's 1x at step 16**: G16 loses to C16 by
      −7.9 (30 of 40 pairs); against the anchor G's trolls trail C's at steps 12 and 16
      (−3.4, −5.4; p = 0.018, 0.001), its dwarfs at step 8 (−9.3, p = 0.001). The only
      difference is the buffer (same learning cadence, 21,845 positions a step, and the
      same 64 batches a step): through step 16 G keeps training on every position since
      step 1, the weak early games included. KataGo's rule, taken literally, would have
      done much the same: its buffer starts at c = 250,000 positions and holds all data
      below that — every position through our step ~11, ~290,000 at step 16 (*Settings
      to determine*, 7) — so its constants do not transfer to our scale, where C's
      65,536 learnt faster early, and E's gain came from a longer memory *later*, in a
      run already trained. So **grow the buffer from a small start**: KataGo's formula
      with c = 65,536 (α 0.75, β 0.4) gives ~2.3x at step 16, ~4.6x after a million
      positions. Needs a growing buffer in our copy (sample only the newest N_buffer
      positions of a larger buffer).
    - G' against C (not played directly): against the anchor about equal in total
      (+35.3 against +36.3), its dwarfs a little better (+3.2, p = 0.29), its trolls
      worse (−4.2, p = 0.008) — augmentation about makes up for the large buffer's
      handicap.
    - The trainer's overfitting measure shows nothing here: with the large buffer, new
      positions score *better* than trained ones (G'16: 4.17 against 4.52), because the
      trained sample spans the run's whole history, its old targets flatter — the drift
      *Instrumentation* predicts; the validation set will measure this properly.
    - Caveat as always: one run per setting.
  - **G' continued** (from 2026-10-03 13:41, `~/thud-runs/stage5b_Gaug_continue.sh`, the
    first run on the instrumented trainer; matches after step 44). What the new
    statistics show by step 39 (22:00):
    - **The dwarfs' prior is almost uniform, all along**: its effective moves equal the
      legal moves within a few percent at every step from 17 to 39 (200 of 201 at step
      17, 244 of 261 at 39), its likeliest move is the search's most visited in 1-2.5%
      of dwarf positions; confirmed by another code path, the new positions' dwarf
      policy loss, only 0.05-0.3 below log(legal moves), a uniform prior's loss (step
      39: 5.25 against 5.56). The trolls' prior learns, slowly (policy loss 3.67 →
      3.03; effective 20.5 of 24 moves; 13% top agreement). The dwarfs' play is
      therefore the value head choosing among ~19 nearly arbitrary candidates — which
      fits the broad-search results (C16's dwarfs +12.1 with every move tried, C''s
      +24.9).
    - **Hypothesis, unchecked: root noise sets the dwarfs' targets.** With a prior of
      ~0.004 per move, the noise (ε 0.25 spread by α 0.1 over ~26 of ~250 moves, ~0.01
      each) outweighs the prior several times, so the ~19 moves a dwarf search visits
      are mostly the noise's picks; the target records them, the network cannot predict
      noise, the prior stays flat — a loop. Remedies to examine: **KataGo's forced
      playouts and policy target pruning** (arXiv 1902.10565, section 3.2, read
      2026-10-03 via ar5iv): each root child gets at least n_forced(c) = (k P(c) Σ N)^½
      playouts from the noised prior, and afterwards, from every child but the most
      visited, up to n_forced playouts are subtracted from the policy target as long as
      that child's PUCT value stays below the best's — because "the vast majority of the
      time, noise moves are bad moves, and in AlphaZero since the policy target is the
      playout distribution, we would train the policy to predict these extra bad
      playouts"; it decouples "the policy target in AlphaZero from the dynamics of MCTS
      or the use of explorative noise". Also weaker or per-side noise, and more
      simulations for the dwarfs.
    - **Tested the same evening — confirmed for G'** (`thud/experiments/az_noise_probe.cc`,
      2026-10-03 22:05-22:25: the reference pilot's 80 dwarf and 81 troll positions, each
      searched as self-play records it, 100 simulations with root noise under two seeds,
      and once without noise):

      | Dwarfs | Prior below uniform | Two noise seeds' most visited agree | Agrees with the noise-free search | Visits on noise-boosted moves (chance) |
      |---|---|---|---|---|
      | G'39 | **0.04 nats** | **2%** | **4%** | 71% (60%) |
      | C16 | 0.40 | 25% | 34% | 58% (59%) |
      | E44 | 0.94 | 49% | 60% | 41% (48%) |
      | C29 | 2.50 | 88% | 89% | 10% (26%) |

      In G''s dwarf searches the noise decides: another seed almost never gives the same
      most visited move, and the visits crowd onto the noise-boosted moves. E44's and
      C29's priors have learnt and their searches follow them rather than the noise; C
      had begun by step 16. (Trolls: G'39's seeds agree 7%, E44's 19%, C29's 38%, C16's
      30% — their 20-30 moves leave more room to the noise for every network.) **Why G'
      never started** (22:25-22:40, same positions):

      | Dwarfs | Prior below uniform | Seeds agree | With the noise-free search |
      |---|---|---|---|
      | G16 (7x buffer from step 1) | 0.10 nats | 2% | 6% |
      | G'16 (the same with augmentation) | 0.003 | 0% | 3% |
      | G'29 | 0.01 | 0% | 2% |
      | D29 (C's line, 4x from step 15) | 0.61 | 42% | 47% |

      **The 7x buffer from step 1 stalls the dwarfs' policy** (G16 0.10 against C16
      0.40 nats, the buffer the only difference) **and augmentation stalls it further**
      (G'16 0.003) — a near-uniform start plus noise-made targets kept from the very
      first steps, then eight orientations of them. In C → D → E the long memory came
      after C's small buffer had started the dwarfs' policy. Yet G'16 beat G16 by
      +10.2: augmentation's gain came through the value head (G''s value losses are
      lower), the dwarfs playing by value-guided search among noise-chosen moves. So
      the two directions this points to: **policy target pruning** (keep the noise out
      of the targets, so the policy learns from the value-driven part of the visits) and
      **a buffer grown from a small start**. For the user to decide; the CPU is free
      after G''s matches (tomorrow morning).
    - **G''s results** (trained to step 44 by 2026-10-03 23:40, 10 hours on mains, no
      pause; matches until 2026-10-04 03:23; each network as trained):

      | Match | Pairs | Per pair (95%) | Won / drawn / lost | G' as dwarfs / as trolls |
      |---|---|---|---|---|
      | G'29 vs C29 | 40 | **+13.3** (+9.9 to +16.6) | 36 / 1 / 3 | −4.2 / +17.4 |
      | G'29 vs D29 | 40 | **+11.9** (+8.4 to +15.4) | 36 / 0 / 4 | +1.5 / +10.4 |
      | G'44 vs E44 | 40 | **+8.0** (+4.1 to +11.8) | 30 / 0 / 10 | −2.4 / +10.4 |
      | **G'44 vs A14** | 60 | **+3.2** (+0.7 to +5.8) | 36 / 8 / 16 | −3.5 / +6.8 |
      | G'20 / 24 / 29 / 44 vs the anchor | 20 each | +24.3 / +26.3 / +33.8 / +31.5 | | dwarfs +9.8 / +10.8 / +11.0 / +12.1; trolls +14.6 / +15.5 / +22.8 / +19.4 |

      - **G' is the strongest network so far and the first to beat A14** (+3.2, 36 of 60
        pairs won, 16 lost): it beats C29 and D29 at equal steps by +13.3 and +11.9, and
        E44 at equal steps by +8.0. **Ladder** (`ladder.py`, 21 matches, 17 within
        their intervals): G'44 +6.9 ± 2.5, G'29 +6.3 ± 3.3, A14 +2.0, E44 0, D29 −5.1,
        C29 −9.6. By the proposed promotion rule (the top anchor beaten in ≥ 40 pairs,
        interval above 0) G'44 becomes the top anchor — the rule awaits the user.
      - **Its dwarfs are the best we have**: against A14 −3.5, E44's −13.7 (+10.1, p <
        0.001), its trolls weaker (+6.8 against E44's +10.1, p = 0.009); against the
        anchor its dwarfs +12.1, E44's +8.7 (p = 0.14), its trolls +19.4, E44's +29.0 (p
        < 0.001) — while its dwarf prior was near uniform: the value head carries them.
      - **The long memory from step 1 pays off by step 29**: G16 lost to C16 (−7.9), G'29
        beats C29 by +13.3 — the early handicap is overtaken (G without augmentation was
        not continued, so the two changes are not separated after step 16). This weakens
        the case for a growing buffer as far as strength goes; the stalled dwarf policy
        remains its argument.
      - **The dwarfs' prior begins to learn at the end**: its likeliest move is the most
        visited in 2.5%, 3.1%, 3.6%, 4.1%, 5.6%, 7.7% of dwarf positions at steps 39-44
        (effective moves 244 of 261 → 201 of 219); in self-play the dwarfs' mean return
        stays ~−0.1, battles ending with the dwarfs gone ~50-60 and the trolls gone
        ~20-28 times a step. Huge headroom if the dwarfs' policy learns properly — the
        argument for policy target pruning. **Decided next** (the user, 2026-10-04):
        forced playouts and policy target pruning, behind a switch. Note: pruning
        changes each position's policy target, not the number of positions stored;
        with our 100 simulations it removes only ~(k P N)^½ ≈ 1-4 visits from each
        noise-boosted move (KataGo's searches have 600-1,000 visits), so whether it
        cleans our targets enough is measured first — the noise diagnostic on pruned
        targets (two seeds' agreement, G' raw: 2%); if too little, weaker noise for
        the dwarfs is the next lever. Then a run against G' at equal steps; the hybrid
        head decided after it (the user: first see that the dwarfs learn).
        **Built 2026-10-04** (our copy, behind `--policy_target_pruning`, default off):
        `MCTSBot`'s new `forced_playouts_k` (0 off) gives a root child with playouts
        but fewer than (k P N)^½ an infinite selection value; `PrunedRootVisits` (in
        `thud/az/mcts.h`) subtracts up to that many playouts from every child but the
        most visited while its PUCT value, the mean held, stays below the best's, and
        zeroes a child left with one; k = 2 as KataGo. In self-play the actors search
        with forced playouts and record the pruned counts as the policy target; the move
        is still chosen from the unpruned counts, the evaluator's and the matches'
        searches unchanged. **Tests** (`thud/az/pruning_test.cc`, new): five hand-built
        children against values worked out by hand (the most visited kept; one above
        the best's PUCT at once kept; one pruned to a single playout dropped to 0; one
        stopped by the PUCT bound before n_forced; an unvisited one 0), a planted error
        (the single-playout rule removed) caught; in 40 real searches (G'44, 100
        simulations, root noise) visited root children left below n_forced: 6 of 809
        with forced playouts, 62 of 807 without — at 100 simulations n_forced is only
        ~1-4 playouts, so forcing binds for few children; `identity_test` 12 of 12
        with the switch off. **Test plan** (the user asked, 2026-10-04): equal steps,
        not equal time — pruning is free and forced playouts keep 100 simulations a
        move, so a step costs the same; first the noise diagnostic on pruned targets,
        then a run of G''s settings with pruning to step 16 (one night), judged first
        by the new statistics (the dwarfs' prior moving away from uniform by steps 8-16:
        G'16 0.003 nats, C16 0.40) and then by matches against G'16.
        **The diagnostic says it does not work at our scale** (2026-10-04,
        `az_noise_probe` extended to pruned targets; the pilot's positions, two noise
        seeds): G'44's dwarf targets carry 65% of their mass on noise-boosted moves raw
        and 65% pruned, 15.2 against 14.7 effective moves, the two seeds' targets 0.758
        and 0.761 apart; E44 alike (41% / 41%). Why: pruning removes only *forced*
        extra playouts, and at 100 simulations there are almost none; the noise acts
        earlier — with a near-flat prior it reshapes the prior PUCT itself uses, so the
        noise-boosted moves are visited legitimately and pruning leaves them. So no
        training run with it. (The diagnostic also shows G'44's dwarf prior 0.076 nats
        below uniform, against 0.039 at step 39: learning slowly at the end of G'.)
        **Next candidate: a policy target from the search's values, not its visits** —
        Gumbel AlphaZero's (Danihelka et al., "Policy improvement by planning with
        Gumbel", ICLR 2022; the paper cited above for "AlphaZero can fail to improve its
        policy network, if not visiting all actions at the root"): π' = softmax(log π +
        σ(completed Q)), the completed Q being each visited move's search value and, for
        unvisited moves, the mixed value (the network's value blended with the
        prior-weighted mean of the visited moves' values), rescaled to [0, 1]; σ(q) = (50
        + the largest visit count) × 0.1 × q (DeepMind's `mctx`,
        `qtransform_completed_by_mix_value`, read 2026-10-04: `maxvisit_init` 50,
        `value_scale` 0.1, `rescale_values` on). The target raises the moves the search
        judged good and lowers those it judged bad by their values, wherever the
        visits went — so noise choosing which moves get evaluated no longer becomes the
        target. Used here with our PUCT search (the paper pairs it with its own Gumbel
        root search — an adaptation to test). The user asked whether training toward
        values is wise (picking the final move by value instead of visits plays
        badly — the "robust child" rule): the target does not choose the move (we still
        play the most visited), it shifts the prior's log-probabilities by a bounded
        σ(Q) rather than taking the maximum, and unvisited moves get an average; but
        with ~5 visits a move our Q values are noisy, so it trades root noise for value
        noise — not settled by the literature for our case. Kept in reserve. If ever
        used with our PUCT search: σ does not discount rarely visited moves (its scale
        follows the *largest* visit count; a move with 1 visit enters with full weight —
        Gumbel's own search gives its candidates equal visits), so add the user's
        threshold (moves under m visits count as unvisited) or shrink each Q toward
        the mixed value by n / (n + n0).
        **More simulations do not fix it either** (2026-10-04, `az_noise_probe
        sims=N`, G'44's dwarf searches): two noise seeds' most visited moves agree 6% at
        100 simulations, 11% at 200, 10% at 400 (with the noise-free search 10%, 16%,
        14%); the extra simulations spread the search (effective moves 15, 24, 37)
        instead of settling it — with a flat prior over ~220 moves even 400 is ~2
        visits a move. E44, whose prior learnt, agrees 49% at 100. **So the cure is a
        prior that learns early**: C's small buffer started the dwarfs' prior by step 16
        (0.40 nats; seeds 25%), G's 7x did not (0.10), the buffer the only difference —
        **the growing buffer** (C's 65,536 at first, then KataGo's formula with c =
        65,536) with augmentation is the best-supported candidate, Gumbel's target in
        reserve. Open risk: augmentation slowed the dwarfs' prior (G'16 0.003 against
        G16 0.10), and C with augmentation was never run; the per-step statistics show
        it within a few steps.
        **Built 2026-10-04** (the user's go-ahead; `--replay_buffer_start_size`, default 0
        = every position stored, as upstream): `GrowingBufferSize` and `SampleNewest` in
        `thud/az/alpha_zero.h` — the learner (and the new-against-trained measure's
        trained sample) draws only from the newest W(N) positions, W = N up to the
        start, then start (1 + 0.4 ((N / start)^0.75 − 1) / 0.75); distinct samples by
        Floyd's algorithm; `growing_buffer_size` logged per step. **Tests**
        (`thud/az/growing_buffer_test.cc`, new): the formula against values worked out by hand
        (153,375 at 350,000 generated, 300,431 at a million, start 65,536); samples all
        among the newest, distinct, as many as asked, before and after the buffer wraps;
        uniform by a chi-square test (311 and 332 for 299 degrees of freedom, below the
        99.9% point 375; a first min/max bound was poorly calibrated — the extremes of
        300 counts — and replaced); control, upstream's whole-buffer `Sample` draws
        older positions too; a smoke run (start 3,000) logged buffer sizes 2,160, 3,526,
        4,259 — the formula's values. **Run W** (`~/thud-runs/stage5b_W.sh`, queued
        2026-10-04 after the target-quality run): G''s settings with
        `--replay_buffer_start_size=65536`, fresh, to step 16; judged first by the dwarfs'
        prior (G'16 0.003 nats, C16 0.40), then W16 against G'16 and C16, W against the
        anchor, `az_noise_probe` on W16. **Result to step 16** (2026-10-04 16:36 to
        2026-10-05 01:16; the buffer 22,036 → 153,778 positions): **the dwarfs' prior did
        not start** — effective moves within 1-2 of the legal moves at every step, its
        top move the most visited in 0.6-1.2% of dwarf positions; on the pilot's positions
        0.010 nats below uniform, two noise seeds agreeing 0% (C16 0.40 and 25%, G16 0.10
        and 2%, G'16 0.003 and 0%). **And W16 is weaker than G'16**: W16 vs G'16 −10.4
        (−14.7 to −6.1, 31 of 40 pairs lost), vs C16 −1.5 (−5.5 to +2.6); against the
        anchor W8 / W12 / W16 −2.3 / +18.4 / +25.6 — its dwarfs as G''s (+13.4 at 12 and
        16, G' +13.1, +12.7), **its trolls far behind** (+0.2, +5.0, +12.2 against G''s
        +12.2, +23.6, +22.6; p < 0.001 at each step). Ladder: W16 −16.1 ± 3.7 against E44
        (G'16 −7.1, C16 −13.1). Reading, with the caveat of one run per setting (early
        training varies between runs, and run-to-run variation is unmeasured): the pattern
        of the dwarfs' prior at step 16 — C 0.40 (small buffer, no augmentation), G 0.10
        (7x, none), W 0.010 (growing, augmentation), G' 0.003 (7x, augmentation) — points
        to **augmentation as the main brake on the dwarfs' early policy**, the buffer's
        size second; the growing buffer did not help it and coincided with slower trolls.
        Run W continues to step 29 (`stage5b_W_continue.sh`), to see whether its prior
        starts later and how W29 compares with G'29.
        **Result to step 29** (resumed 2026-10-05 01:17, step 29 at 06:42, matches until
        09:23; the user working on the laptop overnight — equal steps, unaffected):
        - **The dwarfs' prior started at step ~21**, 15-20 steps before G''s: its top move
          the most visited in 3.0%, 4.6%, 7.0%, 8.7% … 15.4% of dwarf positions at steps
          21-29 (G' at 39-44: 2.5% → 7.7%); on fresh positions its dwarf policy beats a
          uniform prior by 0.72 nats at step 29 (0.23 at 20); on the pilot's positions
          0.165 nats below uniform, two noise seeds agreeing 20% (G'29 0.013 and 0%).
        - **But W29 is far weaker**: against G'29 **−20.2** (−24.5 to −15.9, 35 of 40
          pairs lost), C29 −6.6, D29 −11.7. Against the anchor its dwarfs equal G''s at
          every step (+8.5, +14.6, +10.2 at 20, 24, 29), **its trolls fall away** — +12.2,
          +8.8, −3.2, +3.8 at steps 16, 20, 24, 29 against G''s +22.6, +14.6, +15.5, +22.8
          (p < 0.001 at 24 and 29). In its own self-play the sides became balanced (the
          dwarfs' mean return ~0 from step 22; at step 29 the trolls captured out 51 times,
          the dwarfs 24): its trolls learnt to play its own dwarfs and lost strength
          against everyone else — the drift run C showed for the dwarfs with a small
          buffer, now on the trolls' side. Steps 19-20 a crisis like G''s at 33-37 (the
          trolls' legal moves ~22 → 56; the value loss on new troll positions 0.49 against
          0.055 trained).
        - Ladder: W29 −16.9 ± 3.0, W16 −16.3 against E44; G'29 +5.5, G'44 +6.9.
        - **Reading** (one run per setting): the growing buffer starts the dwarfs' policy
          earlier but cost far more strength than it bought; **G' — a stalled dwarf
          policy, a large buffer, augmentation — is still the strongest**, its dwarfs
          carried by the value head. So the dwarfs' policy is not, at this stage, what
          limits strength (the user had wondered whether we were worrying about it too
          much: the evidence now says so, for the CPU's short runs). **G''s settings stay
          our baseline** (confirmed by the user, 2026-10-05; G' and W differ only in
          `replay_buffer_start_size`, besides their clock-seeded random numbers); the
          growing buffer is not adopted. The dwarfs' policy remains
          worth watching in the long GPU runs (G''s started by itself at ~40).
        **Do more simulations bring the dwarfs' targets closer to a deep search?** (the
        user, 2026-10-04: with a near-flat prior, 200 simulations may approximate the
        truth better than 100 — the question an equal-time comparison does not answer)
        `~/thud-runs/target_quality_Gaug44.sh`: G'44's positions at 100 / 200 / 400 with
        noise against 4,000 and 16,000 without (a million simulations would take ~10
        minutes a position and still be judged by the same value head; 4,000 against
        16,000 shows whether the reference has settled). If 200 is clearly closer, a
        per-side budget (200 for the dwarfs, 100 for the trolls, ~1.5x the compute) is
        the next test. **Result** (2026-10-04 15:52-16:36, 111 dwarf and 113 troll
        positions, `target_quality_Gaug44.jsonl`): **only slightly closer** — the
        dwarfs' top move agrees with the 16,000-simulation search 5.4% at 100, 7.2% at
        200, 9.9% at 400 (neither gain significant), the distance 0.833, 0.756 (−0.078,
        −0.099 to −0.056), 0.670 (−0.164); against 4,000: 9.9%, 14.4%, 15.3%. All far
        from a deep search — D29, whose prior had learnt, agreed ~52% at 100 against its
        2,000 — and the deep reference itself has not settled for the dwarfs (4,000
        against 16,000: 52% agreement, distance 0.215; trolls 68%). So a per-side budget
        buys a little, not a fix; the prior is the problem. **Parked** for the GPU phase,
        where simulations are cheap; run W (the growing buffer) is the experiment that
        matters. A cheap test: dwarf searches of G'39 at 100 simulations with two
      noise seeds and without noise — how much the visited moves and the most visited
      move follow the noise.
    - **A crisis and a recovery, steps 33-37**: the dwarfs' mean return in self-play fell
      from ~−0.2 to −0.89 and recovered to −0.09 by step 39; the trolls' legal moves
      doubled (~30 → 64: new kinds of positions); the value loss on new dwarf positions
      jumped from 0.04 to 0.54 while staying ~0.05 on trained ones — self-play found
      positions the value head did not know, and it adapted within ~5 steps. Exactly
      what the new-against-trained measure per side is for.
    - **G' continued again, steps 45-73** (2026-10-05 14:44 to 2026-10-06 03:07; stopped
      at step 54 for the replay buffer fix and resumed at 19:56; stopped after step 73 at
      the user's request, the power adapter very hot; its evaluation not yet run). **The
      dwarfs' prior took off, then collapsed onto few moves**: its effective moves 92% of
      the legal ones at step 44, 69% at 54, 32% at 62, 5% at 72 (~14 of ~285); its top
      move the search's choice 8% → 41% → 68% → 78%; its gain over uniform on new
      positions 0.32 → 1.12 → 2.18 → 3.40 nats; the search visiting a median 20 → 16 →
      12 → 7 moves and moving the prior ever less (2.34 → 1.90 → 1.46 → 0.79 nats).
      Meanwhile the dwarfs' self-play margin rose from ~−4 to +0.6 (step 60) and fell to
      −9.3 (72); games more than doubled (238 → 540 turns a game, steps 45-48 against
      69-72), more of them at a limit (2 → 7-11 a step), the dwarfs' wipe-outs of the
      trolls 29 a step (56) → 3 (72); long hurls nearly gone (0.12 → 0.04 a game) and the
      2-move openings 97% → 70% distinct (`analyse_games.py`, 1,082 games). The trolls'
      policy sharpened too (0.08 → 0.37 nats over uniform). No value crisis (new and
      trained value losses 0.03-0.04). This looks much like run C's narrowing (its long
      hurls 0.02-0.04, openings 65-68% distinct) — a policy teaching itself to narrow,
      the search no longer correcting it — but G' has the 7x buffer and augmentation, and
      a sharper policy may simply be right: only fixed opponents can tell, per side.
    - **G'73's evaluation (2026-10-06 14:35-16:26, part 1 of
      `~/thud-runs/stage5b_Gaug_eval73.sh`; mains, no pause): from step 44 to 73 the
      dwarfs lost and the trolls gained — no overall progress — but the strength curve
      below shows a peak at step 64 in between.**

      | G'73 as trained against | Pairs | Per pair (95%) | W / D / L | As dwarfs / as trolls | G'44 against the same: per pair; as dwarfs / as trolls |
      |---|---|---|---|---|---|
      | G'44 | 40 | **+4.70** (+1.89 to +7.51) | 27 / 1 / 12 | −3.33 / +8.03 | — |
      | E44 | 40 | +0.12 (−3.71 to +3.96) | 19 / 1 / 20 | −8.60 / +8.72 | +7.97; −2.40 / +10.38 |
      | A14 | 40 | +3.10 (+0.62 to +5.58) | 27 / 0 / 13 | −6.90 / +10.00 | +3.23; −3.52 / +6.75 |
      | the anchor A0 | 20 | +26.55 (+23.97 to +29.13) | 20 / 0 / 0 | +1.55 / +25.00 | +31.50; +12.10 / +19.40 |

      Per side against the same fixed opponents (Welch): **the dwarfs worse every time**
      — against E44 −6.20 (p = 0.006), A14 −3.38 (p = 0.015), A0 −10.55 (p < 0.001); the
      trolls better against A14 +3.25 (p = 0.006) and A0 +5.60 (p < 0.001), even against
      E44 (−1.65, p = 0.17). The noise diagnostic: root noise no longer decides the
      dwarfs' searches — two seeds' most visited agree 78% (G'44 6%, E44 49%), the prior
      1.47 nats below uniform (G'44 0.08, E44 0.94); the trolls' 16% and 0.30. **Ladder:
      G'73 +4.8 ± 2.3** (as dwarfs −2.6, as trolls +7.4) against G'44's +4.4 ± 2.2 (+1.4,
      +3.0) and G'29's +5.1 ± 3.0 — the same within the errors. The fit flags G'73's
      matches as non-transitive: against G'44 observed +4.7, predicted +0.4; against E44
      +0.1, predicted +4.6 — its trolls beat G'44's dwarfs in particular. The promotion
      rule as it stood was met (G'73 beat the top anchor G'44 in 40 pairs, interval
      above 0) while the ladder showed no overall gain and weaker dwarfs: **G'44 stays the
      top anchor, and the rule now also needs a higher ladder rating** (the user,
      2026-10-06; *How we evaluate networks*) — G'73 − G'44 +0.4, −2.0 to +2.8.
      So the dwarfs' policy, once it began to learn (step ~40), narrowed past what helps:
      the search stopped correcting it (KL 2.34 → 0.79 nats), much like run C's drift
      but with the 7x buffer and augmentation.
    - **The strength curve** (part 2, 2026-10-06 16:54-19:38, the evaluation watcher's
      first real use: each checkpoint against G'44 and A14, 20 pairs each; the ladder
      refitted with every match, G'44 now +3.2 ± 2.1):

      | Checkpoint | Rating (95%) | As dwarfs | As trolls | The dwarfs' prior, share of legal |
      |---|---|---|---|---|
      | G'44 | +3.2 ± 2.1 | −0.4 | +3.6 | 92% |
      | G'48 | +5.0 ± 4.0 | −2.6 | +7.6 | 83% |
      | G'56 | +5.6 ± 3.9 | +1.5 | +4.0 | 62% |
      | **G'64** | **+10.4 ± 3.9** | **+5.2** | +5.2 | 20% |
      | G'72 | +6.1 ± 3.8 | +3.5 | +2.6 | 5% |
      | G'73 | +4.4 ± 2.3 | −2.5 | +6.9 | ~5% |

      **G'64 is the peak**: G'64 − G'44 +7.2 (+3.7 to +10.8), G'64 − G'73 +6.0 (+2.0 to
      +10.1); its neighbours borderline (G'64 − G'56 +4.9, −0.0 to +9.8; G'72 − G'64
      −4.4, −9.2 to +0.5). So the dwarfs' narrowing first helped — at step 64 their prior
      covered ~20% of the legal moves and agreed with the search 67% of the time, the
      best dwarfs of the run — and then hurt, by step 72-73 (5%, 78%). G'64 meets the
      tightened rule's ladder test; its head-to-head with G'44 (+9.6) has only 20 pairs
      (the rule needs 40). Caveat: the per-side numbers of the watcher's checkpoints
      rest on two opponents and 20 pairs each — G'72's dwarfs +3.5 against G'73's −2.5
      one step later shows how noisy they are; the overall ratings are firmer.
    - **G'64 confirmed** (2026-10-07 02:28-04:14; 40 pairs each, as trained): against
      G'44 with a new seed **+8.60 (+5.87 to +11.33), 32 / 1 / 7** — as dwarfs +3.25, as
      trolls +5.35; against E44 +2.58 (−0.82 to +5.97), 24 / 2 / 14 — as dwarfs −4.58, as
      trolls +7.15. Against E44, per side (Welch): its dwarfs better than G'73's (+4.02,
      p = 0.025) and not significantly different from G'44's (−2.18, p = 0.31), its
      trolls worse than G'44's (−3.22, p = 0.021). Ladder (refitted, 3,000 games):
      **G'64 +7.4 ± 2.3** (dwarfs +1.5, trolls +5.8), G'72 +4.8, G'73 +3.6, G'44 +1.6;
      **G'64 − G'44 +5.8 (+3.7 to +7.9)**. So **G'64 passes both tests of the tightened
      promotion rule — promoted to top anchor** (the user, 2026-10-07). E44 stays non-transitive with the G'
      family: G'44 beats it by more than the ratings predict (+8.0 against +1.6), G'64
      by less (+2.6 against +7.3).
    - **Run H** (2026-10-07 04:14-11:00, steps 65-83, mains, no pause; G' branched at
      step 64 with the dwarfs' policy softmax temperature 1.5): **the dwarfs' collapse
      did not happen** in 19 steps, where G' collapsed within 8 from the same start —
      the dwarfs' prior stays at 13-34% of the legal moves (mostly 15-25%; G' 18% → 5%
      by step 73), its top move the search's choice 39-57% (G' 71% → 78%), the search
      moving it 1.46-1.86 nats (G' 1.18 → 0.79), their searches over 10.4-12.1 effective
      moves (G' 5.7 → 4.2), their self-play margin −3.2 to +1.5 (G' −1.9 → −9.3), the
      trolls wiped out in 15-31 games a step (G' 14 → 3-5). Self-play ~12% slower (~17.5
      positions a second against ~20; wider searches find fewer positions in the
      cache, likely). Its checkpoints are evaluated as trained: `az_match` takes
      `temperature_a` / `temperature_b` (built 2026-10-07; test: `1,1` plays the same
      games as none, `1.5,1` different ones — the control), the evaluation watcher reads
      each run's temperature from its `config.json`, and the ladder counts a network
      searching with another temperature than its run's as another player ("H72
      [temperature none]"). **Result** (`~/thud-runs/eval_runH.sh`, 2026-10-07
      12:14-16:28: the watcher on H68-H80 against G'64 and G'44, 20 pairs each; H83
      against G'64, 40 pairs): **run H is stronger at every step, and it is the dwarfs.**
      Ladder (refitted, 49 matches; against E44): H68 +14.9 ± 3.8, H72 +15.9, H76 +12.4,
      H80 +18.7 ± 3.9, H83 +18.7 ± 4.1 — where G' from the same start fell (G'64 +6.5 ±
      2.1, G'72 +5.0, G'73 +3.7). As dwarfs H68-H83 +9.2 to +14.2 (H83 +14.2 ± 2.9)
      against G'64's +3.3, G'72's +3.2, G'73's −2.6; as trolls +3.2 to +6.9, G''s +1.7 to
      +6.3 — no clear difference. H76's dip is within the noise (± 3.8). **H83 against G'64: +11.75
      a pair (+9.0 to +14.5), 37 of 40 pairs**, as dwarfs +10.55, as trolls +1.2; ladder
      difference **H83 − G'64 +12.2 (+8.7 to +15.6)**, H80 − G'64 +12.1 (+8.6 to +15.7).
      **H83 meets both tests of the promotion rule — promoted by the user** (2026-10-07
      evening; its rating rests on G'64 alone, H80's on G'64 and G'44). Proposed: **run H the main line**
      (no collapse, its dwarfs ~+10 stronger on our ladder) — with the caveat of the same
      day's outside opponents (*How we evaluate networks*): the ladder measures our
      networks against each other, and how H83 fares against players without a network
      is being measured the same night (`~/thud-runs/outside_2026-10-07.py`, hexparrot
      first).
    - **Training the dwarfs better** (discussed with the user, 2026-10-06; sources: Leela
      Chess Zero's `--policy-softmax-temp`, default 1.36, "higher values make priors
      closer to each other, widening the search"; Danihelka et al., ICLR 2022; MiniZero,
      arXiv 2310.11305: with 200 simulations plain AlphaZero matched or beat the Gumbel
      variants on 9x9 Go and Othello, Gumbel wins with few, and "progressive
      simulation" — more simulations as training goes on — helped): the collapse fits
      too few simulations for a confident prior. Order agreed: (1) per-side search
      settings in our copy — **built 2026-10-06**: `--player_policy_temperature`
      (Leela's policy softmax temperature per player, at every node of that player,
      before root noise; `MCTSBot::SetPolicyTemperatures`) and `--player_simulations`
      (self-play simulations per player), both recorded in `config.json`, off by
      default; checked by `thud/az/search_settings_test.cc` (temperature 1 changes no
      visit; 2 flattens the dwarfs' root priors and not the trolls'; the trainer's
      searches get their settings; old configs load). (2) The search-only filter on
      G'64's positions (100 / 200 / 400 / 800 against 4,000 and 16,000, with the binary
      of G'44's filter, so the two compare directly) — how much more search changes G'64's
      own targets; not the temperature (its reference would share the prior's bias).
      Stopped on 2026-10-07 at 91 positions: with 32 threads and the 16,000 reference
      it held 8.0 GB and, beside the confirmation matches, filled RAM and swap; rerun
      alone with 16 threads (2026-10-07 11:30-12:13, 143 dwarf and 144 troll positions,
      `target_quality_Gaug64.jsonl`). **Result: more search barely moves the dwarfs'
      choice; it helps the trolls more.** Against 16,000 simulations the dwarfs' most
      visited move agrees 28.0% at 100, 28.7% at 200, 30.1% at 400, 32.2% at 800 (over
      100: +0.7, +2.1, +4.2 points, none significant — 800's interval −0.9 to +9.3); the
      distance falls 0.641, 0.616, 0.577, 0.527 (every step significant, 800 −0.114,
      −0.136 to −0.092; no flattening by 800); the mass on the reference's best falls
      0.174 → 0.146 (more simulations spread the visits of a sharp prior the reference
      mostly shares). The trolls: 6.9%, 14.6%, 15.3%, 19.4% (+7.6, +8.3, +12.5 points,
      200 and up significant), distance 0.413 → 0.324. Against G'44's filter: the
      dwarfs' agreement at 100 rose from 5.4% to 28.0% — the sharper prior, not the
      search, made that difference — while what 4x more search adds stays small (G'44
      +4.5, G'64 +2.1 points at 400). The reference has not settled: 4,000 against
      16,000 agree 48% for the dwarfs (G'44 52%), 62% for the trolls (68%); against
      4,000, 800 gains the dwarfs +9.8 points (+3.2 to +16.3), but that reference shares
      more of 100's errors. A limit made concrete the same day: the reference is the
      same network searching longer and shares its blind spots — against players
      without a network G'64 loses material it never sees (*How we evaluate networks*,
      outside opponents) — so the filter measures closeness to the network's own deep
      search, not to good play.
      (3) **Run H**: G' branched at step 64 with the dwarfs' temperature 1.5, its
      control G''s own steps 65-73; the buffer as it was at step 64 rebuilt from step
      73's by `thud/experiments/az_buffer_truncate.cc` (259,963 of 458,752 positions
      kept, the 198,789 added after step 64 dropped; its control: a loaded and re-saved
      buffer byte-identical to the trainer's file). (4) If the filter shows more
      simulations clearly help: a branch with 400 dwarf simulations — **not shown**
      (2026-10-07: 400 and 800 bring the dwarfs' choice no significantly closer to a
      deep search; the trolls' gain more), so no such branch for now. On the GPU:
      playout caps with deep dwarf searches, raised over training; tree reuse once
      searches are deep; Gumbel AlphaZero only if the dwarfs' budget has to stay
      small.
- **The value of untried moves**: the parent's value minus a reduction (KataGo, Leela
  Chess Zero) or a loss (AlphaZero) instead of OpenSpiel's 0. The first runs showed the
  dwarfs' searches far too broad (*Margins as the value target*), so it is stage 3a,
  first (user, 2026-09-27).

**If we ever fall back to the Python route** (user, 2026-09-25): first **re-verify the
layout-bug findings below**, then put the fix into **one concise PR, including experiments
that verify its correctness — for example on tic-tac-toe, chess and Thud**. An upstream PR
can carry only the tic-tac-toe and chess experiments, since Thud is not upstream (see the
pre-PR checklist); the Thud evidence would stay in this fork. The uncompiled inference
(above) is a separate flaw and would need its own fix.

**The Python models' layout bug** (found 2026-09-25):

- Both Python models reshape each observation to `game.observation_tensor_shape()` and pass
  it straight to flax's `nn.Conv` (`model_linen.py:209`, `:217`; `model_nnx.py:311`,
  `:322`). OpenSpiel's observations are planes first ("First dimension interpreted as
  selecting from 2D planes", `docs/api_reference/game_observation_tensor_shape.md:28`);
  `nn.Conv` takes the last axis as channels. Nothing transposes on the way
  (`alpha_zero.py:246` → `:455` → `:589` → `:144` → `model_linen.py:209`). For Thud the
  first kernel has 15 input channels — the board's columns — instead of 6, and the 3x3
  windows slide over (plane, row).
- A regression: the TensorFlow model of March 2020 transposed planes-first input
  (`data_format="channels_first"`, `permute_dimensions(torso, (0, 2, 3, 1))`, passed by the
  tic-tac-toe example); the rewrite of 2020-03-23 (`bcdb0b44`, "Switch to an explicit graph
  model") dropped it, and the 2025 flax port kept that. No upstream issue or PR mentions it
  (searched 2026-09-25).
- It hurts learning (`thud/experiments/az_layout_probe.py`): OpenSpiel's own model and
  update step, unmodified, resnet 32 x 2, 1,500 steps of 128, 3 seeds per variant, the same
  positions from random games — fed as they are, or transposed to planes last with a
  matching input shape. On held-out positions, mean of the seeds (range):

  | Task | Baseline | As is | Planes last |
  |---|---|---|---|
  | Dwarfs: is a hurl available? (value head) | 66.9% | 79.0% (77.4-81.0) | **98.0%** (97.9-98.2) |
  | Trolls: is a capture available? (value head) | 91.8% | 91.2% | **99.4%** (99.3-99.5) |
  | Dwarfs: policy mass on hurls | 1.2% | 13.7% | **68.1%** |

  The baseline is a constant guess of the more frequent answer, or a uniform policy. As is,
  the model plateaus by step 750; planes last, it reaches 97% on the dwarfs' question by
  step 500. Planes last costs about 1.7 times as long per step and still wins at equal
  time. (The trolls' policy scored about 99% in both: troll capture steps have action IDs
  of their own, so the policy needs no board reading to prefer them.) Limits: a supervised
  task on a small network, not full training; a deeper network might partly compensate.
- Why nobody noticed is a guess: it still learns, and on a 3x3 board one 3x3 window covers
  the whole board anyway; the damage grows with the board, and serious users probably
  train with the C++ version.

---

## Upstreaming to OpenSpiel — pre-PR checklist

Not a near-term goal, and it may be blocked outright (see step 1). Recorded now because
several steps are cheap to honour as we go and expensive to retrofit — above all keeping our
files out of `open_spiel/` and keeping `master` clean.

**1. Ask before polishing.** OpenSpiel's contributing guide says to contact the maintainers
*before* writing a large piece of code, and they keep a "Call for New Games" issue. Raise the
copyright question in that first contact: their guide explicitly warns that "some games may
have copyrights which might require legal approval", and Thud is commercially published by
Trevor Truran / The Cunning Artificer. A "no" here makes every later step moot, so ask early.

**2. Strip copyrighted text.** Game *mechanics* are not copyrightable, but the *expression*
of them is, and `thud/THUD_RULES.md` quotes the official rules verbatim in places.

Three layers guard this, because **no GitHub feature can block a file from being
upstreamed** — a PR is just a diff between two branches, and nothing in a file's contents can
veto it:

- *Structural (strongest).* Build the PR branch so our files were never on it. Nothing to
  strip means nothing to forget.
- *Mechanical.* `.githooks/pre-push` refuses any push whose target remote URL is
  `deepmind/open_spiel` when `CLAUDE.md` or anything under `thud/` is in the diff. Pushes to
  our own fork are unaffected. Requires `git config core.hooksPath .githooks` per clone, and
  is bypassable with `--no-verify` — a backstop, not a guarantee.
- *Advisory.* An uppercase DO-NOT-UPSTREAM banner at the top of `thud/THUD_RULES.md`, plus
  the rule in `CLAUDE.md`. Realistically this is the layer that matters most, since the agent
  preparing a PR reads those files.

Note that `.gitattributes export-ignore` does **not** help here: it only affects
`git archive` output, not pushes or pull requests.

- `thud/THUD_RULES.md` must **not** be upstreamed at all.
- Any rules description that does go upstream — header comments, the `docs/games.md` entry —
  must be written from scratch in our own words, with no quoted phrasing.
- The name "Thud" and its Discworld associations are plausibly trademarked. Flag this to the
  maintainers; it may require a rename or explicit permission.

**3. The PR branch contains only these files.** Nothing from `CLAUDE.md` or `thud/` — in
particular not `thud/experiments/`, whose scripts run hexparrot/thudgame's engine (cloned
outside this repo) to produce the reference numbers our tests quote.

- `open_spiel/games/thud/{thud.h,thud.cc,thud_test.cc}`
- `open_spiel/games/CMakeLists.txt` — game sources plus the test target
- `open_spiel/python/tests/pyspiel_test.py` — the `thud` short name
- `open_spiel/integration_tests/playthroughs/thud.txt` — generated, not hand-written
- `docs/games.md` — one table row: status badge, name, players, deterministic, perfect-info,
  description

The upstreamed files must not point into `thud/` either. Comments in
`open_spiel/games/thud/` cite `THUD_RULES.md` and its section numbers, `thud/PLAN.md`, and
the scripts in `thud/experiments/`. Rewrite them to stand on their own: keep the facts (for
example, that `TestPerft`'s counts come from hexparrot/thudgame at commit 7b171108) and drop
the pointers. This lists them:
`grep -rniE '[^/]thud/|THUD_RULES|section [0-9]' open_spiel/games/thud/`

**4. Remove our Apache 2.0 "modified file" notices** from `games/CMakeLists.txt` and
`pyspiel_test.py`. Those exist because *we* distribute a modified fork (Apache 2.0 §4(b));
once the changes are upstream they are no longer third-party modifications and the notices
are just noise in someone else's file.

**5. Style and hygiene.** `pip install pre-commit && pre-commit install`; clang-format for
C++; follow the Google C++ style guide. Commit from Linux so line endings stay LF — OpenSpiel
explicitly calls out CRLF contamination from Windows contributors.

**6. All tests green.** Full `ctest`, `pyspiel_test.py`, and the playthrough must regenerate
byte-identically.

**7. Branch hygiene.** Rebase onto current upstream `master` and open the PR from a branch
carrying only the upstreamable commits. This is the whole reason `master` stays clean and our
diff to existing files inside `open_spiel/` stays at the two registration points.

**8. Expect a wait.** PRs are merged in batches, roughly every two weeks.

### A first, smaller PR: the replay buffer's memory (agreed with the user, 2026-10-05)

Generic, no Thud content, so none of the copyright steps above apply: upstream's
`CircularBuffer::Add` copies into full slots, which keep their largest size, and
`SerializableCircularBuffer::LoadBuffer` leaves spare capacity (*Instrumentation*, the
buffer's memory). Upstream's guide calls bug fixes "straightforward to be included" and asks
for an issue first only for large or design changes, so a PR directly. None of the three
files has changed upstream since our copy (checked against upstream `master`, 2026-08-31).

1. **The Google CLA**, signed by the user for the GitHub account `lemony-fresh`
   (<https://cla.developers.google.com/>), covering the commit address.
2. **Commits only as `lemony-fresh <6112333+lemony-fresh@users.noreply.github.com>`**, the
   GitHub noreply address (the personal one is never to appear in a public commit: the fork's
   32 commits were rewritten to the noreply address on 2026-10-05).
3. **A branch off upstream `master`**, not `thud` — **prepared 2026-10-06** (branch
   `replay-buffer-memory`, a git worktree in `~/open_spiel-buffer-memory`, not committed;
   the draft description, for the maintainers, in `~/open_spiel-buffer-memory_PR.md`):
   `open_spiel/utils/circular_buffer.h` — `Add(T value)`, moved into its slot (the
   pass-by-value idiom for a stored argument: every caller is fixed without a change, an
   lvalue copied into the parameter as before, so upstream's `alpha_zero.cc` needs none);
   `serializable_circular_buffer.h` — `LoadBuffer` replaces each element by a copy of
   itself (libnop reads vectors of non-integral elements by `push_back`, deliberately
   without `reserve()`, `nop/base/vector.h`); a test in each of `circular_buffer_test.cc`
   (a slot replaced by a small vector keeps less than the large one's capacity) and
   `serializable_circular_buffer_test.cc` (a loaded vector of 1,025 floats keeps less than
   1.5 times its size) — no exact-capacity assertions (implementation-dependent). **Checked
   so far** (compiled directly against `libopen_spiel.so`): both test programs pass with
   the change, and **fail at exactly the new tests without it** (the controls), and run
   cleanly under AddressSanitizer and UndefinedBehaviorSanitizer.
4. **Tests — done 2026-10-06** (the worktree with its own CMake builds, upstream's default
   "Testing" one and a Release one with LibTorch, 6 jobs): `circular_buffer_test` and
   `serializable_circular_buffer_test` pass through `ctest`; so do `torch_integration_test`,
   `torch_model_test`, `torch_vpnet_test` and `dqn_torch_test` (DQN, the buffer's third
   user upstream); and upstream's `alpha_zero_torch_example`
   trains tic-tac-toe 2 steps (its buffer of 512 full at step 2) and resumes from its
   `config.json` to step 3 (loading the buffer, then overwriting full slots), exit 0 both.
5. **The user reviews** the diff and the description (our measurements, in our own words);
   push and PR only on the user's go-ahead. **Done 2026-10-06: PR
   [#1637](https://github.com/google-deepmind/open_spiel/pull/1637)** (commit `0c73c409`,
   only the noreply address; no co-author line, which Google's CLA check would also
   check). The CLA check (`cla/google`) passed at once: the user's CLA, signed with their
   Google account and the GitHub username, covers commits with the noreply address. Next:
   upstream's CI (`check-changes`) and the maintainers' review; merged in batches, at
   least every two weeks.

**Upstream's state** (checked 2026-10-17, the user asked): merges come in batches — 05-12,
05-22, 07-13 (a large one), 07-16/17, 08-11/12, 08-25, 08-31 — with releases 2.0, 2.0.1 and
2.0.2 in July and August; none since 08-31. On 2026-09-18 Marc Lanctot, OpenSpiel's lead,
announced he had left Google DeepMind and lost admin rights, handing maintenance to John
Schultz (@jhtschultz) and Zun Li (@rezunli96) (issue #1621; accepted 09-21). Since then no
merge, and on 10-01 Lanctot wrote that he "can't import PRs anymore" (PRs are imported
into Google's repository and synced out, hence the batches). Open PRs are piling up (51:
17 opened in September, 11 in October so far). So: maintained, in a handover — our #1637
and #1646 wait for the new maintainers' first batch. **Decided (the user):** wait a few
weeks, then ping them — around 2026-11-07 if nothing has moved. On 2026-11-07 nothing had (both
open, no comments; #1637's CI runs expired unapproved on 11-05, #1646's expire ~11-17): **wait
another month, ping on 2026-12-07** (the user).

### Further upstream candidates (2026-10-15)

Found while building the GPU checklist's features; each checked in upstream's own code
(`upstream/master`, 48401890).

1. **`json::FromString`'s comment** (`open_spiel/utils/json.h:161`) says it returns
   `nullopt` on a parse failure; `ParseError` in `json.cc` deliberately stops the program
   instead (its own comment says so). A PR fixing the comment was prepared (branch
   `json-fromstring-doc`, worktree `~/open_spiel-json-doc`, one commit with the noreply
   identity, the description in `~/open_spiel-json-doc_PR.md`); **the user decided not to
   open it** (2026-10-15). Nothing pushed.
2. **`SerializableCircularBuffer::LoadBuffer` ignores its reads' status**
   (`open_spiel/utils/serializable_circular_buffer.h:55-64`): a file cut short — which
   upstream's AlphaZero leaves when killed while it overwrites the buffer in place
   (`alpha_zero.cc:403`; a second Ctrl-C exits at once, `alpha_zero_torch_example.cc:90`)
   — loads without an error, only the positions before the cut, its count of positions
   added still the file's, which breaks the slots' order (`replay_buffer_test`, part 5,
   on upstream's class). A clear bug; no issue or PR upstream. **Decided (the user):** a
   PR of its own after #1637 is merged (#1637 changes the same function), with the
   read validation of our `ReplayBuffer::LoadBuffer` and a test.
3. **The legal policy** (our `VPNetModel::SetLegalPolicy`): upstream's AlphaZero masks and
   normalises the policy over every distinct action (`model.cc:210-211, 259-260, 335`,
   `vpnet.cc:161, 199-214`) — a general design whose cost grows with the action count
   (Thud 19,800, chess 4,674, Go 362, Hex 121). An optimisation, not a fix; measured here
   only with networks cheap to evaluate (chess, a tiny network: +49%), none with a real
   one on this CPU (chess 64 x 4: ±0). Revisit after GPU measurements.
4. **The learner's batch norms on a shared device** (found 2026-10-17, the design's §10,
   *E1's offline sweep*): `VPNetModel::Learn` sets the network to training mode
   (`vpnet.cc:270`) and `Inference` to evaluation mode (`:191`), on one shared module;
   `DeviceManager`'s mutex guards only its count of requests (`device_manager.h:71, 97`),
   and with one device `explicit_learning` must be off (`alpha_zero.cc:579`), so the
   inference threads serving the actors use the learner's network while it learns, and
   set it to evaluation mode during its steps. Reproduced on our copy (the same code):
   N161's training-mode losses on batches of its buffer, value 0.12-0.14, fall to
   0.023-0.027 with one inference thread beside the steps — the level our trainer
   reported throughout; so the batch norms normalise mostly by their running statistics
   while learning, and those are rarely updated. The batch norms' own counters
   (`num_batches_tracked`, one per batch in training mode) agree: in run N's step 161 the
   input batch norm counted 7 of the 64 learning batches, the deeper ones 11-51, rising
   with depth — an inference call under way when the learner switches to training
   apparently finishes its deeper layers in training mode, normalised by its few
   positions' statistics (run H's step 65 alike: 16-53). A real bug (the step's mode is not the one
   `Learn` sets; the parameters are also written while inference reads them). **Fixed in
   our copy** (2026-10-17: `thud/az/vpnet.h` — a reader-writer lock, the network kept in
   evaluation mode outside learning, each learning step's counts checked;
   `batch_norm_test` has upstream's class as its control). **Decided (the user):** a PR
   with a reproduction on Connect Four, prepared in a separate worktree once the runs are
   going; reviewed by the user before anything is pushed. **Prepared 2026-10-17**: branch
   `vpnet-batch-norm-race` (worktree `~/open_spiel-bn-race`, commit `cb154b7b`, the noreply
   identity, not pushed; the description `~/open_spiel-bn-race_PR.md`): a reader-writer
   lock in `vpnet.h`/`vpnet.cc` (Inference shared, Learn and LoadCheckpoint exclusive, the
   model in evaluation mode outside Learn), and `TestLearnUnaffectedByConcurrentInference`
   in `vpnet_test.cc` (Connect Four: two copies learn the same batches, one beside a thread
   calling Inference; equal losses required) — failing on unchanged upstream at the first
   step in 3 runs of 3, passing with the fix in 3 of 3; `torch_model_test`,
   `torch_integration_test` and the tic-tac-toe example pass. The comments shortened at
   the user's review (commit `cb154b7b`). **Opened 2026-10-17 as
   [#1646](https://github.com/google-deepmind/open_spiel/pull/1646)** (the user's
   go-ahead; only the noreply identity, no co-author line): the CLA check passed;
   upstream's CI (`check-changes`) and the maintainers' review next.

## Deferred decisions

Recorded here so they are decided deliberately rather than by accident.

| Decision | Blocked on |
|---|---|
| ~~Classical MCTS + evaluation function vs AlphaZero-style learning~~ | **Decided 2026-09-25 (user): AlphaZero-style learning, with OpenSpiel's C++ AlphaZero** — Phase 6. The Python AlphaZero's input-layout concern (noticed 2026-09-24) is verified and recorded there; any fix belongs in the training code, not in `ObservationTensorShape`, since every upstream board game reports planes first, as we do. |
| Local CPU training vs rented cloud GPU | **Direction 2026-09-25 (user): this CPU until everything works, then a cloud GPU.** When to switch follows from Phase 6's throughput step. For AlphaZero-style training the network, not the game, dominates the cost, and this machine has no CUDA GPU. |
| ~~`OPEN_SPIEL_BUILD_WITH_LIBTORCH` on aarch64 (needed for C++ AlphaZero)~~ | **Works (2026-09-25)**, with LibTorch 2.10 from PyTorch's aarch64 pip wheel and no change to upstream code; the tic-tac-toe control learns — Phase 6. |
| **Match-aware play** (raised 2026-09-25) | The single-battle agent first (**user, 2026-09-25**). A match is two battles with the sides swapped, won on the combined margin (`THUD_RULES.md` §9.5). Our agent maximises its **expected margin** in each battle, which maximises the expected match total, but not quite the chance of **winning the match**: in the second battle the right play depends on the margin carried over (leading by 10, the trolls only need to lose by less than 10, and should play safe). To learn that, the network needs the battle number and the carried margin as input — the battle number alone is not enough — for example as two constant observation planes. A separate network for the second battle would need the carried margin just the same. Two designs: (a) one OpenSpiel game per match, with the returns from the match result — exact, but twice as long, and the first battle learns from a target that includes the second's noise; (b) a single battle with the carried margin as a game parameter, sampled during self-play, as KataGo does with komi (its network input includes "Komi / 15.0 (current player's perspective)", arXiv 1902.10565, appendix A.1) — simpler, but the first battle is not strictly optimised for the match. A pure win/loss target drops any incentive to score once the match is decided, so a mix of the match result and a small score term is likely better (KataGo's search maximises the sum of a win utility and a bounded score utility, `u_score(x) = c_score * (2/π) * arctan((x - x_0) / b)` with `c_score` 0.5; same paper, appendix F). A rules and representation change, so decided with the user. |
| ~~**Our own copy of OpenSpiel's C++ AlphaZero and its MCTS**~~ | **Decided 2026-09-26 (user): yes**, for stage 3 of the roadmap. Needed for any change inside the search or the trainer (*Changes to the search and trainer*, Phase 6), not for growing the network. About 2,400 lines of AlphaZero plus 714 of MCTS, copied into `thud/` under our own namespace (so they cannot clash with the originals inside `libopen_spiel.so`), their Apache headers kept with our change notices, built with `build_az_program.sh`; upstream stays untouched. Cost: we maintain it, and upstream fixes no longer flow in (the C++ AlphaZero is unmaintained upstream anyway). |
| Whether to attempt upstreaming to OpenSpiel | Thud is commercially published; copyright question unresolved |
| **End-of-battle limits** (`THUD_RULES.md` §6: no-capture cap and hard turn cap) — **re-evaluate once our engine plays strongly** | A strong engine of our own. The current defaults rest on proxies only (random play and hexparrot's heuristic AI; see `PROGRESS.md`, session 2), and strong play may stall in ways the proxies never do. Re-measure on our engine's self-play: how games end (rout, no legal move, no-capture cap, hard cap), the longest no-capture stretches, and the "dead tail" after the last capture. Lower the no-capture cap if games regularly sit out the whole cap; raise it if it cuts off real manoeuvring. Both are game parameters, so no code change is needed. **Measured 2026-11-03** (`~/thud-runs/quiet_stretch.py`; R7's self-play at 400/200, steps 526-565, 983 games from 20 of the 64 actors' logs, at self-play's limit of 100 since 2026-10-19): every game ends at the limit, 199 plies on average, the last capture at ply 99 (median 82), so the final quiet stretch is 50% of the recorded positions; but play resumes after long quiet stretches — of those that reach 50 quiet turns 25% end with a capture, of those at 90 4.9%, the longest 99 — so a limit of 50 would change the result of 28% of the games to save ~25% of the plies (75: 12% for 12.6%); in matches at 200, R7_545 against R7_525 captured after 90 or more quiet turns in 15 of 80 games (the longest 195). Claude's reading: 100 is as low as it should go. **Read again 2026-11-23** (the user: the dwarfs lose most in the opening — would longer games let them capture more?; `thud/experiments/late_captures.py`, the 965 stop's matches at 200, 100 simulations, and 500 self-play games of steps 946-965 at 100): R8_965's dwarfs hurl 19-31 times per 1,000 turns in the first 25 after a capture, 0-2 in the next 25, next to never after — 2 hurls after 100 quiet turns in 240 games (8 of their 3,088 points); along the final stall their hurl reach (the finer evaluation's term) rises over its first ~50 turns (against R8_945 35 → 39) and is flat to 200, the trolls within a hurl ~0.02 throughout, the trolls' cohesion still rising (they bunch); our trolls do capture late against weaker dwarfs (R7_565's and R6_366's: 17-20 of ~1,100 points after 100 quiet turns); in self-play the dwarfs' rate at 25-99 quiet turns 1.2, 0.3, 0.4 per 1,000, the trolls' 4.2, 2.0, 1.6. So the limit cuts off no build-up of the dwarfs: a longer one in self-play would give a few tenths of a point a game, more to the trolls than to the dwarfs. |
| **An exploiter** (raised 2026-11-13; kept for later, the user, 2026-11-14; **at the end of R8's training, the user, 2026-12-15**: trigger (a) dropped — a hole closed mid-run can reopen): a network trained only to beat one frozen network of ours — as AlphaStar's exploiters (Vinyals et al., 2019) and the adversarial policy that beats KataGo (Wang et al., 2023) — to find the blind spots self-play shares with itself, now that the outside opponents lose nearly every pair | **Its trigger** (Claude's proposal, 2026-11-14), any one of: (a) **a plateau the cheaper fixes have not lifted** — at three stops in a row (60 steps) no gain over the previous network significant at either `uct_c`, after the fresh network (F805) and the capacity test (and growth, if it points at the network's size): the network then sits at self-play's fixed point, which is what an exploiter probes, and pausing a main line that no longer gains costs little; (b) **an earlier sign of a blind spot** — a newer main-line network losing to an older one at the stops' protocol (the pair margin's 95% interval below 0); (c) **a second machine** (the cloud GPU), where it runs beside the main line instead of pausing it. **How** (a sketch, decided then): the frozen network the one that set the trigger; the exploiter starting from its weights and playing both sides against it; up to ~40 steps (~a day here), stopped after 20 without a gain; a hole found when it beats the frozen network (the interval above 0) while doing no better than the frozen network against our references (R6_366, the finer teacher:5) — it beats one network rather than playing better in general; then its games read for what it does, and the exploiter a share of the main line's training opponents (as the alpha-beta opponent's games are: only our network's positions recorded) until the main line beats it. Needs a frozen-network opponent in the trainer (beside `--alphabeta_share`) and its test, with a positive control. |

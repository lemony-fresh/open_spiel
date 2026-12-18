# CLAUDE.md — Thud on OpenSpiel

This is a **fork of `google-deepmind/open_spiel`**. Our purpose here is to implement the
board game **Thud** as a C++ game inside OpenSpiel, and then build an AI for it.

Our work lives in exactly two places:

- `open_spiel/games/thud/` — the game implementation (`thud.h`, `thud.cc`, `thud_test.cc`)
- `thud/` — our roadmap, session log, rules spec, and experiment scripts

Everything else in this tree is upstream OpenSpiel code.

**Between us** (agreed 2026-10-01): in interactive sessions the user and Claude call each
other "bro", and Claude sprinkles it into many sentences, at the start or the end, to
build a connection. The user has twice asked for it more often than Claude used it: on
2026-10-01 several times in a reply, in short replies too; on 2026-11-07 "a lot more than
now", though "not an absolutely obnoxious amount" — so in most sentences of a reply, in
list items and in the short updates between tool calls too, but not in every sentence. In
the docs (`thud/`, commit messages) the user stays "the user" or "they".

**Important information goes at the end of a reply, never in its middle** (the user,
2026-10-15): results, decisions needed, questions and anything the user must act on
belong in the final message of a turn, after the work, not in the text between tool
calls, where long output buries them.

**Answer as long as needed, no longer** (the user, 2026-10-16, to save tokens): a
confirmation can be just a confirmation, and a simple question gets a simple answer;
detail where the question or the result calls for it.

**Update the Elo chart with every stop's results** (the user, 2026-11-22): whenever Claude reads
and summarizes a stop's results, it also refits the ratings and publishes them to the chart, the
private claude.ai page "Thud Network Ratings" (Dashboard type; its link is in Claude's memory, kept
out of this public repo), without being asked:

1. `python3 thud/experiments/elo_ratings.py ~/thud-runs OUT.json --anchor R6_366 --dash DASH.json`
   (in the scratchpad; ~3 s and 36 MB over 509 match files, 2026-11-22, so fine beside training
   in the idle class).
2. Upload `DASH.json` to the page as an asset (`Artifact` with `asset: true`; with the
   claude-artifacts tools, `upload_asset`).
3. Point the page's `ratings` dataset at it: `ArtifactData update` (or `db_write`'s `update`) of `datasets/ratings` — its
   `source.url` and `source.name`, and `updated` — pinned to the version last read.
4. Tell the user the new network's ratings at both weights, and the ones that moved (old → new).

The run scripts cannot do this: only Claude's artifact tools, signed in as the user, write the page.

---

## Session start

Before doing anything else, read:

1. `thud/PROGRESS.md` — the `## Current status` block at the top says where we actually are
   and what the next step is.
2. `thud/PLAN.md` — the roadmap and which phase we are in.
3. `thud/THUD_RULES.md` — the authoritative ruleset and action encoding. **Implement what
   this file says**, not what you remember about Thud. The published rules are ambiguous in
   several places; its section 9 records which reading we chose and why. All of those
   points were settled with the user on 2026-09-22 — if one ever needs changing, raise it
   with the user rather than deviating in code.
4. **Look for experiments still running** from an earlier session. Every long run is a
   script in `~/thud-runs/` or a program in `build-shared/`, so this lists them all:

   ```bash
   ps -eo pid,etime,args | grep -E '[t]hud-runs/|[b]uild-shared/' | grep -v shell-snapshots
   ```

   (the brackets stop `grep` from matching itself, `shell-snapshots` drops Claude Code's
   own shell; checked 2026-09-30 with a dummy process). Then read the end of
   `~/thud-runs/stage1_matches/progress.log`, and compare it with the status block. A run
   started detached (Environment, below) outlives sessions; one that was not may have
   died with its session — check its files (the trainer's `learner.jsonl`, checkpoints,
   `command.txt`) before restarting anything, and never start a second copy of a run
   that is still alive.

## Session end

This project runs across many sessions, so the log is what keeps it coherent. At the end of
each working session, without being asked:

1. Append a dated entry to `thud/PROGRESS.md` under `## Session log` covering: what changed,
   what decisions were made (and why), what is half-finished, and what the next step is.
2. Overwrite the `## Current status` block at the top of `thud/PROGRESS.md` so it reflects
   reality.
3. If the roadmap itself changed — scope, phase order, a deferred decision now resolved —
   update `thud/PLAN.md` too. Do not record roadmap changes only in the session log.
4. **Check the docs for consistency** — also before every commit that touches them (user,
   2026-09-27: "I always want consistency checks"): statements superseded by newer
   results, stale status lines, next steps already done, changed cross-references (stage
   numbers, file names), numbers that differ between places. Fix superseded statements in
   place in `thud/PLAN.md` and the status block; the session log stays chronological and
   is corrected by later entries.

Prefer concrete detail over summary. "Implemented hurl generation; blocked on whether a hurl
onto an empty square is legal" is useful. "Worked on move generation" is not.

---

## Environment

These facts were established by measurement and cost real time to work out. Do not
re-derive them — on this machine. On any other (a cloud GPU), the machine-dependent
settings below and in the plan (buffer, network and batch sizes, threads, cadence) are
reasoned about or benchmarked again first (user, 2026-10-03; `thud/PLAN.md`, *Cloud GPU
options*).

- **Development happens in WSL2 / Ubuntu on ARM64.** The host is a Snapdragon X, 10 cores,
  ~31.6 GB RAM — but **WSL itself sees 15 GB RAM + 4 GB swap** (its default is half the
  host). Since 2026-10-07 `C:\Users\waech\.wslconfig` sets `swap=8GB` (a safety net,
  not working memory: a job that needs swap crawls; in effect from the next `wsl
  --shutdown`); `memory=20GB` is an option for later (the user: Windows would keep ~11.6
  GB at worst). That is ample for the build: full `make -j10` takes ~4m40s with a 1.2 GB peak per
  compiler process; full `ctest -j10` takes ~90 s.
- **Do not develop on the Windows side.** The Windows Python is an x64 build running under
  emulation (its pip tags are `win_amd64`), and no `win_arm64` OpenSpiel wheels exist.
- **Keep the repo on the WSL native filesystem** (`~/thud-openspiel`), never under
  `/mnt/c/...`. Cross-filesystem I/O is drastically slower and makes every build painful.
- **There is no CUDA GPU.** The integrated GPU is a Qualcomm Adreno X1-85. Any serious
  neural-network training will need either cloud compute or a reduced scale.
- **LibTorch for aarch64 comes from PyTorch's pip wheel.** PyTorch publishes no standalone
  LibTorch download for aarch64 Linux, but the wheel `torch==2.10.0` (cp314,
  `manylinux_2_28_aarch64`) ships LibTorch complete — libraries, C++ headers and
  `TorchConfig.cmake` — built with the C++11 ABI, like our clang build (checked
  2026-09-25). **From torch 2.15 PyPI's aarch64 wheel is the CUDA build** (it requires the CUDA
  toolkit, cuDNN and NCCL); the CPU wheel is on PyTorch's index, `pip install torch==2.15.0
  --index-url https://download.pytorch.org/whl/cpu` (`2.15.0+cpu`; tried 2026-11-18 in `~/venvs/torch215`:
  no clear gain over 2.10, `thud/PLAN.md`, the speed levers). OpenSpiel's C++ AlphaZero (`OPEN_SPIEL_BUILD_WITH_LIBTORCH=ON`) builds
  that way, unpatched, in its own folder `build-torch/` (below), and passes its tests and
  the tic-tac-toe control: `thud/PLAN.md` Phase 6.
- **Set `OMP_NUM_THREADS` for LibTorch programs to match the work split.** LibTorch
  gives every caller 10 OpenMP threads, so several callers oversubscribe the 10 cores:
  three searches at once ran at 16 simulations/s each by default, 128 each with one
  thread (2026-09-25). Without batched inference every AlphaZero actor calls the network
  itself: use `OMP_NUM_THREADS=1`. With batched inference, much faster for Thud's small
  networks, only the inference threads call it: 2 inference threads with
  `OMP_NUM_THREADS=4` was best for every network size tried, and matched in the trainer
  (`thud/PLAN.md` Phase 6, throughput final report, 2026-09-26). **Since 2026-10-19, with
  today's network (64 x 4, the 50 input planes, the convolutional head) the network is ~90%
  of a self-play step** (`az_search_cost`: 15,578 simulations/s behind a nearly free
  network, 1,526 with R201), and batches of 16 beat 32: 32 actors, 2 inference threads,
  `OMP_NUM_THREADS=4` — 2,828 simulations/s against 1,512 (64 actors, 4 inference threads,
  `OMP_NUM_THREADS=2`: 3,038); with 32 actors a batch of 32 waits for every actor, so the
  two inference threads take turns. The full sweep (2026-10-19, with `precision=`): float32
  at best 2,815, mixed precision 3,604, bfloat16 4,384 (both: 64 actors, batches of 16, 4
  inference threads, `OMP_NUM_THREADS=2`) — 2.9x the old setting's 1,495. For matches
  (`az_match`, one evaluator per network; games are identical whatever these settings):
  a match of 64+ pairs alone with `threads=64 batch=32` and `OMP_NUM_THREADS=4` (1,923
  simulations/s for 64 x 4); smaller matches up to 3 at once with `OMP_NUM_THREADS=1`
  and threads = pairs (1,720) — against ~1,050 for one match at a time with its default
  16 threads, whose last long pairs leave most threads idle (2026-09-29). With the
  50-plane network (M102) one 40-pair match alone ran ~680 simulations/s, three at once
  ~1,500 together, six at once no more (~1,400-1,700; 2026-10-13); the teacher mixed into
  a prior (`teacher_mix_a`) costs ~1.5x.
- **The settings by use, tuned 2026-10-20 — use these for every experiment** (the user;
  each measured with the CPU's limit beside it, 75-100%; `thud/PLAN.md`, the GPU checklist;
  these supersede the older numbers in the bullet above). **Never more threads than
  cores**: OpenMP's threads wait busily, so the extra ones take the cores from each other
  (the learner at 6 threads beside 4 x 2 learnt 2.4x slower).
  - *The trainer*: `--actors=64 --inference_batch_size=16 --inference_threads=3
    --inference_precision=bfloat16 --learner_threads=4`, `OMP_NUM_THREADS=2` — exactly the
    10 cores (`bench_trainer.sh`, from R201's state: 796 s a step; 4 inference threads with
    the learner sharing OMP 2 856, the learner's 4 beside 4 x 2 951, its 6 1,919, 2 x 4
    1,038; the old float32 setting, 32 actors, batches of 32, 2 x 4, 1,630). Since 2026-11-11
    also `--inference_layout=folded_channels_last` (the user; the search 1.13x plain's at this
    setting, `az_search_cost rounds=6`; on in R8 from step 726).
  - *Matches between networks* (`az_match`): bfloat16 for both (`precision_a=bfloat16
    precision_b=bfloat16`), 3 at once, `threads=40` (as pairs) `batch=16
    inference_threads=2`, `OMP_NUM_THREADS=1`: 3,302 simulations/s in all; with 1
    inference thread 3,002-3,030 (at the start, the middle and the end: no drift with the
    heat), batches of 8 alike, 2 at once 3,025-3,131, one alone 2,843-2,893 whatever its
    threads; float32 2,097 (bfloat16 1.44x).
  - *Matches against hexparrot* (`b=hexparrot:3`, one network's evaluator): `threads=40
    inference_threads=4`, `OMP_NUM_THREADS=2`: 1,674 simulations/s on the network's side,
    2.8x the old `threads=10` with 1 inference thread at 1 (590; 20 and 40 threads with
    those 648 and 664 — its one inference thread set the pace, the load ~1.2); 2 inference
    threads at 2 1,554; 8 at 1 1,352. 40 hexparrot processes: ~2.6 GB in all.
  - *Offline training* (`az_restructure`, batches of 1,024): `OMP_NUM_THREADS=8` (3.67 s a
    batch; 10 3.61, 6 4.39, 4 5.02); independent trainings (a forward test's seeds) two at
    once at 5 each give ~10% more in all (6.6 s a batch each).
  - *The plasticity test* (`az_plasticity`, batches of 256): `OMP_NUM_THREADS=8` (0.67 s a
    batch; 10 1.27, 6 0.89, 4 1.03; two at once at 5 each 1.69 s each, worse in all).
  - The other probes (`az_dwarf_value_probe` and `az_dormant_probe` at 8,
    `az_precision_probe` at 1 with `threads=8`) take minutes: not tuned.
- **Jobs beside a training run: the idle scheduling class, and mind the memory.**
  `nice -n 19` competes as an equal with our trainers, which run at nice 19 themselves;
  `chrt --idle 0 CMD` (SCHED_IDLE, allowed unprivileged here) weighs 3 against a nice-19
  task's 15 (the kernel's `WEIGHT_IDLEPRIO` and `sched_prio_to_weight`), so it still gets
  ~1/6 of a contended core — beside run G''s trainer two idle-class matches cut the
  trainer's CPU from ~7.4-8.0 to ~6.6-7.0 cores. **And even idle-class matches cost the
  trainer ~25-35% of its self-play speed** (the load test, 2026-10-05, 5 pairs of
  20-minute blocks; `thud/PLAN.md`, *Instrumentation*): mostly efficiency — shared caches
  and memory bandwidth — not CPU share, so no priority setting fixes it. Run evaluations
  between training runs, not beside them. Memory, measured
  2026-10-05 at the plateau, not at the start: a 7x trainer ~9.9 GB of WSL's 15 (7.4 GB
  in its first hour, its cache still filling); an `az_match` 1.4 GB with its default
  cache of 262,144 evaluations, 0.76 GB with `cache=32768` (20 threads; the cache
  changes no game). The out-of-memory killer would pick the largest process, the
  trainer — check `free -m` (available) first, and again once the job's caches are full.
  Searches grow with their simulations too: `az_target_quality` with 32 threads and a
  16,000-simulation reference held 8.0 GB, and a 40-pair `az_match` (40 threads, the
  default cache) up to 3.6 GB — together with a second match they filled RAM and swap on
  2026-10-07 (the filter was stopped). Run such jobs alone, or with fewer threads.
  OpenSpiel's MCTS with random rollouts (`az_match b=mcts:SIMS`) holds up to 1.03 GB of
  tree per thread at 100,000 simulations (the opening's dwarf move, at its 1,000 MB cap;
  230 MB a few moves in) but only ~12 MB at 10,000 (peak RSS, the opening; measured
  2026-10-07) — deeper searches expand the dwarf nodes, each with ~650 children.
- **The laptop throttles under sustained full load** (found 2026-10-19/20): Windows held the
  CPU at 40% of its maximum (`% Performance Limit`, all 10 cores) for ~1.5 hours under the
  trainer, lifting to 100% within ~50 s of pausing it and falling back within ~20 s of
  resuming — heat or a power cap tied to it, not energy saver (off) or the charger
  ("adequate"); at 75-90% most of that night and the next morning, depending on the room and
  the airflow. Run R's steps varied 21-37 minutes before, plausibly the same. So **record the
  limit with every speed measurement** (`bench_trainer.sh`'s `BENCH_PROBE`), and compare
  timings only at equal limits. `~/thud-runs/cpu_limit_log.sh` logs it, the CPU use and the
  load once a minute (`~/thud-runs/cpu_limit.log`). The counter, from WSL: `powershell.exe
  -NoProfile -Command "(Get-Counter '\Processor Information(_Total)\% Performance
  Limit').CounterSamples[0].CookedValue"`. On battery the Surface driver also lowers its
  power limit, to 55,000 against 100,000 on mains (2026-10-19, the System log's
  `Microsoft-Surface-SmfCpuClientDriver`; a learning step then took 22% longer).
- **Sleep freezes WSL**: nothing runs, WSL's clocks stop, and the wall clock jumps on
  resume. The laptop used to sleep after 5 minutes without input even on mains power; on
  2026-09-26 the user set sleep to never while plugged in (on battery it still sleeps
  after 3 minutes). Before long runs, check from WSL with `powercfg.exe /query
  SCHEME_CURRENT SUB_SLEEP` ("Sleep after", AC index 0 = never) and keep it plugged in
  with the lid open — even with sleep off it paused ~18 minutes on 2026-09-26, most likely
  from the lid (its setting cannot be read with `powercfg` here). The setting is Settings >
  System > Power & battery, or `powercfg /change standby-timeout-ac 0`. Long runs keep a
  pause detector (wall clock against `/proc/uptime` every 10 s) to prove they ran
  unpaused. Time measurements with a
  monotonic clock survive a pause; wall-clock times (the AlphaZero trainer's logs, `date`
  differences) do not. A pause shows as `/proc/uptime` falling behind the wall clock.
  **A sleep can also end WSL altogether**: on 2026-10-01 the laptop slept on battery from
  ~15:12 to 16:43 (Windows logged nothing in between, then "Wake from sleep detected"),
  and WSL restarted on waking — every process ended, detached ones too (2026-09-30 it had
  survived a 3-hour battery freeze). So check with `powershell.exe -NoProfile -Command
  "(Get-CimInstance Win32_Battery).BatteryStatus"` (2 = mains, 1 = battery) before and
  during long runs; `uptime -s` shows when WSL last started. **WSL has also ended without
  a sleep**: on 2026-11-02 at ~01:45, ~2.5 minutes after a 12-second loss of mains, Windows
  running on (cause not found; `thud/PROGRESS.md`, 2026-11-02). **And Windows Update restarts the laptop on its own**: on 2026-12-09 at
  04:30 (`TrustedInstaller.exe`, "Operating System: Upgrade (Planned)", event 1074; twice, 04:30 and
  04:36), and WSL stays down until someone opens it — R8 stood 8 hours; again on 2026-12-11 at 06:14
  (`MoUsoCoreWorker.exe`, "Service pack (Planned)", KB5143579), 5.5 hours. Both fell outside the active
  hours, 10:00-04:00 (read 2026-12-11). `Get-WinEvent` on the System log, IDs 1074, 6006, 6008, 41,
  shows who restarted it.
- **Background jobs die with the Claude Code session that started them.** On 2026-09-30
  run D's whole process tree stopped at 10:54, minutes after a new session replaced the
  old one following a battery freeze (no crash, no out-of-memory kill; the harness marked
  the job "[killed]"). Start any long run detached, in its own session: `setsid nohup
  SCRIPT > LOG 2>&1 < /dev/null &`; watch it through its files (e.g.
  `~/thud-runs/stage1_matches/progress.log`) or a separate waiter whose death is harmless.
  Keep long runs as scripts in `~/thud-runs/` calling programs in `build-shared/`, so
  that the session-start listing (above) finds them. A waiter must not match itself:
  `pgrep -f NAME` also matches a shell whose command line contains NAME — write the
  pattern with brackets (`pgrep -f 'step2_buffer4x_resum[e].sh'`). Brackets do not
  stop it matching *another* shell that merely mentions the name, and the Claude Code
  shell that wrote or launched a script holds the whole text in its command line and can
  outlive the launch: on 2026-10-02 `head_check_augment.sh` waited on `head_check.sh`,
  matched the shell that had created it 3.5 hours earlier, and stalled the queue until
  that shell was ended. Anchor waits to the script's own command line instead: `pgrep -f
  '^/bin/bash [^ ]*/head_check[.]sh'` (checked: a dummy shell mentioning the name, and
  Claude Code's own, do not match; the running script does). **Never `pkill -f` a
  pattern — kill by PID.** The same matching kills more than meant: on 2026-10-07
  `pkill -f 'C16_vs_hexparrot3_games.jsonl'`, aimed at a test's stand-in, also killed
  the real match with that file in its command line (at 9 of 20 pairs) and the Claude
  Code shell running the command (exit 144, which also left the command's later steps
  undone).
- **The venv has OpenSpiel's pinned JAX set** (`jax==0.9.0.1`, `flax==0.12.3`, ... from
  `open_spiel/scripts/python_extra_deps.sh`), which pins numpy to 2.3.5: flax 0.12.3
  requires numpy below 2.4. The JAX CPU build warns "An NVIDIA GPU may be present"; there
  is none, and it falls back to the CPU as it should.
- OpenSpiel does publish `manylinux_2_28_aarch64` wheels (cp311–cp314). If the C++ build
  breaks, `pip install open_spiel` is a usable fallback to keep Python-side work moving.

## Shell environment — one-time setup, then nothing per session

**Claude Code's Bash tool does not persist shell state between commands.** The working
directory carries over, but exported variables and `source venv/bin/activate` do not. So an
activated venv cannot be relied on across tool calls.

Put the environment in `~/.bashrc` instead, where every new shell inherits it:

```bash
export PYTHONPATH=$PYTHONPATH:$HOME/thud-openspiel
export PYTHONPATH=$PYTHONPATH:$HOME/thud-openspiel/build/python
source $HOME/thud-openspiel/venv/bin/activate
```

Do this once. Afterwards there is nothing to do at the start of a session. If a build command
fails with a missing module or a missing `pyspiel`, check `~/.bashrc` first rather than
prefixing activation onto the command.

## Build and test

From the repo root:

```bash
# one-time setup
./install.sh
python3 -m pip install --upgrade pip setuptools
python3 -m pip install -r requirements.txt

# build
mkdir -p build && cd build
CXX=clang++ cmake -DPython3_EXECUTABLE=$(which python3) \
  -DCMAKE_CXX_COMPILER=clang++ ../open_spiel
make -j10

# test
ctest -j10                 # everything
ctest -R thud              # just ours
./examples/example --game=thud
```

`build/` is OpenSpiel's default build type, "Testing" (`-O2`, all runtime assertions on). **For
speed measurements use a Release build** (`-O3`, `SPIEL_DCHECK` off) in its own folder, which
git ignores:

```bash
mkdir -p build-release && cd build-release
BUILD_TYPE=Release CXX=clang++ cmake -DPython3_EXECUTABLE=$(which python3) \
  -DCMAKE_CXX_COMPILER=clang++ ../open_spiel
make -j10 benchmark_game mcts_example   # ~2.5 min; add targets as needed
```

OpenSpiel's C++ AlphaZero needs LibTorch (from the pip wheel, above) and libnop
(`open_spiel/libnop/libnop/`, cloned by `install.sh`; git ignores it). It has its own
Release folder, `build-torch/`, which builds only the C++ targets: `pyspiel` keeps
coming from `build/`, and LibTorch's bundled pybind11 was reported to clash with ours in
a `pyspiel` build (OpenSpiel issue #966; not tried with 2.10):

```bash
mkdir -p build-torch && cd build-torch
BUILD_TYPE=Release OPEN_SPIEL_BUILD_WITH_LIBTORCH=ON OPEN_SPIEL_BUILD_WITH_LIBNOP=ON \
  CXX=clang++ cmake -DPython3_EXECUTABLE=$(which python3) -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_PREFIX_PATH=$(python3 -c 'import torch; print(torch.utils.cmake_prefix_path)') \
  ../open_spiel
make -j10 torch_integration_test torch_model_test torch_vpnet_test \
  alpha_zero_torch_example alpha_zero_torch_game_example   # ~3.5 min
```

cmake warns "static library kineto_LIBRARY-NOTFOUND not found" (a profiling library
the wheel does not ship); the build does not need it. Our AlphaZero defaults for Thud
are in `thud/experiments/az_thud.flags` (`--flagfile`).

Our own C++ programs that use the AlphaZero model link against OpenSpiel built as a
shared library, as `docs/library.md` describes, in `build-shared/`, so no upstream CMake
file changes: `build-torch/`'s configure plus `BUILD_SHARED_LIB=ON`, then `make -j10
open_spiel` (~2.5 min). The commands, and the compiler flags copied from CMake, are in
`thud/experiments/build_az_program.sh`, which builds the programs on upstream's
AlphaZero (`az_layout_probe`, `az_throughput`, `az_reuse`, `az_buffer_stats`). Programs on
**our copy** (`thud/az/`: the trainer `az_trainer` — upstream's example plus
`--untried_move_value`, `--untried_move_reduction`, `--learner_batches`,
`--nn_model=resnet_conv_policy`, `--symmetry_augmentation`, `--policy_target_pruning`
and `--replay_buffer_start_size` (2026-10-04), `--player_policy_temperature` and
`--player_simulations` (2026-10-06), `--alphabeta_share` and `--alphabeta_depth`
(2026-10-07; the depth per side since 2026-10-08: a share of the positions from games against OpenSpiel's alpha-beta,
`thud/az/alphabeta_player.h`, only the network's positions recorded, reported apart
as `vs_alphabeta`), `--kickstart_weight`, `--kickstart_depth` and
`--kickstart_temperature` (2026-10-08: each recorded position's policy target mixed with
a softmax of alpha-beta's move scores, a teacher; actors log the settings),
`--kickstart_ties=even|search` (2026-10-23: `search` shares each group of moves the teacher
scores alike by the search's visits within it, the groups' totals unchanged; `even`, the
default, as before), `--teacher_threat=off|scan|captures` with `--teacher_threat_weights=WD,WT`
and `--kickstart_ties=positional` with `--teacher_terms_weights=REACH,PAIRS` (2026-11-04, merged
2026-11-06: the teacher's finer evaluation — a threat term in its search, the positional terms
sharing its ties, `thud/az/teacher_terms.h`; off by default; R8 from step 606 at `captures`
0.25,0 and 0.104,-0.197; kickstarting's teacher only; the probes that rebuild the trainer's
targets share its ties through `TeacherTies`), `--alphabeta_finer` (2026-11-07: the training
opponent with the same finer evaluation, `MakeOpponent`; needs `--alphabeta_player=teacher`;
off by default; R8 from step 646 if the 645 stop's conditions hold; the opponent's choices
logged a game — the moves tied for its best, its draw's effective number), `--kickstart_root_margin` (2026-10-27: the teacher's root window — moves
that many points below the best get a bound; 0, the default, every score exact; measured too
small a gain at 3 to use; the teacher as a player, the training opponent and `az_match
b=teacher:N`, uses 1, which is exact for its choice: 1.3-1.5x at depth 5), `--policy_target=visits|completed_q`
(2026-10-29: Gumbel AlphaZero's completed-Q target from the root's values, `CompletedQPolicy` in
`thud/az/mcts.h`, matching DeepMind's mctx to ~1e-16 — `completed_q_test`; visits, the default, as
before), `--gumbel_search`, `--gumbel_considered`, `--gumbel_scale` (2026-10-29: Gumbel AlphaZero's
search in self-play — sequential halving at the root over 16 sampled actions, the deterministic rule
below it, the move the halving's winner, the completed-Q target; `gumbel_search_test`: its schedule
and rules as mctx's, its searches following the schedule; off by default), `--player_kickstart_depth` (2026-10-24: the teacher's depth per player to
move, "4,5"; empty: `--kickstart_depth` for both; the teacher's search keeps a transposition
table a thread, 4 MB, the same scores — `thud/az/material_search.h`),
`--player_kickstart_weight` and `--player_policy_alpha` / `--player_policy_epsilon`
(2026-10-13: the teacher's weight and the root noise per player to move; empty: as
before; built as `az_trainer_d1`), `--lr_warmup_steps`, `--lr_warmup_start`,
`--lr_schedule=STEP:FACTOR,...` and `--value_loss_weight` (2026-10-15: a learning-rate
schedule on the network's own rate, logged per step, and the value loss's weight; off by
default), `--playout_cap_full_share` and `--playout_cap_fast_simulations` (2026-10-15:
KataGo's playout cap randomisation; off by default), `--max_memory_mb` (2026-11-01: the
self-play searches' memory limit, beyond which a search garbage-collects rarely visited
subtrees; 10 by default, upstream's; run R7 at 32 from step 526; `learner.jsonl`'s
`by_side` logs each side's trees, `median_tree_mb`, `max_tree_mb` and `collected_share`),
`--tree_reuse` (2026-11-16: one tree for both sides, each search from the subtree the previous
one grew under the move played; off by default; `learner.jsonl`'s `mean_reused_share` per side —
the visits a search was given against the ones it ran; since 2026-11-21 also `p90_reused_share` and
`over_budget_share`), `--deep_search=off|surprise|random`, `--deep_search_share`,
`--deep_search_simulations` and `--deep_search_window` (2026-11-21: the surprise search, `thud/PLAN.md`
#plan-surprise-search — a share of the network's searches continued to a deeper budget,
`MCTSBot::ContinueSearch`, chosen by their KL(visits ‖ prior) against the side's latest window or at
random; off by default; `learner.jsonl`'s `deep_share`, `mean_deep_threshold`, `mean_surprise_deepened`
and `mean_surprise_other` per side, and the deepening's movement, `mean_deep_change` and
`deep_top_changed_share`; since 2026-11-22 how far its extra visits carry with tree reuse,
`mean_deep_extra`, `deep_reused_next_share` — the share the next search, the opponent's, was given
under the move played — and `deep_reused_own_share` — the share passed on under the reply toward the
side's own next search, `DeepCarried`), `--late_temperature` and `--late_temperature_drop` (2026-11-23:
late sampling, `thud/PLAN.md` #plan-late-sampling — from `temperature_drop` to the drop the move drawn
from the visits at the late temperature, the target the visits as before; off by default; R8 at 0.5 to
ply 40 from step 986 if its gate passes), `--counter_game_limit` (2026-11-26: true reads the quiet-turn
counter as the game's observation does, over the game's limit; false, the default, as the turns left
capped at 100 — `thud/az/network_observation.h`, bit for bit the same at self-play's limit of 100;
`VPNetEvaluator::SetCounterReading`, whose own default is the old reading, so the probes read as before;
the config key named for the old reading so that its default reads as off to `since_change`),
`--learner_threads` (2026-10-20: the
learner's own LibTorch thread count, the inference threads keeping OMP_NUM_THREADS's — LibTorch
shares one value between threads not yet started, so each inference thread sets its own;
`learner.jsonl`'s `threads` records them; 0, the default, as before); since 2026-10-27 the games waiting at a run's last step carried into the buffer
(`carried_games.txt`, so that the next start's first step collects that many fewer) and the
games in play ended at a stop (the exit waited minutes for them); since 2026-11-04 each actor
seeded from the clock and its number and its searches from the actor's generator (upstream: the
clock alone and every search 0, so two actors started in one clock tick played identical games —
twin actors; `ActorGenerator`, tested in `instrumentation_test`); since 2026-10-15 crash-safe saving (the buffer and the checkpoints written under
a temporary name and renamed, a truncated last record skipped on resume, a cut-off buffer
refused; since 2026-10-19 the buffer compact, `thud/az/position_buffer.h`: ~7x fewer bytes,
bit for bit the same training, older and smaller buffers' files load, `az_merge_buffers OUT
SIZE IN... [--legacy]` merges and converts — `--legacy` for programs on upstream's
AlphaZero such as `az_buffer_stats`, and for `az_trainer_d1`) and **the legal policy by default** (`VPNetModel::SetLegalPolicy`: the priors
from the legal moves' logits alone, equal to upstream's mask-and-softmax over all 19,800
actions to ~1e-7; `SetLegalPolicy(false)` is upstream's, bit for bit); since 2026-10-05 a replay buffer that moves
positions into their slots and compacts itself after loading (`thud/az/replay_buffer.h`)
and actor and evaluator logs that append; and since 2026-10-03
logging per-side losses, self-play margins and endings and search statistics (since
2026-10-27 also the network prior's distance from the teacher, `mean_kl_teacher_prior` and
`mean_prior_on_teacher_best`, beside the visits' `mean_kl_visits_prior`; since 2026-11-12 each
step's settings, `config` — config.json as the trainer wrote it at its start, so their history
survives config.json's rewrites between segments) —
`identity_test` (built with upstream's `model`, `vpnet` and `vpevaluator` sources as
extra arguments, as its header says), `untried_move_test`, `conv_policy_test`,
`augmentation_test`, `instrumentation_test`, `pruning_test`, `growing_buffer_test`,
`search_settings_test`, `alphabeta_training_test`, `kickstart_test`, `input_planes_test`
(the 50 input planes inside the network, since 2026-12-02 the 62 with the tactical planes too;
`features_test` tests the planes themselves, `az_feature_probe planes_test=1` the tactical ones),
`grow_test` (Net2Net, on small networks), `thread_count_test` (the thread counts per thread),
`layout_test` (2026-11-11: the inference layout's outputs, with controls),
`completed_q_test` (2026-10-29: the completed-Q target against mctx and its wiring in the trainer),
`tree_reuse_test` (2026-11-16: the search from a reused subtree, `DetachChild`, `PlayGame`'s tree reuse, `MCTSBot::SetRootNoise` — root noise given by move — and `ResetRootVisits`, the plan's reset),
`search_continuation_test` (2026-11-21: `MCTSBot::ContinueSearch`, without LibTorch, also sanitized) and `deep_search_test` (2026-11-21: the surprise search's selection and `PlayGame` with it; since 2026-11-22 how far the deepening's visits carry with reuse),
`late_sampling_test` (2026-11-23: late sampling's move choice in `PlayGame`, the targets unchanged),
`counter_reading_test` (2026-11-26, also sanitized: the counter's readings' values) and `counter_wiring_test`
(where the reading reaches the network: the evaluator, the recorded positions, the config),
`value_head_test` (2026-11-26: the value head's size as model options),
`gumbel_search_test` (2026-10-29: the Gumbel search's schedule and rules against mctx, its searches),
`threat_search_test` and `teacher_terms_test` (2026-11-04: the teacher's threat term and positional terms; with `teacher_terms_test.py`, `teacher_terms_cross_test.py` and `terms_fit_test.py` in `thud/experiments/`),
`frontier_bound_test` (2026-11-27, also sanitized: the search's bound one ply above the frontier, `MaterialSearch::SetFrontierBound`, on by default — the scores with it as without it; `thud/PLAN.md` #plan-alphabeta-speed),
`search_features_test` (2026-11-27, also sanitized: the search's other exact switches, `MaterialSearch::Features` — staged moves, PVS, countermoves, iterative deepening and the rest, by default automatic by depth and margin — each and together giving the scores of the search without them),
`teacher_identity_test` (2026-10-23: the faster teacher computes exactly what it did, since 2026-10-24 with its transposition table; `ThudState::UndoAction` and `BoardHash` are tested in `thud_test`),
`make_test_network` (small untrained networks for the tests; since 2026-12-02 `learn=N` learning
steps first, for an optimizer state, and `input_planes=2`), and from
`thud/experiments/`
`az_match` (since 2026-10-07 also against players without a network:
`b=hexparrot:N`, through `hexparrot_player.py`, `b=alphabeta:N`, `b=mcts:N`, since 2026-10-25
`b=teacher:N` — kickstarting's teacher as a player, a move drawn among its best-scored; since
2026-10-13 self-play's root noise per side and sampled plies, `noise=`, `sample_plies=` (since
2026-11-24 also `noise_epsilon=D,T`, a value per player, and late sampling, `late_temperature=`,
`late_plies=`),
and the teacher in one network's prior, `teacher_mix_a=`; since 2026-10-28 `side_sims=D,T`, every search by the side it plays, as the trainer's player_simulations; since 2026-10-29 `gumbel_a=M`, `gumbel_b=M`, a network searching as `--gumbel_search` does over M sampled actions, `gumbel_scale_a=`, `gumbel_scale_b=` its noise; since 2026-10-30 `side_sims_a=D,T`, `side_sims_b=D,T`, each network its own budgets by side; since 2026-11-04 `teacher_threat=`, `teacher_threat_weights=`, `teacher_terms=`, `teacher_terms_temperature=`: b=teacher:N's finer evaluation; since 2026-11-11 `uct_c_a=`, `uct_c_b=`, `reduction_a=`, `reduction_b=` (`uct_c=`, `reduction=` for both), each network's exploration weight and untried-move reduction; since 2026-11-14 `b=teacher:D,T`, the teacher's depth a side, the dwarfs' first; since 2026-11-27 `teacher_table_bits=N`, the teacher's table 2^N entries a thread (its moves the same); since 2026-11-26 `counter=`, `counter_a=`, `counter_b=`, each network's reading of the quiet-turn counter, `turns_left` by default — every match before then read it over the game's limit, `game_limit`, recorded in the summary and left out of the Elo fit), `az_opponent_probe` (2026-11-07: the training opponent plain against finer on a run's games against it — the moves it chooses among, its time a move), `az_tree_reuse` (2026-11-16: what tree reuse would carry into a run's self-play searches, one tree shared or a tree a side), `az_reuse_targets` (2026-11-16: tree reuse's targets in games with reuse on — fresh, full reuse, the reset and a control with the inherited visits added, each with and without the same root noise, against references at 4,000 and 8,000; every root move's priors, visits, value and exploration term logged; `thud/experiments/reuse_targets.py` reads it and applies the rule fixed beforehand, `thud/PLAN.md`, tree reuse, test 6), `az_threat_probe` (2026-11-04: the teacher's milliseconds and its KL against a deeper search per threat setting, on a run's games), `az_forgetting`, `az_merge_buffers`, `az_target_quality`, `az_head_probe`,
`az_reference_pilot`, `az_noise_probe`, `az_search_cost`, `az_blunder_probe`,
`az_capture_targets`, `az_capture_choice` (the capture probes: the network's choice where a capture is
on offer against the teacher's verdict at each depth; since 2026-11-23 `side=dwarfs`, `sims=`, frozen
positions with `positions_out=`/`positions=`, run at every R8 stop on both sides' frozen sets),
`az_absorption` (2026-12-18, `thud/PLAN.md` #plan-capacity-probe, part 1: what a network has not absorbed from
its own search's targets — K searches a position, the gap KL(t̄ ‖ q) with the finite-K bias removed, the uniform
policy's beside it; `targets_out=`, and `reference=FILE` measuring networks against those targets, no search),
`az_teacher_vs_search` (2026-10-25: the trainer's search's visits at
several budgets, the teacher's policy and the recorded target, each against the network's own
long search, on a run's own games; since 2026-10-29 `gumbel=1`, a Gumbel search's target and move, `considered=M,...` one per
count; since 2026-10-30 `gumbel_sims=N,...` at each budget, `targetN`, the trainer's target at each budget of `sims`, and per position the search's signals — the top two moves' visit gap, unstable, surprise, breadth, the teacher's gap; since 2026-11-12 `uct_cs=C,...`, `visits_cC` and `target_cC`, the trainer's search at other exploration weights, seeded alike, and `ref_uct_c=`, the long search's; since 2026-11-14 the teacher's best-scored moves, `teacher_best` lines: the prior's, the search's and the reference's top move among them, and their mass there; since 2026-11-16 the moves themselves, `best_actions` and `tops`, which `thud/experiments/teacher_absorbed.py` reads — `absorbed`, the network against its long search on them, and `judge`, two probes at different `depths=` paired by position (the searches do not repeat exactly from run to run; the prior does); `temperatures=T,...`, `teacher_tT` and `target_tT`, the teacher's policy and the target at another temperature; since 2026-11-21 `judge_depths=D,T judge_out=FILE`, the judge's deeper teacher in the same pass — FILE the judge's DEEP, the probe's output its SHALLOW, both against the very same searches), `az_relabel` (2026-10-30: a run's own self-play positions searched again as the trainer does at its budget and a deeper one, four buffers of the same positions — every target low, every target deep, deep on a random share, deep on the most surprised share — and `probe=1`, trained networks' priors against a long search on held-out games; since 2026-11-21 `armN=NAME:BASE:SELECTION[:SHARE:DEEP]`, chains: each game replayed an arm as the trainer plays it, tree reuse and the surprise search's deepening included — the experiments E1 and E2), `az_feature_probe` (since 2026-11-26 the exchange fact, #plan-new-planes step (b), against the input too; since 2026-11-27 the trap and long-move facts; since 2026-11-29 threats a move ahead and group sizes; `self_test=1`), `az_teacher_stats` (since 2026-10-24 the search's time a position,
`ms_a_position`, and `check=1`: the table against none; since 2026-10-27 a line a side with the
root moves' score gaps, the root window's bound per margin and the nodes a position, and
`margin=M`: the timed search with the window, its promise checked; `quick=1`: the timed search
alone, for deep searches; since 2026-11-27 `threat=`, `threat_weights=` — the run's threat term — `side=`,
one side alone, and `measure=1`, the move order's and the bound's counts, `MaterialSearch::Measures`), `az_feature_probe`, `az_long_capture_probe`,
`az_input_plane_trace`, `az_risk_probe`, `az_dwarf_value_probe` (since 2026-10-17 `each=`:
every position's values, for `thud/experiments/dwarf_value_report.py`'s intervals, which
resample whole games) and `teacher_mix_test`;
`az_precision_probe` (2026-10-19: lower-precision inference against float32 — outputs,
searches, the near ties where the chosen move differs, float32 with another seed as the
control; since 2026-11-11 `layouts=`, each in these inference layouts, by default the run's; the trainer's `--inference_precision=float32|mixed|bfloat16`, `az_match
precision_a= precision_b=`, `az_search_cost precision=LIST`; since 2026-11-11 the inference copy's layout too,
`VPNetModel::SetInferenceLayout` — folded batch norms, channels-last; the trainer's
`--inference_layout=plain|folded|channels_last|folded_channels_last`, `az_match layout_a=
layout_b=`, `az_teacher_vs_search layout=` (the run's by default), off by default; both together 1.13x the search's speed at the trainer's setting —
and `az_search_cost layout=LIST rounds=N`, the grid measured N times, forwards and backwards,
with medians and paired ratios), `az_dormant_probe` and `az_plasticity` (2026-10-18, the capacity tests: dead and dormant
channels per rectifier, Sokar et al.; random targets fitted against fresh networks of
other widths, after Lyle, Rowland and Dabney, ICLR 2022), `az_batch_norm_convert` (2026-10-17, the race's fix: a network's batch norms set to the
true statistics of what reaches them, its function unchanged), `batch_norm_test` (the
lock against upstream's class, the counts' check, the conversion),
`az_restructure`, which builds a network of a new structure from a trained one and
its replay buffer (since 2026-11-26 the value head's offline test: `copy=not_value` — a new value head,
`value_filters=`/`value_units=` its size, carried in vpnet.pb only when not upstream's 1 and `nn_width` —
`freeze=not_value` with `copy=all`, `redo=TAU` (ReDo on the head's dormant units), the best by the
held-out value loss, `positions_out=` for `value_head_report.py`; since 2026-10-17 also trains a network on at another value-loss
weight, as the trainer would: `copy=all freeze=none optimizer=source
batch_norms=evaluation keep=every`, `warmup_batches=`; its reports carry the trunk's
gradient sizes per loss; since 2026-10-18 `copy=none`, a fresh network trained on the
buffer: a reset that keeps the data; since 2026-12-18 `lr_decay=F lr_decays=N`, the rate lowered at each
plateau before stopping, and `data_share=S`, a contiguous share of the buffer — the capacity probe's part 2), `az_grow`, which grows a network wider or deeper computing the same
(Net2Net, 2026-10-15; since 2026-12-13 `shrink=ALPHA`, shrink and perturb — every parameter
interpolated toward a fresh initialisation, `thud/PLAN.md` #plan-plateau-tests), `az_fresh_optimizer`, a network's weights with a fresh optimizer, and
`az_widen_run` (2026-12-02, `thud/PLAN.md` #plan-new-planes: a run's every checkpoint widened to the
62 planes with the tactical ones, each tested exact in float32 and bfloat16, the optimizer taken over —
`VPNetModel::CopyOptimizerStateFrom`; R8's switch at the 1225 stop, the originals kept in
`~/thud-runs/runR8_56`; `az_restructure input_planes=2 optimizer=source` the same for one checkpoint,
with a learning-step test);
`az_match devices=`, `az_restructure device=` and `az_grow device=` choose where the
networks run)
are built by
**`thud/build_programs.sh`** (2026-10-17: `thud/programs.mk`, incremental, a second when
nothing changed; it refuses while one of them runs, since a run's next segment would start
the new binary): **every queue in `~/thud-runs/` runs it before it starts**, and
`run_tests.sh --full` (so the pre-push hook) does too. One-offs can still use
`thud/az/build.sh MAIN.cc`, which also links Abseil's static libraries (the flag parsing
`libopen_spiel.so` does not re-export) and runs at `nice 19`. The tests build in
`build-tests/` (below).

**Until 2026-10-17 our trainer learnt with its batch norms in evaluation mode, in effect**
(`thud/DESIGN_dwarf_signal.md` §10, *E1's offline sweep*): on one device its inference
threads shared the learner's network and set it to evaluation mode while the learner's
steps ran (upstream's design; in run N's step 161 the input batch norm ran 7 of 64
learning batches in training mode). **Fixed in our copy** (`thud/az/vpnet.h`): a lock
keeps learning and inference on one network apart, and every learning step checks that
each batch norm counted its batch (`num_batches_tracked`) and stops the program if not;
`learner.jsonl`'s `batch_norms` records the counts per step. `az_trainer_d1` (run N's
binary) keeps the race: the old regime, for controls. A network trained before the fix
goes on learning in training mode only after `az_batch_norm_convert` (its batch norms set
to the true statistics of what reaches them, its function unchanged: N161's stored ones
were off by up to 1.8 deviations); offline training meant to match the old trainer uses
`az_restructure batch_norms=evaluation`.

**Now that JAX and PyTorch are in the venv, the next cmake run in `build/` adds their
Python tests** (OpenSpiel detects both when `OPEN_SPIEL_ENABLE_JAX`/`_PYTORCH` are
unset, `open_spiel/python/CMakeLists.txt:172-190`; `build-torch/`'s configure did), so
`ctest` will then run more than the 285 tests recorded so far.

Playthrough regression baseline (our most valuable correctness tool — it catches accidental
rule changes): `open_spiel/integration_tests/playthroughs/thud.txt`, one random game
recorded by `./open_spiel/scripts/generate_new_playthrough.sh thud` (once, 2026-09-25).
The test replays **the moves recorded in it** and compares every line, as upstream's
`playthrough_test.py` does (`docs/developer_guide.md`, step 11) — run it after any change
to move generation, the action encoding, the text formats or the observation:

```bash
thud/run_tests.sh playthrough       # ours alone; ctest's playthrough_test does every game's
```

Running `generate_new_playthrough.sh` again is not the test: it plays new random moves
(its seed is drawn afresh), so its diff is never empty (found 2026-10-15; this file said
otherwise until then). A difference in the replay means behaviour changed; if the change
was intended, update the baseline from its own moves and read the diff:

```bash
python3 open_spiel/python/examples/playthrough.py \
  --update_path open_spiel/integration_tests/playthroughs/thud.txt && git diff --stat
```

(Upstream's `regenerate_playthroughs.sh` would rewrite every game's baseline: never run it
here.)

**Our tests, in one command** (2026-10-15): `thud/run_tests.sh` builds what is out of
date — the game in `build/` and `build-shared/`, the tests and the programs the
end-to-end tests run in `build-tests/` (`thud/tests.mk`: incremental, **without
`-DNDEBUG`**, so these differ from `build.sh`'s binaries) — and runs the quick tests
(~20 s), or with `--full` every test (~4 min in October; 36 min beside a run on 2026-11-27, and
`search_features_test` adds ~14 min since 11-28: `thud_test`, the hexparrot cross-check,
the playthrough diff — against a temporary file, never over the baseline — the
sanitized tests, every test program, `thud/az/trainer_test.sh` and
`thud/experiments/az_match_test.sh`); `--list` names them, `NAME ...` runs only those; beside an experiment they run one at a
time in the idle class, with `--nice` (2026-10-27) two at a time at nice 19 as it runs (much
faster there, but it slows the experiment more);
each test's output is in `build-tests/last/NAME.log`. None needs a run folder. **The
git hooks run them**: `.githooks/pre-commit` the quick tests when a commit changes code
(docs alone go through at once), `.githooks/pre-push` every test when the pushed commits
change code, after its upstream guard (`core.hooksPath` is set in this clone). What each
test covers, and what no test covers yet: `thud/PLAN.md`, *Tests*.

**For another machine** (2026-10-15; `thud/PLAN.md`, the GPU readiness checklist):
`thud/setup_machine.sh` sets a fresh clone up — packages, the venv with torch, the
builds, our programs, hexparrot, every test, and with a GPU a CUDA smoke test (rerun it
after a failure: done steps are skipped; since 2026-12-15 on aarch64 with a GPU torch
`2.10.0+cu128` — PyPI's 2.10.0 there is the CPU build — and `build-shared/` without OpenSpiel's
LibTorch parts, byte for byte the same library, so that no CUDA toolkit is needed: `thud/PLAN.md`
#plan-machine-switch); `thud/gpu_speed_test.sh RUN OUT` the speed test on a rented GPU machine, in one
command (2026-12-15; since 2026-12-16 with part `native`, `thud/build_native.sh`'s `-mcpu=native`
build in `build-native/` against the generic one, and part `branches`, trainers at once);
`thud/sweep.py SPEC run` a training sweep — branches per arm and seed from one base, a round robin, the
reading fixed beforehand (2026-12-16, `thud/PLAN.md` #plan-gpu-sweeps); `thud/experiments/capacity_probe.sh
snapshot|run RUN OUT` the capacity probe's part 2 (2026-12-18, #plan-capacity-probe: fresh networks of four sizes
trained to convergence on a run's buffer, against `az_absorption`'s averaged targets and in matches; for the GPU); `thud/pull_results.sh SOURCE DEST PATH...` pulls a
rented machine's results home every 10 minutes (`--final`: checksums, before terminating);
`thud/transfer_run.sh FROM TO [--state-only]`
moves a run folder (rsync, checksums at both ends, the copy's `config.json` path set to
its folder); `thud/az/watchdog.sh RUN_DIR -- TRAINER ARGS` keeps a run going through
crashes and kills. `az_search_cost parts=2 net=RUN:STEP` with lists of
`batched_threads`, `batch` and `inference_threads` is the throughput sweep,
`thud/experiments/bench_trainer.sh RUN OUT SETTING...` the trainer benchmark (2026-10-20: each
setting's step time with the learner sharing the machine, which side sets the pace, and an
optional probe sampled once a minute, such as the CPU's limit), and
`thud/experiments/regression_gates.py` the regression gates (from a candidate's and the
anchor's matches and probes).

---

## Conventions

**Stay out of upstream code.** Do not edit anything under `open_spiel/` except
`open_spiel/games/thud/`, these two registration points:

- `open_spiel/games/CMakeLists.txt` — add the Thud sources and test target
- `open_spiel/python/tests/pyspiel_test.py` — add the `thud` short name

and the generated playthrough baseline `open_spiel/integration_tests/playthroughs/thud.txt`
(a new file, written only by OpenSpiel's playthrough tools — `generate_new_playthrough.sh`,
`playthrough.py --update_path` on this one file — never by hand).

Keeping the diff that small is what lets us rebase onto upstream without pain.

**Branches.** Work on `thud`. Leave `master` tracking upstream so rebasing stays easy.

**Commits and pushes** (the user, 2026-11-27): Claude commits and pushes to our fork (`origin`,
branch `thud`) whenever it judges that it makes sense — a piece of work done and tested, the docs
checked for consistency — without asking first, and says so in its reply. Always as `lemony-fresh
<6112333+lemony-fresh@users.noreply.github.com>`, the GitHub noreply address, never a personal
one (the fork is public); never to upstream; never `--no-verify`.

**Style.** Follow the Google C++ style guide and match the surrounding OpenSpiel code. Mirror
`open_spiel/games/tic_tac_toe/` for the surrounding boilerplate and `open_spiel/games/chess/`
for the from-square × direction × distance action layout. The implementation must be very
fast yet readable — see `thud/PLAN.md` Phase 3.

**Suppress diagnostics narrowly** (user, 2026-10-05): never a blanket switch such as
`-Wno-everything` for code we build. Suppress one named diagnostic, at the one place
where we are certain it is safe — `#pragma clang diagnostic push` / `ignored "-W..."` /
`pop` around the line or the `#include` that triggers it — with a comment saying why it
is safe (example: `thud/az/replay_buffer_test.cc`, libnop's
`-Wmissing-template-arg-list-after-template-kw`). Upstream's CMake passes
`-Wno-everything` (`open_spiel/CMakeLists.txt`), and our `thud/az/build.sh` and
`thud/experiments/build_az_program.sh` copied it: to be narrowed the same way, after
seeing what fires without it. More generally, **keep the safety flags** (user,
2026-10-05: "I would like to keep the code safe"): never weaken a warning, assertion or sanitizer flag to make something build; tests build without `-DNDEBUG` (so
`assert` and `SPIEL_DCHECK` run), and changes to memory handling in our copies (moves,
pointers, lifetimes) are also run under `-fsanitize=address,undefined`. Such a build
needs `-DNDEBUG_SANITIZER` (2026-10-05): with AddressSanitizer on, abseil adds fields to
its hash tables unless that is defined, so sanitized code and the uninstrumented abseil
in `libopen_spiel.so` disagree on their layout and the sanitizers report false errors
(a null load in an `LRUCache`, a new-delete size mismatch in the flag registry).

**Detailed plans first** (the user, 2026-11-16, after tree reuse was built without its 2026-09-29
plan's reset step): before planning or building a feature, look up its detailed plan in
`thud/PLAN.md` — the rows that name it link there (`[detailed plan](#plan-NAME)`, the plan
marked `<a id="plan-NAME"></a>`); grep the feature's names too, as older plans may not be
linked yet — and build from that plan, not from memory or a summary. Record in the plan which
steps were built, changed or left out; a new detailed plan gets an anchor, and the rows naming
the feature link to it.

**Decide from evidence, not preference.** When choosing between approaches — a layout, a
convention, an encoding — check what the upstream project actually documents and what other
implementations actually do, and cite it. "The developer guide documents only this workflow"
settles a question; an unsourced recommendation invites a round trip. This project has
already been bitten the other way: the rules were pinned down by reading three existing Thud
implementations, which overturned two conclusions reached by reasoning alone.

## Licensing — these are obligations, not preferences

OpenSpiel is Apache License 2.0, and we keep Apache 2.0 for our own files too.

- **Every new file** we add carries an Apache 2.0 header with our own copyright line.
- **Every upstream file we modify** must carry a prominent notice stating that we changed it.
  Apache 2.0 section 4(b) requires this. Currently that means `open_spiel/games/CMakeLists.txt`
  and `open_spiel/python/tests/pyspiel_test.py` — and our **copies** of upstream files in
  `thud/az/` (OpenSpiel's C++ AlphaZero and MCTS, our namespace `open_spiel::thud_az`), which
  keep their original headers and get a change notice from `thud/az/import_from_upstream.py`.
  Rerun that script only to re-import from upstream: it overwrites the copies, and with them
  any change we made later.
- **Never** remove or alter existing copyright notices, and never touch `LICENSE`.

Note that Thud itself is a commercially published game. Upstreaming our implementation to
OpenSpiel may not be possible — their contributing guide flags that copyrighted games can
need legal approval. Assume this fork is the final home unless that question gets resolved.

**`thud/THUD_RULES.md` quotes the official rules verbatim and must never be upstreamed.**
Game mechanics are not copyrightable but their expression is, so anything that could go
upstream — header comments, a `docs/games.md` entry — must be written from scratch in our own
words. `thud/PLAN.md` has the full pre-PR checklist.

Never upstream `CLAUDE.md` or anything under `thud/`. A `.githooks/pre-push` hook enforces
this for pushes aimed at `deepmind/open_spiel`, but it only runs if this clone has been set
up with `git config core.hooksPath .githooks`, and `--no-verify` bypasses it. **Do not reach
for `--no-verify` if that hook fires** — it is telling you the branch is wrong, not that the
hook is.

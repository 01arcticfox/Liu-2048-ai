# Liu 2048 AI

A 2048 solver that plays the game better than most humans and shows its work: a
bitboard expectimax engine with a compact line-pattern evaluation, shipped both
as a Windows desktop app and as a browser build that runs the same search in
WebAssembly across a pool of Web Workers.

<p align="center">
  <img src="docs/screenshot-32768.jpg" width="46%" alt="The board right after the AI built the 32768 tile, score 452,832">
  <img src="docs/screenshot-32768-overlay.jpg" width="46%" alt="The win overlay: 32768 reached">
</p>

<p align="center"><sub>WebView2 build, 8x speed: the AI builds the 32768 tile at a score of 452,832, then offers to keep going.</sub></p>

Play it in the browser: **https://01arcticfox.github.io/Liu-2048-ai/** - append
`?auto=1` to watch the AI from the first move.

## Two builds, one engine

| Build | Path | Search | Speed |
|---|---|---|---|
| Desktop console / WebView2 app | `native/` | C++20, up to 16 threads | 46+ moves/s on 16 threads |
| Browser | `web/` | C++20 compiled to wasm32 + Web Workers, per-cell tasks | ~51 ms median per move on 8 workers (adaptive depth 5) |

The desktop app is the strong one. The browser build runs the identical
algorithm, at a depth the device can afford; it picks its own depth per move so
that a phone and a workstation feel similar.

## Measured results

All numbers below are 40 independent games on one machine (Ryzen 7 8845H,
8 cores / 16 threads), target tile 32768, 8 games running in parallel:

| Search budget | Average depth | Games reaching 32768 | Average score at 32768 | Average score, all 40 games |
|---|---|---|---|
| 2^19 | 4.5 plies | 19/40 (48%) | **452,860** | 398,237 |
| **2^21 (default)** | **5.2 plies** | **24/40 (60%)** | **452,861** | **415,992** |

The default evaluator is the original analytic table. A rank-weighted bonus to
merges between large tiles (`--himerge 300,9`) was evaluated as an optional A/B
candidate: a 16-game run raised the average score from 525,374 to 544,612 but did
not improve the 32768 hit rate, and at high ranks its score scale drifts. It is
therefore **off by default**; pass `--himerge 300,9` to opt in. The A/B data is in
the project's draft tuning report.

Both budgets land within one point of each other at 32768, which is expected: the
score is a function of the tile chain, so reaching 32768 always pays about
452,900. The all-games column is lower only because the runs that stop at 16384
(about 367,000 each) are averaged in.

Going deeper is not automatically better, which is why 2^21 is the default: the
depth the probe returns is an integer, so a 1.5x budget increase leaves the
midgame depth almost unchanged while pushing the endgame one ply deeper, and
that costs 2.5x the time for less strength. Measured at the same seeds: 2^19
5/8, 2^21 7/8, 1.5x 4/8, 2^22 5/8.

Everything else in the search was measured the same way, and at this point most
of it does not pay - the engine sits at a local optimum for this evaluation:

| Change | Measured on the 32768 position | Result |
|---|---|---|
| table 2^20 / 2^21 / 2^22 | 200 moves, 16 workers | 10% fewer nodes with one worker, 2% slower with sixteen |
| depth-preferred replacement | 200 moves, 1 worker | 11% more nodes, hit rate 73% -> 70% |
| two slots per bucket | same | neutral (71.5% hit rate) |
| node budget instead of the probe | same | 2x the nodes for +0.3 ply, identical play |
| one extra ply at three free cells | same | 2.6x the time for the same score |
| reusing the probe depth for 3-6 moves | same | 0.4 s saved per 200 moves, but nodes rise whenever a merge opens the board |

Two settings moved the result: formation pruning on and 2^21 instead of 2^19.
Both are defaults. The released build also pins the transposition table to 2^18
slots, keeps the depth-preferred replacement policy, leaves four-spawn pruning
off, and uses no positional bias in the evaluator.

The browser build cannot afford the desktop build's depth: one ply costs an order
of magnitude more there than the previous one, and measured over real games four
plies cost 53 ms while five cost 726 ms. So the browser is back on the **26
November adaptive policy**: one depth per move, raised after a cheap move and
lowered after an expensive one, so a phone and a workstation settle at the depth
their own hardware sustains. The sixth ply is capped off: on this core it once
measured 4.5 s for a single move.

| Configuration (8 workers, 300 real moves, same seed) | p50 | p90 | max | score |
|---|---|---|---|---|
| 26 Nov adaptive, 8 workers (reference) | 185 ms | 786 ms | 2,628 ms | 4,400 |
| 4 M node budget, 4 workers | 299 ms | 568 ms | 1,035 ms | 4,464 |
| 4 M node budget, 8 workers | 249 ms | 432 ms | 549 ms | 4,536 |
| **Adaptive 4/5, 8 workers (shipped)** | **168 ms** | **418 ms** | **625 ms** | **4,544** |

The short bursts of 10-30 ms moves in the old build were transposition-table hits,
not extra throughput: it alternated them with second-long plies. Keeping the
ladder at four and five plies preserves the responsive feel without the tail.
With the C++ wasm core now shipped, the same capped policy settles on depth five
at **51 ms median / 68 ms p90** over 80 real moves (8 workers) - the AssemblyScript
numbers above are historical.

The page turns the target time into a three-position strength button: **Balanced**
(160 ms, the 26 November default), **Fast** (80 ms) and **Rush** (40 ms). Animation
speed is a separate control and never lowers search strength. The node-budget
ladder remains available as `?budget=N` for measurements.

Dropping the 4-spawn child at the last expansion layer carries 10% of the
chance-node probability and about half of the leaf cost, so it multiplies every
leaf value by exactly 0.9 - and a constant on all leaves cannot reorder root
moves. Checked on 108 sampled positions: the chosen move was identical in 108 of
108, with a 10.0% value bias in each. It is on by default; `?prune=2` is the
deeper variant (93% of moves unchanged, 19% bias).

The large-tile formation rule is ported from the desktop engine and validated
against it, but it is **off by default**: at equal depth it cost 20% more time here
and slightly more nodes, because the rule's bookkeeping (rebuilding the layout
whenever a merge changes it) is not repaid at four or five plies. `?form=1` turns
it on for A/B runs.

## How the engine works

- **Board.** Sixteen cells packed as four 16-bit rows, one 4-bit tile rank per
  cell. A move is four table lookups, and up/down go through a nibble transpose.
- **Search.** Expectimax over the real spawn distribution (90% twos, 10% fours).
  The native build keeps the four-spawn branch at every ply: dropping it deeper
  in the tree makes the engine assume only twos appear, which measurably loses
  games. The browser build drops it at the leaf layer only, where the effect is a
  constant factor on all leaf values (see the table above), and exposes the
  deeper variants as `?prune=N` for A/B runs.
  Formation pruning is enabled and only filters directions after the large-tile
  layout changes; it is part of the shipped configuration.
- **Depth policy (browser).** A free-cell ladder sets the level, a signed cost
  guard can veto a ply, and a depth probe in the search core can replace the
  ladder when it is switched on. The probe is ported from the native build
  (breadth-first expansion over boards, deduplicated, stopped when the next layer
  would overflow the budget) and it is **off by default**, because measured
  against the ladder it loses: it counts
  *distinct* boards while the search pays for *tree* nodes, and in this build
  those differ by orders of magnitude, so a budget that is honest about the
  boards it expands asks for three plies on a position where five cost 180 ms.
  `?probe=65536` turns it on. What is shipped is the ladder, a signed cost guard
  that can only take a ply away, and the leaf pruning above.
- **The browser search core is C++, not a TypeScript port.** `web/wasm/solver.cpp`
  is the console engine's bitboard expectimax, formation cut, 64-bit transposition
  table and depth probe, compiled straight to wasm32. Compared with the previous
  AssemblyScript binary on 9,352 shard scores and 23,380 cell scores across random
  boards and depths 1-4: median relative difference 0, p99 4e-5. A fixed-seed
  `--depth 4` game went from 25.8 moves/s to 248.1 moves/s (~9.6x).
- **Evaluation.** Five features per line - free cells, merge potential,
  monotonicity, tile magnitude, and a constant - precomputed into a
  65,536-entry table, summed over the four rows and four columns. Weights:
  `200000 + 270*empty + 700*merges - 47*mono - 11*sum`, with tile magnitudes
  raised to 3.5 (sum) and 4.0 (monotonicity). Re-tuning these at the default
  depth produced no improvement in 40-game samples, so they are left as they are.
- **Transposition table.** 2^18 slots, and an entry is accepted when it was
  searched *at least* as deep as the request. That single policy is worth about
  1.5x throughput at equal depth; requiring an exact depth match makes almost
  every lookup miss.
- **Depth.** A breadth-first probe counts distinct boards under a node budget
  and returns the number of layers that fit. Counting distinct boards is much
  cheaper than counting tree nodes, and it tracks the position: a crowded board
  gets a deeper search than a wide-open one. The optional `--moveceil N` puts a
  hard ceiling on one move: an aborted depth is discarded and retried one ply
  lower instead of being averaged. Measured on two seeds to 16384 it changed
  score by at most 28 points (noise) and time by -2% to +4%, so it stays opt-in.
- **Parallelism.** The root chance node is cut into one task per (direction,
  spawn cell) - about 40 short tasks - and handed to a persistent worker pool.
  Uneven four-way slices used to leave cores idle; per-cell tasks keep all of
  them busy. The browser build splits each cell further into eight WebAssembly
  tasks (two spawn values times four follow-up moves), so sixteen workers stay
  busy through the tail of a deep search without changing the search value.
  The browser now cuts each cell into only two WebAssembly tasks (one per spawn
  value); each task evaluates all four follow-up moves internally. That reduces
  queue traffic fourfold - 128 to 32 tasks per move - and measured 220 ms to
  66 ms per move in an eight-worker harness, with identical scores.

## Running the desktop build

```
2048AI-console.exe                 # interactive: arrows/WASD, space toggles the AI
2048AI-console.exe --quiet --delay 0 --target 32768 --seed 200 --threads 1
2048AI-console.exe --help          # every knob, including --budget and --threads
```

```
2048AI-web.exe                     # WebView2 window, animated board
```

Both are statically linked and need no runtime. The WebView2 build uses the
WebView2 runtime that ships with Windows 10 and 11.

## Running the browser build

Serve `web/` over HTTP (workers and WebAssembly will not load from `file://`):

```
cd web && python -m http.server 8080
# then open http://127.0.0.1:8080/  (add ?auto=1 to start the AI immediately)
```

Swipe on a phone: the move fires as soon as the finger travels far enough to
name a direction, without waiting for the finger to lift. Manual moves animate a
little slower than the AI's own pace on purpose - at 8x the tiles are a blur,
which is fine to watch and confusing to play.

## Building from source

Desktop (MSVC, C++20):

```
native\build.bat          # WebView2 app -> build\Game2048AI.exe
native\build-console.bat  # console app  -> build\2048ai.exe
```

The WebView2 build expects the SDK in `native/third_party/WebView2`
(`include/` and `x64/WebView2Loader.dll.lib`).

Browser search core (C++ -> wasm32; `zig` on PATH, or set `ZIG=/path/to/zig`):

```
cd web/wasm
./build.sh          # Windows: build.bat
# prints the SHA-256 of solver.wasm
```

Headless benchmark for the WebAssembly core (plays real games, prints hit rate
and speed):

```
node tools/nodebench.mjs --games 6 --target 32768 --depth 4
```

## Licence

MIT. See `LICENSE`.

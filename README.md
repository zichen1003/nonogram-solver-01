# Nonogram solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/zichen1003/nonogram-solver-01/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/zichen1003/nonogram-solver-01/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A fast, exact nonogram (paint-by-numbers) solver in a single dependency-free
`main.ts`, built for make.fun's "Build the best nonogram solver, 2 December
2026" bounty ($150 in USDC).

## How it works

1. **Exact line solving.** Every row and column is solved exactly with a
   forward/backward dynamic program over its block clues (forced cells are
   the intersection of all consistent arrangements), propagated to a fixed
   point. The DP runs on reused scratch buffers, so it is fast enough to be
   called tens of thousands of times.
2. **Belief propagation.** Each line is also a factor in a loopy belief
   propagation over the grid (row and column factors exchange messages,
   computed by a weighted version of the same line DP). The resulting
   marginals rank the unknown cells by confidence.
3. **Decimation with backtracking.** The most confident cells are fixed in
   batches, re-running propagation and BP after each batch. If a batch leads
   to a contradiction or a provably unsatisfiable residual, the search
   backtracks chronologically and flips the least-confident cells of the
   batch. A depth-first search with probing finishes small residuals.
4. **Local-search repair fallback.** If decimation fails, the BP fixed point
   (thresholded at 0.5) is repaired by local search: the energy is the sum
   over all lines of the minimum flips needed to satisfy their clues,
   minimised by steepest-descent flips (evaluated in O(blocks) from cached
   forward/backward tables) with WalkSAT-style noise, plus pair-flip moves
   at low energy.

Everything is deterministic: fixed seeds and fixed work budgets, so two runs
on the same input write identical bytes.

## Usage

```sh
MAKEFUN_INPUT_DIR=<dir with <id>/puzzle.txt> \
MAKEFUN_OUTPUT_DIR=<output dir> \
node main.ts
```

Each instance is one `puzzle.txt` (`<width> <height>`, then one line of block
lengths per row, then per column; `0` for an empty clue). The solver writes
`<id>/solution.txt`: one line per row, `#` filled and `.` empty. The whole
set of 10 puzzles is solved in about 15 seconds on one CPU, well inside the
60-second budget.

## Practice-set result

900,000 / 1,000,000 on the kit's practice set (9 of 10 puzzles solved; the
house baseline `line-guess 1.0.0` scores 200,000 on the same set).

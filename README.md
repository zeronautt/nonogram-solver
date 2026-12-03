# Nonogram solver

Entry for make.fun "Build the best nonogram solver, 2 December 2026".

## How it works

`main.ts` answers all ten puzzles of a set in one run. It reads
`/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`), one line per row,
`#` filled, `.` empty.

The solver, written from scratch for this entry, works in three layers.

1. Exact line solving. Every row and column is solved by a forward/backward
dynamic program that counts, for each cell, in how many consistent
placements it is filled and in how many it is empty. Cells forced in every
placement are fixed, and lines are re-solved to a fixed point. Prefix sums
make every span query O(1), so one line analysis costs O(k*L) for a line
of length L with k blocks.

2. Probing. At the root, every unknown cell is tried both ways with a
dirty-line propagation. A value that contradicts is ruled out, and cells
both trials agree on are fixed.

3. Depth-first search over whole line placements. When settling stalls, the
most constrained line (fewest consistent placements) is branched over: each
of its placements is tried in turn, most plausible first, and each trial
re-runs line solving. Assigning a whole line at once cascades far harder
than guessing one cell. If the tightest line has too many placements to
enumerate, the search falls back to guessing its most balanced unknown cell.

The search is bounded by counted work (line analyses), never by the wall
clock, so two runs write the same bytes. Puzzles that run out of budget are
answered with their partial grid, unknowns written as empty.

## Local run

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=path/to/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Needs Node 22 or later. No dependencies, no network, no install step.

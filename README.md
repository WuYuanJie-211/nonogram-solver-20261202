# NONOGRAM SOLVER — a nonogram solver

[![nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202/)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/WuYuanJie-211/nonogram-solver-20261202/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202/)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/WuYuanJie-211/nonogram-solver-20261202/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202/)

A nonogram solver for [nonogram-solver-01-run-20261202](https://make.fun/c/nonogram-solver-01-run-20261202/).
Bounty page: [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202)

## How it works

`main.ts` (plain JavaScript, run with `node /bot/main.ts`) reads every
`puzzle.txt` under `MAKEFUN_INPUT_DIR` (default `/input`) and writes a
`solution.txt` for each instance under `MAKEFUN_OUTPUT_DIR` (default
`/output`).

- Exact DP line solver: forward/backward feasibility tables with prefix
  sums, so every block-fit test is O(1); per-cell can-fill / can-empty
  come from the same tables, and their intersection is the forced cells.
- Priority propagation: dirty lines run fewest-unknowns first (tie:
  smallest slack), and only lines that gain a new cell requeue the
  lines crossing them.
- Probing: when propagation stalls, unknown cells are tried both ways
  on scratch copies; one side contradicting settles the other, and
  cells both trials agree on are set for free. Trial propagation size
  orders the branch values.
- DFS backtracking on single cells (copy-on-branch), branching on the
  line with fewest unknowns, FILLED first.
- Two rounds, smallest puzzle first, all budgets in deterministic work
  units (line solves) — no clock, no randomness, so two runs produce
  byte-identical output. Unsolved puzzles still get a legal grid
  (unknown cells written as `.`).

## Practice set results (measured locally, Node 24)

6/10 solved: i001 (22×17), i002 (23×20), i003 (30×24), i004 (26×21),
i005 (44×43), i006 (49×40). The four 60–70 puzzles stay unsolved —
single-cell probing barely moves on them (their line solver leaves
~4000 of ~4400 cells unknown), and the search budget is spent on the
puzzles probing can crack instead. Whole set runs in ~15 s locally,
two runs byte-identical, and a run under `umask 077` still exits 0
with `solution.txt` files at mode 644.

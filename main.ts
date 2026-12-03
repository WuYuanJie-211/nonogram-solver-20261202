// Nonogram solver — written from scratch for nonogram-solver-01-run-20261202.
// Plain JavaScript (Node 22 runs it directly). No clock, no randomness:
// every decision is driven by deterministic work counters (line solves),
// so two runs produce byte-identical output. No Date, no Math.random.
//
// Method:
//  - Exact DP line solver: forward/backward feasibility tables with
//    prefix sums, so every block-fit test is O(1); per-cell can-fill /
//    can-empty come from the same tables, their intersection is the
//    forced cells. No placement enumeration.
//  - Propagation to a fixed point with a priority queue: the dirty line
//    with the fewest unknowns runs first (tie: smallest slack = line
//    length minus clue span, then rows before columns, then lowest
//    index). Only lines that gain a newly set cell requeue the lines
//    crossing them.
//  - Probing (the main lever): when propagation stalls, sweep unknown
//    cells cheapest-first; each cell gets a FILLED trial and an EMPTY
//    trial on scratch copies with full propagation. One side
//    contradicting sets the other side; both surviving keeps the cells
//    the two propagated grids agree on; both contradicting kills the
//    node. How many cells each trial newly sets is recorded and used
//    as the branch value-order score.
//  - DFS backtracking on single cells (never whole lines): branch on
//    the first unknown cell of the line with fewest unknowns, copy-on-
//    branch (the board is tiny, copying is cheap), shallow probing
//    only, value order by trial propagation size.
//  - Four rounds, smallest first: round 1 gives every puzzle a soft
//    work budget and skips past it; round 2 spends the remaining
//    shared work budget on the unsolved small/mid puzzles with the
//    branch value order flipped. Rounds 3-4 (r2) try the unsolved big
//    puzzles with whole-row placement DFS, then min-conflicts with
//    whole-row re-placement moves, each on its own try/step budget.
//    All budgets are work counters, never wall time.
//  - Any clue-satisfying grid scores, so we stop at the first complete
//    solution. Unsolved puzzles still get a legal grid (unknown cells
//    written as '.').

const fs = require('node:fs');
const path = require('node:path');

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR || '/output';

// Shared deterministic work budget for the whole set (line solves).
// Calibrated so the practice set finishes well inside the 60 s wall
// even on a slower grader; per-puzzle soft budgets sit under it.
const TOTAL_WORK = 400000;

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.split('\n').map(function (s) { return s.trim(); })
    .filter(function (s) { return s.length > 0; });
  const dims = lines[0].split(/\s+/).map(Number);
  const width = dims[0];
  const height = dims[1];
  const clues = [];
  for (let i = 1; i < lines.length; i++) {
    const parts = lines[i].split(/\s+/).map(Number);
    if (parts.length === 1 && parts[0] === 0) clues.push([]);
    else clues.push(parts);
  }
  return {
    width: width,
    height: height,
    rows: clues.slice(0, height),
    cols: clues.slice(height, height + width),
  };
}

// ---------------------------------------------------------------------------
// Exact line solver (DP, forward/backward feasibility, prefix sums)
// ---------------------------------------------------------------------------
// lineSolve(line, clue, state) -> { ok, forced, canF, canE }
// forced[i] is FILLED / EMPTY when every consistent placement agrees on
// cell i, UNKNOWN otherwise; canF/canE say whether cell i can be filled /
// empty in some placement. Counts 1 unit of work per call.
//
// F[i][b]: first b blocks fit inside the first i cells (cells 0..i-1).
// B[i][b]: blocks b..end fit inside cells i..n-1. Both are flat
// (n+1) x (m+1) tables, index i*(m+1)+b.

function lineSolve(line, clue, state) {
  state.work += 1;
  const n = line.length;
  const m = clue.length;
  const W = m + 1;
  const F = new Uint8Array((n + 1) * W);
  const B = new Uint8Array((n + 1) * W);
  // Prefix counts: prefFill[i] = # of fillable cells among first i cells,
  // prefEmpty[i] = # of emptiable cells among first i cells.
  const prefFill = new Int16Array(n + 1);
  const prefEmpty = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) {
    prefFill[i + 1] = prefFill[i] + (line[i] !== EMPTY ? 1 : 0);
    prefEmpty[i + 1] = prefEmpty[i] + (line[i] !== FILLED ? 1 : 0);
  }
  const blockFits = function (s, e) { return prefFill[e] - prefFill[s] === e - s; };
  const allEmpty = function (s, e) { return prefEmpty[e] - prefEmpty[s] === e - s; };

  F[0] = 1;
  for (let i = 1; i <= n; i++) F[i * W] = allEmpty(0, i) ? 1 : 0;
  B[n * W + m] = 1;
  for (let i = n - 1; i >= 0; i--) B[i * W + m] = allEmpty(i, n) ? 1 : 0;

  for (let b = 1; b <= m; b++) {
    const len = clue[b - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      // Cell i-1 left empty, b blocks still inside first i-1 cells.
      if (line[i - 1] !== FILLED && F[(i - 1) * W + b]) v = 1;
      // Block b-1 ends exactly at i (occupies s..i-1).
      if (!v) {
        const s = i - len;
        if (s >= 0 && blockFits(s, i) && (s === 0 || line[s - 1] !== FILLED)) {
          const prev = (b === 1) ? s : s - 1;
          if (prev >= 0 && F[prev * W + b - 1]) v = 1;
        }
      }
      F[i * W + b] = v;
    }
  }
  for (let b = m - 1; b >= 0; b--) {
    const len = clue[b];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      // Cell i left empty, blocks b..end inside cells i+1..n-1.
      if (line[i] !== FILLED && B[(i + 1) * W + b]) v = 1;
      // Block b starts exactly at i (occupies i..i+len-1).
      if (!v) {
        const e = i + len;
        if (e <= n && blockFits(i, e) && (e === n || line[e] !== FILLED)) {
          const next = (b === m - 1) ? e : e + 1;
          if (next <= n && B[next * W + b + 1]) v = 1;
        }
      }
      B[i * W + b] = v;
    }
  }
  const forced = new Int8Array(n);
  const canF = new Int8Array(n);
  const canE = new Int8Array(n);
  if (!F[n * W + m]) return { ok: false, forced: forced, canF: canF, canE: canE };
  // For each block, mark the cells covered by at least one legal start.
  // A start s of block b is legal iff the block fits, its separators are
  // emptiable, and the blocks before/after it fit in the remaining prefix
  // / suffix. A difference array turns the per-start ranges into O(n*m).
  const coverDiff = new Int16Array(n + 1);
  for (let b = 0; b < m; b++) {
    const len = clue[b];
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (!blockFits(s, e)) continue;
      if (s > 0 && line[s - 1] === FILLED) continue;
      if (e < n && line[e] === FILLED) continue;
      const prev = (b === 0) ? s : s - 1;
      if (prev < 0 || !F[prev * W + b]) continue;
      const next = (b === m - 1) ? e : e + 1;
      if (next > n || !B[next * W + b + 1]) continue;
      coverDiff[s]++;
      coverDiff[e]--;
    }
  }
  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += coverDiff[i];
    const canFilled = cover > 0;
    // Can cell i be empty in some placement? Split blocks before/after it.
    let canEmpty = false;
    for (let b = 0; b <= m; b++) {
      if (F[i * W + b] && B[(i + 1) * W + b]) { canEmpty = true; break; }
    }
    if (!canEmpty && !canFilled) return { ok: false, forced: forced, canF: canF, canE: canE };
    canF[i] = canFilled ? 1 : 0;
    canE[i] = canEmpty ? 1 : 0;
    if (canFilled && !canEmpty) forced[i] = FILLED;
    else if (canEmpty && !canFilled) forced[i] = EMPTY;
    else forced[i] = UNKNOWN;
  }
  return { ok: true, forced: forced, canF: canF, canE: canE };
}

// ---------------------------------------------------------------------------
// Solver state: grid + priority propagation
// ---------------------------------------------------------------------------

function clueSpan(clue) {
  let t = 0;
  for (let i = 0; i < clue.length; i++) t += clue[i];
  if (clue.length > 0) t += clue.length - 1;
  return t;
}

function makeSolver(puzzle, budget, opts) {
  const W = puzzle.width;
  const H = puzzle.height;
  const slackRow = [];
  const slackCol = [];
  for (let r = 0; r < H; r++) slackRow.push(W - clueSpan(puzzle.rows[r]));
  for (let c = 0; c < W; c++) slackCol.push(H - clueSpan(puzzle.cols[c]));
  return {
    W: W, H: H,
    rows: puzzle.rows, cols: puzzle.cols,
    grid: new Int8Array(W * H), // all UNKNOWN
    unkRow: new Int16Array(H).fill(W),
    unkCol: new Int16Array(W).fill(H),
    unk: W * H,
    slackRow: slackRow, slackCol: slackCol,
    work: 0,
    budget: budget,
    aborted: false,
    opts: opts || { flipOrder: false },
  };
}

// Copy a solver state for a branch (copy-on-branch; slack tables are
// immutable and shared).
function copySolver(s) {
  return {
    W: s.W, H: s.H, rows: s.rows, cols: s.cols,
    grid: s.grid.slice(),
    unkRow: s.unkRow.slice(), unkCol: s.unkCol.slice(),
    unk: s.unk,
    slackRow: s.slackRow, slackCol: s.slackCol,
    work: s.work, budget: s.budget, aborted: false,
    opts: s.opts,
  };
}

// Set an UNKNOWN cell; updates the per-line unknown counts.
function setCell(s, r, c, v) {
  s.grid[r * s.W + c] = v;
  s.unkRow[r]--;
  s.unkCol[c]--;
  s.unk--;
}

function rowLine(s, r) {
  const line = new Int8Array(s.W);
  for (let c = 0; c < s.W; c++) line[c] = s.grid[r * s.W + c];
  return line;
}

function colLine(s, c) {
  const line = new Int8Array(s.H);
  for (let r = 0; r < s.H; r++) line[r] = s.grid[r * s.W + c];
  return line;
}

// Propagate to a fixed point. Dirty lines are picked by priority:
// fewest unknowns, then smallest slack, then rows before columns, then
// lowest index. seedRows/seedCols (optional): only these lines start
// dirty — valid when the grid was already at a fixed point apart from
// those lines (a probe trial or a DFS branch). Without seeds, every
// line starts dirty.
// Returns 'solved' | 'stalled' | 'contradiction' | 'aborted'.
function propagate(s, seedRows, seedCols) {
  const dirtyRow = new Array(s.H).fill(false);
  const dirtyCol = new Array(s.W).fill(false);
  let dirtyCount = 0;
  const markRow = function (r) {
    if (!dirtyRow[r]) { dirtyRow[r] = true; dirtyCount++; }
  };
  const markCol = function (c) {
    if (!dirtyCol[c]) { dirtyCol[c] = true; dirtyCount++; }
  };
  if (seedRows === undefined) {
    for (let r = 0; r < s.H; r++) markRow(r);
    for (let c = 0; c < s.W; c++) markCol(c);
  } else {
    for (let k = 0; k < seedRows.length; k++) markRow(seedRows[k]);
    for (let k = 0; k < seedCols.length; k++) markCol(seedCols[k]);
  }
  while (dirtyCount > 0) {
    if (s.work >= s.budget) { s.aborted = true; return 'aborted'; }
    // Pick the highest-priority dirty line.
    let bestIsRow = true;
    let bestIdx = -1;
    let bestUnk = 0;
    let bestSlack = 0;
    for (let r = 0; r < s.H; r++) {
      if (!dirtyRow[r]) continue;
      if (bestIdx < 0 || s.unkRow[r] < bestUnk ||
          (s.unkRow[r] === bestUnk && s.slackRow[r] < bestSlack)) {
        bestIsRow = true; bestIdx = r;
        bestUnk = s.unkRow[r]; bestSlack = s.slackRow[r];
      }
    }
    for (let c = 0; c < s.W; c++) {
      if (!dirtyCol[c]) continue;
      if (bestIdx < 0 || s.unkCol[c] < bestUnk ||
          (s.unkCol[c] === bestUnk && s.slackCol[c] < bestSlack)) {
        bestIsRow = false; bestIdx = c;
        bestUnk = s.unkCol[c]; bestSlack = s.slackCol[c];
      }
    }
    if (bestIsRow) { dirtyRow[bestIdx] = false; dirtyCount--; }
    else { dirtyCol[bestIdx] = false; dirtyCount--; }
    const res = bestIsRow
      ? lineSolve(rowLine(s, bestIdx), s.rows[bestIdx], s)
      : lineSolve(colLine(s, bestIdx), s.cols[bestIdx], s);
    if (!res.ok) return 'contradiction';
    if (bestIsRow) {
      const r = bestIdx;
      for (let c = 0; c < s.W; c++) {
        if (res.forced[c] !== UNKNOWN && s.grid[r * s.W + c] === UNKNOWN) {
          setCell(s, r, c, res.forced[c]);
          markCol(c);
        }
      }
    } else {
      const c = bestIdx;
      for (let r = 0; r < s.H; r++) {
        if (res.forced[r] !== UNKNOWN && s.grid[r * s.W + c] === UNKNOWN) {
          setCell(s, r, c, res.forced[r]);
          markRow(r);
        }
      }
    }
  }
  return s.unk === 0 ? 'solved' : 'stalled';
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------
// Try both values for one unknown cell on scratch copies (seeded
// propagation: only its row and column start dirty). Returns:
//   { move, rows, cols } -> something was learned; rows/cols list the
//     lines that changed, for seeded re-propagation by the caller
//   { move: false }      -> nothing learned from this cell
//   { contradiction }    -> both trials contradict (caller state bad)
//   { aborted }          -> work budget ran out
//   fillNew / emptyNew   -> cells each trial newly set (branch scoring)
function probeCell(s, r, c) {
  const idx = r * s.W + c;
  const results = [];
  const news = [0, 0];
  for (let v = 0; v < 2; v++) {
    const val = (v === 0) ? FILLED : EMPTY;
    const trial = copySolver(s);
    trial.grid[idx] = val;
    trial.unkRow[r]--;
    trial.unkCol[c]--;
    trial.unk--;
    const st = propagate(trial, [r], [c]);
    s.work = trial.work;
    if (trial.aborted) { s.aborted = true; return { move: false, aborted: true, fillNew: 0, emptyNew: 0 }; }
    if (st === 'contradiction') { results.push(null); continue; }
    let newly = 0;
    for (let i = 0; i < s.grid.length; i++) {
      if (s.grid[i] === UNKNOWN && trial.grid[i] !== UNKNOWN) newly++;
    }
    news[v] = newly;
    results.push(trial.grid);
  }
  const out = { fillNew: news[0], emptyNew: news[1] };
  if (results[0] === null && results[1] === null) {
    out.move = false; out.contradiction = true; return out;
  }
  if (results[0] === null) {
    setCell(s, r, c, EMPTY);
    out.move = true; out.rows = [r]; out.cols = [c]; return out;
  }
  if (results[1] === null) {
    setCell(s, r, c, FILLED);
    out.move = true; out.rows = [r]; out.cols = [c]; return out;
  }
  // Both trials survive: keep every cell the two propagated grids agree on.
  const rows = [];
  const cols = [];
  const seenR = {};
  const seenC = {};
  let changed = false;
  for (let i = 0; i < s.grid.length; i++) {
    if (s.grid[i] === UNKNOWN && results[0][i] !== UNKNOWN && results[0][i] === results[1][i]) {
      setCell(s, Math.floor(i / s.W), i % s.W, results[0][i]);
      changed = true;
      const rr = Math.floor(i / s.W);
      const cc = i % s.W;
      if (!seenR[rr]) { seenR[rr] = true; rows.push(rr); }
      if (!seenC[cc]) { seenC[cc] = true; cols.push(cc); }
    }
  }
  out.move = changed; out.rows = rows; out.cols = cols;
  return out;
}

// One probing sweep: probe unknown cells cheapest-first (by the smaller
// of their row/column unknown counts, then row, then column). Probes up
// to maxProbes cells. sweptAll is true when every unknown cell was
// probed in this sweep.
function probePass(s, maxProbes) {
  const cands = [];
  for (let r = 0; r < s.H; r++) {
    for (let c = 0; c < s.W; c++) {
      if (s.grid[r * s.W + c] === UNKNOWN) {
        cands.push({ r: r, c: c, k: Math.min(s.unkRow[r], s.unkCol[c]) });
      }
    }
  }
  cands.sort(function (a, b) {
    if (a.k !== b.k) return a.k - b.k;
    if (a.r !== b.r) return a.r - b.r;
    return a.c - b.c;
  });
  const sweptAll = cands.length <= maxProbes;
  let moved = false;
  const limit = Math.min(maxProbes, cands.length);
  for (let k = 0; k < limit; k++) {
    const cd = cands[k];
    if (s.grid[cd.r * s.W + cd.c] !== UNKNOWN) continue;
    const res = probeCell(s, cd.r, cd.c);
    if (res.aborted) return { moved: moved, aborted: true };
    if (res.contradiction) return { moved: moved, contradiction: true };
    if (res.move) {
      moved = true;
      const st = propagate(s, res.rows, res.cols);
      if (st === 'contradiction') return { moved: moved, contradiction: true };
      if (st === 'aborted') return { moved: moved, aborted: true };
      if (st === 'solved') return { moved: moved, solved: true };
    }
  }
  return { moved: moved, sweptAll: sweptAll };
}

// Probe repeatedly until a sweep that covered every unknown cell makes
// no move (or budget / contradiction / pass cap).
function probeLoop(s, maxProbesPerPass, maxPasses) {
  for (let pass = 0; pass < maxPasses; pass++) {
    const res = probePass(s, maxProbesPerPass);
    if (res.aborted) return 'aborted';
    if (res.contradiction) return 'contradiction';
    if (res.solved) return 'solved';
    if (res.sweptAll && !res.moved) return 'stalled';
    if (s.unk === 0) return 'solved';
  }
  return 'stalled';
}

// ---------------------------------------------------------------------------
// DFS backtracking (single cells only)
// ---------------------------------------------------------------------------

function pickBranch(s) {
  // Line (row or column) with the fewest unknown cells (> 0); first
  // unknown cell of that line. Deterministic tie-break: rows before
  // columns, lowest index first. Prefer cells next to the settled
  // frontier: among the line's unknown cells, take the first one that
  // neighbours a set cell, else the first unknown cell.
  let best = null;
  for (let r = 0; r < s.H; r++) {
    if (s.unkRow[r] === 0) continue;
    let first = -1;
    let frontier = -1;
    for (let c = 0; c < s.W; c++) {
      if (s.grid[r * s.W + c] === UNKNOWN) {
        if (first < 0) first = c;
        const near = (c > 0 && s.grid[r * s.W + c - 1] !== UNKNOWN) ||
          (c + 1 < s.W && s.grid[r * s.W + c + 1] !== UNKNOWN) ||
          (r > 0 && s.grid[(r - 1) * s.W + c] !== UNKNOWN) ||
          (r + 1 < s.H && s.grid[(r + 1) * s.W + c] !== UNKNOWN);
        if (near) { frontier = c; break; }
      }
    }
    const pick = (frontier >= 0) ? frontier : first;
    if (best === null || s.unkRow[r] < best.unk) best = { r: r, c: pick, unk: s.unkRow[r] };
  }
  for (let c = 0; c < s.W; c++) {
    if (s.unkCol[c] === 0) continue;
    let first = -1;
    let frontier = -1;
    for (let r = 0; r < s.H; r++) {
      if (s.grid[r * s.W + c] === UNKNOWN) {
        if (first < 0) first = r;
        const near = (r > 0 && s.grid[(r - 1) * s.W + c] !== UNKNOWN) ||
          (r + 1 < s.H && s.grid[(r + 1) * s.W + c] !== UNKNOWN) ||
          (c > 0 && s.grid[r * s.W + c - 1] !== UNKNOWN) ||
          (c + 1 < s.W && s.grid[r * s.W + c + 1] !== UNKNOWN);
        if (near) { frontier = r; break; }
      }
    }
    const pick = (frontier >= 0) ? frontier : first;
    if (best === null || s.unkCol[c] < best.unk) best = { r: pick, c: c, unk: s.unkCol[c] };
  }
  return best;
}

// s enters at a fixed point (propagated by the caller). Returns a solved
// grid, or null.
function dfs(s, depth) {
  while (true) {
    if (s.aborted) return null;
    if (s.unk === 0) return s.grid;
    // Shallow probing only, to keep deep nodes cheap.
    if (depth <= 1) {
      const ps = probeLoop(s, 32, 4);
      if (ps === 'contradiction' || ps === 'aborted') return null;
      if (ps === 'solved') return s.grid;
    }
    const br = pickBranch(s);
    if (br === null) return s.grid;
    // Probe the branch cell itself: a ruled-out value settles it without
    // branching, and the trial propagation sizes order the two values
    // (try the side that propagates more first).
    const pr = probeCell(s, br.r, br.c);
    if (pr.aborted) return null;
    if (pr.contradiction) return null;
    if (pr.move) {
      const st = propagate(s, pr.rows, pr.cols);
      if (st === 'contradiction' || st === 'aborted') return null;
      if (st === 'solved') return s.grid;
      continue;
    }
    let order = (pr.fillNew >= pr.emptyNew) ? [FILLED, EMPTY] : [EMPTY, FILLED];
    if (s.opts.flipOrder) order = [order[1], order[0]];
    const idx = br.r * s.W + br.c;
    for (let t = 0; t < 2; t++) {
      const child = copySolver(s);
      child.grid[idx] = order[t];
      child.unkRow[br.r]--;
      child.unkCol[br.c]--;
      child.unk--;
      const st = propagate(child, [br.r], [br.c]);
      s.work = child.work;
      if (child.aborted) s.aborted = true;
      if (st === 'contradiction' || st === 'aborted') continue;
      if (st === 'solved') return child.grid;
      const found = dfs(child, depth + 1);
      s.work = child.work;
      if (child.aborted) s.aborted = true;
      if (found !== null) return found;
      if (s.aborted) return null;
    }
    return null;
  }
}

function solvePuzzle(puzzle, budget, opts) {
  const s = makeSolver(puzzle, budget, opts);
  const st = propagate(s);
  if (st === 'solved') return { grid: s.grid, work: s.work, status: 'solved' };
  if (st === 'contradiction' || st === 'aborted') {
    return { grid: s.grid, work: s.work, status: st };
  }
  const ps = probeLoop(s, 512, 12);
  if (ps === 'solved') return { grid: s.grid, work: s.work, status: 'solved' };
  if (ps === 'contradiction' || ps === 'aborted') {
    return { grid: s.grid, work: s.work, status: ps };
  }
  const found = dfs(s, 0);
  if (found !== null) return { grid: found, work: s.work, status: 'solved' };
  return { grid: s.grid, work: s.work, status: s.aborted ? 'aborted' : 'unsolved' };
}

// ---------------------------------------------------------------------------
// r2 engines — only for puzzles the v1 pipeline leaves unsolved (the big
// 60-70 tier). Measured on practice before writing them:
//   * After v1 propagation ~4000/4400 cells stay unknown and the least
//     constrained row still has ~7.5e4 placements (median ~1e8), so whole-
//     line enumeration at the root is hopeless without pruning; the filter
//     below (column block continuations force later rows) passes only
//     0.1-10% of sampled placements, and full propagation survives only
//     ~1 in 200k samples on i007 — route A is a bounded lottery ticket,
//     not a solver for these puzzles.
//   * Single-cell min-conflicts stalls at cost ~712 in 30k steps; whole-
//     row re-placement moves reach ~364 (same cost function), so route B
//     uses row moves.
// Both engines are deterministic: fixed-seed xoshiro128**, budgets counted
// in tries / steps, no clock, no Math.random. A grid is accepted only
// after verifyGrid() checks every clue, so a failed engine can never
// corrupt a v1 result.
// ---------------------------------------------------------------------------

function makeRng(s0, s1, s2, s3) {
  let a = s0 >>> 0, b = s1 >>> 0, c = s2 >>> 0, d = s3 >>> 0;
  const rotl = function (x, k) { return ((x << k) | (x >>> (32 - k))) >>> 0; };
  return function () {
    const res = (rotl((b * 5) >>> 0, 7) * 9) >>> 0;
    const t = (b << 9) >>> 0;
    c ^= a; d ^= b; b ^= c; a ^= d; c ^= t; d = rotl(d, 11);
    return res >>> 0;
  };
}

// Counting DP table for one line: C[i][b] = # placements of the first b
// blocks inside the first i cells consistent with `line` (Number, capped).
function countTable(line, clue) {
  const n = line.length, m = clue.length, W = m + 1, CAP = 1e12;
  const C = new Float64Array((n + 1) * W);
  C[0] = 1;
  for (let i = 1; i <= n; i++) C[i * W] = (line[i - 1] !== FILLED) ? C[(i - 1) * W] : 0;
  for (let b = 1; b <= m; b++) {
    const len = clue[b - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += C[(i - 1) * W + b];
      const s = i - len;
      if (s >= 0) {
        let ok = true;
        for (let k = s; k < i; k++) { if (line[k] === EMPTY) { ok = false; break; } }
        if (ok && (s === 0 || line[s - 1] !== FILLED)) {
          const prev = (b === 1) ? s : s - 1;
          if (prev >= 0) v += C[prev * W + b - 1];
        }
      }
      C[i * W + b] = Math.min(CAP, v);
    }
  }
  return { C: C, total: C[n * W + m], n: n, m: m, W: W };
}

// Uniform sample of a placement consistent with `line`, from a countTable.
function sampleFromTable(tab, line, clue, rng) {
  const C = tab.C, total = tab.total, n = tab.n, m = tab.m, W = tab.W;
  if (total === 0) return null;
  const totBig = BigInt(Math.floor(total));
  let rank = Number(((BigInt(rng()) << 32n) | BigInt(rng())) % totBig);
  const pl = new Int8Array(n);
  let i = n, b = m;
  while (b > 0) {
    const len = clue[b - 1];
    const emptyCount = (line[i - 1] !== FILLED) ? C[(i - 1) * W + b] : 0;
    if (rank < emptyCount) { i--; continue; }
    rank -= emptyCount;
    const s = i - len;
    for (let k = s; k < i; k++) pl[k] = 1;
    i = (b === 1) ? s : s - 1;
    b--;
  }
  return pl;
}

// One step of a column's block automaton. State [b, run]: b blocks
// completed (the current block counts once it starts), run = length of the
// current block so far (0 = in a gap). Returns the new state or null.
function advColState(clue, b, run, v) {
  if (v === 1) {
    if (run === 0) {
      if (b >= clue.length) return null;
      return [b + 1, 1];
    }
    if (b < 1 || run + 1 > clue[b - 1]) return null;
    return [b, run + 1];
  }
  if (run > 0) {
    if (run !== clue[b - 1]) return null;
    return [b, 0];
  }
  return [b, 0];
}

// Route A filter: a candidate placement `pl` for row k is rejected when a
// column's block continuation forces cells in a later row that its clue
// cannot cover. The continuation of a block with rem cells left forces
// rows k+1..k+rem filled and row k+rem+1 empty. Returns the new column
// states, or null.
function rowFilter(pl, colStates, s, k, puzzle) {
  const W = puzzle.width, H = puzzle.height;
  const newStates = new Array(W);
  const forced = new Map();
  for (let c = 0; c < W; c++) {
    const st = colStates[c];
    const ns = advColState(puzzle.cols[c], st[0], st[1], pl[c]);
    if (ns === null) return null;
    newStates[c] = ns;
    if (ns[1] > 0) {
      const L = puzzle.cols[c][ns[0] - 1];
      const rem = L - ns[1];
      for (let r = k + 1; r <= k + rem && r < H; r++) {
        let f = forced.get(r);
        if (f === undefined) { f = new Int8Array(W); forced.set(r, f); }
        f[c] = 1;
      }
      const sep = k + rem + 1;
      if (sep < H) {
        let f = forced.get(sep);
        if (f === undefined) { f = new Int8Array(W); forced.set(sep, f); }
        f[c] = 2;
      }
    }
  }
  const rows = Array.from(forced.keys());
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    const f = forced.get(r);
    const line = rowLine(s, r);
    for (let c = 0; c < W; c++) {
      if (f[c] === 1) {
        if (line[c] === EMPTY) return null;
        line[c] = FILLED;
      } else if (f[c] === 2) {
        if (line[c] === FILLED) return null;
        line[c] = EMPTY;
      }
    }
    if (countTable(line, puzzle.rows[r]).total === 0) return null;
  }
  return newStates;
}

// Check a complete grid against every row and column clue.
function verifyGrid(grid, puzzle) {
  const W = puzzle.width, H = puzzle.height;
  for (let r = 0; r < H; r++) {
    let run = 0, bi = 0;
    for (let c = 0; c <= W; c++) {
      const v = (c < W) ? (grid[r * W + c] === FILLED ? 1 : 0) : 0;
      if (v === 1) run++;
      else if (run > 0) {
        if (bi >= puzzle.rows[r].length || puzzle.rows[r][bi] !== run) return false;
        bi++; run = 0;
      }
    }
    if (bi !== puzzle.rows[r].length) return false;
  }
  for (let c = 0; c < W; c++) {
    let run = 0, bi = 0;
    for (let r = 0; r <= H; r++) {
      const v = (r < H) ? (grid[r * W + c] === FILLED ? 1 : 0) : 0;
      if (v === 1) run++;
      else if (run > 0) {
        if (bi >= puzzle.cols[c].length || puzzle.cols[c][bi] !== run) return false;
        bi++; run = 0;
      }
    }
    if (bi !== puzzle.cols[c].length) return false;
  }
  return true;
}

// Route A: whole-row placement DFS. Rows are placed top to bottom; each
// row's placements are sampled uniformly (deduped) from its counting DP,
// filtered by rowFilter, then placed + propagated; contradiction
// backtracks. Returns a verified grid, or null when the try budget runs out.
function rowDfsSolve(puzzle, maxTries, maxSamplesPerNode, rng) {
  const W = puzzle.width, H = puzzle.height;
  const allCols = [];
  for (let c = 0; c < W; c++) allCols.push(c);
  let tries = 0;
  let aborted = false;
  const s0 = makeSolver(puzzle, 1000000000, { flipOrder: false });
  const st0 = propagate(s0);
  if (st0 === 'solved') return s0.grid;
  if (st0 === 'contradiction' || st0 === 'aborted') return null;
  const initStates = [];
  for (let c = 0; c < W; c++) initStates.push([0, 0]);
  function dfs(s, k, colStates) {
    if (aborted) return null;
    if (s.unk === 0) return s.grid;
    while (k < H && s.unkRow[k] === 0) {
      const line = rowLine(s, k);
      for (let c = 0; c < W; c++) {
        const ns = advColState(puzzle.cols[c], colStates[c][0], colStates[c][1], line[c] === FILLED ? 1 : 0);
        if (ns === null) return null;
        colStates[c] = ns;
      }
      k++;
    }
    if (k >= H) return s.unk === 0 ? s.grid : null;
    const line = rowLine(s, k);
    const tab = countTable(line, puzzle.rows[k]);
    if (tab.total === 0) return null;
    const seen = new Set();
    for (let t = 0; t < maxSamplesPerNode; t++) {
      if (tries >= maxTries) { aborted = true; return null; }
      const pl = sampleFromTable(tab, line, puzzle.rows[k], rng);
      if (pl === null) return null;
      let h1 = 0, h2 = 0;
      for (let c = 0; c < W; c++) { h1 = (h1 * 31 + pl[c]) >>> 0; h2 = (h2 * 17 + pl[c] + 1) >>> 0; }
      const key = h1 + ':' + h2;
      if (seen.has(key)) continue;
      seen.add(key);
      tries++;
      const ncs = rowFilter(pl, colStates, s, k, puzzle);
      if (ncs === null) continue;
      const child = copySolver(s);
      child.budget = 1000000000;
      for (let c = 0; c < W; c++) {
        if (child.grid[k * W + c] === UNKNOWN) {
          child.grid[k * W + c] = pl[c] ? FILLED : EMPTY;
          child.unkRow[k]--; child.unkCol[c]--; child.unk--;
        }
      }
      const st = propagate(child, [k], allCols);
      if (st === 'contradiction' || st === 'aborted') continue;
      if (st === 'solved') return child.grid;
      const found = dfs(child, k + 1, ncs);
      if (found !== null) return found;
      if (aborted) return null;
    }
    return null;
  }
  const found = dfs(s0, 0, initStates);
  if (found !== null && verifyGrid(found, puzzle)) return found;
  return null;
}

// Min flips for one 0/1 line to satisfy its clue, plus a cheapest placement.
function bestLineCost(line01, clue) {
  const n = line01.length, m = clue.length, W = m + 1, INF = 1000000;
  const prefE = new Int16Array(n + 1);
  for (let i = 0; i < n; i++) prefE[i + 1] = prefE[i] + (line01[i] === 0 ? 1 : 0);
  const F = new Int32Array((n + 1) * W);
  const choice = new Int8Array((n + 1) * W);
  for (let i = 0; i < F.length; i++) F[i] = INF;
  F[0] = 0;
  for (let i = 1; i <= n; i++) { F[i * W] = F[(i - 1) * W] + (line01[i - 1] === 1 ? 1 : 0); choice[i * W] = 0; }
  for (let b = 1; b <= m; b++) {
    const len = clue[b - 1];
    for (let i = 1; i <= n; i++) {
      let v = F[(i - 1) * W + b] + (line01[i - 1] === 1 ? 1 : 0);
      let ch = 0;
      const s = i - len;
      if (s >= 0) {
        const prev = (b === 1) ? s : s - 1;
        if (prev >= 0) {
          const base = F[prev * W + b - 1];
          if (base < INF) {
            let cand = base + (prefE[i] - prefE[s]);
            if (b > 1) cand += (line01[s - 1] === 1 ? 1 : 0);
            if (cand < v) { v = cand; ch = 1; }
          }
        }
      }
      F[i * W + b] = v; choice[i * W + b] = ch;
    }
  }
  const cost = F[n * W + m];
  const pl = new Int8Array(n);
  let i = n, b = m;
  while (i > 0) {
    if (choice[i * W + b] === 1) {
      const len = clue[b - 1], s = i - len;
      for (let k = s; k < i; k++) pl[k] = 1;
      i = (b === 1) ? s : s - 1; b--;
    } else i--;
  }
  return { cost: cost, placement: pl };
}

// Max-weight placement for a row: per-cell filled weight wf (empty weight
// 0), optionally forced cell (forcedPos, forcedVal). Returns a 0/1
// placement, or null when no placement covers the forced cell.
function bestWeightedPlacement(n, clue, wf, forcedPos, forcedVal) {
  const m = clue.length, W = m + 1, NEG = -1e18;
  const pref = new Float64Array(n + 1);
  for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + wf[i];
  const F = new Float64Array((n + 1) * W);
  const ch = new Int8Array((n + 1) * W);
  for (let i = 0; i < F.length; i++) F[i] = NEG;
  F[0] = 0;
  const emptyOk = function (i) { return forcedPos !== i || forcedVal === 0; };
  const fillOk = function (s, e) { return forcedPos < s || forcedPos >= e || forcedVal === 1; };
  for (let i = 1; i <= n; i++) {
    if (emptyOk(i - 1) && F[(i - 1) * W] > NEG / 2) { F[i * W] = F[(i - 1) * W]; ch[i * W] = 0; }
  }
  for (let b = 1; b <= m; b++) {
    const len = clue[b - 1];
    for (let i = 1; i <= n; i++) {
      let v = NEG, c = 0;
      if (emptyOk(i - 1) && F[(i - 1) * W + b] > NEG / 2) { v = F[(i - 1) * W + b]; c = 0; }
      const s = i - len;
      if (s >= 0 && fillOk(s, i)) {
        const prev = (b === 1) ? s : s - 1;
        if (prev >= 0 && F[prev * W + b - 1] > NEG / 2) {
          if (!(b > 1 && !emptyOk(s - 1))) {
            const cand = F[prev * W + b - 1] + (pref[i] - pref[s]);
            if (cand > v) { v = cand; c = 1; }
          }
        }
      }
      F[i * W + b] = v; ch[i * W + b] = c;
    }
  }
  if (F[n * W + m] <= NEG / 2) return null;
  const pl = new Int8Array(n);
  let i = n, b = m;
  while (i > 0) {
    if (ch[i * W + b] === 1) {
      const len = clue[b - 1], s = i - len;
      for (let k = s; k < i; k++) pl[k] = 1;
      i = (b === 1) ? s : s - 1; b--;
    } else i--;
  }
  return pl;
}

// Route B: deterministic min-conflicts with whole-row re-placement moves.
// Cost = sum over columns of min flips to satisfy the column clue (rows
// always satisfy their clues by construction). Each step picks the worst
// column, takes its cheapest target placement, picks a wrong row in it,
// and re-places that row by max-weight DP (weights from column targets),
// forced to the target value in the picked column. Simulated annealing
// acceptance with a deterministic temperature schedule; restarts from the
// best grid seen. Returns a verified grid, or null.
function minConflictsSolve(puzzle, maxSteps, rng) {
  const W = puzzle.width, H = puzzle.height;
  const grid = new Int8Array(W * H);
  const blank = new Int8Array(W);
  for (let r = 0; r < H; r++) {
    const tab = countTable(blank, puzzle.rows[r]);
    const pl = sampleFromTable(tab, blank, puzzle.rows[r], rng);
    if (pl === null) return null;
    for (let c = 0; c < W; c++) grid[r * W + c] = pl[c] ? FILLED : EMPTY;
  }
  const colOf = function (c) {
    const l = new Int8Array(H);
    for (let r = 0; r < H; r++) l[r] = grid[r * W + c] === FILLED ? 1 : 0;
    return l;
  };
  const colCost = new Int32Array(W);
  const colTarget = [];
  let total = 0;
  for (let c = 0; c < W; c++) {
    const b = bestLineCost(colOf(c), puzzle.cols[c]);
    colCost[c] = b.cost; colTarget.push(b.placement); total += b.cost;
  }
  if (total === 0) return verifyGrid(grid, puzzle) ? grid : null;
  let best = total, bestGrid = grid.slice(), bestSince = 0;
  let steps = 0;
  while (total > 0 && steps < maxSteps) {
    steps++;
    const T = 3.0 * (1 - steps / maxSteps) + 0.05;
    let c = -1, bv = 0;
    for (let j = 0; j < W; j++) { if (colCost[j] > bv) { bv = colCost[j]; c = j; } }
    if (c < 0) break;
    const tgt = colTarget[c];
    const wrong = [];
    for (let r = 0; r < H; r++) { if ((grid[r * W + c] === FILLED ? 1 : 0) !== tgt[r]) wrong.push(r); }
    if (wrong.length === 0) break;
    const r = wrong[rng() % wrong.length];
    const wf = new Float64Array(W);
    for (let j = 0; j < W; j++) {
      const tw = 1 + colCost[j];
      wf[j] = (colTarget[j][r] === 1 ? 1 : -1) * tw;
    }
    const pl = bestWeightedPlacement(W, puzzle.rows[r], wf, c, tgt[r]);
    if (pl === null) continue;
    const oldRow = new Int8Array(W);
    for (let j = 0; j < W; j++) oldRow[j] = grid[r * W + j] === FILLED ? 1 : 0;
    const changed = [];
    for (let j = 0; j < W; j++) { if (pl[j] !== oldRow[j]) changed.push(j); }
    if (changed.length === 0) continue;
    for (let j = 0; j < W; j++) grid[r * W + j] = pl[j] ? FILLED : EMPTY;
    let newTotal = total;
    const newCosts = [];
    for (let i = 0; i < changed.length; i++) {
      const j = changed[i];
      const nb = bestLineCost(colOf(j), puzzle.cols[j]);
      newCosts.push(nb);
      newTotal += nb.cost - colCost[j];
    }
    const delta = newTotal - total;
    let accept = false;
    if (delta <= 0) accept = true;
    else if ((rng() / 4294967296) < Math.exp(-delta / T)) accept = true;
    if (accept) {
      total = newTotal;
      for (let i = 0; i < changed.length; i++) {
        colCost[changed[i]] = newCosts[i].cost;
        colTarget[changed[i]] = newCosts[i].placement;
      }
      if (total < best) { best = total; bestGrid = grid.slice(); bestSince = steps; }
    } else {
      for (let j = 0; j < W; j++) grid[r * W + j] = oldRow[j] ? FILLED : EMPTY;
    }
    if (steps - bestSince > 1000 && steps < maxSteps) {
      grid.set(bestGrid);
      total = 0;
      for (let j = 0; j < W; j++) {
        const b = bestLineCost(colOf(j), puzzle.cols[j]);
        colCost[j] = b.cost; colTarget[j] = b.placement; total += b.cost;
      }
      for (let q = 0; q < 6; q++) {
        const rr = rng() % H;
        const tab = countTable(blank, puzzle.rows[rr]);
        const pl2 = sampleFromTable(tab, blank, puzzle.rows[rr], rng);
        if (pl2 !== null) { for (let j = 0; j < W; j++) grid[rr * W + j] = pl2[j] ? FILLED : EMPTY; }
      }
      total = 0;
      for (let j = 0; j < W; j++) {
        const b = bestLineCost(colOf(j), puzzle.cols[j]);
        colCost[j] = b.cost; colTarget[j] = b.placement; total += b.cost;
      }
      best = total; bestGrid = grid.slice(); bestSince = steps;
    }
  }
  if (total === 0 && verifyGrid(grid, puzzle)) return grid;
  if (best === 0 && verifyGrid(bestGrid, puzzle)) return bestGrid;
  return null;
}

// ---------------------------------------------------------------------------
// Main: two rounds, smallest first, shared deterministic work budget.
// ---------------------------------------------------------------------------

function gridToText(grid, W, H) {
  const out = [];
  for (let r = 0; r < H; r++) {
    let line = '';
    for (let c = 0; c < W; c++) {
      line += (grid[r * W + c] === FILLED) ? '#' : '.';
    }
    out.push(line);
  }
  return out.join('\n') + '\n';
}

function main() {
  const ids = fs.readdirSync(INPUT_DIR)
    .filter(function (name) {
      return fs.statSync(path.join(INPUT_DIR, name)).isDirectory();
    })
    .sort();
  const puzzles = [];
  for (let i = 0; i < ids.length; i++) {
    const p = path.join(INPUT_DIR, ids[i], 'puzzle.txt');
    const puzzle = parsePuzzle(fs.readFileSync(p, 'utf8'));
    puzzles.push({ id: ids[i], puzzle: puzzle, grid: null, status: 'pending' });
  }
  // Smallest first: bank the easy points before the big puzzles.
  puzzles.sort(function (a, b) {
    const ca = a.puzzle.width * a.puzzle.height;
    const cb = b.puzzle.width * b.puzzle.height;
    if (ca !== cb) return ca - cb;
    return a.id < b.id ? -1 : 1;
  });
  let spent = 0;
  const remaining = function () { return TOTAL_WORK - spent; };
  // Round 1: every puzzle gets a soft per-puzzle budget; over budget we
  // skip to the next puzzle instead of burning the shared budget.
  // Mid-size puzzles get a generous cap (probing can crack them if it
  // is allowed to finish its sweeps). The 60-70 tier gets only a token
  // cap (r2 measurement: v1 leaves ~4000/4400 cells unknown there and
  // burns ~4 s per puzzle without solving, so a bigger v1 cap only
  // starves the other puzzles); the r2 engines in rounds 3-4 take over
  // for the big tier with their own budgets.
  for (let i = 0; i < puzzles.length; i++) {
    const item = puzzles[i];
    const cells = item.puzzle.width * item.puzzle.height;
    const soft = (cells < 3000) ? 25000 + 25 * cells : 4000;
    const budget = Math.max(500, Math.min(soft, remaining()));
    const res = solvePuzzle(item.puzzle, budget, { flipOrder: false });
    spent += res.work;
    item.grid = res.grid;
    item.status = res.status;
  }
  // Round 2: the remaining shared budget goes to the unsolved small and
  // mid-size puzzles, smallest first, each taking up to 60000 work
  // (enough to finish a probing run that round 1 cut short), with the
  // branch value order flipped (restart strategy). Big puzzles skip
  // this round: v1 never came close on them, and rounds 3-4 own them.
  const unsolved = puzzles.filter(function (p) {
    return p.status !== 'solved' && p.puzzle.width * p.puzzle.height < 3000;
  });
  for (let i = 0; i < unsolved.length; i++) {
    if (remaining() <= 500) break;
    const budget = Math.max(500, Math.min(60000, remaining()));
    const item = unsolved[i];
    const res = solvePuzzle(item.puzzle, budget, { flipOrder: true });
    spent += res.work;
    if (res.status === 'solved') {
      item.grid = res.grid;
      item.status = 'solved';
    }
  }
  // Round 3 (r2, route A): whole-row placement DFS for the unsolved big
  // puzzles, each with its own deterministic try budget (independent of
  // the v1 work budget above). Only a verifyGrid-checked grid replaces
  // the v1 partial grid.
  // Round 4 (r2, route B): deterministic min-conflicts with whole-row
  // re-placement moves, same rule: independent step budget, verified
  // grid only. Seeds are fixed constants plus the puzzle's position in
  // the (deterministically sorted) list, so two runs agree byte for byte.
  const bigUnsolved = puzzles.filter(function (p) {
    return p.status !== 'solved' && p.puzzle.width * p.puzzle.height >= 3000;
  });
  for (let i = 0; i < bigUnsolved.length; i++) {
    const item = bigUnsolved[i];
    const rngA = makeRng((0x12345678 + i * 0x01000193) >>> 0, 0x9e3779b9, 0x85ebca6b, 0xc2b2ae35);
    const foundA = rowDfsSolve(item.puzzle, 6000, 6000, rngA);
    if (foundA !== null) {
      item.grid = foundA;
      item.status = 'solved';
      continue;
    }
    const rngB = makeRng((0x87654321 + i * 0x01000193) >>> 0, 0x9e3779b9, 0x85ebca6b, 0xc2b2ae35);
    const foundB = minConflictsSolve(item.puzzle, 3000, rngB);
    if (foundB !== null) {
      item.grid = foundB;
      item.status = 'solved';
    }
  }
  for (let i = 0; i < puzzles.length; i++) {
    const item = puzzles[i];
    const outDir = path.join(OUTPUT_DIR, item.id);
    fs.mkdirSync(outDir, { recursive: true });
    const outFile = path.join(outDir, 'solution.txt');
    fs.writeFileSync(outFile, gridToText(item.grid, item.puzzle.width, item.puzzle.height), 'utf8');
    fs.chmodSync(outFile, 0o644);
  }
}

main();

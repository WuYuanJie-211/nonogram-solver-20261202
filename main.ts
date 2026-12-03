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
//  - Two rounds, smallest first: round 1 gives every puzzle a soft
//    work budget and skips past it; round 2 spends the remaining
//    shared work budget on the unsolved puzzles with the branch value
//    order flipped. All budgets are work counters, never wall time.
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
  // is allowed to finish its sweeps); the 60-70 tier gets a small cap —
  // one probe sweep there shows whether probing moves at all, and
  // burning more on a stalled search only starves the other puzzles.
  for (let i = 0; i < puzzles.length; i++) {
    const item = puzzles[i];
    const cells = item.puzzle.width * item.puzzle.height;
    const soft = (cells < 3000) ? 25000 + 25 * cells : 30000;
    const budget = Math.max(500, Math.min(soft, remaining()));
    const res = solvePuzzle(item.puzzle, budget, { flipOrder: false });
    spent += res.work;
    item.grid = res.grid;
    item.status = res.status;
  }
  // Round 2: the remaining shared budget goes to the unsolved puzzles,
  // smallest first, each taking up to 60000 work (enough to finish a
  // probing run that round 1 cut short), with the branch value order
  // flipped (restart strategy).
  const unsolved = puzzles.filter(function (p) { return p.status !== 'solved'; });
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

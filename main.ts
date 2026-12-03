// Nonogram solver for make.fun "Build the best nonogram solver, 2 December 2026".
//
// Approach, written from scratch for this entry:
//   1. Exact line solving. Every row and column is solved by a forward/backward
//      dynamic program that counts, for each cell, in how many consistent
//      placements it is filled and in how many it is empty. Cells forced in
//      every placement are fixed. Lines are re-solved to a fixed point.
//      Prefix sums make every span query O(1), so one line analysis is O(k*L).
//   2. Probing. At the root, every unknown cell is tried both ways with a
//      dirty-line propagation; a value that contradicts is ruled out, and
//      cells both trials agree on are fixed.
//   3. Depth-first search over whole line placements. When settling stalls,
//      the most constrained line (fewest consistent placements) is branched
//      over: each of its placements is tried in turn, most plausible first,
//      and each trial re-runs line solving. Assigning a whole line at once
//      cascades far harder than guessing one cell, which is what the large
//      random puzzles need. If the tightest line has too many placements to
//      enumerate, fall back to guessing its most balanced unknown cell.
//   4. Deterministic work budget. The search is bounded by counted work
//      (line analyses), never by the wall clock, so two runs write the
//      same bytes. Puzzles that run out of budget are answered with their
//      partial grid, unknowns written as empty, in the stated format.
//
// Input:  /input/<id>/puzzle.txt (or $MAKEFUN_INPUT_DIR), one set, ids i001..i010.
// Output: /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), '#' filled, '.' empty.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INF = 1e15;
/** Most placements of one line ever enumerated for a branch. */
const PLACEMENT_CAP = 64;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

interface Workspace {
  fwd: Float64Array;
  bwd: Float64Array;
  fillPref: Float64Array;
  emptyPref: Float64Array;
  forced: Int8Array;
  emptyCount: Float64Array;
}

function makeWorkspace(maxLen: number, maxK: number): Workspace {
  return {
    fwd: new Float64Array((maxK + 1) * (maxLen + 1)),
    bwd: new Float64Array((maxK + 1) * (maxLen + 2)),
    fillPref: new Float64Array(maxLen + 1),
    emptyPref: new Float64Array(maxLen + 1),
    forced: new Int8Array(maxLen),
    emptyCount: new Float64Array(maxLen),
  };
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/**
 * The forward/backward placement-count tables for one line, in ws.fwd/ws.bwd.
 * fwd[j][i] counts ways to place blocks 0..j-1 inside cells [0, i);
 * bwd[j][i] counts ways to place blocks j..k-1 inside cells [i, L).
 * Returns the capped total placement count, or null when no placement fits.
 * Counts are capped at INF; capping keeps zero/non-zero exact.
 */
function lineDP(line: Int8Array, clue: number[], ws: Workspace): number | null {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = ws.fwd;
  const bwd = ws.bwd;
  const fillPref = ws.fillPref;
  const emptyPref = ws.emptyPref;

  fillPref[0] = 0;
  emptyPref[0] = 0;
  for (let i = 0; i < L; i++) {
    fillPref[i + 1] = fillPref[i] + (line[i] === FILLED ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  }

  for (let i = 0; i <= L; i++) fwd[i] = fillPref[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prevBase = (j - 1) * W1;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && line[i - 1] !== FILLED) v += fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prevBase + s - 1];
      }
      fwd[base + i] = v > INF ? INF : v;
    }
  }
  const total = fwd[k * W1 + L];
  if (total === 0) return null;

  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fillPref[L] - fillPref[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const nextBase = (j + 1) * W2;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L && line[i] !== FILLED) v += bwd[base + i + 1];
      const e = i + len;
      if (e <= L && emptyPref[e] - emptyPref[i] === 0) {
        if (j === k - 1) v += bwd[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += bwd[nextBase + e + 1];
      }
      bwd[base + i] = v > INF ? INF : v;
    }
  }
  return total;
}

/**
 * One line analysed exactly. Writes forced cells into ws.forced and
 * per-cell empty-placement counts into ws.emptyCount. Returns the capped
 * total placement count, or null on contradiction.
 */
function analyzeLine(line: Int8Array, clue: number[], ws: Workspace): number | null {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const total = lineDP(line, clue, ws);
  if (total === null) return null;
  const fwd = ws.fwd;
  const bwd = ws.bwd;
  const forced = ws.forced;
  const emptyCount = ws.emptyCount;
  for (let c = 0; c < L; c++) emptyCount[c] = 0;
  for (let j = 0; j <= k; j++) {
    const fb = j * W1;
    const bb = j * W2;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      const a = fwd[fb + c];
      if (a === 0) continue;
      const b = bwd[bb + c + 1];
      if (b === 0) continue;
      const v = emptyCount[c] + a * b;
      emptyCount[c] = v > INF ? INF : v;
    }
  }
  for (let c = 0; c < L; c++) {
    const ec = emptyCount[c];
    const canEmpty = ec > 0;
    const canFill = line[c] !== EMPTY && total - ec > 0;
    if (!canEmpty && !canFill) return null;
    forced[c] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
  }
  return total;
}

/**
 * Every consistent placement of one line, as FILLED/EMPTY arrays, when
 * there are at most `cap` of them; null when there are none or more than
 * `cap`. Uses the tables lineDP just wrote into ws.
 */
function enumeratePlacements(
  line: Int8Array,
  clue: number[],
  ws: Workspace,
  cap: number,
): Int8Array[] | null {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  const total = lineDP(line, clue, ws);
  if (total === null || total > cap) return null;
  const fwd = ws.fwd;
  const bwd = ws.bwd;
  const fillPref = ws.fillPref;
  const emptyPref = ws.emptyPref;
  const noFilled = (a: number, b: number): boolean => fillPref[b] - fillPref[a] === 0;
  const noEmpty = (a: number, b: number): boolean => emptyPref[b] - emptyPref[a] === 0;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L);
  for (let i = 0; i < L; i++) cur[i] = line[i] === UNKNOWN ? EMPTY : line[i];

  const gen = (j: number, pos: number): void => {
    if (out.length > cap) return;
    if (j === k) {
      // pos can be L+1 when the last block ends exactly at L: empty remainder.
      if (pos > L || noFilled(pos, L)) out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = pos; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      if (s > pos && !noFilled(pos, s)) continue;
      if (j === 0) {
        if (!noFilled(0, s)) continue;
      } else {
        if (s < 1 || line[s - 1] === FILLED || fwd[j * W1 + s - 1] === 0) continue;
      }
      const e = s + len;
      if (j === k - 1) {
        if (!noFilled(e, L)) continue;
      } else if (e >= L || line[e] === FILLED || bwd[(j + 1) * W2 + e + 1] === 0) {
        continue;
      }
      for (let t = pos; t < s; t++) cur[t] = EMPTY;
      for (let t = s; t < e; t++) cur[t] = FILLED;
      gen(j + 1, e + 1);
      if (out.length > cap) return;
      for (let t = s; t < e; t++) cur[t] = line[t] === UNKNOWN ? EMPTY : line[t];
    }
  };
  gen(0, 0);
  return out.length > cap ? null : out;
}

/**
 * Line solving to a fixed point on `grid` (changed in place), starting from
 * the dirty lines given. Returns 'solved', 'stuck' or 'contradiction'.
 * `work` counts line analyses, the deterministic budget unit.
 */
function propagate(
  puzzle: Puzzle,
  grid: Int8Array,
  ws: Workspace,
  dirtyRows: Uint8Array | null,
  dirtyCols: Uint8Array | null,
): { status: 'solved' | 'stuck' | 'contradiction'; work: number } {
  const W = puzzle.width;
  const H = puzzle.height;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work++;
      if (analyzeLine(rowBuf, puzzle.rows[y], ws) === null) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        const f = ws.forced[x];
        if (f !== UNKNOWN && f !== rowBuf[x]) {
          grid[y * W + x] = f;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      work++;
      if (analyzeLine(colBuf, puzzle.cols[x], ws) === null) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        const f = ws.forced[y];
        if (f !== UNKNOWN && f !== colBuf[y]) {
          grid[y * W + x] = f;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  // A full grid still has to satisfy every clue: a line completed by the
  // perpendicular direction is skipped above and never re-checked.
  return { status: verifyGrid(puzzle, grid) ? 'solved' : 'contradiction', work };
}

/** Whether a full grid satisfies every row and column clue. */
function verifyGrid(puzzle: Puzzle, grid: Int8Array): boolean {
  const W = puzzle.width;
  const H = puzzle.height;
  const clueOf = (cells: Int8Array, n: number): number[] => {
    const out: number[] = [];
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (cells[i] === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!same(clueOf(line, W), puzzle.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!same(clueOf(line, H), puzzle.cols[x])) return false;
  }
  return true;
}

interface SearchState {
  work: number;
  budget: number;
  exhausted: boolean;
  solution: Int8Array | null;
}

/** One trial: `cell` set to `value`, propagated from its row and column only. */
function trial(
  puzzle: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  ws: Workspace,
): { grid: Int8Array; status: 'solved' | 'stuck' | 'contradiction'; work: number } {
  const g = grid.slice();
  g[cell] = value;
  const W = puzzle.width;
  const H = puzzle.height;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = propagate(puzzle, g, ws, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown cell
 * tried both ways; a value that contradicts is ruled out, the cells both
 * trials agree on are fixed, until a full pass moves nothing. Stops at the
 * work budget with 'stuck'.
 */
function probe(
  puzzle: Puzzle,
  grid: Int8Array,
  ws: Workspace,
  st: SearchState,
): 'solved' | 'stuck' | 'contradiction' {
  const r = propagate(puzzle, grid, ws, null, null);
  st.work += r.work;
  if (r.status !== 'stuck' || st.work > st.budget) return r.status;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (st.work > st.budget) {
        st.exhausted = true;
        return 'stuck';
      }
      const a = trial(puzzle, grid, cell, FILLED, ws);
      st.work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trial(puzzle, grid, cell, EMPTY, ws);
      st.work += b.work;
      if (st.work > st.budget) {
        st.exhausted = true;
        return 'stuck';
      }
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          const rr = propagate(puzzle, grid, ws, null, null);
          st.work += rr.work;
          if (rr.status !== 'stuck') return rr.status;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

type Branch =
  | { kind: 'line'; isRow: boolean; index: number; placements: Int8Array[] }
  | { kind: 'cell'; cell: number; tryFilledFirst: boolean };

/**
 * The branch: the line with the fewest consistent placements. When it has
 * few enough placements to enumerate, branch over whole placements, most
 * plausible first (most cells agreeing with the per-cell majority). When
 * it has too many, fall back to its most balanced unknown cell.
 */
function branch(
  puzzle: Puzzle,
  grid: Int8Array,
  ws: Workspace,
  st: SearchState,
): Branch | null {
  const W = puzzle.width;
  const H = puzzle.height;
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  let bestTotal = Infinity;
  let bestIsRow = true;
  let bestIndex = -1;
  let bestLine: Int8Array | null = null;
  let bestClue: number[] | null = null;
  let bestEmpty: Float64Array | null = null;

  const consider = (line: Int8Array, clue: number[], isRow: boolean, index: number): void => {
    let unknown = 0;
    for (let c = 0; c < line.length; c++) if (line[c] === UNKNOWN) unknown++;
    if (unknown === 0) return;
    st.work++;
    const total = analyzeLine(line, clue, ws);
    if (total === null || total >= bestTotal) return;
    bestTotal = total;
    bestIsRow = isRow;
    bestIndex = index;
    bestLine = line.slice();
    bestClue = clue;
    bestEmpty = ws.emptyCount.slice();
  };

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    consider(rowBuf, puzzle.rows[y], true, y);
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    consider(colBuf, puzzle.cols[x], false, x);
  }
  if (bestLine === null || bestClue === null || bestEmpty === null) return null;

  const placements = enumeratePlacements(bestLine, bestClue, ws, PLACEMENT_CAP);
  if (placements !== null) {
    // Most plausible first: most cells agreeing with the per-cell majority.
    const scored = placements.map((p) => {
      let s = 0;
      for (let c = 0; c < p.length; c++) {
        const filled = bestTotal - bestEmpty![c];
        s += p[c] === FILLED ? filled : bestEmpty![c];
      }
      return { p, s };
    });
    scored.sort((a, b) => {
      if (b.s !== a.s) return b.s - a.s;
      for (let c = 0; c < a.p.length; c++) {
        if (a.p[c] !== b.p[c]) return a.p[c] - b.p[c];
      }
      return 0;
    });
    return {
      kind: 'line',
      isRow: bestIsRow,
      index: bestIndex,
      placements: scored.map((e) => e.p),
    };
  }
  // Too many placements: guess the most balanced unknown cell of the line.
  let cell = -1;
  let bestBalance = Infinity;
  let tryFilled = true;
  for (let c = 0; c < bestLine.length; c++) {
    if (bestLine[c] !== UNKNOWN) continue;
    const filled = bestTotal - bestEmpty[c];
    const balance = Math.abs(filled - bestEmpty[c]);
    if (balance < bestBalance) {
      bestBalance = balance;
      cell = bestIsRow ? bestIndex * W + c : c * W + bestIndex;
      tryFilled = filled >= bestEmpty[c];
    }
  }
  if (cell < 0) return null;
  return { kind: 'cell', cell, tryFilledFirst: tryFilled };
}

function search(
  puzzle: Puzzle,
  grid: Int8Array,
  ws: Workspace,
  st: SearchState,
  depth: number,
): void {
  if (st.solution !== null || st.exhausted) return;
  // Probe at the root and one level down; deeper nodes settle by line solving.
  let status: 'solved' | 'stuck' | 'contradiction';
  if (depth <= 1) {
    status = probe(puzzle, grid, ws, st);
  } else {
    const r = propagate(puzzle, grid, ws, null, null);
    st.work += r.work;
    status = r.status;
  }
  if (st.work > st.budget) {
    st.exhausted = true;
    return;
  }
  if (status === 'contradiction') return;
  if (status === 'solved') {
    st.solution = grid.slice();
    return;
  }
  const b = branch(puzzle, grid, ws, st);
  if (b === null) return;
  if (b.kind === 'line') {
    const W = puzzle.width;
    for (const placement of b.placements) {
      const g = grid.slice();
      if (b.isRow) {
        for (let x = 0; x < W; x++) g[b.index * W + x] = placement[x];
      } else {
        for (let y = 0; y < puzzle.height; y++) g[y * W + b.index] = placement[y];
      }
      search(puzzle, g, ws, st, depth + 1);
      if (st.solution !== null || st.exhausted) return;
    }
  } else {
    const first = b.tryFilledFirst ? FILLED : EMPTY;
    const second = b.tryFilledFirst ? EMPTY : FILLED;
    for (const v of [first, second]) {
      const g = grid.slice();
      g[b.cell] = v;
      search(puzzle, g, ws, st, depth + 1);
      if (st.solution !== null || st.exhausted) return;
    }
  }
}

function solvePuzzle(puzzle: Puzzle, budget: number): Int8Array {
  const maxLen = Math.max(puzzle.width, puzzle.height);
  const maxK = Math.max(
    ...puzzle.rows.map((r) => r.length),
    ...puzzle.cols.map((c) => c.length),
  );
  const ws = makeWorkspace(maxLen, maxK);
  const st: SearchState = { work: 0, budget, exhausted: false, solution: null };
  const grid = new Int8Array(puzzle.width * puzzle.height);
  search(puzzle, grid, ws, st, 0);
  if (st.solution !== null) return st.solution;
  // Unfinished: answer with the line-solved partial grid, unknowns as empty.
  const partial = new Int8Array(puzzle.width * puzzle.height);
  propagate(puzzle, partial, ws, null, null);
  return partial;
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
    const cells = puzzle.width * puzzle.height;
    // Deterministic work budget, scaled by puzzle size: small puzzles need
    // little search, large ones get the most. The whole set shares the
    // 60 second wall in the sandbox; these budgets keep a local run fast.
    // The cap keeps the big puzzles from eating the whole wall: a run
    // past the wall scores nothing, so the set must finish with room.
    const budget = Math.min(4000 + 60 * cells, 130000);
    const grid = solvePuzzle(puzzle, budget);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();

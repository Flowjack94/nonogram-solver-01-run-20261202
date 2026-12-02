// Nonogram solver — original work, written from first principles for this competition.
// Method: exact line solving by forward/backward dynamic programming over block
// placements, iterated to a fixed point over all rows and columns (worklist),
// probing (trial-and-error: a value whose trial propagation contradicts is
// refuted, so the cell is forced the other way), plus deterministic depth-first
// search with propagation at every node. No clock is read anywhere: every budget
// is a count of search nodes or probe trials, so two runs write identical bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------- puzzle parsing ----------

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width: width!, height: height!, rows, cols };
}

// ---------- solver ----------
//
// One Solver object per puzzle holds all reusable scratch buffers, so the hot
// line-solving loop allocates nothing. A line's forced cells are computed
// exactly by two DP tables over block placements (no placement enumeration,
// whose count can be astronomically large):
//   pre[i][j]: blocks 0..j-1 fit within cells [0..i)
//   suf[i][j]: blocks j..k-1 fit within cells [i..n)
// A cell is possibly empty iff some split j has pre[p][j] and suf[p+1][j]; it is
// possibly filled iff some block j has a feasible start s covering it.
//
// Work accounting: every probe trial costs 1 work unit, every search branch 3.
// `work` is shared across the whole run (one global cap) so the set's total
// wall stays bounded; each puzzle also has its own cap, so one hard puzzle
// cannot eat the whole run. No clock is ever read: the budgets are counts, so
// two runs write identical bytes.

const WORK_PER_BRANCH = 3;
const PUZZLE_WORK_CAP = 25000;
const GLOBAL_WORK_CAP = 100000;

class Solver {
  puzzle: Puzzle;
  work: { used: number; max: number };
  w: number;
  h: number;
  private maxN: number;
  private maxK: number;
  private emptyPref: Int16Array;
  private pre: Uint8Array;
  private suf: Uint8Array;
  private possEmpty: Uint8Array;
  private possFilled: Uint8Array;
  private line: Int8Array;
  private forced: Int8Array;
  private rD: Uint8Array;
  private cD: Uint8Array;
  private chA: number[];
  private chB: number[];

  constructor(puzzle: Puzzle, work: { used: number; max: number }) {
    this.puzzle = puzzle;
    this.work = work;
    this.w = puzzle.width;
    this.h = puzzle.height;
    this.maxN = Math.max(this.w, this.h);
    this.maxK = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) {
      if (c.length > this.maxK) this.maxK = c.length;
    }
    this.emptyPref = new Int16Array(this.maxN + 1);
    this.pre = new Uint8Array((this.maxN + 1) * (this.maxK + 1));
    this.suf = new Uint8Array((this.maxN + 1) * (this.maxK + 1));
    this.possEmpty = new Uint8Array(this.maxN);
    this.possFilled = new Uint8Array(this.maxN);
    this.line = new Int8Array(this.maxN);
    this.forced = new Int8Array(this.maxN);
    this.rD = new Uint8Array(this.h);
    this.cD = new Uint8Array(this.w);
    this.chA = [];
    this.chB = [];
  }

  // Solve one line exactly. `cells` holds -1/0/1 for the line's n cells; `out`
  // receives the forced line (known cells preserved, newly forced values filled
  // in, still-unknown cells -1). Returns -1 when no placement is consistent.
  solveLine(clue: number[], cells: Int8Array, out: Int8Array): number {
    const n = cells.length;
    const k = clue.length;
    const W = k + 1;
    const { emptyPref, pre, suf, possEmpty, possFilled } = this;

    for (let i = 0; i < n; i++) {
      emptyPref[i + 1] = emptyPref[i] + (cells[i] === EMPTY ? 1 : 0);
    }
    const blockFits = (s: number, len: number): boolean =>
      emptyPref[s + len] - emptyPref[s] === 0;

    pre.fill(0, 0, W); // boundary: no blocks fit in zero cells, except zero blocks
    pre[0] = 1;
    for (let i = 1; i <= n; i++) {
      pre[i * W] = cells[i - 1] !== FILLED && pre[(i - 1) * W] ? 1 : 0;
      for (let j = 1; j <= k; j++) {
        let v = 0;
        if (cells[i - 1] !== FILLED && pre[(i - 1) * W + j]) {
          v = 1; // cell i-1 empty; blocks 0..j-1 already fit before it
        } else {
          // Block j-1 ends exactly at i-1.
          const s = i - clue[j - 1]!;
          if (s >= 0 && blockFits(s, clue[j - 1]!)) {
            if (s === 0) {
              if (j - 1 === 0) v = 1;
            } else if (pre[(s - 1) * W + (j - 1)] && cells[s - 1] !== FILLED) {
              v = 1; // earlier blocks fit before the separator cell s-1
            }
          }
        }
        pre[i * W + j] = v;
      }
    }

    suf.fill(0, n * W, n * W + k); // boundary: blocks cannot fit past the end
    suf[n * W + k] = 1;
    for (let i = n - 1; i >= 0; i--) {
      suf[i * W + k] = cells[i] !== FILLED && suf[(i + 1) * W + k] ? 1 : 0;
      for (let j = k - 1; j >= 0; j--) {
        let v = 0;
        if (cells[i] !== FILLED && suf[(i + 1) * W + j]) {
          v = 1; // cell i empty; blocks j.. already fit after it
        } else {
          // Block j starts exactly at i.
          const e = i + clue[j]!;
          if (e <= n && blockFits(i, clue[j]!)) {
            if (e === n) {
              if (j + 1 === k) v = 1;
            } else if (suf[(e + 1) * W + (j + 1)] && cells[e] !== FILLED) {
              v = 1; // later blocks fit after the separator cell e
            }
          }
        }
        suf[i * W + j] = v;
      }
    }

    if (!pre[n * W + k]) return -1;

    possEmpty.fill(0, 0, n);
    for (let p = 0; p < n; p++) {
      if (cells[p] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (pre[p * W + j] && suf[(p + 1) * W + j]) {
          possEmpty[p] = 1;
          break;
        }
      }
    }

    possFilled.fill(0, 0, n);
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= n; s++) {
        if (!blockFits(s, len)) continue;
        if (s > 0 && cells[s - 1] === FILLED) continue;
        const e = s + len;
        if (e < n && cells[e] === FILLED) continue;
        const beforeOk =
          s === 0 ? j === 0 : pre[(s - 1) * W + j] === 1 && cells[s - 1] !== FILLED;
        if (!beforeOk) continue;
        const afterOk =
          e === n ? j + 1 === k : suf[(e + 1) * W + (j + 1)] === 1 && cells[e] !== FILLED;
        if (!afterOk) continue;
        for (let p = s; p < e; p++) possFilled[p] = 1;
      }
    }

    for (let p = 0; p < n; p++) {
      if (cells[p] !== UNKNOWN) {
        out[p] = cells[p];
        continue;
      }
      if (possFilled[p] && !possEmpty[p]) out[p] = FILLED;
      else if (possEmpty[p] && !possFilled[p]) out[p] = EMPTY;
      else if (!possFilled[p] && !possEmpty[p]) return -1; // cannot happen if pre passed
      else out[p] = UNKNOWN;
    }
    return 0;
  }

  // Propagate to a fixed point over the grid, starting from the lines flagged
  // in rDirty/cDirty (which this consumes). Returns 1 solved, -1 contradiction,
  // 0 stuck with unknowns left. Only lines touching a changed cell are re-solved.
  // When `changed` is given, the indices of cells this call newly sets are
  // appended to it (cleared first).
  propagate(
    grid: Int8Array,
    rDirty: Uint8Array,
    cDirty: Uint8Array,
    changed?: number[],
  ): number {
    const { w, h, line, forced } = this;
    const { rows, cols } = this.puzzle;
    if (changed) changed.length = 0;
    const rStack: number[] = [];
    const cStack: number[] = [];
    for (let y = 0; y < h; y++) if (rDirty[y]) rStack.push(y);
    for (let x = 0; x < w; x++) if (cDirty[x]) cStack.push(x);
    rDirty.fill(0);
    cDirty.fill(0);
    let unknown = 0;
    for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) unknown++;

    while (rStack.length > 0 || cStack.length > 0) {
      while (rStack.length > 0) {
        const y = rStack.pop()!;
        rDirty[y] = 0;
        for (let x = 0; x < w; x++) line[x] = grid[y * w + x];
        if (this.solveLine(rows[y]!, line.subarray(0, w), forced.subarray(0, w)) < 0) {
          return -1;
        }
        for (let x = 0; x < w; x++) {
          if (forced[x] !== UNKNOWN && grid[y * w + x] === UNKNOWN) {
            grid[y * w + x] = forced[x];
            unknown--;
            if (changed) changed.push(y * w + x);
            if (!cDirty[x]) {
              cDirty[x] = 1;
              cStack.push(x);
            }
          }
        }
      }
      while (cStack.length > 0) {
        const x = cStack.pop()!;
        cDirty[x] = 0;
        for (let y = 0; y < h; y++) line[y] = grid[y * w + x];
        if (this.solveLine(cols[x]!, line.subarray(0, h), forced.subarray(0, h)) < 0) {
          return -1;
        }
        for (let y = 0; y < h; y++) {
          if (forced[y] !== UNKNOWN && grid[y * w + x] === UNKNOWN) {
            grid[y * w + x] = forced[y];
            unknown--;
            if (changed) changed.push(y * w + x);
            if (!rDirty[y]) {
              rDirty[y] = 1;
              rStack.push(y);
            }
          }
        }
      }
    }
    return unknown === 0 ? 1 : 0;
  }

  // Probing (trial and error) to a fixed point: for each unknown cell, try each
  // value with propagation. A value whose trial contradicts is refuted, so the
  // cell is forced the other way — and the whole surviving trial grid is
  // adopted, since every cell it forced follows from the now-proven value.
  // When neither value contradicts, the cells both trials forced to the same
  // value are forced anyway (they hold whichever way the cell goes). A trial
  // that itself solves the grid returns it at once. Each trial costs 1 work
  // unit; when the work caps run out, probing stops as "stuck". Returns 1
  // solved, -1 contradiction, 0 stuck.
  probe(grid: Int8Array, startUsed: number): number {
    const { w, h, rD, cD, chA, chB, work } = this;
    const over = () =>
      work.used >= work.max || work.used - startUsed >= PUZZLE_WORK_CAP;
    let progress = true;
    while (progress) {
      progress = false;
      for (let idx = 0; idx < w * h; idx++) {
        if (grid[idx] !== UNKNOWN) continue;
        const y = Math.floor(idx / w);
        const x = idx % w;
        if (over()) return 0;
        // Trial A: cell filled.
        const trialA = grid.slice();
        trialA[idx] = FILLED;
        rD.fill(0);
        cD.fill(0);
        rD[y] = 1;
        cD[x] = 1;
        work.used++;
        const ra = this.propagate(trialA, rD, cD, chA);
        if (ra === 1) {
          grid.set(trialA);
          return 1;
        }
        if (over()) return 0;
        // Trial B: cell empty.
        const trialB = grid.slice();
        trialB[idx] = EMPTY;
        rD.fill(0);
        cD.fill(0);
        rD[y] = 1;
        cD[x] = 1;
        work.used++;
        const rb = this.propagate(trialB, rD, cD, chB);
        if (rb === 1) {
          grid.set(trialB);
          return 1;
        }
        if (ra < 0 && rb < 0) return -1;
        if (ra < 0) {
          grid.set(trialB); // cell is empty; adopt everything that follows
          progress = true;
          continue;
        }
        if (rb < 0) {
          grid.set(trialA); // cell is filled; adopt everything that follows
          progress = true;
          continue;
        }
        // Agreement: cells both trials forced to the same value.
        let agreed = false;
        rD.fill(0);
        cD.fill(0);
        for (const i of chA) {
          if (grid[i] === UNKNOWN && trialB[i] === trialA[i] && trialA[i] !== UNKNOWN) {
            grid[i] = trialA[i];
            rD[Math.floor(i / w)] = 1;
            cD[i % w] = 1;
            agreed = true;
          }
        }
        if (agreed) {
          const r = this.propagate(grid, rD, cD);
          if (r < 0) return -1;
          if (r === 1) return 1;
          progress = true;
        }
      }
    }
    return 0;
  }

  // First unknown cell of the most-constrained line (fewest unknowns), rows
  // checked before columns; -1 when solved.
  pickBranch(grid: Int8Array): number {
    const { w, h } = this;
    let bestCell = -1;
    let bestUnknown = Infinity;
    for (let y = 0; y < h; y++) {
      let u = 0;
      let first = -1;
      for (let x = 0; x < w; x++) {
        if (grid[y * w + x] === UNKNOWN) {
          if (first < 0) first = y * w + x;
          u++;
        }
      }
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        bestCell = first;
      }
    }
    for (let x = 0; x < w; x++) {
      let u = 0;
      let first = -1;
      for (let y = 0; y < h; y++) {
        if (grid[y * w + x] === UNKNOWN) {
          if (first < 0) first = y * w + x;
          u++;
        }
      }
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        bestCell = first;
      }
    }
    return bestCell;
  }

  // Depth-first search with propagation at every node. Each branch attempt
  // costs WORK_PER_BRANCH work units; the work caps (per-puzzle and global)
  // are the only budgets — no clock is read, so the search tree is identical
  // on every run.
  search(grid: Int8Array, startUsed: number): Int8Array | null {
    const { w, h, rD, cD, work } = this;
    const over = () =>
      work.used >= work.max || work.used - startUsed >= PUZZLE_WORK_CAP;
    if (over()) return null;
    const cell = this.pickBranch(grid);
    if (cell < 0) return grid; // fully solved
    const y = Math.floor(cell / w);
    const x = cell % w;
    for (const v of [FILLED, EMPTY]) {
      work.used += WORK_PER_BRANCH;
      if (over()) return null;
      const child = grid.slice();
      child[cell] = v;
      rD.fill(0);
      cD.fill(0);
      rD[y] = 1;
      cD[x] = 1;
      const res = this.propagate(child, rD, cD);
      if (res < 0) continue; // contradiction: try the other value
      if (res === 1) return child;
      const solved = this.search(child, startUsed);
      if (solved) return solved;
      if (over()) return null;
    }
    return null;
  }

  // Solve one puzzle: propagate, probe, then search. Returns the solved grid,
  // or the propagated partial grid (unknowns empty) if the budgets run out.
  solve(): Int8Array {
    const { w, h, rD, cD, work } = this;
    const startUsed = work.used;
    const grid = new Int8Array(w * h).fill(UNKNOWN);
    rD.fill(1);
    cD.fill(1);
    const dbg = !!process.env.NONO_DEBUG;
    const tStart = dbg ? Date.now() : 0;
    const countUnk = (g: Int8Array) => {
      let u = 0;
      for (let i = 0; i < w * h; i++) if (g[i] === UNKNOWN) u++;
      return u;
    };
    const res = this.propagate(grid, rD, cD);
    if (dbg) console.error(`propagate res=${res} unk=${countUnk(grid)} ms=${Date.now() - tStart}`);
    if (res === 1) return grid;
    if (res < 0) return new Int8Array(w * h).fill(EMPTY); // cannot happen: every puzzle is solvable
    const pr = this.probe(grid, startUsed);
    if (dbg) console.error(`root probe pr=${pr} work=${work.used - startUsed} unk=${countUnk(grid)} ms=${Date.now() - tStart}`);
    if (pr === 1) return grid;
    if (pr < 0) return new Int8Array(w * h).fill(EMPTY); // cannot happen
    const solved = this.search(grid, startUsed);
    if (dbg) {
      console.error(
        `solved=${!!solved} work=${work.used - startUsed} unkAfterProp=${countUnk(grid)} ms=${Date.now() - tStart}`,
      );
    }
    if (solved) return solved;
    const out = new Int8Array(w * h);
    for (let i = 0; i < w * h; i++) out[i] = grid[i] === FILLED ? FILLED : EMPTY;
    return out;
  }
}

// ---------- main: one run answers the whole set ----------

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const { width: w, height: h } = puzzle;
  const lines: string[] = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += grid[y * w + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const work = { used: 0, max: GLOBAL_WORK_CAP };
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = new Solver(puzzle, work).solve();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}

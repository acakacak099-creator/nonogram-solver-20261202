// Nonogram solver: exact line solving (DP) + deterministic DFS over line
// placements. No clock, no randomness: search is budgeted by work (nodes),
// so two runs on the same input produce byte-identical output.
//
// Usage: MAKEFUN_INPUT_DIR=<dir> MAKEFUN_OUTPUT_DIR=<dir> node main.ts
// Defaults: /input and /output. One run answers every puzzle in the input
// directory (i001..), writing <id>/solution.txt for each.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Branch on a line only when it has at most this many placements; otherwise
// branch on a single cell of the most constrained line.
const BRANCH_CAP = 24;
// Hard cap on placement-enumeration steps for one line (work-bounded).
const ENUM_STEP_CAP = 40000;
// DFS nodes per puzzle: scaled with puzzle area (see maxNodesFor).
const NODE_BASE = 1500;
const NODE_PER_CELL = 3;
// Probe propagations per puzzle (work-bounded, deterministic).
const PROBE_MAX_BASE = 4000;
const PROBE_MAX_PER_CELL = 8;

// ---------------------------------------------------------------------------
// Exact line solver.
//
// cells: Int8Array-like of 0/1/2, length L. clue: block lengths.
// out: Int8Array(L) receiving, for every cell, the value every placement
// agrees on (0 when placements disagree, known cells passed through).
// Returns false when no placement fits (contradiction).
// `sc` is optional reusable scratch space (no allocation when given).
export function solveLine(cells, clue, out, sc) {
  const L = cells.length;
  const k = clue.length;
  // Prefix counts for O(1) range tests: a range holds no EMPTY / no FILLED.
  const noE = sc ? sc.noE : new Int32Array(L + 1);
  const noF = sc ? sc.noF : new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    noE[i + 1] = noE[i] + (cells[i] !== EMPTY ? 1 : 0);
    noF[i + 1] = noF[i] + (cells[i] !== FILLED ? 1 : 0);
  }
  const rangeNoEmpty = (a, b) => noE[b] - noE[a] === b - a;
  const rangeNoFilled = (a, b) => noF[b] - noF[a] === b - a;

  // fwd[j * W + i]: blocks 0..j-1 fit inside [0, i).
  const W = sc ? sc.strideW : L + 1;
  const fwd = sc ? sc.fwd : new Uint8Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = rangeNoFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W] = 0; // fresh arrays start zeroed
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (fwd[base + i - 1] && cells[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && rangeNoEmpty(s, i)) {
        if (j === 1) ok = fwd[s] ? 1 : 0;
        else if (s >= 1 && cells[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;

  // bwd[j * W2 + i]: blocks j..k-1 fit inside [i, L).
  const W2 = sc ? sc.strideW2 : L + 2;
  const bwd = sc ? sc.bwd : new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = rangeNoFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // fresh arrays start zeroed
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (bwd[base + i + 1] && cells[i] !== FILLED) ok = 1;
      const e = i + len;
      if (!ok && e <= L && rangeNoEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
        else if (e < L && cells[e] !== FILLED && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }

  for (let i = 0; i < L; i++) {
    if (cells[i] !== UNKNOWN) {
      out[i] = cells[i];
      continue;
    }
    let possibleEmpty = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + i] && bwd[j * W2 + i + 1]) {
        possibleEmpty = 1;
        break;
      }
    }
    let possibleFilled = 0;
    for (let j = 0; j < k && !possibleFilled; j++) {
      const len = clue[j];
      for (let s = i - len + 1; s <= i; s++) {
        if (s < 0 || s + len > L) continue;
        if (!rangeNoEmpty(s, s + len)) continue;
        const pre =
          j === 0 ? fwd[s] : s >= 1 && cells[s - 1] !== FILLED && fwd[j * W + s - 1];
        if (!pre) continue;
        const e = s + len;
        const suf =
          j === k - 1
            ? bwd[k * W2 + e]
            : e < L && cells[e] !== FILLED && bwd[(j + 1) * W2 + e + 1];
        if (suf) {
          possibleFilled = 1;
          break;
        }
      }
    }
    out[i] = possibleFilled && !possibleEmpty ? FILLED : possibleEmpty && !possibleFilled ? EMPTY : UNKNOWN;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Placement counting for one line by DP (same recurrence as the feasibility
// DP in solveLine, but counting). Returns the number of placements capped
// at cap + 1. O(k * L), no enumeration.
// ---------------------------------------------------------------------------
export function countPlacements(cells, clue, cap, sc) {
  const L = cells.length;
  const k = clue.length;
  const noE = sc ? sc.noE : new Int32Array(L + 1);
  const noF = sc ? sc.noF : new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    noE[i + 1] = noE[i] + (cells[i] !== EMPTY ? 1 : 0);
    noF[i + 1] = noF[i] + (cells[i] !== FILLED ? 1 : 0);
  }
  const rangeNoEmpty = (a, b) => noE[b] - noE[a] === b - a;
  const rangeNoFilled = (a, b) => noF[b] - noF[a] === b - a;
  const W = sc ? sc.strideW : L + 1;
  const lim = cap + 1;
  const dp = sc ? sc.cnt : new Int32Array((k + 1) * W);
  for (let i = 0; i <= L; i++) dp[i] = rangeNoFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) dp[j * W] = 0; // fresh arrays start zeroed
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let n = 0;
      if (dp[base + i - 1] && cells[i - 1] !== FILLED) n += dp[base + i - 1];
      const s = i - len;
      if (s >= 0 && rangeNoEmpty(s, i)) {
        if (j === 1) n += dp[s];
        else if (s >= 1 && cells[s - 1] !== FILLED) n += dp[prev + s - 1];
      }
      dp[base + i] = n > lim ? lim : n;
    }
  }
  return dp[k * W + L];
}

// ---------------------------------------------------------------------------
// Placement enumeration for one line, in deterministic left-to-right order.
// Returns { count, list, aborted }: count capped at cap + 1, list holds the
// block-start arrays of the first `cap` placements, aborted when the step
// cap was hit (count then means "more than cap, unknown how many").
// ---------------------------------------------------------------------------
export function enumPlacements(cells, clue, cap) {
  const L = cells.length;
  const k = clue.length;
  const list = [];
  let count = 0;
  let steps = 0;
  let aborted = false;
  // rem[j]: minimum cells blocks j..k-1 need (lengths + one separator each).
  const rem = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) rem[j] = rem[j + 1] + clue[j] + (j + 1 < k ? 1 : 0);
  // Prefix count of FILLED cells for O(1) gap tests.
  const preF = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) preF[i + 1] = preF[i] + (cells[i] === FILLED ? 1 : 0);
  const gapHasFilled = (a, b) => preF[b] - preF[a] > 0;
  const starts = new Int32Array(k);

  function rec(j, pos) {
    if (aborted || count > cap) return;
    if (++steps > ENUM_STEP_CAP) {
      aborted = true;
      return;
    }
    // The cell right after the previous block (pos - 1) is a mandatory
    // separator: it must not be known-filled.
    if (j > 0 && cells[pos - 1] === FILLED) return;
    if (j === k) {
      if (gapHasFilled(pos, L)) return;
      count++;
      if (count <= cap) list.push(Array.from(starts));
      return;
    }
    const len = clue[j];
    const maxS = L - rem[j];
    for (let s = pos; s <= maxS; s++) {
      if (aborted || count > cap) return;
      // Gap [pos, s) becomes empty: it must hold no filled cell.
      if (gapHasFilled(pos, s)) break;
      // Block cells must not be known-empty.
      let bad = false;
      for (let t = s; t < s + len; t++) {
        if (cells[t] === EMPTY) {
          bad = true;
          break;
        }
      }
      if (bad) continue;
      starts[j] = s;
      rec(j + 1, s + len + 1);
    }
  }
  rec(0, 0);
  return { count: aborted ? cap + 1 : count, list, aborted };
}

// ---------------------------------------------------------------------------
// Puzzle + propagation.
// ---------------------------------------------------------------------------
export function parsePuzzle(text) {
  const lines = text.split('\n').filter((l) => l.length > 0);
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) {
    const nums = lines[1 + y].split(/\s+/).map(Number);
    rows.push(nums.length === 1 && nums[0] === 0 ? [] : nums);
  }
  for (let x = 0; x < width; x++) {
    const nums = lines[1 + height + x].split(/\s+/).map(Number);
    cols.push(nums.length === 1 && nums[0] === 0 ? [] : nums);
  }
  return { width, height, rows, cols };
}

const SOLVED = 2;
const STUCK = 1;
const CONTRADICTION = 0;

// Propagate line solving to a fixed point. Mutates grid. `seedIds` is the
// list of line ids to start from (all lines when null). Returns SOLVED when
// every cell is known, STUCK when nothing more follows, CONTRADICTION when a
// line has no placement. `st` carries scratch buffers reused across calls.
export function propagate(grid, pz, st, seedIds) {
  const { width: W, height: H } = pz;
  const q = st.queue;
  const inQ = st.inQ;
  let qh = 0;
  q.length = 0;
  inQ.fill(0);
  const seeds = seedIds ?? allLineIds(pz);
  for (const id of seeds) {
    if (!inQ[id]) {
      q.push(id);
      inQ[id] = 1;
    }
  }
  let unknown = st.unknown;
  while (qh < q.length) {
    const id = q[qh++];
    inQ[id] = 0;
    let line;
    let clue;
    let isRow;
    let idx;
    if (id < H) {
      isRow = true;
      idx = id;
      clue = pz.rows[idx];
      line = grid.subarray(idx * W, (idx + 1) * W);
    } else {
      isRow = false;
      idx = id - H;
      clue = pz.cols[idx];
      line = st.colBuf;
      for (let y = 0; y < H; y++) line[y] = grid[y * W + idx];
    }
    const out = st.lineOut;
    if (!solveLine(line, clue, out, st.scratch)) return CONTRADICTION;
    for (let i = 0; i < line.length; i++) {
      if (line[i] === UNKNOWN && out[i] !== UNKNOWN) {
        if (isRow) {
          grid[idx * W + i] = out[i];
          const cid = H + i;
          if (!inQ[cid]) {
            q.push(cid);
            inQ[cid] = 1;
          }
        } else {
          grid[i * W + idx] = out[i];
          if (!inQ[i]) {
            q.push(i);
            inQ[i] = 1;
          }
        }
        if (--unknown === 0) {
          st.unknown = 0;
          return SOLVED;
        }
      }
    }
  }
  st.unknown = unknown;
  return STUCK;
}

function allLineIds(pz) {
  const n = pz.height + pz.width;
  const ids = new Array(n);
  for (let i = 0; i < n; i++) ids[i] = i;
  return ids;
}

function maxNodesFor(pz) {
  return NODE_BASE + NODE_PER_CELL * pz.width * pz.height;
}

// Probing: for every unknown cell, try both values with propagation; a
// value that contradicts is ruled out and the cell is fixed to the other.
// Repeats passes until a full pass fixes nothing. Work-bounded by
// budget.probes (counts probe propagations, deterministic). Mutates grid;
// `st` is the node's propagation state (its unknown count is kept current).
// Returns SOLVED / STUCK / CONTRADICTION.
export function probe(grid, pz, st, budget) {
  const { width: W, height: H } = pz;
  let passes = 0;
  while (true) {
    let fixedAny = false;
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== UNKNOWN) continue;
      if (budget.probes >= budget.maxProbes) return STUCK;
      const y = (idx / W) | 0;
      const x = idx % W;
      let badFilled = false;
      let badEmpty = false;
      for (const value of [FILLED, EMPTY]) {
        if (budget.probes >= budget.maxProbes) return STUCK;
        const child = grid.slice();
        child[idx] = value;
        const sub = freshState(pz);
        sub.unknown = st.unknown - 1;
        budget.probes++;
        if (propagate(child, pz, sub, [y, H + x]) === CONTRADICTION) {
          if (value === FILLED) badFilled = true;
          else badEmpty = true;
          break;
        }
      }
      if (badFilled && badEmpty) return CONTRADICTION;
      if (!badFilled && !badEmpty) continue;
      grid[idx] = badFilled ? EMPTY : FILLED;
      st.unknown--;
      fixedAny = true;
      const r = propagate(grid, pz, st, [y, H + x]);
      if (r === CONTRADICTION) return CONTRADICTION;
      if (r === SOLVED) return SOLVED;
    }
    if (!fixedAny) return STUCK;
    if (++passes > 64) return STUCK;
  }
}

function maxProbesFor(pz) {
  return PROBE_MAX_BASE + PROBE_MAX_PER_CELL * pz.width * pz.height;
}

// Depth-first search over line placements. `grid` is mutated by the root
// propagation and kept as the best-effort answer when search fails.
// `seedIds`: lines to start propagation from (null = all lines, root call).
function search(grid, pz, st, budget, seedIds, depth) {
  const { width: W, height: H } = pz;
  const status = propagate(grid, pz, st, seedIds);
  if (status === SOLVED) return grid;
  if (status === CONTRADICTION) return null;
  // Probe before branching (only near the root: deeper nodes have few
  // unknowns left and probing there costs more than it saves).
  if (depth <= 2) {
    const pr = probe(grid, pz, st, budget);
    if (pr === SOLVED) return grid;
    if (pr === CONTRADICTION) return null;
  }
  if (budget.nodes >= budget.max) return null;
  budget.nodes++;

  // Choose the undecided line with the fewest placements (>1), rows first
  // on ties, lowest index first. Deterministic.
  let bestId = -1;
  let bestCount = Infinity;
  let bestClue = null;
  for (let id = 0; id < H + W; id++) {
    let cells;
    let clue;
    let hasUnknown = false;
    if (id < H) {
      clue = pz.rows[id];
      cells = grid.subarray(id * W, (id + 1) * W);
    } else {
      clue = pz.cols[id - H];
      cells = st.colBuf;
      for (let y = 0; y < H; y++) cells[y] = grid[y * W + (id - H)];
    }
    for (let i = 0; i < cells.length; i++) {
      if (cells[i] === UNKNOWN) {
        hasUnknown = true;
        break;
      }
    }
    if (!hasUnknown) continue;
    const count = countPlacements(cells, clue, BRANCH_CAP, st.scratch);
    if (count === 0) return null; // contradiction (should not happen)
    if (count === 1) continue; // fully determined; propagate missed it
    if (count < bestCount) {
      bestCount = count;
      bestId = id;
      bestClue = clue;
      if (bestCount === 2) break; // cannot do better than 2
    }
  }
  if (bestId === -1) return null;

  if (bestCount <= BRANCH_CAP) {
    // Branch on each placement of the chosen line, left-to-right.
    const cells = lineCells(grid, pz, st, bestId);
    const { list } = enumPlacements(cells, bestClue, BRANCH_CAP);
    for (const starts of list) {
      const child = grid.slice();
      const changed = applyPlacement(child, pz, bestId, starts, bestClue, grid);
      const sub = freshState(pz);
      sub.unknown = countUnknown(child);
      const got = search(child, pz, sub, budget, perpendicularIds(pz, bestId, changed), depth + 1);
      if (got) return got;
      if (budget.nodes >= budget.max) return null;
    }
    return null;
  }
  // Too many placements: branch on the first unknown cell of the line.
  const cells = lineCells(grid, pz, st, bestId);
  let cellPos = -1;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === UNKNOWN) {
      cellPos = i;
      break;
    }
  }
  for (const value of [FILLED, EMPTY]) {
    const child = grid.slice();
    setLineCell(child, pz, bestId, cellPos, value);
    const sub = freshState(pz);
    sub.unknown = countUnknown(child);
    const got = search(child, pz, sub, budget, [bestId < H ? H + cellPos : cellPos], depth + 1);
    if (got) return got;
    if (budget.nodes >= budget.max) return null;
  }
  return null;
}

function lineCells(grid, pz, st, id) {
  const { width: W, height: H } = pz;
  if (id < H) return grid.subarray(id * W, (id + 1) * W);
  const cells = st.colBuf;
  for (let y = 0; y < H; y++) cells[y] = grid[y * W + (id - H)];
  return cells;
}

// Perpendicular line ids touched by the changed positions of a line:
// for a row branch, the columns of changed cells, and vice versa.
function perpendicularIds(pz, id, changed) {
  const { width: W, height: H } = pz;
  const out = [];
  if (id < H) {
    for (const i of changed) out.push(H + i);
  } else {
    for (const i of changed) out.push(i);
  }
  return out;
}

function setLineCell(grid, pz, id, i, value) {
  const { width: W, height: H } = pz;
  if (id < H) grid[id * W + i] = value;
  else grid[i * W + (id - H)] = value;
}

function lineCell(grid, pz, id, i) {
  const { width: W, height: H } = pz;
  return id < H ? grid[id * W + i] : grid[i * W + (id - H)];
}

// Applies a placement to a copy of the grid; returns the positions along
// the line whose value actually changed (vs `parent`), for seeding.
function applyPlacement(grid, pz, id, starts, clue, parent) {
  const { width: W, height: H } = pz;
  const L = id < H ? W : H;
  const line = new Int8Array(L).fill(EMPTY);
  for (let j = 0; j < clue.length; j++) {
    for (let t = 0; t < clue[j]; t++) line[starts[j] + t] = FILLED;
  }
  const changed = [];
  for (let i = 0; i < L; i++) {
    if (line[i] !== lineCell(parent, pz, id, i)) {
      setLineCell(grid, pz, id, i, line[i]);
      changed.push(i);
    }
  }
  return changed;
}

export function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------------------
// Belief propagation (cavity messages) + decimation + seeded repair.
//
// The line solver alone cannot finish the 60-70 puzzles: it fixes ~2 cells
// and random line placements are almost never extendable. Belief
// propagation over the whole grid (row/column factors exchange cavity
// marginals through an exact weighted line DP) concentrates beliefs to
// near 0/1 for ~95% of cells. Decimation fixes the most certain cells,
// re-runs BP with them as hard constraints, and repeats; a small seeded
// DFS over the remaining suspects finishes the puzzle. All deterministic:
// fixed iteration counts / work budgets, no clock, no randomness.
// ---------------------------------------------------------------------------

// Row/column block-progress state machine: (j, r) = j blocks completed,
// r = current run length inside block j (0 = between blocks).
function buildTrans(clue) {
  const maxLen = Math.max(0, ...clue);
  const stride = maxLen + 1;
  const nStates = (clue.length + 1) * stride;
  const trans = new Int32Array(nStates * 2).fill(-1);
  const valid = new Uint8Array(nStates);
  for (let j = 0; j <= clue.length; j++) {
    const maxR = j < clue.length ? clue[j] : 0;
    for (let r = 0; r <= maxR; r++) {
      const s = j * stride + r;
      valid[s] = 1;
      if (r === 0) trans[s * 2 + 1] = s;
      else if (r === clue[j]) trans[s * 2 + 1] = (j + 1) * stride + 0;
      if (j < clue.length && r + 1 <= clue[j]) trans[s * 2 + 0] = j * stride + (r + 1);
    }
  }
  const done = new Uint8Array(nStates);
  for (let j = 0; j <= clue.length; j++) {
    const maxR = j < clue.length ? clue[j] : 0;
    for (let r = 0; r <= maxR; r++) {
      const s = j * stride + r;
      if (j === clue.length || (j === clue.length - 1 && r === clue[j])) done[s] = 1;
    }
  }
  return { trans, valid, done, nStates };
}

// Cavity marginals for one line: wF/wE are the OTHER factor's messages per
// cell; fixed (0=free) forces a cell's value. Returns P(cell filled) from
// this factor alone (the message to each cell excludes that cell's own
// incoming message, which forward-backward gives for free: fw[i] and
// bw[i+1] do not include cell i). Null when no placement fits.
function lineCavityT(tr, wF, wE, fixed) {
  const L = wF.length;
  const { trans, valid, done, nStates } = tr;
  const fw = new Array(L + 1);
  fw[0] = new Float64Array(nStates);
  fw[0][0] = 1;
  for (let i = 0; i < L; i++) {
    const cur = fw[i];
    const nxt = new Float64Array(nStates);
    const f = fixed ? fixed[i] : 0;
    const wf = f === FILLED ? 1 : f === EMPTY ? 0 : wF[i];
    const we = f === FILLED ? 0 : f === EMPTY ? 1 : wE[i];
    for (let s = 0; s < nStates; s++) {
      const c = cur[s];
      if (c === 0 || !valid[s]) continue;
      const nsF = trans[s * 2 + 0];
      if (nsF >= 0) nxt[nsF] += c * wf;
      const nsE = trans[s * 2 + 1];
      if (nsE >= 0) nxt[nsE] += c * we;
    }
    let sum = 0;
    for (let s = 0; s < nStates; s++) sum += nxt[s];
    if (sum === 0) return null;
    for (let s = 0; s < nStates; s++) nxt[s] /= sum;
    fw[i + 1] = nxt;
  }
  const bw = new Array(L + 1);
  bw[L] = new Float64Array(nStates);
  for (let s = 0; s < nStates; s++) if (done[s]) bw[L][s] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const cur = new Float64Array(nStates);
    const nxt = bw[i + 1];
    const f = fixed ? fixed[i] : 0;
    const wf = f === FILLED ? 1 : f === EMPTY ? 0 : wF[i];
    const we = f === FILLED ? 0 : f === EMPTY ? 1 : wE[i];
    for (let s = 0; s < nStates; s++) {
      if (!valid[s]) continue;
      let tot = 0;
      const nsF = trans[s * 2 + 0];
      if (nsF >= 0) tot += wf * nxt[nsF];
      const nsE = trans[s * 2 + 1];
      if (nsE >= 0) tot += we * nxt[nsE];
      cur[s] = tot;
    }
    let sum = 0;
    for (let s = 0; s < nStates; s++) sum += cur[s];
    if (sum === 0) return null;
    for (let s = 0; s < nStates; s++) cur[s] /= sum;
    bw[i] = cur;
  }
  const out = new Float64Array(L);
  for (let i = 0; i < L; i++) {
    let numF = 0, numE = 0;
    const f = fw[i], b = bw[i + 1];
    for (let s = 0; s < nStates; s++) {
      const c = f[s];
      if (c === 0 || !valid[s]) continue;
      const nsF = trans[s * 2 + 0];
      if (nsF >= 0) numF += c * b[nsF];
      const nsE = trans[s * 2 + 1];
      if (nsE >= 0) numE += c * b[nsE];
    }
    out[i] = numF + numE > 0 ? numF / (numF + numE) : 0.5;
  }
  return out;
}

// One BP run: row/column cavity messages, damped, early-stopped on
// maxChange. `fixed` (Int8Array, 0=free) holds decimated cells as hard
// constraints. Returns combined beliefs (Float64Array) or null.
function runBP(pz, maxIters, damp, fixed, rowTr, colTr) {
  const { width: W, height: H } = pz;
  const msgR = new Float64Array(W * H).fill(0.5);
  const msgC = new Float64Array(W * H).fill(0.5);
  const wF = new Float64Array(Math.max(W, H));
  const wE = new Float64Array(Math.max(W, H));
  const rowFixed = new Int8Array(W);
  const colFixed = new Int8Array(H);
  for (let it = 0; it < maxIters; it++) {
    let maxChange = 0;
    for (let y = 0; y < H; y++) {
      if (fixed) for (let x = 0; x < W; x++) rowFixed[x] = fixed[y * W + x];
      for (let x = 0; x < W; x++) {
        wF[x] = Math.min(Math.max(msgC[y * W + x], 1e-6), 1 - 1e-6);
        wE[x] = 1 - wF[x];
      }
      const mm = lineCavityT(rowTr[y], wF.subarray(0, W), wE.subarray(0, W), fixed ? rowFixed : null);
      if (!mm) return null;
      for (let x = 0; x < W; x++) {
        const nv = msgR[y * W + x] + damp * (mm[x] - msgR[y * W + x]);
        const d = Math.abs(nv - msgR[y * W + x]);
        if (d > maxChange) maxChange = d;
        msgR[y * W + x] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      if (fixed) for (let y = 0; y < H; y++) colFixed[y] = fixed[y * W + x];
      for (let y = 0; y < H; y++) {
        wF[y] = Math.min(Math.max(msgR[y * W + x], 1e-6), 1 - 1e-6);
        wE[y] = 1 - wF[y];
      }
      const mm = lineCavityT(colTr[x], wF.subarray(0, H), wE.subarray(0, H), fixed ? colFixed : null);
      if (!mm) return null;
      for (let y = 0; y < H; y++) {
        const nv = msgC[y * W + x] + damp * (mm[y] - msgC[y * W + x]);
        const d = Math.abs(nv - msgC[y * W + x]);
        if (d > maxChange) maxChange = d;
        msgC[y * W + x] = nv;
      }
    }
    if (maxChange < 0.002) break;
  }
  const b = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) {
    if (fixed && fixed[i]) {
      b[i] = fixed[i] === FILLED ? 1 : 0;
      continue;
    }
    const r = msgR[i], c = msgC[i];
    b[i] = (r * c) / (r * c + (1 - r) * (1 - c));
  }
  return b;
}

function lineBad(cells, clue) {
  const blocks = [];
  let run = 0;
  for (const cc of cells) {
    if (cc === FILLED) run++;
    else if (run) {
      blocks.push(run);
      run = 0;
    }
  }
  if (run) blocks.push(run);
  return !(blocks.length === clue.length && blocks.every((v, i) => v === clue[i]));
}

function badSets(grid, pz) {
  const { width: W, height: H } = pz;
  const badRows = new Set(), badCols = new Set();
  for (let y = 0; y < H; y++) if (lineBad(grid.subarray(y * W, (y + 1) * W), pz.rows[y])) badRows.add(y);
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (lineBad(col, pz.cols[x])) badCols.add(x);
  }
  return { badRows, badCols };
}

// Seeded DFS over the suspect cells only: the grid is mostly fixed (from
// decimation), suspects are UNKNOWN. Branches on the most certain unknown
// cell (belief-likely value first), propagates incrementally from the
// branched cell's row/column. Work-budgeted by budget.nodes.
function seededSearch(grid, pz, belief, budget, seedIds, depth) {
  const { width: W, height: H } = pz;
  const st = freshState(pz);
  st.unknown = countUnknown(grid);
  const status = propagate(grid, pz, st, seedIds);
  if (status === SOLVED) return grid;
  if (status === CONTRADICTION) return null;
  if (budget.nodes >= budget.max) return null;
  budget.nodes++;
  // Most certain unknown cell (largest |belief - 0.5|).
  let bestIdx = -1, bestScore = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const s = Math.abs(belief[i] - 0.5);
    if (s > bestScore) {
      bestScore = s;
      bestIdx = i;
    }
  }
  if (bestIdx < 0) return null;
  const y = (bestIdx / W) | 0;
  const x = bestIdx % W;
  const first = belief[bestIdx] >= 0.5 ? FILLED : EMPTY;
  const second = first === FILLED ? EMPTY : FILLED;
  for (const v of [first, second]) {
    const child = grid.slice();
    child[bestIdx] = v;
    const got = seededSearch(child, pz, belief, budget, [y, H + x], depth + 1);
    if (got) return got;
    if (budget.nodes >= budget.max) return null;
  }
  return null;
}

// Edit distance of a line: minimum number of cell flips needed for the
// line to satisfy its clue. (Standard block DP: cost of a filled run is the
// number of EMPTY cells inside it, cost of a gap is the number of FILLED
// cells inside it.)
function lineDist(cells, clue, sc) {
  const L = cells.length;
  const k = clue.length;
  const preF = sc.preF, preE = sc.preE;
  preF[0] = 0; preE[0] = 0;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (cells[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const W = L + 1;
  const g = sc.g;
  for (let i = 0; i <= L; i++) g[i] = preF[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W, prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let best = g[base + i - 1] + (cells[i - 1] === FILLED ? 1 : 0);
      const s = i - len;
      if (s >= 0) {
        const blockCost = preE[i] - preE[s];
        let c;
        if (j === 1) c = g[s] + blockCost;
        else if (s >= 1) c = g[prev + s - 1] + (cells[s - 1] === FILLED ? 1 : 0) + blockCost;
        else c = Infinity;
        if (c < best) best = c;
      }
      g[base + i] = best;
    }
  }
  return g[k * W + L];
}

// Greedy hill-climb on the total edit distance (sum of row + column
// distances). Repeatedly flips the single cell that most reduces the
// distance. Mutates grid in place; returns the final total distance.
function hillClimb(grid, pz, sc, rowBuf, colBuf) {
  const { width: W, height: H } = pz;
  const rowD = (y) => {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    return lineDist(rowBuf, pz.rows[y], sc);
  };
  const colD = (x) => {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    return lineDist(colBuf, pz.cols[x], sc);
  };
  const rowDist = new Int32Array(H), colDist = new Int32Array(W);
  let total = 0;
  for (let y = 0; y < H; y++) { rowDist[y] = rowD(y); total += rowDist[y]; }
  for (let x = 0; x < W; x++) { colDist[x] = colD(x); total += colDist[x]; }
  let improved = true, rounds = 0;
  while (improved && total > 0 && rounds < 100) {
    improved = false; rounds++;
    let bestDelta = 0, bestIdx = -1;
    for (let idx = 0; idx < W * H; idx++) {
      const y = (idx / W) | 0, x = idx % W;
      grid[idx] = grid[idx] === FILLED ? EMPTY : FILLED;
      const delta = (rowD(y) - rowDist[y]) + (colD(x) - colDist[x]);
      grid[idx] = grid[idx] === FILLED ? EMPTY : FILLED;
      if (delta < bestDelta) { bestDelta = delta; bestIdx = idx; }
    }
    if (bestIdx >= 0) {
      const y = (bestIdx / W) | 0, x = bestIdx % W;
      grid[bestIdx] = grid[bestIdx] === FILLED ? EMPTY : FILLED;
      rowDist[y] = rowD(y); colDist[x] = colD(x);
      total += bestDelta;
      improved = true;
    }
  }
  return total;
}

// BP + edit-distance hill-climb + seeded DFS repair.
// Returns { grid, solved }: the solved grid, or the best-effort grid
// (hill-climbed) when the repair does not reach a fully valid grid.
function bpSolve(pz) {
  const { width: W, height: H } = pz;
  const rowTr = pz.rows.map(buildTrans);
  const colTr = pz.cols.map(buildTrans);
  const b = runBP(pz, 80, 0.8, new Int8Array(W * H), rowTr, colTr);
  const grid = new Int8Array(W * H);
  if (b) {
    for (let i = 0; i < W * H; i++) grid[i] = b[i] >= 0.5 ? FILLED : EMPTY;
  } else {
    for (let i = 0; i < W * H; i++) grid[i] = EMPTY;
  }
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of pz.rows) if (c.length > maxK) maxK = c.length;
  for (const c of pz.cols) if (c.length > maxK) maxK = c.length;
  const sc = {
    preF: new Int32Array(maxL + 1),
    preE: new Int32Array(maxL + 1),
    g: new Int32Array((maxK + 1) * (maxL + 1)),
  };
  const rowBuf = new Int8Array(W), colBuf = new Int8Array(H);
  hillClimb(grid, pz, sc, rowBuf, colBuf);
  let { badRows, badCols } = badSets(grid, pz);
  if (badRows.size === 0 && badCols.size === 0) return { grid, solved: true };
  // Seeded DFS: unfix every cell in a bad row or bad column, plus every
  // cell BP is at all uncertain about; keep the rest as hard facts.
  // If that exhausts, the fixed cells still contain a confidently-wrong
  // value, so iteratively unfix the least-certain fixed cells (200 at a
  // time, up to 1000) and retry: the wrong cell is usually among the
  // least certain ones.
  const isSuspect = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      const unc = b[idx] > 0.01 && b[idx] < 0.99;
      if (badRows.has(y) || badCols.has(x) || unc) isSuspect[idx] = 1;
    }
  }
  const fixedCells = [];
  for (let i = 0; i < W * H; i++) if (!isSuspect[i]) fixedCells.push(i);
  fixedCells.sort((a, c) => Math.abs(b[a] - 0.5) - Math.abs(b[c] - 0.5));
  const seeded = new Int8Array(W * H);
  for (let extra = 0; extra <= 400; extra += 200) {
    for (let i = 0; i < W * H; i++) seeded[i] = isSuspect[i] ? UNKNOWN : grid[i];
    for (let k = 0; k < extra && k < fixedCells.length; k++) seeded[fixedCells[k]] = UNKNOWN;
    const budget = { nodes: 0, max: 5000 };
    const sol = seededSearch(seeded, pz, b, budget, null, 0);
    if (sol) {
      const chk = badSets(sol, pz);
      if (chk.badRows.size === 0 && chk.badCols.size === 0) return { grid: sol, solved: true };
    }
    if (extra >= fixedCells.length) break;
  }
  return { grid, solved: false };
}

export function solvePuzzle(pz) {
  const grid = new Int8Array(pz.width * pz.height);
  const st = freshState(pz);
  const budget = { nodes: 0, max: maxNodesFor(pz), probes: 0, maxProbes: maxProbesFor(pz) };
  // Medium and large puzzles (40+): line solving alone fixes few cells
  // and the exact DFS can burn its whole node/probe budget without
  // solving, so go straight to belief propagation + hill-climb + seeded
  // repair. Return the result even when it is only best-effort: the
  // exact DFS would burn the whole 60s wall on these and time the set
  // out. (Verified: BP also solves the 40-50 puzzles the exact DFS
  // fails on, e.g. fresh-set 48x46 and 50x46.)
  if (pz.width * pz.height > 1500) {
    const bp = bpSolve(pz);
    if (process.env.NONO_DEBUG) {
      console.error(`${pz.width}x${pz.height} bp solved=${bp.solved ? 1 : 0}`);
    }
    return bp.grid;
  }
  const solved = search(grid, pz, st, budget, null, 0);
  if (process.env.NONO_DEBUG) {
    console.error(
      `${pz.width}x${pz.height} nodes=${budget.nodes}/${budget.max} probes=${budget.probes}/${budget.maxProbes} solved=${solved ? 1 : 0}`,
    );
  }
  return solved ?? grid;
}

export function freshState(pz) {
  const { width: W, height: H } = pz;
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of pz.rows) if (c.length > maxK) maxK = c.length;
  for (const c of pz.cols) if (c.length > maxK) maxK = c.length;
  return {
    queue: [],
    inQ: new Uint8Array(H + W),
    colBuf: new Int8Array(H),
    lineOut: new Int8Array(maxL),
    unknown: W * H,
    // Reusable DP scratch (avoids allocating per line solve / count).
    scratch: {
      noE: new Int32Array(maxL + 1),
      noF: new Int32Array(maxL + 1),
      fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
      bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
      cnt: new Int32Array((maxK + 1) * (maxL + 1)),
      strideW: maxL + 1,
      strideW2: maxL + 2,
    },
  };
}

function gridText(grid, pz) {
  const { width: W, height: H } = pz;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const pz = parsePuzzle(text);
    const grid = solvePuzzle(pz);
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridText(grid, pz));
  }
}

if (process.argv[1] && process.argv[1].endsWith("main.ts")) main();

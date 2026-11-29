// 2048 search core, compiled to WebAssembly with AssemblyScript.
//
// Same algorithm as the native engine: expectimax over the spawn distribution,
// a per-line heuristic table, and a transposition table that accepts entries
// searched at least as deep as the request. Boards are four 16-bit rows, each
// row holding four 4-bit tile ranks, so a move is four table lookups.
//
// ---------------------------------------------------------------- constants

const ROWS: i32 = 4;
const LINE_COUNT: i32 = 65536;
// Transposition table. The size is picked at boot from the device: 2^19 entries
// costs 6 MB per worker and was worth about 20% of the search time in the
// benchmark, which is too much for a phone, so small devices keep 2^17.
let ttBits: i32 = 17;
let ttSize: i32 = 1 << ttBits;
let ttMask: i32 = ttSize - 1;

// Tile ranks are 0 (empty) .. 15 (32768). The heuristic works on tile values.
let powSum: StaticArray<f32> = new StaticArray<f32>(0);    // rank ^ sumExp
let powMono: StaticArray<f32> = new StaticArray<f32>(0);   // rank ^ monoExp

// Move tables: one entry per 16-bit line.
let rowLeft: StaticArray<i32> = new StaticArray<i32>(0);   // line after sliding left
let rowRight: StaticArray<i32> = new StaticArray<i32>(0);  // line after sliding right
let gainLeft: StaticArray<f32> = new StaticArray<f32>(0);  // score gained sliding left
let gainRight: StaticArray<f32> = new StaticArray<f32>(0);
let lineScore: StaticArray<f32> = new StaticArray<f32>(0); // heuristic value of a line

// Transposition table.
let ttKey: StaticArray<i32> = new StaticArray<i32>(0);
let ttVal: StaticArray<f32> = new StaticArray<f32>(0);
let ttDep: StaticArray<i32> = new StaticArray<i32>(0);

// Heuristic weights (kept identical to the native build).
let wEmpty: f32 = 270.0;
let wMerges: f32 = 700.0;
let wMono: f32 = 47.0;
let wSum: f32 = 11.0;
let sumExp: f32 = 3.5;
let monoExp: f32 = 4.0;
let wHiMerge: f32 = 0.0;
let hiRank: i32 = 9;
let wDup: f32 = 0.0;
let dupRank: i32 = 9;
// Depth at which the 4-spawn child is dropped from the chance node (0 = keep).
let pruneDepth: i32 = 0;

// Scratch rows written by the transpose helper.
let t0: i32 = 0;
let t1: i32 = 0;
let t2: i32 = 0;
let t3: i32 = 0;

let nodes: i64 = 0;

// ---------------------------------------------------------------- tables

@inline function nib(line: i32, idx: i32): i32 {
  return (line >> (idx * 4)) & 0xF;
}

function buildMoveTables(): void {
  rowLeft = new StaticArray<i32>(LINE_COUNT);
  rowRight = new StaticArray<i32>(LINE_COUNT);
  gainLeft = new StaticArray<f32>(LINE_COUNT);
  gainRight = new StaticArray<f32>(LINE_COUNT);

  const cells = new StaticArray<i32>(4);
  const out = new StaticArray<i32>(4);
  for (let line = 0; line < LINE_COUNT; ++line) {
    // slide left
    let n = 0;
    for (let i = 0; i < 4; ++i) {
      const v = nib(line, i);
      if (v != 0) { cells[n] = v; n += 1; }
    }
    let w = 0;
    let gain: f32 = 0;
    let i = 0;
    while (i < n) {
      if (i + 1 < n && cells[i] == cells[i + 1]) {
        const merged = cells[i] + 1;
        out[w] = merged;
        w += 1;
        // The score of merging two tiles of rank r is the value of rank r+1.
        gain += f32(1 << merged);
        i += 2;
      } else {
        out[w] = cells[i];
        w += 1;
        i += 1;
      }
    }
    let packed = 0;
    for (let k = 0; k < w; ++k) packed |= out[k] << (k * 4);
    rowLeft[line] = packed;
    gainLeft[line] = gain;
  }

  // Slide right needs the left table for the mirrored line, so it takes a second
  // pass: filling both in one loop would read entries that are not built yet.
  for (let line = 0; line < LINE_COUNT; ++line) {
    let mirrored = 0;
    for (let k = 0; k < 4; ++k) mirrored |= nib(line, k) << ((3 - k) * 4);
    const ml = rowLeft[mirrored];
    let back = 0;
    for (let k = 0; k < 4; ++k) back |= nib(ml, k) << ((3 - k) * 4);
    rowRight[line] = back;
    gainRight[line] = gainLeft[mirrored];
  }
  // free the temporaries; the arrays above are module level
}

function buildPowTables(): void {
  powSum = new StaticArray<f32>(16);
  powMono = new StaticArray<f32>(16);
  powSum[0] = 0; powMono[0] = 0;
  for (let r = 1; r < 16; ++r) {
    const f = f32(r);
    powSum[r] = f32(Math.pow(f64(f), f64(sumExp)));
    powMono[r] = f32(Math.pow(f64(f), f64(monoExp)));
  }
}

function buildLineScore(): void {
  lineScore = new StaticArray<f32>(LINE_COUNT);
  for (let line = 0; line < LINE_COUNT; ++line) {
    let empty = 0;
    let merges = 0;
    let prev = 0;
    let counter = 0;
    let runRank = 0;
    let hiMerge: f32 = 0;
    let sum: f32 = 0;
    for (let i = 0; i < 4; ++i) {
      const rank = nib(line, i);
      sum += powSum[rank];
      if (rank == 0) {
        empty += 1;
      } else {
        if (prev == rank) {
          counter += 1;
        } else {
          if (counter > 0) {
            merges += 1 + counter;
            if (runRank >= hiRank) { const m: i32 = (1 + counter) * (runRank - hiRank + 1); hiMerge += f32(m); }
          }
          counter = 0;
          runRank = rank;
        }
        prev = rank;
      }
    }
    if (counter > 0) {
      merges += 1 + counter;
      if (runRank >= hiRank) { const m: i32 = (1 + counter) * (runRank - hiRank + 1); hiMerge += f32(m); }
    }

    let monoLeft: f32 = 0;
    let monoRight: f32 = 0;
    for (let i = 1; i < 4; ++i) {
      const a = nib(line, i - 1);
      const b = nib(line, i);
      if (a > b) monoLeft += powMono[a] - powMono[b];
      else monoRight += powMono[b] - powMono[a];
    }
    const mono = monoLeft < monoRight ? monoLeft : monoRight;
    lineScore[line] = 200000.0
      + wEmpty * f32(empty)
      + wMerges * f32(merges)
      - wMono * mono
      - wSum * sum
      + wHiMerge * hiMerge;
  }
}

export function init(): void {
  initPatterns();
  buildPowTables();
  buildMoveTables();
  buildLineScore();
  allocTT(ttBits);
}

function allocTT(bits: i32): void {
  ttBits = bits < 12 ? 12 : bits > 21 ? 21 : bits;
  ttSize = 1 << ttBits;
  ttMask = ttSize - 1;
  ttKey = new StaticArray<i32>(ttSize);
  ttVal = new StaticArray<f32>(ttSize);
  ttDep = new StaticArray<i32>(ttSize);
}

// Called before the first search; the pool asks for a table sized to the device.
export function setTTBits(bits: i32): void { allocTT(bits); }

function dupBonus(r0: i32, r1: i32, r2: i32, r3: i32): f32 {
  const cnt = new StaticArray<i32>(16);
  const rows = [r0, r1, r2, r3];
  for (let r = 0; r < 4; ++r)
    for (let c = 0; c < 4; ++c) {
      const rank = nib(rows[r], c);
      if (rank >= dupRank) cnt[rank] += 1;
    }
  let bonus: f32 = 0;
  for (let r = dupRank; r < 16; ++r)
    if (cnt[r] >= 2) bonus += f32(cnt[r] * (cnt[r] - 1) / 2) * f32(r - dupRank + 1);
  return wDup * bonus;
}

export function setHiMerge(w: f32, threshold: i32): void {
  wHiMerge = w;
  hiRank = threshold < 1 ? 1 : threshold > 14 ? 14 : threshold;
  buildLineScore();
}

export function setDup(w: f32, threshold: i32): void {
  wDup = w;
  dupRank = threshold < 2 ? 2 : threshold > 14 ? 14 : threshold;
}

// 0 restores the full chance node; N > 0 drops the 4-spawn child at depth <= N.
export function setPruneDepth(n: i32): void {
  pruneDepth = n < 0 ? 0 : n > 6 ? 6 : n;
}

export function setWeights(e: f32, m: f32, mo: f32, s: f32): void {
  wEmpty = e; wMerges = m; wMono = mo; wSum = s;
  buildLineScore();
}

export function clearTT(): void {
  for (let i = 0; i < ttSize; ++i) ttDep[i] = 0;
}

export function nodeCount(): i64 { return nodes; }
export function resetNodes(): void { nodes = 0; }

// ---------------------------------------------------------------- board ops

@inline function transpose(a0: i32, a1: i32, a2: i32, a3: i32): void {
  const m: i32 = 0xF;
  t0 = (a0 & m) | ((a1 & m) << 4) | ((a2 & m) << 8) | ((a3 & m) << 12);
  t1 = ((a0 >> 4) & m) | (((a1 >> 4) & m) << 4) | (((a2 >> 4) & m) << 8) | (((a3 >> 4) & m) << 12);
  t2 = ((a0 >> 8) & m) | (((a1 >> 8) & m) << 4) | (((a2 >> 8) & m) << 8) | (((a3 >> 8) & m) << 12);
  t3 = ((a0 >> 12) & m) | (((a1 >> 12) & m) << 4) | (((a2 >> 12) & m) << 8) | (((a3 >> 12) & m) << 12);
}

// Writes the four rows of the board after moving in `dir` into t0..t3 and
// returns the score gained, or -1 when the move changes nothing.
// dir: 0 up, 1 right, 2 down, 3 left
@inline function applyMove(r0: i32, r1: i32, r2: i32, r3: i32, dir: i32): f32 {
  let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
  let gain: f32 = 0;
  if (dir == 3 || dir == 1) {
    if (dir == 3) {
      a0 = rowLeft[r0]; a1 = rowLeft[r1]; a2 = rowLeft[r2]; a3 = rowLeft[r3];
      gain = gainLeft[r0] + gainLeft[r1] + gainLeft[r2] + gainLeft[r3];
    } else {
      a0 = rowRight[r0]; a1 = rowRight[r1]; a2 = rowRight[r2]; a3 = rowRight[r3];
      gain = gainRight[r0] + gainRight[r1] + gainRight[r2] + gainRight[r3];
    }
  } else {
    transpose(r0, r1, r2, r3);
    const c0 = t0, c1 = t1, c2 = t2, c3 = t3;
    let m0 = 0, m1 = 0, m2 = 0, m3 = 0;
    if (dir == 0) {
      m0 = rowLeft[c0]; m1 = rowLeft[c1]; m2 = rowLeft[c2]; m3 = rowLeft[c3];
      gain = gainLeft[c0] + gainLeft[c1] + gainLeft[c2] + gainLeft[c3];
    } else {
      m0 = rowRight[c0]; m1 = rowRight[c1]; m2 = rowRight[c2]; m3 = rowRight[c3];
      gain = gainRight[c0] + gainRight[c1] + gainRight[c2] + gainRight[c3];
    }
    transpose(m0, m1, m2, m3);
    a0 = t0; a1 = t1; a2 = t2; a3 = t3;
  }
  if (a0 == r0 && a1 == r1 && a2 == r2 && a3 == r3) return -1.0;
  t0 = a0; t1 = a1; t2 = a2; t3 = a3;
  return gain;
}

@inline function evalRows(r0: i32, r1: i32, r2: i32, r3: i32): f32 {
  return lineScore[r0] + lineScore[r1] + lineScore[r2] + lineScore[r3];
}

@inline function evalBoard(r0: i32, r1: i32, r2: i32, r3: i32): f32 {
  const rows = evalRows(r0, r1, r2, r3);
  transpose(r0, r1, r2, r3);
  let score = rows + lineScore[t0] + lineScore[t1] + lineScore[t2] + lineScore[t3];
  if (wDup != 0.0) score += dupBonus(r0, r1, r2, r3);
  return score;
}

@inline function hash4(r0: i32, r1: i32, r2: i32, r3: i32): i32 {
  let h: i32 = r0 * 73856093;
  h ^= r1 * 19349663;
  h ^= r2 * 83492791;
  h ^= r3 * 50331653;
  h = h ^ (h >> 13);
  return h;
}

// ------------------------------------------------------------- formation rule
//
// The native engine prunes with a rule that has no equivalent anywhere else: it
// describes the layout of the largest tiles as one of 24 patterns and skips any
// move that leaves the cells of that pattern without a large tile. It is a
// branching-factor shortcut rather than a positional score - the tree simply
// stops expanding in directions that break the layout, which is what frees the
// plies the desktop build spends. Ported here bit for bit so the browser plays
// the same tree the desktop build plays; `setFormation(0)` turns it off for A/B.
//
// A formation is four masks. `even`/`odd` mark the cells that must still hold a
// tile of at least `cutoff`; `addend` is the SWAR constant that tests that in one
// 64-bit add per lane parity; `layout` is the large-tile set the masks were built
// for, and is what makes the cheap "has anything large moved?" refresh possible.

const MIN_RANK: i32 = 9;
const FM_SLOTS: i32 = 26;          // one formation per remaining depth, DFS-safe
const FM_SCRATCH: i32 = 25;        // the root's own formation
let fmEven: StaticArray<i64> = new StaticArray<i64>(FM_SLOTS);
let fmOdd: StaticArray<i64> = new StaticArray<i64>(FM_SLOTS);
let fmAddend: StaticArray<i64> = new StaticArray<i64>(FM_SLOTS);
let fmLayout: StaticArray<i64> = new StaticArray<i64>(FM_SLOTS);
let formationOn: bool = true;

export function setFormation(on: i32): void { formationOn = on != 0; }

@inline function pack2(hi: i32, lo: i32): i64 {
  return (i64(hi) << 32) | (i64(lo) & 0xFFFFFFFF);
}

const FM_LANES: i64 = pack2(0x0F0F0F0F, 0x0F0F0F0F);
const FM_ONES: i64 = pack2(0x01010101, 0x01010101);
const FM_GUARD: i64 = pack2(0x80808080, 0x80808080);

// The 24 layouts, exactly the native table.
let FM_PATTERNS: StaticArray<i64> = new StaticArray<i64>(24);
function initPatterns(): void {
  FM_PATTERNS[0] = pack2(0x00000000, 0xff00fff0);
  FM_PATTERNS[1] = pack2(0x0fff00ff, 0x00000000);
  FM_PATTERNS[2] = pack2(0x0000000f, 0x00ff00ff);
  FM_PATTERNS[3] = pack2(0xff00ff00, 0xf0000000);
  FM_PATTERNS[4] = pack2(0xfff0ff00, 0x00000000);
  FM_PATTERNS[5] = pack2(0x00ff00ff, 0x000f0000);
  FM_PATTERNS[6] = pack2(0x0000f000, 0xff00ff00);
  FM_PATTERNS[7] = pack2(0x00000000, 0x00ff0fff);
  FM_PATTERNS[8] = pack2(0xff00ff00, 0x00000000);
  FM_PATTERNS[9] = pack2(0x00ff00ff, 0x00000000);
  FM_PATTERNS[10] = pack2(0x00000000, 0xff00ff00);
  FM_PATTERNS[11] = pack2(0x00000000, 0x00ff00ff);
  FM_PATTERNS[12] = pack2(0xff00f000, 0x00000000);
  FM_PATTERNS[13] = pack2(0x00ff000f, 0x00000000);
  FM_PATTERNS[14] = pack2(0x00000000, 0xf000ff00);
  FM_PATTERNS[15] = pack2(0x00000000, 0x000f00ff);
  FM_PATTERNS[16] = pack2(0xff000000, 0x00000000);
  FM_PATTERNS[17] = pack2(0x000f000f, 0x00000000);
  FM_PATTERNS[18] = pack2(0x00000000, 0xf000f000);
  FM_PATTERNS[19] = pack2(0x00000000, 0x000000ff);
  FM_PATTERNS[20] = pack2(0x00000000, 0x0000ff00);
  FM_PATTERNS[21] = pack2(0x00ff0000, 0x00000000);
  FM_PATTERNS[22] = pack2(0x00000000, 0x000f000f);
  FM_PATTERNS[23] = pack2(0xf000f000, 0x00000000);
}

// SWAR "which cells hold at least `rank`": one add per lane parity, then the
// guard bit is read back as 0/1 per cell. Returns a 16-bit cell mask.
@inline function atLeast(board: i64, rank: i32): i64 {
  const evens = board & FM_LANES;
  const odds = (board >> 4) & FM_LANES;
  const addend = i64(0x80 - rank) * FM_ONES;
  const evenHit = (evens + addend) & FM_GUARD;
  const oddHit = (odds + addend) & FM_GUARD;
  const evenCells = (evenHit >> 3) - (evenHit >> 7);
  const oddCells = (oddHit >> 3) - (oddHit >> 7);
  return evenCells | (oddCells << 4);
}

@inline function largeTiles(board: i64): i64 {
  return board & atLeast(board, MIN_RANK);
}

// True when every cell the masks mark still holds a large tile.
@inline function intactAt(slot: i32, board: i64): bool {
  const e = fmEven[slot];
  const o = fmOdd[slot];
  if ((e | o) == 0) return true;
  const add = fmAddend[slot];
  const evens = board & FM_LANES;
  const odds = (board >> 4) & FM_LANES;
  return ((evens + add) & e) == e && ((odds + add) & o) == o;
}

@inline function ctz32(v: i32): i32 {
  let n = 0;
  let x = v;
  if (x == 0) return 32;
  while ((x & 1) == 0) { x >>= 1; n += 1; }
  return n;
}

@inline function maskedValue(board: i64, cells: i64): i64 {
  let masked = board & cells;
  let total: i64 = 0;
  for (let i = 0; i < 16; i += 1) {
    const tile = i32(masked & 0xF);
    masked >>= 4;
    if (tile != 0) total += i64(1) << i64(tile);
  }
  return total;
}

// Rebuilds the formation for `board` into `slot`.
function formGet(board: i64, slot: i32): void {
  const layout = largeTiles(board);
  fmEven[slot] = 0;
  fmOdd[slot] = 0;
  fmAddend[slot] = 0;
  fmLayout[slot] = layout;

  let present: i32 = 0;
  let repeated: i32 = 0;
  for (let i = 0; i < 16; i += 1) {
    const tile = i32((board >> i64(i * 4)) & 0xF);
    if (tile < MIN_RANK) continue;
    const bit = 1 << tile;
    repeated |= present & bit;
    present |= bit;
  }
  if (present == 0) return;

  let cutoff = ctz32(present) + 1;
  if (cutoff > 15) cutoff = 15;
  // A repeated rank above the cutoff means the pattern cannot be expressed as a
  // set of large-tile cells, so no rule applies to this board.
  if ((repeated >> cutoff) != 0) return;

  const big = atLeast(board, cutoff);
  const addend = i64(0x80 - cutoff) * FM_ONES;
  let bestValue: i64 = 0;
  let bestCells: i64 = 0;
  for (let k = 0; k < 24; k += 1) {
    const cells = FM_PATTERNS[k];
    if ((big & cells) != cells) continue;
    const value = maskedValue(board, cells);
    if (value <= bestValue) continue;
    bestValue = value;
    bestCells = cells;
  }
  if (bestCells == 0) return;
  fmEven[slot] = (bestCells & FM_ONES) << 7;
  fmOdd[slot] = ((bestCells >> 4) & FM_ONES) << 7;
  fmAddend[slot] = addend;
}

// The parent's formation still describes this board as long as no large tile
// moved, which a spawn never does - so this is the cheap path in the inner loop.
@inline function formUpdate(board: i64, slot: i32): void {
  const layout = largeTiles(board);
  const ps = slot + 1;
  if (ps < FM_SLOTS && fmLayout[ps] == layout) {
    fmEven[slot] = fmEven[ps];
    fmOdd[slot] = fmOdd[ps];
    fmAddend[slot] = fmAddend[ps];
    fmLayout[slot] = layout;
    return;
  }
  formGet(board, slot);
}

// The root gate: a direction that breaks the layout is not considered at all,
// unless every direction breaks it (then the rule has nothing to say).
function rootDirAllowed(r0: i32, r1: i32, r2: i32, r3: i32, dir: i32, moved: i64): bool {
  if (!formationOn) return true;
  formGet(pack4(r0, r1, r2, r3), FM_SCRATCH);
  let anyIntact = false;
  for (let k = 0; k < 4; k += 1) {
    if (k == dir) continue;
    if (applyMove(r0, r1, r2, r3, k) < 0) continue;
    if (intactAt(FM_SCRATCH, pack4(t0, t1, t2, t3))) { anyIntact = true; break; }
  }
  if (!anyIntact) return true;
  return intactAt(FM_SCRATCH, moved);
}

// ---------------------------------------------------------------- search

function maxNode(r0: i32, r1: i32, r2: i32, r3: i32, depth: i32): f32 {
  nodes += 1;
  let best: f32 = 0;
  const slot = depth < 0 ? 0 : depth > FM_SLOTS - 3 ? FM_SLOTS - 3 : depth;
  for (let d = 0; d < 4; ++d) {
    const g = applyMove(r0, r1, r2, r3, d);
    if (g < 0) continue;
    // The formation rule lives here and nowhere else: a move that leaves a cell
    // of the large-tile pattern without a large tile is not expanded at all.
    if (formationOn && !intactAt(slot, pack4(t0, t1, t2, t3))) continue;
    const v = expectNode(t0, t1, t2, t3, depth - 1);
    if (v > best) best = v;
  }
  return best;
}

function expectNode(r0: i32, r1: i32, r2: i32, r3: i32, depth: i32): f32 {
  nodes += 1;
  if (depth <= 0) return evalBoard(r0, r1, r2, r3);

  const h = hash4(r0, r1, r2, r3);
  const slot = h & ttMask;
  if (ttDep[slot] >= depth && ttKey[slot] == h) return ttVal[slot];

  // Count empty cells and the spawn weights.
  let n = 0;
  let mask: i32 = 0;
  if ((r0 & 0xF) == 0) { mask |= 1; n += 1; }
  if ((r0 & 0xF0) == 0) { mask |= 2; n += 1; }
  if ((r0 & 0xF00) == 0) { mask |= 4; n += 1; }
  if ((r0 & 0xF000) == 0) { mask |= 8; n += 1; }
  if ((r1 & 0xF) == 0) { mask |= 16; n += 1; }
  if ((r1 & 0xF0) == 0) { mask |= 32; n += 1; }
  if ((r1 & 0xF00) == 0) { mask |= 64; n += 1; }
  if ((r1 & 0xF000) == 0) { mask |= 128; n += 1; }
  if ((r2 & 0xF) == 0) { mask |= 256; n += 1; }
  if ((r2 & 0xF0) == 0) { mask |= 512; n += 1; }
  if ((r2 & 0xF00) == 0) { mask |= 1024; n += 1; }
  if ((r2 & 0xF000) == 0) { mask |= 2048; n += 1; }
  if ((r3 & 0xF) == 0) { mask |= 4096; n += 1; }
  if ((r3 & 0xF0) == 0) { mask |= 8192; n += 1; }
  if ((r3 & 0xF00) == 0) { mask |= 16384; n += 1; }
  if ((r3 & 0xF000) == 0) { mask |= 32768; n += 1; }

  if (n == 0) return evalBoard(r0, r1, r2, r3);

  if (formationOn) {
    const slot = depth > FM_SLOTS - 3 ? FM_SLOTS - 3 : depth;
    formUpdate(pack4(r0, r1, r2, r3), slot);
  }

  const w2: f32 = 0.9 / f32(n);
  const w4: f32 = 0.1 / f32(n);
  // At the last expansion layer the 4-spawn child is the dominant share of the
  // leaf cost and carries only 10% of the probability, so dropping it roughly
  // halves the node count for a small accuracy loss. Off by default: whether
  // that trade pays is a decision for the pool, not something to assume here.
  const skip4 = depth <= pruneDepth;
  let score: f32 = 0;
  let bit: i32 = 1;
  for (let cell = 0; cell < 16; ++cell) {
    if ((mask & bit) != 0) {
      const row = cell >> 2;
      const shift = (cell & 3) * 4;
      let a0 = r0, a1 = r1, a2 = r2, a3 = r3;
      if (row == 0) a0 |= 1 << shift;
      else if (row == 1) a1 |= 1 << shift;
      else if (row == 2) a2 |= 1 << shift;
      else a3 |= 1 << shift;
      score += w2 * maxNode(a0, a1, a2, a3, depth);

      if (!skip4) {
        if (row == 0) a0 = r0 | (2 << shift);
        else if (row == 1) a1 = r1 | (2 << shift);
        else if (row == 2) a2 = r2 | (2 << shift);
        else a3 = r3 | (2 << shift);
        score += w4 * maxNode(a0, a1, a2, a3, depth);
      }
    }
    bit <<= 1;
  }

  ttKey[slot] = h;
  ttVal[slot] = score;
  ttDep[slot] = depth;
  return score;
}

// Value of one root direction, restricted to the spawn cell with index `shard`.
// Summing the shards of a direction reproduces the whole root chance node.
export function scoreShard(r0: i32, r1: i32, r2: i32, r3: i32,
                           dir: i32, shard: i32, nShard: i32, depth: i32): f32 {
  const g = applyMove(r0, r1, r2, r3, dir);
  if (g < 0) return -1e30;
  const b0 = t0, b1 = t1, b2 = t2, b3 = t3;
  const moved = pack4(b0, b1, b2, b3);
  if (!rootDirAllowed(r0, r1, r2, r3, dir, moved)) return -1e30;
  if (formationOn) formGet(moved, depth > FM_SLOTS - 3 ? FM_SLOTS - 3 : depth);
  const w2: f32 = 0.9 / f32(nShard);
  const w4: f32 = 0.1 / f32(nShard);
  let seen = 0;
  let bit: i32 = 1;
  for (let cell = 0; cell < 16; ++cell) {
    const row = cell >> 2;
    const shift = (cell & 3) * 4;
    let empty = false;
    if (row == 0) empty = (b0 & (0xF << shift)) == 0;
    else if (row == 1) empty = (b1 & (0xF << shift)) == 0;
    else if (row == 2) empty = (b2 & (0xF << shift)) == 0;
    else empty = (b3 & (0xF << shift)) == 0;
    if (!empty) continue;
    if (seen == shard) {
      let a0 = b0, a1 = b1, a2 = b2, a3 = b3;
      if (row == 0) a0 |= 1 << shift;
      else if (row == 1) a1 |= 1 << shift;
      else if (row == 2) a2 |= 1 << shift;
      else a3 |= 1 << shift;
      let v = w2 * maxNode(a0, a1, a2, a3, depth);

      a0 = b0; a1 = b1; a2 = b2; a3 = b3;
      if (row == 0) a0 |= 2 << shift;
      else if (row == 1) a1 |= 2 << shift;
      else if (row == 2) a2 |= 2 << shift;
      else a3 |= 2 << shift;
      v += w4 * maxNode(a0, a1, a2, a3, depth);
      return v;
    }
    seen += 1;
    bit <<= 1;
  }
  return -1e30;
}

// Applies a move and returns the score gained (-1 when the move does nothing).
// The resulting rows are read back with outR0..outR3.
export function doMove(r0: i32, r1: i32, r2: i32, r3: i32, dir: i32): f32 {
  return applyMove(r0, r1, r2, r3, dir);
}

export function outR0(): i32 { return t0; }
export function outR1(): i32 { return t1; }
export function outR2(): i32 { return t2; }
export function outR3(): i32 { return t3; }

// A quarter of a shard: one move out of one spawn outcome, unweighted.
//
// The root needs max over moves anyway, so each of those moves can be a task of
// its own. That is what keeps the pool busy: a single shard is up to 0.24 s at
// depth 5, which becomes the whole move's latency once it is the last task.
// `move` 0-3 is the two-tile spawn with that move, 4-7 the four-tile spawn.
export function scoreCellMove(r0: i32, r1: i32, r2: i32, r3: i32,
                              dir: i32, shard: i32, nShard: i32,
                              move: i32, depth: i32): f32 {
  const g = applyMove(r0, r1, r2, r3, dir);
  if (g < 0) return -1e30;
  const b0 = t0, b1 = t1, b2 = t2, b3 = t3;
  const dep = depth < 1 ? 1 : depth > FM_SLOTS - 3 ? FM_SLOTS - 3 : depth;
  const moved = pack4(b0, b1, b2, b3);
  if (!rootDirAllowed(r0, r1, r2, r3, dir, moved)) return -1e30;
  if (formationOn) formGet(moved, dep);
  const tile: i32 = move < 4 ? 1 : 2;
  const dir2: i32 = move & 3;
  let seen = 0;
  for (let cell = 0; cell < 16; ++cell) {
    const row = cell >> 2;
    const shift = (cell & 3) * 4;
    let empty = false;
    if (row == 0) empty = (b0 & (0xF << shift)) == 0;
    else if (row == 1) empty = (b1 & (0xF << shift)) == 0;
    else if (row == 2) empty = (b2 & (0xF << shift)) == 0;
    else empty = (b3 & (0xF << shift)) == 0;
    if (!empty) continue;
    if (seen == shard) {
      let a0 = b0, a1 = b1, a2 = b2, a3 = b3;
      if (row == 0) a0 |= tile << shift;
      else if (row == 1) a1 |= tile << shift;
      else if (row == 2) a2 |= tile << shift;
      else a3 |= tile << shift;
      if (applyMove(a0, a1, a2, a3, dir2) < 0) return -1e30;
      if (formationOn && !intactAt(dep, pack4(t0, t1, t2, t3))) return -1e30;
      return expectNode(t0, t1, t2, t3, dep - 1);
    }
    seen += 1;
  }
  return -1e30;
}

// One spawn outcome for one root direction: max over the four replies.
// Four of these replace eight scoreCellMove tasks, halving the worker
// round-trips while keeping every worker busy on early moves.
export function scoreCellSpawn(r0: i32, r1: i32, r2: i32, r3: i32,
                               dir: i32, shard: i32, nShard: i32,
                               tile: i32, depth: i32): f32 {
  const g = applyMove(r0, r1, r2, r3, dir);
  if (g < 0) return -1e30;
  const b0 = t0, b1 = t1, b2 = t2, b3 = t3;
  const dep = depth < 1 ? 1 : depth > FM_SLOTS - 3 ? FM_SLOTS - 3 : depth;
  const moved = pack4(b0, b1, b2, b3);
  if (!rootDirAllowed(r0, r1, r2, r3, dir, moved)) return -1e30;
  if (formationOn) formGet(moved, dep);
  let seen = 0;
  for (let cell = 0; cell < 16; ++cell) {
    const row = cell >> 2;
    const shift = (cell & 3) * 4;
    let empty = false;
    if (row == 0) empty = (b0 & (0xF << shift)) == 0;
    else if (row == 1) empty = (b1 & (0xF << shift)) == 0;
    else if (row == 2) empty = (b2 & (0xF << shift)) == 0;
    else empty = (b3 & (0xF << shift)) == 0;
    if (!empty) continue;
    if (seen == shard) {
      let a0 = b0, a1 = b1, a2 = b2, a3 = b3;
      if (row == 0) a0 |= tile << shift;
      else if (row == 1) a1 |= tile << shift;
      else if (row == 2) a2 |= tile << shift;
      else a3 |= tile << shift;
      // The spawn cannot move a large tile, so the formation above still
      // describes this board; the max over moves - and the rule - happen here.
      return maxNode(a0, a1, a2, a3, dep);
    }
    seen += 1;
  }
  return -1e30;
}

// Number of empty cells after a move (0 = illegal).
export function freeAfterMove(r0: i32, r1: i32, r2: i32, r3: i32, dir: i32): i32 {
  const g = applyMove(r0, r1, r2, r3, dir);
  if (g < 0) return 0;
  let n = 0;
  if ((t0 & 0xF) == 0) n += 1;
  if ((t0 & 0xF0) == 0) n += 1;
  if ((t0 & 0xF00) == 0) n += 1;
  if ((t0 & 0xF000) == 0) n += 1;
  if ((t1 & 0xF) == 0) n += 1;
  if ((t1 & 0xF0) == 0) n += 1;
  if ((t1 & 0xF00) == 0) n += 1;
  if ((t1 & 0xF000) == 0) n += 1;
  if ((t2 & 0xF) == 0) n += 1;
  if ((t2 & 0xF0) == 0) n += 1;
  if ((t2 & 0xF00) == 0) n += 1;
  if ((t2 & 0xF000) == 0) n += 1;
  if ((t3 & 0xF) == 0) n += 1;
  if ((t3 & 0xF0) == 0) n += 1;
  if ((t3 & 0xF00) == 0) n += 1;
  if ((t3 & 0xF000) == 0) n += 1;
  return n;
}

// ---------------------------------------------------------------- depth probe
//
// How many plies a position can afford is decided by how fast the tree of
// *distinct* boards grows, not by how many cells are empty: six free cells in a
// tidy chain collapse into far fewer reachable boards than six free cells
// scattered around the grid. The probe measures that growth directly with a
// breadth-first expansion that deduplicates by board, then reports the last
// layer that fitted inside `budget` boards.
//
// This is the same idea as the native build's depth probe, with one deliberate
// difference: the native probe also filters children through the formation
// rule, which has no equivalent here, so the browser probe sees slightly more
// children and therefore asks for a slightly shallower depth. That bias is
// conservative - it errs towards a move that finishes in time.

const PROBE_MAX_DEPTH: i32 = 10;
let probeA: StaticArray<i64> = new StaticArray<i64>(0);   // current layer
let probeB: StaticArray<i64> = new StaticArray<i64>(0);   // next layer
let probeSlot: StaticArray<i64> = new StaticArray<i64>(0); // open-addressed set
let probeHalf: i32 = 0;    // boards per layer
let probeSlotMask: i32 = 0;

@inline function pack4(r0: i32, r1: i32, r2: i32, r3: i32): i64 {
  return (i64(r0 & 0xFFFF) << 48) | (i64(r1 & 0xFFFF) << 32)
       | (i64(r2 & 0xFFFF) << 16) | i64(r3 & 0xFFFF);
}

@inline function probeHash(b: i64): i32 {
  let h: i64 = b * 0x9E3779B97F4A7C15;
  h ^= h >> 31;
  h *= 0xBF58476D1CE4E5B9;
  h ^= h >> 27;
  return i32(h & 0x7FFFFFFF);
}

function probeAlloc(half: i32): void {
  probeHalf = half;
  probeA = new StaticArray<i64>(half);
  probeB = new StaticArray<i64>(half);
  // Four slots per board, so the table stays at or below a 0.5 load factor: with
  // two slots a full layer plus its children fills it exactly, and a full table
  // makes the insert below give up and mistake a new board for a duplicate -
  // which silently shrinks every layer and inflates the reported depth.
  let slots: i32 = 16;
  while (slots < half * 4) slots <<= 1;
  probeSlot = new StaticArray<i64>(slots);
  probeSlotMask = slots - 1;
}

// True when `b` was not in the set yet. The empty board is never a child, so
// zero is a safe "free slot" marker and the set needs no separate stamp array.
@inline function probeAdd(b: i64): bool {
  let i: i32 = probeHash(b) & probeSlotMask;
  for (let step = 0; step < 64; step += 1) {
    const k = probeSlot[i];
    if (k == 0) { probeSlot[i] = b; return true; }
    if (k == b) return false;
    i = (i + 1) & probeSlotMask;
  }
  // Table exhausted: counting an unseen board is the safe error here, because
  // under-counting children is what makes a crowded position look cheap.
  return true;
}

@inline function probeClear(): void {
  const slots: i32 = probeSlotMask + 1;
  for (let i = 0; i < slots; i += 1) probeSlot[i] = 0;
}

// Depth in plies that fitted inside `budget` distinct boards, starting from the
// boards this position reaches after one move.
export function probeDepth(r0: i32, r1: i32, r2: i32, r3: i32, budget: i32): i32 {
  let b: i32 = budget;
  if (b < 512) b = 512;
  if (b > 262144) b = 262144;
  const half: i32 = b >> 1;
  if (half < 1) return 0;
  if (probeHalf != half) probeAlloc(half);

  // Seeds: the position after each legal move. A move that changes nothing is
  // not a child, and duplicate seeds are dropped by the set as well.
  probeClear();
  let curLen: i32 = 0;
  for (let d = 0; d < 4; d += 1) {
    const g = applyMove(r0, r1, r2, r3, d);
    if (g < 0) continue;
    const seed = pack4(t0, t1, t2, t3);
    if (probeAdd(seed)) {
      if (curLen == half) break;
      probeA[curLen] = seed;
      curLen += 1;
    }
  }

  let prevLen: i32 = 1;
  let depth: i32 = 0;
  let a: StaticArray<i64> = probeA;
  let next: StaticArray<i64> = probeB;

  while (curLen > 0 && depth < PROBE_MAX_DEPTH) {
    // Predicted size of the next layer. Stopping here is what keeps the probe
    // proportional: without it a single open board would materialise millions
    // of children and cost more than the search it is meant to schedule.
    const est: i64 = (i64(curLen) * i64(curLen)) / i64(prevLen);
    if (est > i64(half) * 2) break;

    probeClear();
    let nextLen: i32 = 0;
    let full: bool = false;

    for (let i = 0; i < curLen; i += 1) {
      const board = a[i];
      if (!probeAdd(board)) continue;   // duplicate inside this layer
      const b0 = i32((board >> 48) & 0xFFFF);
      const b1 = i32((board >> 32) & 0xFFFF);
      const b2 = i32((board >> 16) & 0xFFFF);
      const b3 = i32(board & 0xFFFF);

      for (let cell = 0; cell < 16; cell += 1) {
        const row = cell >> 2;
        const shift = (cell & 3) * 4;
        let empty = false;
        if (row == 0) empty = (b0 & (0xF << shift)) == 0;
        else if (row == 1) empty = (b1 & (0xF << shift)) == 0;
        else if (row == 2) empty = (b2 & (0xF << shift)) == 0;
        else empty = (b3 & (0xF << shift)) == 0;
        if (!empty) continue;

        for (let tile = 1; tile <= 2; tile += 1) {
          let s0 = b0, s1 = b1, s2 = b2, s3 = b3;
          if (row == 0) s0 = b0 | (tile << shift);
          else if (row == 1) s1 = b1 | (tile << shift);
          else if (row == 2) s2 = b2 | (tile << shift);
          else s3 = b3 | (tile << shift);
          for (let d = 0; d < 4; d += 1) {
            if (applyMove(s0, s1, s2, s3, d) < 0) continue;
            const child = pack4(t0, t1, t2, t3);
            if (!probeAdd(child)) continue;
            if (nextLen == half) { full = true; break; }
            next[nextLen] = child;
            nextLen += 1;
          }
          if (full) break;
        }
        if (full) break;
      }
      if (full) break;
    }

    if (full) break;
    const swap: StaticArray<i64> = a; a = next; next = swap;
    prevLen = curLen;
    curLen = nextLen;
    depth += 1;
  }

  probeA = a;
  probeB = next;
  return depth;
}

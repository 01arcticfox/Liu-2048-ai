// 2048 search core - native C++ port of console/solver/Solver4x4.h.
//
// This file IS the browser engine's algorithm. There is no TypeScript / AssemblyScript
// translation layer: every move, evaluation, transposition-table probe, formation
// cut and depth probe is the same C++ code the console build runs, compiled straight
// to wasm32 with clang (zig c++). The JS files only dispatch tasks to workers.
//
// Board layout: one 64-bit word, four 16-bit rows of four 4-bit tile ranks.
// The top row lives in the high 16 bits, matching Solver4x4::encode().
//
// Build:
//   zig c++ -target wasm32-freestanding -O3 -fno-exceptions -fno-rtti \
//     -nostdlib -Wl,--no-entry solver.cpp -o solver.wasm
// (see build.sh / build.bat)

#include <stdint.h>

namespace {

typedef uint8_t  u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

static constexpr u64 MULT_64 = 0xf1357aea2e62a9c5ULL;
static constexpr u64 LANES   = 0x0F0F0F0F0F0F0F0FULL;
static constexpr u64 ONES    = 0x0101010101010101ULL;
static constexpr u64 GUARD   = 0x8080808080808080ULL;
static constexpr u32 LINE_COUNT = 1u << 16;
static constexpr int MIN_RANK   = 9;
static constexpr int TT_MAX_BITS = 18;              // 2^18 * 16B = 4 MB per worker
static constexpr int BFS_HALF_MAX = 1 << 17;        // 2 * 131072 * 8B = 2 MB
static constexpr int FORM_SLOTS   = 32;             // formation cache kept for ABI parity

static constexpr u64 FORMATIONS[24] = {
    0x00000000ff00fff0ULL, 0x0fff00ff00000000ULL, 0x0000000f00ff00ffULL, 0xff00ff00f0000000ULL,
    0xfff0ff0000000000ULL, 0x00ff00ff000f0000ULL, 0x0000f000ff00ff00ULL, 0x0000000000ff0fffULL,
    0xff00ff0000000000ULL, 0x00ff00ff00000000ULL, 0x00000000ff00ff00ULL, 0x0000000000ff00ffULL,
    0xff00f00000000000ULL, 0x00ff000f00000000ULL, 0x00000000f000ff00ULL, 0x00000000000f00ffULL,
    0xff00000000000000ULL, 0x000f000f00000000ULL, 0x00000000f000f000ULL, 0x00000000000000ffULL,
    0x000000000000ff00ULL, 0x00ff000000000000ULL, 0x00000000000f000fULL, 0xf000f00000000000ULL,
};

// ------------------------------------------------------------------ tables

static u32 g_line[LINE_COUNT];        // low 16 bits = slide left, high 16 = slide right
static float g_gainL[LINE_COUNT];     // score earned by sliding a line left
static float g_gainR[LINE_COUNT];     // ... and right
static float g_score[LINE_COUNT];
static float g_powSum[16];
static float g_powMono[16];

static float wEmpty  = 270.0f;
static float wMerges = 700.0f;
static float wMono   = 47.0f;
static float wSum    = 11.0f;
static float wHiMerge = 0.0f;
static int   hiRank = 9;
static float wDup = 0.0f;
static int   dupRank = 9;
static int   pruneDepth = 0;        // keep the 4-spawn at depth <= pruneDepth
static bool  formationOn = true;    // AssemblyScript default; engine.js turns it off

struct Slot {
    u64 key;
    u32 bits;
    u32 depth;                      // 0 = empty
};
static Slot g_tt[1u << TT_MAX_BITS];
static int  ttBits = 17;
static int  ttSize = 1 << 17;

static u64  g_bfsA[BFS_HALF_MAX];
static u64  g_bfsB[BFS_HALF_MAX];
static u64  g_probeSlot[1u << 19];              // open-addressed set, <= 0.5 load
static int  g_probeMask;

static u64  g_nodes = 0;
static u64  g_out = 0;              // result of the last doMove()

// ------------------------------------------------------------------ helpers

static inline int popcount64(u64 x) { return __builtin_popcountll(x); }

static inline u64 transpose(u64 x) {
    u64 b = (x ^ (x >> 12)) & 0x0000f0f00000f0f0ULL;
    x ^= b ^ (b << 12);
    b = (x ^ (x >> 24)) & 0x00000000ff00ff00ULL;
    x ^= b ^ (b << 24);
    return x;
}

static inline u16 reverse16(u16 x) {
    return (u16)((x >> 12) | ((x >> 4) & 0x00f0) | ((x << 4) & 0x0f00) | (x << 12));
}

static inline u64 hashBits(u64 data, int bits) {
    return (data * MULT_64) >> (64 - bits);
}

static inline u64 emptyPos(u64 b) {
    b |= (b >> 2) & 0x3333333333333333ULL;
    b |= (b >> 1);
    return ~b & 0x1111111111111111ULL;
}

static inline u64 encodeRows(u32 r0, u32 r1, u32 r2, u32 r3) {
    return ((u64)(r0 & 0xFFFFu) << 48) | ((u64)(r1 & 0xFFFFu) << 32) |
           ((u64)(r2 & 0xFFFFu) << 16) | (u64)(r3 & 0xFFFFu);
}

// Slide one 4-cell line left. Rank 15 + rank 15 saturates at 15, as in the
// native moveLine(); a 4-bit word cannot hold rank 16.
static void moveLine(u8* line) {
    int furthest = 4;
    bool merged = false;
    for (int i = 3; i >= 0; --i) {
        if (line[i] == 0) continue;
        if (!merged && furthest < 4 && line[i] == line[furthest]) {
            const int r = line[furthest] + 1;
            line[furthest] = (u8)(r < 15 ? r : 15);
            line[i] = 0;
            merged = true;
        } else if (furthest == i + 1) {
            furthest = i;
        } else {
            --furthest;
            line[furthest] = line[i];
            line[i] = 0;
            merged = false;
        }
    }
}

static void buildMoveTable() {
    // The console solver mirrors the board left/right (see kSolverToUi in
    // main.cpp), so its moveLine() compacts toward the HIGH nibble while the
    // web build's rows are not mirrored. Generate both directions here and
    // store them in web order: low 16 bits = toward cell 0 (left), high 16
    // bits = toward cell 3 (right).
    static u16 slideHigh[LINE_COUNT];
    static float gainHigh[LINE_COUNT];
    for (u32 row = 0; row < LINE_COUNT; ++row) {
        u8 cells[4] = {
            (u8)(row & 0xF), (u8)((row >> 4) & 0xF),
            (u8)((row >> 8) & 0xF), (u8)((row >> 12) & 0xF),
        };
        u8 work[4] = { cells[0], cells[1], cells[2], cells[3] };
        moveLine(work);                              // compact toward cell 3
        slideHigh[row] = (u16)(work[0] | (work[1] << 4) | (work[2] << 8) | (work[3] << 12));

        // A merge score is the value of the created tile; tile totals alone
        // cannot give it because 2048 merges conserve the total tile value.
        u8 nz[4];
        int n = 0;
        for (int i = 0; i < 4; ++i) if (cells[i] != 0) nz[n++] = cells[i];
        float gain = 0;
        for (int i = 0; i + 1 < n;) {
            if (nz[i] == nz[i + 1]) {
                gain += (float)(1u << (unsigned)(nz[i] + 1));
                i += 2;
            } else {
                ++i;
            }
        }
        gainHigh[row] = gain;
    }
    for (u32 row = 0; row < LINE_COUNT; ++row) {
        const u16 mirrored = reverse16((u16)row);
        const u16 slideLow = reverse16(slideHigh[mirrored]);
        g_line[row] = (u32)slideLow | ((u32)slideHigh[row] << 16);
        g_gainL[row] = gainHigh[mirrored];
        g_gainR[row] = gainHigh[row];
    }
}

static void buildPowTables() {
    g_powSum[0] = 0; g_powMono[0] = 0;
    for (int r = 1; r < 16; ++r) {
        const float f = (float)r;
        // Native defaults: pow(r, 3.5) = r^3 * sqrt(r), pow(r, 4.0) = r^4.
        // There is no setShape() in the browser ABI, so no general powf is needed.
        g_powSum[r]  = f * f * f * __builtin_sqrtf(f);
        g_powMono[r] = f * f * f * f;
    }
}

static void buildLineScore() {
    for (u32 line = 0; line < LINE_COUNT; ++line) {
        const u8 r0 = (u8)(line & 0xF), r1 = (u8)((line >> 4) & 0xF);
        const u8 r2 = (u8)((line >> 8) & 0xF), r3 = (u8)((line >> 12) & 0xF);
        const u8 cells[4] = { r0, r1, r2, r3 };

        int empty = 0, merges = 0, prev = 0, counter = 0, runRank = 0;
        float hiMerge = 0;
        float sum = 0;
        for (int i = 0; i < 4; ++i) {
            const int rank = cells[i];
            sum += g_powSum[rank];
            if (rank == 0) {
                ++empty;
            } else {
                if (prev == rank) {
                    ++counter;
                } else {
                    if (counter > 0) {
                        merges += 1 + counter;
                        if (runRank >= hiRank) {
                            const int m = (1 + counter) * (runRank - hiRank + 1);
                            hiMerge += (float)m;
                        }
                    }
                    counter = 0;
                    runRank = rank;
                }
                prev = rank;
            }
        }
        if (counter > 0) {
            merges += 1 + counter;
            if (runRank >= hiRank) {
                const int m = (1 + counter) * (runRank - hiRank + 1);
                hiMerge += (float)m;
            }
        }

        float monoLeft = 0, monoRight = 0;
        for (int i = 1; i < 4; ++i) {
            const float l = g_powMono[cells[i - 1]];
            const float r = g_powMono[cells[i]];
            if (cells[i - 1] > cells[i]) monoLeft += l - r;
            else monoRight += r - l;
        }
        const float mono = monoLeft < monoRight ? monoLeft : monoRight;
        g_score[line] = 200000.0f
            + wEmpty * (float)empty
            + wMerges * (float)merges
            - wMono * mono
            - wSum * sum
            + wHiMerge * hiMerge;
    }
}

// ---------------------------------------------------------------- formation

struct Formation {
    u64 even, odd, addend, layout;
};

static Formation getFormation(u64 board);

static inline u64 atLeast(u64 board, int rank) {
    const u64 evens = board & LANES;
    const u64 odds  = (board >> 4) & LANES;
    const u64 addend = (0x80 - (u64)rank) * ONES;
    const u64 eh = (evens + addend) & GUARD;
    const u64 oh = (odds  + addend) & GUARD;
    return ((eh >> 3) - (eh >> 7)) | (((oh >> 3) - (oh >> 7)) << 4);
}

static inline u64 largeTiles(u64 board) {
    return board & atLeast(board, MIN_RANK);
}

static inline bool intact(const Formation& f, u64 board) {
    if ((f.even | f.odd) == 0) return true;
    const u64 evens = board & LANES;
    const u64 odds  = (board >> 4) & LANES;
    return ((evens + f.addend) & f.even) == f.even &&
           ((odds  + f.addend) & f.odd)  == f.odd;
}

static inline Formation updateFormation(const Formation& f, u64 board) {
    const u64 layout = largeTiles(board);
    if (f.layout == layout) return f;
    return getFormation(board);
}

static inline u64 maskedValue(u64 board, u64 cells) {
    u64 masked = board & cells;
    u64 total = 0;
    for (int i = 0; i < 16; ++i) {
        const u64 tile = masked & 0xFULL;
        masked >>= 4;
        total += tile ? (1ULL << tile) : 0ULL;
    }
    return total;
}

// Declared before updateFormation's use; definition mirrors Solver4x4::get().
static Formation getFormation(u64 board) {
    const u64 layout = largeTiles(board);
    const Formation empty{ 0, 0, 0, layout };

    u16 present = 0, repeated = 0;
    u64 data = board;
    for (int i = 0; i < 16; ++i) {
        const u8 tile = (u8)(data & 0xFULL);
        data >>= 4;
        if (tile < MIN_RANK) continue;
        const u16 bit = (u16)(1u << tile);
        repeated |= (u16)(present & bit);
        present |= bit;
    }
    if (present == 0) return empty;

    int cutoff = __builtin_ctz((unsigned)present) + 1;
    if (cutoff > 15) cutoff = 15;
    if ((repeated >> cutoff) != 0) return empty;

    const u64 big = atLeast(board, cutoff);
    const u64 addend = (0x80 - (u64)cutoff) * ONES;
    Formation best = empty;
    u64 bestValue = 0;
    for (u64 cells : FORMATIONS) {
        if ((big & cells) != cells) continue;
        const u64 value = maskedValue(board, cells);
        if (value <= bestValue) continue;
        bestValue = value;
        best = Formation{ (cells & ONES) << 7, ((cells >> 4) & ONES) << 7, addend, layout };
    }
    return best;
}

// ---------------------------------------------------------------- move table

struct Moves { u64 up, right, down, left; };

static inline Moves getMoves(u64 data) {
    const u64 dataT = transpose(data);
    u64 up = 0, right = 0, down = 0, left = 0;
    for (int idx = 0; idx < 4; ++idx) {
        const int src = (3 - idx) * 16;
        const u32 r = g_line[(u16)(data >> src)];
        const u32 c = g_line[(u16)(dataT >> src)];
        left  |= (u64)(r & 0xFFFFu) << src;
        right |= (u64)(r >> 16) << src;
        up    |= (u64)(c >> 16) << src;
        down  |= (u64)(c & 0xFFFFu) << src;
    }
    up = transpose(up);
    down = transpose(down);
    return Moves{ up, right, down, left };
}

// 2048 keeps the total tile value constant on a merge; the score is the sum of
// the newly created tile values, which is exactly the per-line gain table.
static inline float moveGain(u64 board, int dir) {
    const bool vertical = (dir == 0 || dir == 2);
    const bool rightward = (dir == 1 || dir == 2);
    const u64 b = vertical ? transpose(board) : board;
    const float* tbl = rightward ? g_gainR : g_gainL;
    return tbl[(u16)(b >> 0)] + tbl[(u16)(b >> 16)] +
           tbl[(u16)(b >> 32)] + tbl[(u16)(b >> 48)];
}

// Web direction numbering: 0 up, 1 right, 2 down, 3 left.
static inline bool applyMove(u64 board, int dir, u64* out) {
    u64 result;
    if (dir == 1 || dir == 3) {
        const Moves m = getMoves(board);
        result = (dir == 1) ? m.right : m.left;
    } else if (dir == 0) {
        result = getMoves(board).up;
    } else if (dir == 2) {
        result = getMoves(board).down;
    } else {
        return false;
    }
    if (result == board) return false;
    if (out) *out = result;
    return true;
}

// ---------------------------------------------------------------- evaluation

static inline float dupBonus(u64 board) {
    int cnt[16];
    for (int i = 0; i < 16; ++i) cnt[i] = 0;
    for (int i = 0; i < 16; ++i) {
        const int rank = (int)(board & 0xFULL);
        board >>= 4;
        if (rank >= dupRank) ++cnt[rank];
    }
    float bonus = 0;
    for (int r = dupRank; r < 16; ++r)
        if (cnt[r] >= 2) bonus += (float)(cnt[r] * (cnt[r] - 1) / 2) * (float)(r - dupRank + 1);
    return wDup * bonus;
}

static inline float evaluate(u64 board) {
    const u64 bt = transpose(board);
    float score = 0;
    for (int i = 0; i < 4; ++i) {
        const int shift = i * 16;
        score += g_score[(u16)(board >> shift)] + g_score[(u16)(bt >> shift)];
    }
    if (wDup != 0.0f) score += dupBonus(board);
    return score;
}

// ---------------------------------------------------------------- transposition table

static inline u64 keyOf(u64 board) {
    u64 mixed = board * 0xD6E8FEB86659FD93ULL;
    mixed ^= mixed >> 29;
    return mixed ? mixed : 1ULL;
}

static inline bool cacheQuery(u64 board, int depth, float& out) {
    const u64 k = keyOf(board);
    const u32 i = (u32)hashBits(board, ttBits);
    const Slot v = g_tt[i];
    if (v.key != k || v.depth == 0 || v.depth < (u32)depth) return false;
    __builtin_memcpy(&out, &v.bits, 4);
    return true;
}

static inline void cacheInsert(u64 board, int depth, float score) {
    const u64 k = keyOf(board);
    const u32 i = (u32)hashBits(board, ttBits);
    Slot& s = g_tt[i];
    if (s.key == k && s.depth >= (u32)depth) return;
    s.key = k;
    __builtin_memcpy(&s.bits, &score, 4);
    s.depth = (u32)depth;
}

static void clearTTImpl() {
    for (int i = 0; i < ttSize; ++i) g_tt[i].depth = 0;
}

// ---------------------------------------------------------------- expectimax

static float expectNode(u64 board, int depth, const Formation& f, float prob);

static inline float maxNode(u64 board, int depth, const Formation& f, float prob) {
    ++g_nodes;
    const Moves m = getMoves(board);
    const u64 arr[4] = { m.up, m.right, m.down, m.left };
    float best = 0.0f;                       // web build floors an all-blocked node at zero
    for (int k = 0; k < 4; ++k) {
        const u64 nb = arr[k];
        if (nb == board) continue;
        if (formationOn && !intact(f, nb)) continue;
        const float v = expectNode(nb, depth - 1, f, prob);
        if (v > best) best = v;
    }
    return best;
}

static float expectNode(u64 board, int depth, const Formation& f, float prob) {
    ++g_nodes;
    if (depth <= 0) return evaluate(board);

    float cached = 0;
    if (cacheQuery(board, depth, cached)) return cached;

    const u64 mask = emptyPos(board);
    const int total = popcount64(mask);
    if (total == 0) return evaluate(board);
    const float w2 = 0.9f / (float)total;
    const float w4 = 0.1f / (float)total;

    const Formation nf = formationOn ? updateFormation(f, board) : f;
    const bool skip4 = depth <= pruneDepth;
    float score = 0;
    u64 bits = mask;
    while (bits) {
        const u64 tile = bits & (~bits + 1ULL);
        bits ^= tile;
        score += w2 * maxNode(board | tile, depth, nf, prob * w2);
        if (!skip4) score += w4 * maxNode(board | (tile << 1), depth, nf, prob * w4);
    }
    cacheInsert(board, depth, score);
    return score;
}

static bool rootDirAllowed(u64 board, int dir, u64 moved) {
    if (!formationOn) return true;
    const Formation f = getFormation(board);
    bool anyIntact = false;
    for (int d = 0; d < 4; ++d) {
        if (d == dir) continue;
        u64 nb;
        if (!applyMove(board, d, &nb)) continue;
        if (intact(f, nb)) { anyIntact = true; break; }
    }
    if (!anyIntact) return true;
    return intact(f, moved);
}

// The JS side numbers empty cells in row-major order (0 = top-left); the
// bitboard numbers them from the low nibble (0 = bottom-right). Translate the
// shard index so per-task scores match the AssemblyScript ABI exactly.
static inline int emptyCellAt(u64 board, int index) {
    const u64 mask = emptyPos(board);
    int seen = 0;
    for (int j = 0; j < 16; ++j) {
        const int k = (3 - (j >> 2)) * 4 + (j & 3);
        if ((mask & (1ULL << (4 * k))) == 0) continue;
        if (seen == index) return k;
        ++seen;
    }
    return -1;
}

// ---------------------------------------------------------------- depth probe
//
// Native Solver4x4::bfsExpand(): breadth-first growth of distinct boards,
// deduplicated with a two-pass 16-bit radix sort. The formation cut is applied
// to children when it is enabled, exactly as in the desktop build.

static inline u64 probeHash(u64 b) {
    u64 h = b * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 31;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return h;
}

static inline bool probeAdd(u64 b) {
    u32 i = (u32)probeHash(b) & (u32)g_probeMask;
    for (int step = 0; step < 64; ++step) {
        const u64 k = g_probeSlot[i];
        if (k == 0) { g_probeSlot[i] = b; return true; }
        if (k == b) return false;
        i = (i + 1) & (u32)g_probeMask;
    }
    return true;                     // a full table must not under-count children
}

static inline void probeClear() {
    for (int i = 0; i <= g_probeMask; ++i) g_probeSlot[i] = 0;
}

static int probeDepthImpl(u64 board, int budget) {
    int b = budget;
    if (b < 512) b = 512;
    if (b > 262144) b = 262144;
    const int half = b >> 1;
    if (half < 1 || half > BFS_HALF_MAX) return 0;

    int slots = 16;
    while (slots < half * 4) slots <<= 1;
    if (slots > (1 << 19)) slots = 1 << 19;
    g_probeMask = slots - 1;

    const Moves mv = getMoves(board);
    const u64 seeds[4] = { mv.up, mv.right, mv.down, mv.left };
    probeClear();
    int curLen = 0;
    for (int d = 0; d < 4; ++d) {
        if (seeds[d] == board || !probeAdd(seeds[d])) continue;
        if (curLen == half) break;
        g_bfsA[curLen++] = seeds[d];
    }
    if (curLen == 0) return 0;

    u64* cur = g_bfsA;
    u64* nxt = g_bfsB;
    int depth = 0;
    int prevLen = 1;

    while (curLen > 0 && depth < 63) {
        const u64 est = (u64)curLen * (u64)curLen / (u64)prevLen;
        if (est > (u64)half * 2u) break;

        probeClear();

        int nextLen = 0;
        bool full = false;
        for (int i = 0; i < curLen && !full; ++i) {
            const u64 nb = cur[i];
            const Formation f = getFormation(nb);
            u64 bits = emptyPos(nb);
            while (bits && !full) {
                const u64 tile = bits & (~bits + 1ULL);
                bits ^= tile;
                const u64 sp2 = nb | tile;
                const u64 sp4 = nb | (tile << 1);
                const Moves m2 = getMoves(sp2);
                const Moves m4 = getMoves(sp4);
                const u64 a2[4] = { m2.up, m2.right, m2.down, m2.left };
                const u64 a4[4] = { m4.up, m4.right, m4.down, m4.left };
                for (int k = 0; k < 4; ++k) {
                    if (a2[k] != sp2 && (!formationOn || intact(f, a2[k])) && probeAdd(a2[k])) {
                        if (nextLen == half) { full = true; break; }
                        nxt[nextLen++] = a2[k];
                    }
                    if (a4[k] != sp4 && (!formationOn || intact(f, a4[k])) && probeAdd(a4[k])) {
                        if (nextLen == half) { full = true; break; }
                        nxt[nextLen++] = a4[k];
                    }
                }
            }
        }
        if (full) break;

        u64* tmp = cur; cur = nxt; nxt = tmp;
        prevLen = curLen;
        curLen = nextLen;
        ++depth;
    }
    return depth;
}

}  // namespace

// ------------------------------------------------------------------- C ABI

#define EXPORT(name) extern "C" __attribute__((export_name(#name)))

EXPORT(init) void init() {
    buildMoveTable();
    buildPowTables();
    buildLineScore();
    for (int i = 0; i < ttSize; ++i) g_tt[i].depth = 0;
}

EXPORT(setTTBits) void setTTBits(int bits) {
    if (bits < 12) bits = 12;
    if (bits > TT_MAX_BITS) bits = TT_MAX_BITS;
    ttBits = bits;
    ttSize = 1 << bits;
    clearTTImpl();
}

EXPORT(setHiMerge) void setHiMerge(float w, int threshold) {
    wHiMerge = w;
    hiRank = threshold < 1 ? 1 : (threshold > 14 ? 14 : threshold);
    buildLineScore();
}

EXPORT(setDup) void setDup(float w, int threshold) {
    wDup = w;
    dupRank = threshold < 2 ? 2 : (threshold > 14 ? 14 : threshold);
}

EXPORT(setPruneDepth) void setPruneDepth(int n) {
    pruneDepth = n < 0 ? 0 : (n > 8 ? 8 : n);
}

EXPORT(setFormation) void setFormation(int on) { formationOn = on != 0; }

EXPORT(setWeights) void setWeights(float e, float m, float mo, float s) {
    wEmpty = e; wMerges = m; wMono = mo; wSum = s;
    buildLineScore();
}

EXPORT(clearTT) void clearTT() { clearTTImpl(); }

EXPORT(nodeCount) u64 nodeCount() { return g_nodes; }

EXPORT(resetNodes) void resetNodes() { g_nodes = 0; }

EXPORT(doMove) float doMove(u32 r0, u32 r1, u32 r2, u32 r3, int dir) {
    const u64 board = encodeRows(r0, r1, r2, r3);
    u64 after;
    if (!applyMove(board, dir, &after)) return -1.0f;
    g_out = after;
    return moveGain(board, dir);
}

EXPORT(outR0) u32 outR0() { return (u32)(g_out >> 48) & 0xFFFFu; }
EXPORT(outR1) u32 outR1() { return (u32)(g_out >> 32) & 0xFFFFu; }
EXPORT(outR2) u32 outR2() { return (u32)(g_out >> 16) & 0xFFFFu; }
EXPORT(outR3) u32 outR3() { return (u32)(g_out) & 0xFFFFu; }

EXPORT(freeAfterMove) int freeAfterMove(u32 r0, u32 r1, u32 r2, u32 r3, int dir) {
    u64 after;
    if (!applyMove(encodeRows(r0, r1, r2, r3), dir, &after)) return 0;
    return popcount64(emptyPos(after));
}

// Value of one root direction, restricted to spawn cell `shard` of `nShard`.
EXPORT(scoreShard) float scoreShard(u32 r0, u32 r1, u32 r2, u32 r3,
                                    int dir, int shard, int nShard, int depth) {
    if (nShard < 1 || shard < 0 || shard >= nShard || depth < 1) return -1e30f;
    const u64 board = encodeRows(r0, r1, r2, r3);
    u64 moved;
    if (!applyMove(board, dir, &moved)) return -1e30f;
    if (!rootDirAllowed(board, dir, moved)) return -1e30f;

    const Formation f = getFormation(moved);
    const int cell = emptyCellAt(moved, shard);
    if (cell < 0) return -1e30f;
    const u64 tile = 1ULL << (4 * (unsigned)cell);
    const float w2 = 0.9f / (float)nShard;
    const float w4 = 0.1f / (float)nShard;
    // The root chance node always keeps both spawn values; the 4-spawn prune
    // applies below the root only, exactly as in the AssemblyScript build.
    return w2 * maxNode(moved | tile, depth, f, w2) +
           w4 * maxNode(moved | (tile << 1), depth, f, w4);
}

// One (spawn cell, follow-up move) task. move 0-3 = 2-tile spawn with that
// follow-up move, 4-7 = 4-tile spawn.
EXPORT(scoreCellMove) float scoreCellMove(u32 r0, u32 r1, u32 r2, u32 r3,
                                          int dir, int shard, int nShard,
                                          int move, int depth) {
    (void)nShard;
    if (move < 0 || move > 7 || depth < 1) return -1e30f;
    const u64 board = encodeRows(r0, r1, r2, r3);
    u64 moved;
    if (!applyMove(board, dir, &moved)) return -1e30f;
    if (!rootDirAllowed(board, dir, moved)) return -1e30f;

    const int dep = depth > FORM_SLOTS - 3 ? FORM_SLOTS - 3 : depth;
    const Formation f = getFormation(moved);
    const int cell = emptyCellAt(moved, shard);
    if (cell < 0) return -1e30f;
    const u64 base = 1ULL << (4 * (unsigned)cell);
    const u64 spawned = moved | (u64)(move < 4 ? 1 : 2) * base;
    u64 after;
    if (!applyMove(spawned, move & 3, &after)) return -1e30f;
    if (formationOn && !intact(f, after)) return -1e30f;
    return expectNode(after, dep - 1, f, 1.0f);
}

// One spawn outcome for one root direction: max over the four replies.
EXPORT(scoreCellSpawn) float scoreCellSpawn(u32 r0, u32 r1, u32 r2, u32 r3,
                                            int dir, int shard, int nShard,
                                            int tileRank, int depth) {
    (void)nShard;
    if (tileRank < 1 || tileRank > 2 || depth < 1) return -1e30f;
    const u64 board = encodeRows(r0, r1, r2, r3);
    u64 moved;
    if (!applyMove(board, dir, &moved)) return -1e30f;
    if (!rootDirAllowed(board, dir, moved)) return -1e30f;

    const int dep = depth > FORM_SLOTS - 3 ? FORM_SLOTS - 3 : depth;
    const Formation f = getFormation(moved);
    const int cell = emptyCellAt(moved, shard);
    if (cell < 0) return -1e30f;
    const u64 base = 1ULL << (4 * (unsigned)cell);
    return maxNode(moved | (u64)tileRank * base, dep, f, 1.0f);
}

EXPORT(probeDepth) int probeDepth(u32 r0, u32 r1, u32 r2, u32 r3, int budget) {
    return probeDepthImpl(encodeRows(r0, r1, r2, r3), budget);
}

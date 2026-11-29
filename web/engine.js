// Browser search engine: a pool of workers sharing the root chance node.
//
// The root position is cut the same way the desktop build cuts it: one task per
// (direction, spawn cell). Tasks go into one queue, and a worker takes the next
// task as soon as it finishes its own - fixed round-robin assignment leaves the
// tail of a move waiting on one worker while the others sit idle, which is
// exactly the cost that makes a browser build feel slow.
//
// Kept deliberately dependency free: it is loaded by index.html, by the WebView2
// host and by the Node benchmark.

(function (global) {
  const MAX_WORKERS = 16;
  const VERSION = '17';
  const FORM_W = 0, FORM_T = 9;     // original evaluator; 300,9 re-enables the A/B candidate
  const query = typeof location !== 'undefined' ? new URLSearchParams(location.search) : new URLSearchParams();

  let workers = [];
  let core = null;              // main-thread instance, used for board arithmetic
  let wasmModule = null;        // compiled once, then handed to every worker
  let readyPromise = null;
  let ready = false;
  let taskSeq = 0;
  const pending = new Map();     // task id -> callback(value)
  let taskMs = 0;                // sum of worker-reported task durations
  let taskCount = 0;
  const queue = [];              // tasks waiting for a free worker
  let qhead = 0;                 // index of the next task to hand out
  const idle = [];               // worker indices currently free
  const busy = [];
  let liveWorkers = 0;      // workers that reported ready and have not died

  // Depth per move. Two signals decide it.
  //
  // The first is the depth probe in the search core: it expands the tree of
  // distinct boards breadth-first from this position and reports the last layer
  // that fitted inside a board budget. That number is what the native build uses
  // to schedule a move, and it is a far better predictor than a free-cell count,
  // because six empty cells in a tidy chain collapse into far fewer reachable
  // boards than six empty cells scattered over the grid.
  //
  // The second is the measured cost of the move just played. The probe is a
  // static estimate, so it is allowed to be wrong in either direction; the
  // measurement is the truth on this device and can veto one ply (or hand one
  // back). The probe runs on the main thread, so it is recomputed every few
  // moves rather than every move, and a probe that overruns halves its own
  // budget - a 70 ms stutter in the middle of an animation is worse than the
  // extra boards are good.
  let depth = 4;
  const DEPTH_MIN = 3;
  const DEPTH_MAX = 7;

  let depthCap = 6;       // ceiling; ?cap=N lowers it
  let endgameFree = 3;    // ladder fallback: crowding that unlocks six plies
  let deepFree = 3;
  // Off by default: measured against the ladder it asks for three plies where
  // five cost 180 ms, so the ladder owns the decision. `?probe=N` re-enables it.
  let probeBudget = 0;
  let probeEvery = 6;          // moves between probes
  let probeDepth = 0;          // plies that fitted the budget, 0 = no probe yet
  let probeMs = 0;
  let movesToProbe = 0;
  const PROBE_SLOW_MS = 12;
  const PROBE_FLOOR = 1 << 13;
  // Plies from the leaf that still spawn a 4. The last expansion layer carries
  // 10% of the chance-node probability and roughly half of the leaf cost, so
  // dropping it there is a 1.95x speedup for exactly a 0.9 factor on every leaf
  // value - and a constant factor on all leaves cannot reorder root moves.
  // Measured: 108 of 108 sampled positions chose the same move, and the value
  // bias was 10.0% on every one of them. Two plies is a different trade: 93% of
  // moves unchanged, 19% bias, so it is left as a knob (?prune=2) rather than
  // the default.
  let pruneLeaf = 1;

  // Cost guard. It only ever drops a ply: one ply costs an order of magnitude
  // more than the previous one in this build, so a move that happened to be
  // cheap says nothing about the next depth being affordable. The probe is the
  // only thing allowed to ask for more.
  let costGuard = 0;
  // Five plies cost a few hundred milliseconds here whatever the position looks
  // like, so the guard has to be set against that floor rather than against a
  // target that only a native build could hit. It demotes on genuine outliers
  // (a sparse board can still quadruple the cost) and reclaims the ply once the
  // move comes back under the floor.
  const SLOW_MS = 800;
  const FAST_MS = 200;

  const qCapRaw = query.get('cap');
  const qFreeRaw = query.get('endfree');
  const qDeepRaw = query.get('deepfree');
  const qProbeRaw = query.get('probe');
  const qEveryRaw = query.get('probeevery');
  if (qCapRaw !== null) depthCap = Math.max(DEPTH_MIN, Math.min(Number(qCapRaw) | 0, DEPTH_MAX));
  if (qFreeRaw !== null) endgameFree = Math.max(0, Math.min(Number(qFreeRaw) | 0, 15));
  if (qDeepRaw !== null) deepFree = Math.max(0, Math.min(Number(qDeepRaw) | 0, 15));
  if (qProbeRaw !== null) probeBudget = Math.max(0, Math.min(Number(qProbeRaw) | 0, 262144));
  if (qEveryRaw !== null) probeEvery = Math.max(1, Math.min(Number(qEveryRaw) | 0, 40));
  const qPruneRaw = query.get('prune');
  if (qPruneRaw !== null) pruneLeaf = Math.max(0, Math.min(Number(qPruneRaw) | 0, 6));

  const forcedDepth = Number(query.get('depth') || 0);
  if (forcedDepth > 0) depth = Math.max(DEPTH_MIN, Math.min(DEPTH_MAX, forcedDepth | 0));

  function workerCount() {
    const forced = Number(query.get('workers') || 0);
    if (forced > 0) return Math.max(1, Math.min(forced, MAX_WORKERS));
    // hardwareConcurrency reports logical CPUs, so a 8-core/16-thread laptop
    // asks for sixteen workers. Sixteen searches on eight cores do not finish a
    // move sooner: they queue behind each other on the same execution units,
    // evict each other's transposition tables out of L2, and pay double the
    // message traffic. Halving above four logical CPUs is the cheap
    // approximation of the physical core count.
    const hw = navigator.hardwareConcurrency || 4;
    const cores = hw < 8 ? hw : Math.round(hw / 2);
    return Math.max(1, Math.min(cores, MAX_WORKERS));
  }

  // Hands the next queued task to every worker that is free. Called when tasks
  // are queued and again whenever a worker reports back. The head index is
  // advanced instead of shifting the array: a move queues a hundred-odd tasks
  // and every shift would move the whole tail.
  function pump() {
    while (idle.length > 0 && qhead < queue.length) {
      const idx = idle.pop();
      const job = queue[qhead];
      queue[qhead++] = null;
      busy[idx] = 1;
      workers[idx].postMessage(job.msg);
    }
    if (qhead === queue.length) {
      queue.length = 0;
      qhead = 0;
    }
  }

  let onWorkerFailed = null;

  function spawnWorker(idx) {
    const w = new Worker('ai-worker.js?v=' + VERSION);
    w.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'ready' || m.type === 'cleared') return;
      if (m.type === 'failed') {
        // A worker that cannot start must not hold the pool hostage: init()
        // waits for every worker, so one broken instance used to leave the page
        // on the single-threaded fallback for the whole session.
        console.error('worker failed:', m.error);
        if (global.LiuEngine) {
          global.LiuEngine.lastError = m.error;
          global.LiuEngine.failedWorkers = (global.LiuEngine.failedWorkers || 0) + 1;
        }
        if (onWorkerFailed) onWorkerFailed();
        return;
      }
      if (m.type === 'result') {
        taskMs += m.t || 0;
        taskCount += 1;
        const cb = pending.get(m.id);
        if (cb) {
          pending.delete(m.id);
          cb(m.v);
        }
        busy[idx] = 0;
        idle.push(idx);
        pump();
      }
    };
    return w;
  }

  async function initCore() {
    if (core) return core;
    const res = await fetch('wasm/solver.wasm?v=' + VERSION);
    const bytes = await res.arrayBuffer();
    // Compile once here and post the module to the workers: compiling the same
    // 13 KB module in eight workers costs more than the first few moves.
    wasmModule = await WebAssembly.compile(bytes);
    const instance = await WebAssembly.instantiate(wasmModule, {
      env: { abort() { throw new Error('wasm abort'); } },
    });
    core = instance.exports;
    core.init();
    core.setTTBits(ttBits());
    core.setHiMerge(FORM_W, FORM_T);
    if (pruneLeaf && core.setPruneDepth) core.setPruneDepth(pruneLeaf);
    core.clearTT();
    return core;
  }

  // Table size by device. The native build settled on 2^18 entries (4 MB per
  // thread) because that fits in L2 and measured 1.6x faster than a 64 MB table;
  // the browser pool follows the same reasoning. 2^19 removes about 13% of the
  // work but loses the same amount again to cache misses, and costs 6 MB per
  // worker, which a phone cannot spare.
  function ttBits() {
    // 2^17 slots per worker, the size this build has always used. 2^18 was tried
    // and is not measurably faster in the pool (six runs at each size: 20-27 vs
    // 20-21 moves/s, i.e. inside the noise), and it doubles the memory every
    // worker holds. The pool runs one table per worker, so the native build's
    // "bigger table pays" result does not transfer.
    const forced = Number(query.get('tt') || 0);
    if (forced >= 12 && forced <= 21) return forced | 0;
    return 17;
  }

  function init() {
    if (readyPromise) return readyPromise;
    readyPromise = (async () => {
      await initCore();
      return new Promise((resolve) => {
        const n = workerCount();
        let pendingReady = n;
        let settled = false;
        onWorkerFailed = () => {
          if (settled) return;
          pendingReady -= 1;
          if (pendingReady === 0) { settled = true; ready = liveWorkers > 0; resolve(liveWorkers); }
        };
        for (let i = 0; i < n; i++) {
          const w = spawnWorker(i);
          workers.push(w);
          const onReady = (e) => {
            if (e.data && e.data.type === 'ready') {
              w.removeEventListener('message', onReady);
              busy[i] = 0;
              idle.push(i);
              liveWorkers += 1;
              if (--pendingReady === 0) {
                settled = true;
                ready = liveWorkers > 0;
                resolve(liveWorkers);
              } else if (global.LiuEngine) {
                global.LiuEngine.booted = n - pendingReady;
              }
            }
          };
          w.addEventListener('message', onReady);
          w.postMessage({ type: 'init', module: wasmModule, wasm: 'wasm/solver.wasm', ttBits: ttBits(),
                          hiMerge: [FORM_W, FORM_T], prune: pruneLeaf });
        }
      });
    })();
    return readyPromise;
  }

  // Empty cells left after each move; 0 means the direction is illegal.
  function freeCounts(rows) {
    const out = [0, 0, 0, 0];
    for (let d = 0; d < 4; d++) out[d] = core.freeAfterMove(rows[0], rows[1], rows[2], rows[3], d);
    return out;
  }

  // Applies a move: returns {rows, gain} or null when nothing moves.
  function applyMove(rows, dir) {
    const g = core.doMove(rows[0], rows[1], rows[2], rows[3], dir);
    if (g < 0) return null;
    return { rows: [core.outR0(), core.outR1(), core.outR2(), core.outR3()], gain: g };
  }

  // Last-resort path: the same tasks, run on the main thread. Used when the
  // worker pool cannot start (restricted contexts) or is still booting, so the
  // page always plays.
  function evaluateSync(rows, freeCounts, depthNow) {
    const scores = [-Infinity, -Infinity, -Infinity, -Infinity];
    for (let d = 0; d < 4; d++) {
      const n = freeCounts[d] | 0;
      if (n <= 0) continue;
      let sum = 0;
      for (let s = 0; s < n; s++) {
        sum += core.scoreShard(rows[0], rows[1], rows[2], rows[3], d, s, n, depthNow);
      }
      scores[d] = sum;
    }
    return scores;
  }

  // Depth probe: how many plies this position can afford. It runs on the main
  // thread's own core instance, which is idle while the pool searches, so it
  // spends no worker time - only the few milliseconds it holds this thread.
  function runProbe(rows) {
    if (probeBudget <= 0 || !core || typeof core.probeDepth !== 'function') { probeDepth = 0; return; }
    const t0 = performance.now();
    const d = core.probeDepth(rows[0], rows[1], rows[2], rows[3], probeBudget);
    probeMs = performance.now() - t0;
    // It overran: halve the budget for the rest of the game. The depth it asks
    // for barely moves, and a visible stutter costs more than the extra boards.
    if (probeMs > PROBE_SLOW_MS && probeBudget > PROBE_FLOOR) {
      probeBudget = Math.max(PROBE_FLOOR, probeBudget >> 1);
    }
    // One expansion layer is one move plus one spawn, which is what the search
    // calls a ply, so this is a depth and not a count of something else.
    //
    // It is an experiment, not the shipped policy, and it is off by default
    // (`?probe=N` turns it on): the probe counts *distinct* boards while the
    // search pays for *tree* nodes, and in this build those two differ by orders
    // of magnitude, so a budget that is honest about the boards it explores asks
    // for three plies on a position where five cost 180 ms. The measured result
    // is in the README; the knob stays so the claim can be reproduced.
    probeDepth = d > 0 ? d : 0;
  }

  // scores: [up, right, down, left]; freeCounts: same indexing, 0 = illegal.
  async function evaluate(rows, freeCounts) {
    const t0 = performance.now();
    if (!ready) {
      // Boot the pool, but never block the first move on it.
      init();
      // One core cannot afford five plies, but it can afford four: the fallback
      // plays a real game instead of the depth-3 guess it used to make, which
      // stalled around 4096.
      const depthNow = Math.min(Math.max(DEPTH_MIN, depth), 4);
      const scores = evaluateSync(rows, freeCounts, depthNow);
      return { scores, ms: performance.now() - t0, depth: depthNow, pool: 0, fallback: true };
    }

    // Depth for this move, decided before anything is queued, so a move is never
    // dispatched at a depth it cannot afford. The ladder (or the probe, when it
    // is switched on) sets the level; the guard only ever takes a ply away.
    if (!forcedDepth) {
      if (movesToProbe <= 0 || probeDepth === 0) { runProbe(rows); movesToProbe = probeEvery; }
      movesToProbe -= 1;
      let target;
      if (probeDepth > 0) {
        target = probeDepth;
      } else {
        // No probe (a core built before it existed): fall back to the free-cell
        // ladder, reading the widest legal direction rather than the narrowest.
        let wideFree = 0;
        for (let d = 0; d < 4; d++) {
          const n = freeCounts[d] | 0;
          if (n > wideFree) wideFree = n;
        }
        target = wideFree <= deepFree ? 6 : 5;
      }
      depth = Math.min(Math.max(DEPTH_MIN, target - costGuard), depthCap);
    }

    // Longest job first: a direction with more spawn cells has more work, so it
    // enters the queue before the cheaper ones. With a shared queue this keeps
    // the tail short without needing a cost estimate per task.
    const order = [0, 1, 2, 3].filter((d) => (freeCounts[d] | 0) > 0);
    order.sort((a, b) => freeCounts[b] - freeCounts[a]);

    // Eight tasks per spawn cell: two tile values times four moves. A single
    // cell is up to a quarter of a second at depth 5, so this is the level of
    // granularity that lets sixteen workers actually finish together.
    const jobs = [];
    for (const d of order) {
      const n = freeCounts[d] | 0;
      for (let s = 0; s < n; s++) {
        for (let tile = 1; tile <= 2; tile++) jobs.push({ d, s, n, tile });
      }
    }
    const total = jobs.length;
    if (total === 0) return { scores: [-Infinity, -Infinity, -Infinity, -Infinity], ms: 0, depth };

    // One promise and one counter for the whole move instead of a promise per
    // task: a full move is a hundred-odd tasks, and at eight moves a second the
    // per-task bookkeeping was visible on the main thread.
    const values = new Array(total);
    let arrived = 0;
    let settleAll = null;
    const allDone = new Promise((resolve) => { settleAll = resolve; });

    for (let i = 0; i < total; i++) {
      const job = jobs[i];
      const id = ++taskSeq;
      pending.set(id, (v) => {
        values[i] = v;
        if (++arrived === total) settleAll();
      });
      queue.push({
        id,
        msg: {
          type: 'task', id, rows,
          dir: job.d, shard: job.s, nShard: job.n, tile: job.tile, depth,
        },
      });
    }
    pump();

    await allDone;

    const scores = [-Infinity, -Infinity, -Infinity, -Infinity];
    let k = 0;
    for (const d of order) {
      const n = freeCounts[d] | 0;
      let sum = 0;
      for (let s = 0; s < n; s++) {
        let v2 = 0;
        let v4 = 0;
        v2 = values[k++] ?? 0;
        v4 = values[k++] ?? 0;
        // The search core floors an all-blocked max node at zero, so the same
        // floor is applied here rather than propagating the sentinel.
        sum += (0.9 * Math.max(0, v2) + 0.1 * Math.max(0, v4)) / n;
      }
      scores[d] = sum;
    }

    const ms = performance.now() - t0;

    // What the move actually cost on this device. Over budget by a wide margin:
    // drop a ply next time. Comfortably under: hand one back, down to two plies
    // above the probe's estimate. That asymmetry is deliberate - the probe is
    // calibrated on cold tables and therefore reads low, and the measurement is
    // the only signal that knows the tables are warm.
    if (ms > SLOW_MS) costGuard = Math.min(2, costGuard + 1);
    else if (ms < FAST_MS) costGuard = Math.max(0, costGuard - 1);

    return { scores, ms, depth, pool: liveWorkers, probe: probeDepth, probeMs };
  }

  // New-game reset. Each worker owns a private transposition table, so the main
  // thread cannot clear them by touching its own instance. A stale entry is
  // harmless while its tag matches, but a long session accumulates collisions;
  // clearing once per game also puts every game back on the same depth policy.
  function reset() {
    depth = 4;
    costGuard = 0;
    probeDepth = 0;
    probeMs = 0;
    movesToProbe = 0;
    if (core) core.clearTT();
    if (!ready) return Promise.resolve(0);
    let left = workers.length;
    return new Promise((resolve) => {
      const onCleared = (e) => {
        if (!e.data || e.data.type !== 'cleared') return;
        e.target.removeEventListener('message', onCleared);
        if (--left === 0) resolve(workers.length);
      };
      for (const w of workers) {
        w.addEventListener('message', onCleared);
        w.postMessage({ type: 'clearTT' });
      }
    });
  }

  global.LiuEngine = {
    get ready() { return ready; },
    booted: 0,
    lastError: '',
    init,
    reset,
    evaluate,
    freeCounts,
    applyMove,
    get depth() { return depth; },
    set depth(v) { depth = Math.max(DEPTH_MIN, Math.min(DEPTH_MAX, v | 0)); },
    // cap: highest depth the probe (or the fallback ladder) may reach; free /
    // deep: the crowding thresholds the fallback ladder uses.
    setTuning(cap, free, deep) {
      depthCap = Math.max(DEPTH_MIN, Math.min(DEPTH_MAX, cap | 0));
      if (free !== undefined) endgameFree = Math.max(0, Math.min(15, free | 0));
      if (deep !== undefined) deepFree = Math.max(0, Math.min(15, deep | 0));
    },
    get tuning() { return { depthCap, endgameFree, deepFree, costGuard, probeBudget, probeEvery, pruneLeaf }; },
    workerCount,
    stats() {
      return { workers: liveWorkers, idle: idle.length, queued: queue.length - qhead, depth,
               costGuard, taskMs, taskCount, probeDepth, probeMs, probeBudget, probeEvery,
               movesToProbe };
    },
  };
})(typeof self !== 'undefined' ? self : this);

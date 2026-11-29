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
  const VERSION = '16';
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

  // Depth per move. Measured on sixteen workers: depth 4 costs 20-30 ms and
  // depth 5 costs 190-400 ms, because a deeper ply has no table entries yet and
  // therefore pays the full branching factor. The open board therefore plays at
  // four plies, and the ladder below spends the extra plies only where the
  // branch factor has collapsed far enough to make them affordable.
  //
  // The gate reads the *widest* legal direction, not the narrowest. A single
  // crowded lane next to a wide-open board must not buy a ply: the search still
  // pays the open board's branching factor, and that mistake measured p95 502 ms
  // against 58 ms once it was corrected.
  let depth = 4;
  const DEPTH_MIN = 3;
  const DEPTH_MAX = 7;

  let depthCap = 6;       // ceiling; ?cap=N lowers it
  let endgameFree = 3;    // reserved for the query override below
  let deepFree = 3;       // every direction down to this many cells -> six plies

  // Cost guard. A position can look affordable and still overrun - a long game
  // fills the table with entries for other boards, and the first search after a
  // shift has nothing cached. So the measured cost of the previous move is
  // allowed one vote: overrun by a wide margin and the next move drops a ply,
  // run comfortably under budget for a while and it is bought back. Without
  // this a mid-game board can settle at six plies and stop moving altogether.
  let costGuard = 0;
  const SLOW_MS = 700;
  const FAST_MS = 220;

  const qCapRaw = query.get('cap');
  const qFreeRaw = query.get('endfree');
  const qDeepRaw = query.get('deepfree');
  if (qCapRaw !== null) depthCap = Math.max(DEPTH_MIN, Math.min(Number(qCapRaw) | 0, DEPTH_MAX));
  if (qFreeRaw !== null) endgameFree = Math.max(0, Math.min(Number(qFreeRaw) | 0, 15));
  if (qDeepRaw !== null) deepFree = Math.max(0, Math.min(Number(qDeepRaw) | 0, 15));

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
          w.postMessage({ type: 'init', module: wasmModule, wasm: 'wasm/solver.wasm', ttBits: ttBits(), hiMerge: [FORM_W, FORM_T] });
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

    // Previous move overran: give the pool a rung back. Under budget: reclaim it
    // one step at a time. Bounded to two plies so the ladder cannot collapse.
    if (ms > SLOW_MS) costGuard = Math.min(2, costGuard + 1);
    else if (ms < FAST_MS) costGuard = Math.max(0, costGuard - 1);

    // Depth for the next move. The position decides, with the cost guard acting
    // only as a veto: a time-driven controller on its own oscillates between two
    // plies every move, because a table hit can make a deep search look cheap.
    if (!forcedDepth) {
      // Widest legal direction: the search budget is set by the largest tree,
      // so that is the number the ladder has to respect. An illegal direction
      // leaves zero cells and must not count as "crowded".
      let wideFree = 0;
      for (let d = 0; d < 4; d++) {
        const n = freeCounts[d] | 0;
        if (n > wideFree) wideFree = n;
      }
      // A pool of workers buys plies that one thread cannot: five everywhere,
      // six once every direction has collapsed. With no pool the page falls back
      // to four, which is what a single thread can hold at interactive speed.
      let target;
      if (!ready)                                    target = 4;
      else if (wideFree <= deepFree)                 target = 6;
      else                                           target = 5;
      depth = Math.min(Math.max(DEPTH_MIN, target), depthCap);
      depth = Math.max(DEPTH_MIN, depth - costGuard);
    }

    return { scores, ms, depth, pool: liveWorkers };
  }

  // New-game reset. Each worker owns a private transposition table, so the main
  // thread cannot clear them by touching its own instance. A stale entry is
  // harmless while its tag matches, but a long session accumulates collisions;
  // clearing once per game also puts every game back on the same depth policy.
  function reset() {
    depth = 4;
    costGuard = 0;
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
    // cap: highest depth the ladder may reach; free / deep: the crowding
    // thresholds that unlock the five- and six-ply rungs.
    setTuning(cap, free, deep) {
      depthCap = Math.max(DEPTH_MIN, Math.min(DEPTH_MAX, cap | 0));
      if (free !== undefined) endgameFree = Math.max(0, Math.min(15, free | 0));
      if (deep !== undefined) deepFree = Math.max(0, Math.min(15, deep | 0));
    },
    get tuning() { return { depthCap, endgameFree, deepFree, costGuard }; },
    workerCount,
    stats() {
      return { workers: liveWorkers, idle: idle.length, queued: queue.length - qhead, depth,
               costGuard, taskMs, taskCount };
    },
  };
})(typeof self !== 'undefined' ? self : this);

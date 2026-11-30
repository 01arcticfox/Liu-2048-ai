// Browser search engine: a pool of workers sharing the root chance node.
//
// The root position is cut the same way the desktop build cuts it: one task per
// (direction, spawn cell). Tasks go into one queue, and a worker takes the next
// task as soon as it finishes its own - fixed round-robin assignment leaves the
// tail of a move waiting on one worker while the others sit idle, which is
// exactly the cost that makes a browser build feel slow.
//
// The depth policy is the one from the 26 November morning build: one depth per
// move, raised after a cheap move and lowered after an expensive one, so a phone
// and a workstation settle at a depth they can afford. The node-budget ladder is
// still selectable with ?budget=N for measurements, but it is not the default.
//
// Kept deliberately dependency free: it is loaded by index.html, by the WebView2
// host and by the Node benchmark.

(function (global) {
  const MAX_WORKERS = 8;
  const VERSION = '21';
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

  // Depth per move: the 26 November adaptive controller.
  //
  // The browser used to pick the next depth from the measured cost of the last
  // move: cheaper than ~88 ms and it went one ply deeper, slower than ~256 ms
  // and it gave a ply back. A phone and a workstation therefore play at the
  // deepest level their own hardware sustains, without a settings screen. A
  // transposition-table hit makes one move unrealistically cheap, so the depth
  // can oscillate between four and five; that is the price of the policy and the
  // reason the node-budget ladder is still kept behind ?budget=N.
  let depth = 4;                 // depth of the last move, for the HUD
  let adaptiveDepth = 4;         // depth chosen for the next move
  const DEPTH_MIN = 3;
  const DEPTH_MAX = 5;   // the sixth ply measured 4.5 s with this core; the 26th build lived on four and five
  const TARGET_MS = 160;
  let targetMs = TARGET_MS;

  let nodeBudget = 4000000;
  let useBudget = false;         // ?budget=N switches to iterative deepening
  let pruneLeaf = 1;             // plies from the leaf that still spawn a 4
  let formation = 0;             // the large-tile layout branch cut; measured neutral here
  let probeBudget = 0;           // ?probe=N switches to the probe policy
  let probeEvery = 6;
  let probeDepth = 0;
  let probeMs = 0;
  let movesToProbe = 0;
  const PROBE_SLOW_MS = 12;
  const PROBE_FLOOR = 1 << 13;

  const qBudgetRaw = query.get('budget');
  const qProbeRaw = query.get('probe');
  const qEveryRaw = query.get('probeevery');
  const qPruneRaw = query.get('prune');
  const qFormRaw = query.get('form');
  if (qBudgetRaw !== null) { nodeBudget = Math.max(20000, Number(qBudgetRaw) | 0); useBudget = true; }
  if (qProbeRaw !== null) probeBudget = Math.max(0, Math.min(Number(qProbeRaw) | 0, 262144));
  if (qEveryRaw !== null) probeEvery = Math.max(1, Math.min(Number(qEveryRaw) | 0, 40));
  if (qPruneRaw !== null) pruneLeaf = Math.max(0, Math.min(Number(qPruneRaw) | 0, 6));
  if (qFormRaw !== null) formation = Number(qFormRaw) ? 1 : 0;

  const forcedDepth = Number(query.get('depth') || 0);
  if (forcedDepth > 0) {
    depth = Math.max(DEPTH_MIN, Math.min(DEPTH_MAX, forcedDepth | 0));
    adaptiveDepth = depth;
  }

  function workerCount() {
    const forced = Number(query.get('workers') || 0);
    if (forced > 0) return Math.max(1, Math.min(forced, 16));
    // This is the 26 November sizing: one worker per reported core, capped at
    // eight. Android reports its physical cores here, and halving an eight-core
    // phone to four workers was measured 16% slower on an 8-core run. Desktop
    // machines reporting 12-16 logical CPUs are capped at the same eight.
    const hw = navigator.hardwareConcurrency || 4;
    return Math.max(1, Math.min(hw, MAX_WORKERS));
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
          cb(m.v, m.n);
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
    if (core.setFormation) core.setFormation(formation);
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
                          hiMerge: [FORM_W, FORM_T], prune: pruneLeaf,
                          formation });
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

  // One pass over the pool: score all four directions at a fixed depth, and
  // report how many nodes the pass cost. The node count is the currency the
  // depth policy spends.
  function runPass(rows, freeCounts, passDepth) {
    // Longest job first: a direction with more spawn cells has more work, so it
    // enters the queue before the cheaper ones, which keeps the tail short.
    const order = [0, 1, 2, 3].filter((d) => (freeCounts[d] | 0) > 0);
    order.sort((a, b) => freeCounts[b] - freeCounts[a]);

    const jobs = [];
    for (const d of order) {
      const n = freeCounts[d] | 0;
      for (let s = 0; s < n; s++) {
        for (let tile = 1; tile <= 2; tile++) jobs.push({ d, s, n, tile });
      }
    }
    const total = jobs.length;
    if (total === 0) {
      return Promise.resolve({ scores: [-Infinity, -Infinity, -Infinity, -Infinity], nodes: 0 });
    }

    const values = new Array(total);
    const nodeCounts = new Array(total);
    let arrived = 0;
    let settleAll = null;
    const allDone = new Promise((resolve) => { settleAll = resolve; });

    for (let i = 0; i < total; i++) {
      const job = jobs[i];
      const id = ++taskSeq;
      pending.set(id, (v, n) => {
        values[i] = v;
        nodeCounts[i] = n || 0;
        if (++arrived === total) settleAll();
      });
      queue.push({
        id,
        msg: {
          type: 'task', id, rows,
          dir: job.d, shard: job.s, nShard: job.n, tile: job.tile, depth: passDepth,
        },
      });
    }
    pump();

    return allDone.then(() => {
      const scores = [-Infinity, -Infinity, -Infinity, -Infinity];
      let k = 0;
      let nodes = 0;
      for (const d of order) {
        const n = freeCounts[d] | 0;
        let sum = 0;
        for (let s = 0; s < n; s++) {
          const v2 = values[k] ?? 0;
          const v4 = values[k + 1] ?? 0;
          nodes += (nodeCounts[k] || 0) + (nodeCounts[k + 1] || 0);
          k += 2;
          // The search core floors an all-blocked max node at zero, so the same
          // floor is applied here rather than propagating the sentinel.
          sum += (0.9 * Math.max(0, v2) + 0.1 * Math.max(0, v4)) / n;
        }
        scores[d] = sum;
      }
      return { scores, nodes };
    });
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
      const depthNow = Math.min(Math.max(DEPTH_MIN, adaptiveDepth), 4);
      const scores = evaluateSync(rows, freeCounts, depthNow);
      return { scores, ms: performance.now() - t0, depth: depthNow, pool: 0, fallback: true };
    }

    if (forcedDepth) {
      const pass = await runPass(rows, freeCounts, forcedDepth);
      depth = forcedDepth;
      return { scores: pass.scores, ms: performance.now() - t0, depth, nodes: pass.nodes, pool: liveWorkers };
    }

    // The probe policy, kept because it is the desktop build's other mode and it
    // is what `?probe=N` selects. One probe, one pass, no budget.
    if (probeBudget > 0) {
      if (movesToProbe <= 0 || probeDepth === 0) { runProbe(rows); movesToProbe = probeEvery; }
      movesToProbe -= 1;
      const target = Math.max(DEPTH_MIN, Math.min(probeDepth, DEPTH_MAX));
      const pass = await runPass(rows, freeCounts, target);
      depth = target;
      return { scores: pass.scores, ms: performance.now() - t0, depth, nodes: pass.nodes,
               pool: liveWorkers, probe: probeDepth, probeMs };
    }

    // ?budget=N keeps the iterative-deepening ladder for A/B measurements. It is
    // not the shipped default any more: the 26 November adaptive policy above is.
    if (useBudget) {
      let spent = 0;
      let costPrev = 0;
      let costPrev2 = 0;
      let reached = DEPTH_MIN;
      let last = null;
      for (let d = DEPTH_MIN; d <= DEPTH_MAX; d++) {
        if (reached >= DEPTH_MIN + 2 && costPrev > 0 && costPrev2 > 0 && spent * 2 > nodeBudget) {
          const ratio = costPrev / costPrev2;
          const next = costPrev * Math.min(ratio, 32);
          if (spent + next > nodeBudget * 1.02) break;
        }
        const pass = await runPass(rows, freeCounts, d);
        last = pass;
        spent += pass.nodes;
        costPrev2 = costPrev;
        costPrev = pass.nodes;
        reached = d;
        if (spent >= nodeBudget) break;
      }
      depth = reached;
      return { scores: last.scores, ms: performance.now() - t0, depth, nodes: spent, pool: liveWorkers };
    }

    // One pass at the depth chosen for this move. The next depth follows the
    // measured wall time of this one, as it did on 26 November:
    // < 0.55 * target asks for another ply, > 1.6 * target gives one back.
    // The ladder stops at five: the old build could ask for six on a cheap
    // position, and with the current core that single move measured 4.5 s.
    const pass = await runPass(rows, freeCounts, adaptiveDepth);
    const ms = performance.now() - t0;
    depth = adaptiveDepth;
    if (ms > targetMs * 1.6 && adaptiveDepth > DEPTH_MIN) adaptiveDepth -= 1;
    else if (ms < targetMs * 0.55 && adaptiveDepth < DEPTH_MAX) adaptiveDepth += 1;
    return { scores: pass.scores, ms, depth, nodes: pass.nodes, pool: liveWorkers };
  }

  // New-game reset. Each worker owns a private transposition table, so the main
  // thread cannot clear them by touching its own instance. A stale entry is
  // harmless while its tag matches, but a long session accumulates collisions;
  // clearing once per game also puts every game back on the same depth policy.
  function reset() {
    depth = 4;
    adaptiveDepth = 4;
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
    set depth(v) {
      depth = Math.max(DEPTH_MIN, Math.min(DEPTH_MAX, v | 0));
      adaptiveDepth = depth;
    },
    // The strength dial sets how long one move may take on this device. The
    // controller turns that into a depth between three and five; the animation
    // speed dial is independent of it.
    setAdaptiveTarget(ms) {
      targetMs = Math.max(40, Math.min(1000, Number(ms) | 0));
    },
    // Kept for the ?budget=N measurement mode.
    setBudget(nodes) {
      nodeBudget = Math.max(20000, Number(nodes) | 0);
      useBudget = true;
    },
    get tuning() { return { targetMs, adaptiveDepth, useBudget, nodeBudget, probeBudget,
                            probeEvery, pruneLeaf, formation }; },
    workerCount,
    stats() {
      return { workers: liveWorkers, idle: idle.length, queued: queue.length - qhead, depth,
               adaptiveDepth, targetMs, useBudget, nodeBudget, taskMs, taskCount,
               probeDepth, probeMs, probeBudget, probeEvery, movesToProbe };
    },
  };
})(typeof self !== 'undefined' ? self : this);

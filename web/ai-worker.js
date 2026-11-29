// Worker for the browser build: loads the WebAssembly search core and answers
// one (direction, spawn cell) task at a time.
//
// Each worker owns its own instance and therefore its own transposition table,
// which keeps the four root directions independent of each other.

let core = null;

const imports = {
  env: {
    abort() {
      throw new Error('wasm abort');
    },
  },
};

self.onmessage = async (e) => {
  const msg = e.data;

  if (msg.type === 'init') {
    try {
      // The main thread compiles the module once and posts it here, so seven
      // other workers do not repeat the same compilation.
      if (msg.module) {
        core = (await WebAssembly.instantiate(msg.module, imports)).exports;
      } else {
        const res = await fetch(msg.wasm);
        const bytes = await res.arrayBuffer();
        // With a buffer source instantiate resolves to { module, instance }.
        core = (await WebAssembly.instantiate(bytes, imports)).instance.exports;
      }
      core.init();
      // Table size comes from the pool, which sizes it to the device.
      if (msg.ttBits) core.setTTBits(msg.ttBits);
      if (msg.hiMerge) core.setHiMerge(msg.hiMerge[0], msg.hiMerge[1]);
      if (msg.formation !== undefined && core.setFormation) core.setFormation(msg.formation);
      // How many plies from the leaf keep the 4-spawn child. See engine.js:
      // dropping it at the last expansion layer is the cheapest way to buy a ply.
      if (msg.prune && core.setPruneDepth) core.setPruneDepth(msg.prune);
      core.clearTT();
      self.postMessage({ type: 'ready' });
    } catch (err) {
      self.postMessage({ type: 'failed', error: String(err) });
    }
    return;
  }

  if (msg.type === 'clearTT') {
    if (core) core.clearTT();
    self.postMessage({ type: 'cleared' });
    return;
  }

  if (msg.type === 'task') {
    if (!core) return;
    const { id, rows, dir, shard, nShard, move, tile, depth, taskId } = msg;
    const t0 = performance.now();
    // Node count is the only cost signal that transfers between devices: the
    // pool spends a fixed number of nodes per move, and the depth that fits
    // those nodes is whatever it happens to be here.
    core.resetNodes();
    const v = tile
      ? core.scoreCellSpawn(rows[0], rows[1], rows[2], rows[3], dir, shard, nShard, tile, depth)
      : core.scoreCellMove(rows[0], rows[1], rows[2], rows[3], dir, shard, nShard, move, depth);
    // Reported back so the pool can show how much of the wall clock was real
    // work rather than dispatch.
    self.postMessage({ type: 'result', id, v, n: Number(core.nodeCount()), t: performance.now() - t0 });
  }
};

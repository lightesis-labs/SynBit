// Reference service core in Node: binary search of each request in a sorted Int32 table.
// usage: node serve_node.js table.bin queries.bin   -> prints JSON {single_s, workers, multi_s, checksum}
const fs = require("fs");
const os = require("os");
const { Worker, isMainThread, workerData, parentPort } = require("worker_threads");

function search(table, q) {
  let lo = 0, hi = table.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (table[mid] < q) lo = mid + 1; else hi = mid;
  }
  return lo;
}
function run(table, queries, from, to) {
  let sum = 0;
  for (let i = from; i < to; i++) sum = (sum + search(table, queries[i])) >>> 0;
  return sum;
}
if (isMainThread) {
  const load = (p) => { const b = fs.readFileSync(p); return new Int32Array(b.buffer, b.byteOffset, b.length / 4); };
  const t = load(process.argv[2]), q = load(process.argv[3]);
  const shareT = new Int32Array(new SharedArrayBuffer(t.byteLength)); shareT.set(t);
  const shareQ = new Int32Array(new SharedArrayBuffer(q.byteLength)); shareQ.set(q);
  run(shareT, shareQ, 0, 20000); // warm-up
  let s0 = process.hrtime.bigint();
  const checksum = run(shareT, shareQ, 0, q.length);
  const single = Number(process.hrtime.bigint() - s0) / 1e9;
  const workers = os.availableParallelism();
  const per = Math.ceil(q.length / workers);
  s0 = process.hrtime.bigint();
  let done = 0, total = 0;
  for (let w = 0; w < workers; w++) {
    const wk = new Worker(__filename, { workerData: { t: shareT, q: shareQ, from: w * per, to: Math.min(q.length, (w + 1) * per) } });
    wk.on("message", (m) => {
      total = (total + m) >>> 0;
      if (++done === workers) {
        const multi = Number(process.hrtime.bigint() - s0) / 1e9;
        console.log(JSON.stringify({ single_s: single, workers, multi_s: multi, checksum, multi_checksum: total }));
      }
    });
  }
} else {
  const { t, q, from, to } = workerData;
  parentPort.postMessage(run(t, q, from, to));
}

// Node counterpart of synbit-server: GET /?q=<i32> -> answer, one process per core.
// usage: node net_node.js <kernel name> table.bin <processes>
const cluster = require("cluster");
const fs = require("fs");
const http = require("http");

// Same logic as the kernels in net_bench.py.
const kernels = {
  lookup(table, q) {
    let lo = 0, hi = table.length;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (table[mid] < q) lo = mid + 1; else hi = mid;
    }
    return lo;
  },
  nearest(table, q) {
    let best = 0, distance = Infinity;
    for (let j = 0; j < table.length; j++) {
      const d = Math.abs(table[j] - q);
      if (d < distance) { distance = d; best = j; }
    }
    return best;
  },
};

const [, , name, tablePath, processes] = process.argv;
if (cluster.isPrimary) {
  cluster.schedulingPolicy = cluster.SCHED_RR; // the default on Windows is uneven
  let ready = 0;
  for (let i = 0; i < Number(processes); i++) cluster.fork();
  cluster.on("listening", (_, address) => {
    if (++ready === Number(processes)) console.log(`listening on 127.0.0.1:${address.port}`);
  });
  cluster.on("exit", (_, code) => { if (code) process.exit(code); });
} else {
  const bytes = fs.readFileSync(tablePath);
  const table = new Int32Array(new Uint8Array(bytes).buffer);
  const kernel = kernels[name];
  http.createServer((request, response) => {
    const q = Number(request.url.slice("/?q=".length));
    const body = String(kernel(table, q));
    response.writeHead(200, { "Content-Length": body.length });
    response.end(body);
  }).listen(0, "127.0.0.1");
}

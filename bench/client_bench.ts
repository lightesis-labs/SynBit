// Same four modes as bench/client_bench.py, from Node.
//   node bench/client_bench.ts <http://host:port> <queries.bin> <expected.bin> [repeat]
import fs from "node:fs";

import { SynbitServerClient } from "../node/index.ts";

const [url, queriesPath, expectedPath, repeatText = "3"] = process.argv.slice(2);
if (!url || !queriesPath || !expectedPath) throw new Error("usage: client_bench.ts <url> <queries.bin> <expected.bin> [repeat]");

const read = (file: string) => {
  const bytes = fs.readFileSync(file);
  return new Int32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
};
const queries = read(queriesPath);
const expected = read(expectedPath);
const getValues = Math.min(20_000, queries.length);

async function workers(call: (value: number) => Promise<number>, count: number, concurrency: number): Promise<Int32Array> {
  const answers = new Int32Array(count);
  let cursor = 0;
  await Promise.all(
    Array.from({ length: concurrency }, async () => {
      while (cursor < count) {
        const i = cursor++;
        answers[i] = await call(queries[i]);
      }
    }),
  );
  return answers;
}

const modes: Record<string, [number, (client: SynbitServerClient) => Promise<Int32Array>]> = {
  "one GET per value (64 sockets)": [getValues, (c) => workers(async (q) => Number(await c.query(q)), getValues, 64)],
  "submit(), 1024 promises": [queries.length, (c) => workers((q) => c.submit(q), queries.length, 1024)],
  "batch(), chunks of 65536": [
    queries.length,
    async (c) => {
      const parts: Int32Array[] = [];
      for (let at = 0; at < queries.length; at += 65536) parts.push((await c.batch(queries.subarray(at, at + 65536))) as Int32Array);
      const out = new Int32Array(queries.length);
      let offset = 0;
      for (const part of parts) {
        out.set(part, offset);
        offset += part.length;
      }
      return out;
    },
  ],
};

for (const [mode, [count, run]] of Object.entries(modes)) {
  const times: number[] = [];
  for (let r = 0; r < Number(repeatText); r++) {
    const client = new SynbitServerClient(url, 64, { batchMaxSize: 4096 });
    const started = performance.now();
    const answers = await run(client);
    times.push((performance.now() - started) / 1000);
    client.close();
    for (let i = 0; i < count; i++) if (answers[i] !== expected[i]) throw new Error(`${mode}: wrong answer at ${i}`);
  }
  times.sort((a, b) => a - b);
  const seconds = times[Math.floor(times.length / 2)];
  console.log(JSON.stringify({ mode: `node ${mode}`, values: count, seconds, values_per_s: count / seconds }));
}

// SynbitServerClient against the real synbit-server (skipped when it is not built)
// and against a stub that closes idle connections.
import assert from "node:assert/strict";
import { execFileSync, spawn, type ChildProcess } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import { SynbitServerClient, SynbitServerError } from "../index.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "..", "..");
const exe = process.platform === "win32" ? ".exe" : "";
const serverBinary = path.join(repoRoot, "server", "target", "release", `synbit-server${exe}`);
const python = [path.join(repoRoot, ".venv", "Scripts", "python.exe"), path.join(repoRoot, ".venv", "bin", "python")].find(
  fs.existsSync,
);
const available = fs.existsSync(serverBinary) && python !== undefined;

interface Fixture {
  folder: string;
  queries: Int32Array;
  expected: Int32Array;
  command: string[];
}

function makeFixture(): Fixture {
  const folder = fs.mkdtempSync(path.join(os.tmpdir(), "synbit-node-client-"));
  const script = [
    "import json, sys",
    "sys.path[:0] = [sys.argv[1], sys.argv[1] + '/bench']",
    "import net_bench",
    "paths = net_bench.write_inputs(sys.argv[2], 'lookup', count=3000)",
    "print(json.dumps(paths))",
  ].join("\n");
  const paths = JSON.parse(execFileSync(python!, ["-c", script, repoRoot, folder], { encoding: "utf8" }));
  const read = (file: string) => {
    const bytes = fs.readFileSync(file);
    return new Int32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
  };
  return {
    folder,
    queries: read(paths["queries.bin"]),
    expected: read(paths["expected.bin"]),
    command: [
      "--program", paths["program.json"], "--table", paths["table.bin"],
      "--listen", "127.0.0.1:0", "--backend", "cpu",
    ],
  };
}

async function withServer<T>(fixture: Fixture, extra: string[], body: (url: string) => Promise<T>): Promise<T> {
  const child: ChildProcess = spawn(serverBinary, [...fixture.command, ...extra], { stdio: ["ignore", "pipe", "inherit"] });
  try {
    const address = await new Promise<string>((resolve, reject) => {
      child.once("error", reject);
      child.once("exit", (code) => reject(new Error(`synbit-server exited early (${code})`)));
      let text = "";
      child.stdout!.on("data", (chunk: Buffer) => {
        text += chunk.toString();
        const match = /listening on (\S+)/.exec(text);
        if (match) resolve(match[1]);
      });
    });
    child.removeAllListeners("exit");
    return await body(`http://${address}`);
  } finally {
    child.kill();
  }
}

test("batch, submit and health match NumPy answers", { skip: !available && "synbit-server or .venv missing" }, async () => {
  const fixture = makeFixture();
  try {
    await withServer(fixture, ["--max-batch", "512"], async (url) => {
      const client = new SynbitServerClient(url, 8, { batchMaxSize: 256 });
      try {
        const health = await client.health();
        assert.equal(health.status, "ok");
        assert.equal(health.argument, "i32");
        assert.deepEqual(Array.from(await client.batch(fixture.queries.subarray(0, 1000))), Array.from(fixture.expected.subarray(0, 1000)));

        const answers = await Promise.all(Array.from(fixture.queries.subarray(0, 2000), (q) => client.submit(q)));
        assert.deepEqual(answers, Array.from(fixture.expected.subarray(0, 2000)));
        // 2000 submit calls from one turn went out as a few batches, not 2000 requests
        const stats = await client.stats();
        assert.ok((stats.batches as number) < 100, `batches=${stats.batches}`);

        assert.equal(await client.query(fixture.queries[0]), String(fixture.expected[0]));
        await assert.rejects(client.batch([]), RangeError);
        await assert.rejects(client.query("abc" as unknown as number), (e: unknown) => e instanceof SynbitServerError && e.status === 400);
      } finally {
        client.close();
      }
      await assert.rejects(client.submit(1), /closed/);
    });
  } finally {
    fs.rmSync(fixture.folder, { recursive: true, force: true });
  }
});

test("a body over the server limit is reported and later calls still work", { skip: !available && "synbit-server or .venv missing" }, async () => {
  const fixture = makeFixture();
  try {
    await withServer(fixture, ["--max-body-bytes", "400"], async (url) => {
      const client = new SynbitServerClient(url);
      try {
        await assert.rejects(client.batch(fixture.queries.subarray(0, 200)), (e: unknown) => e instanceof SynbitServerError && e.status === 413);
        assert.deepEqual(Array.from(await client.batch(fixture.queries.subarray(0, 50))), Array.from(fixture.expected.subarray(0, 50)));
      } finally {
        client.close();
      }
    });
  } finally {
    fs.rmSync(fixture.folder, { recursive: true, force: true });
  }
});

test("a pooled connection the server closed is retried once", async () => {
  let posts = 0;
  const stub = http.createServer((req, res) => {
    if (req.url === "/healthz") {
      res.writeHead(200).end(JSON.stringify({ argument: "i32", returns: "i32" }));
      return;
    }
    const chunks: Buffer[] = [];
    req.on("data", (c: Buffer) => chunks.push(c));
    req.on("end", () => {
      posts++;
      const body = Buffer.concat(chunks);
      const input = new Int32Array(body.buffer.slice(body.byteOffset, body.byteOffset + body.length));
      const out = Buffer.from(Int32Array.from(input, (v) => v * 2).buffer);
      // answer, then drop the connection although we promised keep-alive
      res.writeHead(200, { "Content-Length": out.length });
      res.end(out, () => req.socket.destroy());
    });
  });
  await new Promise<void>((resolve) => stub.listen(0, "127.0.0.1", resolve));
  const address = stub.address();
  assert.ok(address && typeof address !== "string");
  const client = new SynbitServerClient(`http://127.0.0.1:${address.port}`, 1);
  try {
    for (let i = 0; i < 5; i++) {
      assert.deepEqual(Array.from(await client.batch([i, i + 1])), [2 * i, 2 * i + 2]);
    }
    assert.ok(posts >= 5);
  } finally {
    client.close();
    stub.closeAllConnections();
    await new Promise<void>((resolve) => stub.close(() => resolve()));
  }
});

test("submit fails every waiting caller when the server errors", async () => {
  const stub = http.createServer((req, res) => {
    if (req.url === "/healthz") res.writeHead(200).end(JSON.stringify({ argument: "i32", returns: "i32" }));
    else req.resume().on("end", () => res.writeHead(503).end("worker stopped"));
  });
  await new Promise<void>((resolve) => stub.listen(0, "127.0.0.1", resolve));
  const address = stub.address();
  assert.ok(address && typeof address !== "string");
  const client = new SynbitServerClient(`http://127.0.0.1:${address.port}`);
  try {
    const outcomes = await Promise.allSettled([1, 2, 3].map((v) => client.submit(v)));
    for (const outcome of outcomes) {
      assert.equal(outcome.status, "rejected");
      assert.ok(outcome.status === "rejected" && outcome.reason instanceof SynbitServerError);
    }
  } finally {
    client.close();
    await new Promise<void>((resolve) => stub.close(() => resolve()));
  }
});

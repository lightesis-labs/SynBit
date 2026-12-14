import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

import {
  CompileSyntaxError,
  DesugarError,
  SynBitError,
  SynbitServerClient,
  VulkanSession,
  compileSource,
  decode,
  encode,
  run,
  translatePtx,
  translateSpirv,
  verifyProgram,
  vulkanSteps,
} from "../index.ts";
import { getNativeBridge } from "../core.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "..", "..");

function hasCuda(): boolean {
  try {
    const p = compileSource("function k(i: index): i32 { return i; }");
    run(p, 4, { backend: "gpu" });
    return true;
  } catch {
    return false;
  }
}

function hasVulkan(): boolean {
  try {
    const s = VulkanSession.open(0);
    s.close();
    return true;
  } catch {
    return false;
  }
}

const CUDA_AVAILABLE = hasCuda();
const VULKAN_AVAILABLE = hasVulkan();

test("native bridge exposes direct pointer synbit_run", () => {
  const bridge = getNativeBridge();
  assert.equal(bridge.hasRunDirect(), true);
});

test("compile and run basic arithmetic, casts, bitwise and arrow kernels", () => {
  const prog = compileSource(`
    const mixBits = (i: index, a: u32s, b: i32s, k: u32): u32 => {
      let x = a[i];
      let y = b[i];
      let z = (~x ^ (y as u32)) + (k >>> 1) - udiv(x, u32(3));
      return z + Math.imul(i as u32, u32(7));
    };
  `);
  assert.ok(prog.code.length > 0);
  const a = new Uint32Array([10, 20, 30, 40]);
  const b = new Int32Array([1, -2, 3, -4]);
  const res = run(prog, 4, { scalars: [8], arrays: [a, b], backend: "cpu" });
  assert.equal(res.out instanceof Uint32Array, true);
});

test("full TS syntax: bitwise, shifts, idiv/udiv, Math.imul, ternary, for/while/continue/break", () => {
  const prog = compileSource(`
    function helperSum(arr: i32s, limit: i32): i32 {
      let acc = 0;
      for (let j = 0; j < limit; j++) {
        if (j === 1) continue;
        if (j >= 5) break;
        acc += arr[j];
      }
      return acc;
    }

    function kernel(i: index, data: i32s, udata: u32s, scale: i32): i32 {
      let base = helperSum(data, data.length);
      let q = idiv(data[i], 2);
      let uq = udiv(udata[i], 3);
      let s = (udata[i] >>> 2) + u32(Math.imul(q, scale));
      let mask = ~data[i];
      return (i & 1) === 0 ? base + i32(s) : (mask ^ i32(uq));
    }
  `);

  assert.equal(verifyProgram(prog), true);
  const data = new Int32Array([10, 999, -7, 4, 8, 100]);
  const udata = new Uint32Array([30, 0x8000_0004, 15, 9, 12, 60]);

  const cpu = run(prog, data.length, { scalars: [3], arrays: [data, udata], backend: "cpu" });
  assert.equal(cpu.out instanceof Int32Array, true);
  // helperSum skips j=1 (999) and breaks at j=5 (100): 10 + (-7) + 4 + 8 = 15
  assert.equal(cpu.out[0], 15 + (30 >>> 2) + Math.imul(Math.trunc(10 / 2), 3));

  if (CUDA_AVAILABLE) {
    const gpu = run(prog, data.length, { scalars: [3], arrays: [data, udata], backend: "gpu" });
    assert.deepEqual(gpu.rawOut, cpu.rawOut);
  }
  if (VULKAN_AVAILABLE) {
    const vk = run(prog, data.length, { scalars: [3], arrays: [data, udata], backend: "vulkan" });
    assert.deepEqual(vk.rawOut, cpu.rawOut);
  }
});

test("mathlib helpers and sqrt opcode match across CPU, CUDA, Vulkan", () => {
  const trigProg = compileSource(`
    function trigKernel(i: index, xs: f32s, ys: f32s): f32 {
      let x = xs[i];
      let y = ys[i];
      return Math.sin(x) + cos(x) + tan(0.25) + Math.sqrt(abs(x)) + floor(y) - ceil(y);
    }
  `);
  const expPowProg = compileSource(`
    function expLogPowKernel(i: index, xs: f32s, ys: f32s): f32 {
      let x = xs[i];
      let y = ys[i];
      let e = exp(min(x, 2.0)) + log(max(abs(y), 1.0));
      let p = Math.pow(max(abs(x), 0.5), 1.5);
      return e + p;
    }
  `);

  const xs = new Float32Array([-3.5, -0.25, 0.0, 0.75, 2.5, 4.0]);
  const ys = new Float32Array([1.2, -2.7, 3.0, 0.5, -1.1, 8.9]);

  for (const prog of [trigProg, expPowProg]) {
    const cpu = run(prog, xs.length, { arrays: [xs, ys], backend: "cpu" });
    if (CUDA_AVAILABLE) {
      const gpu = run(prog, xs.length, { arrays: [xs, ys], backend: "gpu" });
      assert.deepEqual(gpu.rawOut, cpu.rawOut);
    }
    if (VULKAN_AVAILABLE) {
      const vk = run(prog, xs.length, { arrays: [xs, ys], backend: "vulkan" });
      assert.deepEqual(vk.rawOut, cpu.rawOut);
    }
  }
});

test("bit-exact parity against Python compiler reference", (t) => {
  const pyExe = path.join(repoRoot, ".venv", "Scripts", "python.exe");
  if (!fs.existsSync(pyExe)) {
    t.skip(".venv python not present");
    return;
  }

  const tsProg = compileSource(`
    function addOne(x: f32): f32 {
      return x + 1.0;
    }
    function poly(i: index, xs: f32s, a: f32): f32 {
      let v = addOne(xs[i]);
      let acc = 0.0;
      for (let k = 0; k < 4; k += 1) {
        acc += sin(v + f32(k)) * a;
      }
      return sqrt(abs(acc));
    }
  `);

  const pyScript = `
import json
from dataclasses import asdict
import synbit
p = synbit.compile_source("""
def addOne(x: f32) -> f32:
    return x + 1.0
def poly(i: index, xs: f32s, a: f32) -> f32:
    v = addOne(xs[i])
    acc = 0.0
    for k in range(4):
        acc += sin(v + f32(k)) * a
    return sqrt(abs(acc))
""")
print(json.dumps(asdict(p)))
`;
  const pyProg = JSON.parse(execFileSync(pyExe, ["-c", pyScript], { cwd: repoRoot, encoding: "utf8" }));

  // Compare outputs bit-for-bit on the same inputs, plus compiled program size & constants.
  const xs = new Float32Array([-2.0, -0.5, 0.0, 1.25, 3.5, 10.0]);
  const tsRes = run(tsProg, xs.length, { scalars: [0.75], arrays: [xs], backend: "cpu" });
  const pyRes = run(pyProg, xs.length, { scalars: [0.75], arrays: [xs], backend: "cpu" });
  assert.deepEqual(tsRes.rawOut, pyRes.rawOut);
  assert.equal(tsProg.code.length, pyProg.code.length);
  assert.deepEqual(tsProg.consts, pyProg.consts);

  // Also verify pow and tan/floor/ceil bit-exact parity against Python.
  const parityCases: Array<{ ts: string; py: string }> = [
    {
      ts: `function powKernel(i: index, xs: f32s): f32 { let x = xs[i]; return pow(abs(x) + 0.5, 1.25); }`,
      py: `def powKernel(i: index, xs: f32s) -> f32:\n    x = xs[i]\n    return pow(abs(x) + 0.5, 1.25)`,
    },
    {
      ts: `function trigFloorKernel(i: index, xs: f32s): f32 { let x = xs[i]; return tan(x) + floor(x) - ceil(x); }`,
      py: `def trigFloorKernel(i: index, xs: f32s) -> f32:\n    x = xs[i]\n    return tan(x) + floor(x) - ceil(x)`,
    },
  ];
  const xs2 = new Float32Array([-3.75, -1.0, 0.0, 0.25, 1.5, 2.75]);
  for (const c of parityCases) {
    const tsP = compileSource(c.ts);
    const pyP = JSON.parse(
      execFileSync(
        pyExe,
        ["-c", `import json, synbit; from dataclasses import asdict; print(json.dumps(asdict(synbit.compile_source(${JSON.stringify(c.py)}))))`],
        { cwd: repoRoot, encoding: "utf8" }
      )
    );
    const tsR = run(tsP, xs2.length, { arrays: [xs2], backend: "cpu" });
    const pyR = run(pyP, xs2.length, { arrays: [xs2], backend: "cpu" });
    assert.deepEqual(tsR.rawOut, pyR.rawOut);
    assert.deepEqual(tsP.consts, pyP.consts);
  }
});

test("void helper, array writes, atomics, encode/decode damage detection, PTX/SPIR-V", () => {
  const prog = compileSource(`
    function bump(hist: i32s, slot: i32): void {
      atomicAdd(hist, slot, 1);
    }
    function histKernel(i: index, input: i32s, hist: i32s): void {
      let bucket = input[i] & 3;
      bump(hist, bucket);
    }
  `);

  const input = new Int32Array([0, 1, 2, 3, 4, 5, 6, 7, 0, 1]);
  const histCpu = new Int32Array(4);
  run(prog, input.length, { arrays: [input, histCpu], backend: "cpu" });
  assert.deepEqual(Array.from(histCpu), [3, 3, 2, 2]);

  if (CUDA_AVAILABLE) {
    const histGpu = new Int32Array(4);
    run(prog, input.length, { arrays: [input, histGpu], backend: "gpu" });
    assert.deepEqual(Array.from(histGpu), [3, 3, 2, 2]);
  }
  if (VULKAN_AVAILABLE) {
    const histVk = new Int32Array(4);
    run(prog, input.length, { arrays: [input, histVk], backend: "vulkan" });
    assert.deepEqual(Array.from(histVk), [3, 3, 2, 2]);
  }

  const saved = encode(prog);
  const recovered = decode(saved);
  // One flipped bit must be detected.
  const damaged = new Uint8Array(saved);
  damaged[damaged.length - 8] ^= 1;
  assert.throws(() => decode(damaged));
  assert.deepEqual(recovered.code, prog.code);
  assert.deepEqual(recovered.consts, prog.consts);

  const ptx = translatePtx(prog, 75);
  assert.ok(ptx.includes(".entry"));
  const spirv = translateSpirv(prog, true);
  assert.equal(spirv[0], 0x07230203);
});

test("TypedArray subarray byteOffset handling across run, vulkanSteps, and VulkanSession", () => {
  const prog = compileSource(`
    function twice(i: index, vals: i32s): i32 {
      let v = vals[i] * 2;
      vals[i] = v;
      return v;
    }
  `);

  const backing = new Int32Array([99, 99, 10, 20, 30, 40, 88, 88]);
  const slice = backing.subarray(2, 6);
  const res = run(prog, slice.length, { arrays: [slice], backend: "cpu" });
  assert.deepEqual(Array.from(res.out), [20, 40, 60, 80]);
  assert.deepEqual(Array.from(backing), [99, 99, 20, 40, 60, 80, 88, 88]);

  if (VULKAN_AVAILABLE) {
    const vkBacking = new Int32Array([99, 99, 1, 2, 3, 4, 88, 88]);
    const vkSlice = vkBacking.subarray(2, 6);
    const outSlice = new Int32Array(10).subarray(3, 7);
    const timing = vulkanSteps(
      [prog],
      [{ program: 0, n: 4, arrays: [0], out: 1 }],
      [vkSlice, outSlice],
      { repeats: 1 }
    );
    assert.equal(timing.ms.length, 1);
    assert.deepEqual(Array.from(vkBacking), [99, 99, 2, 4, 6, 8, 88, 88]);
    assert.deepEqual(Array.from(outSlice), [2, 4, 6, 8]);

    const session = VulkanSession.open(0);
    try {
      const upBacking = new Int32Array([77, 5, 6, 7, 8, 77]);
      const upSlice = upBacking.subarray(1, 5);
      const dVals = session.upload(upSlice);
      const dOut = session.alloc(4);
      session.run(prog, 4, { arrays: [dVals], out: dOut, defer: true });
      session.run(prog, 4, { arrays: [dVals], out: dOut, defer: false });
      const dlBacking = new Int32Array(6);
      const dlSlice = dlBacking.subarray(1, 5);
      session.download(dOut, dlSlice);
      assert.deepEqual(Array.from(dlBacking), [0, 20, 24, 28, 32, 0]);
    } finally {
      session.close();
    }
  }
});

test("compiler errors and runtime fault consistency", () => {
  assert.throws(() => compileSource(`function noIndex(a: i32): i32 { return a; }`), DesugarError);
  assert.throws(
    () =>
      compileSource(`
        function rec(x: i32): i32 { return rec(x); }
        function k(i: index): i32 { return rec(i); }
      `),
    DesugarError
  );
  assert.throws(
    () =>
      compileSource(`
        function writer(a: i32s): i32 { a[0] = 1; return 1; }
        function k(i: index, a: i32s): i32 { return writer(a); }
      `),
    DesugarError
  );
  assert.throws(() => compileSource(`function bad(i: index): i32 { return 1 + ; }`), CompileSyntaxError);

  const oob = compileSource(`function oob(i: index, a: i32s): i32 { return a[i + 1]; }`);
  const arr = new Int32Array([1, 2, 3, 4]);
  assert.throws(() => run(oob, 4, { arrays: [arr], backend: "cpu" }), SynBitError);
  if (CUDA_AVAILABLE) {
    assert.throws(() => run(oob, 4, { arrays: [arr], backend: "gpu" }), SynBitError);
  }
  if (VULKAN_AVAILABLE) {
    assert.throws(() => run(oob, 4, { arrays: [arr], backend: "vulkan" }), SynBitError);
  }
});

test("SynbitServerClient queries concurrently in order", async () => {
  const srv = http.createServer((req, res) => {
    const q = Number(new URL(req.url!, "http://127.0.0.1").searchParams.get("q"));
    res.writeHead(200);
    res.end(String(q * 3));
  });
  await new Promise<void>((resolve) => srv.listen(0, "127.0.0.1", resolve));
  const addr = srv.address();
  assert.ok(addr && typeof addr !== "string");
  const client = new SynbitServerClient(`http://127.0.0.1:${addr.port}`, 8);
  try {
    const out = await client.queryMany([1, 2, 3, 4, 5, 6], 3);
    assert.deepEqual(out, ["3", "6", "9", "12", "15", "18"]);
  } finally {
    client.close();
    await new Promise<void>((resolve) => srv.close(() => resolve()));
  }
});

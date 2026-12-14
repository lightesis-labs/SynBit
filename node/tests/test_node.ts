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

test("shared memory and barrier(): reverse in a group and a tiled matmul match across backends and Python", (t) => {
  const backendsToTry = ["cpu", ...(CUDA_AVAILABLE ? ["gpu"] : []), ...(VULKAN_AVAILABLE ? ["vulkan"] : [])];

  const reverse = compileSource(`
    function reverse(t: index, a: u32s): u32 {
      const tile: u32s = shared(256);
      tile[t % 256] = a[t];
      barrier();
      return tile[255 - (t % 256)];
    }
  `);
  assert.deepEqual(reverse.shared, [256]);
  const a = Uint32Array.from({ length: 600 }, (_, i) => i * 7 + 1);   // 600 threads: the last group has 88
  for (const backend of backendsToTry) {
    const got = run(reverse, a.length, { arrays: [a], backend });
    const want = Array.from(a, (_, t) => {
      const group = Math.floor(t / 256), lane = t % 256;
      const mirror = group * 256 + 255 - lane;
      return mirror < a.length ? a[mirror] : 0;       // a lane past the end of the last group reads zeros
    });
    assert.deepEqual(Array.from(got.rawOut as ArrayLike<number>), want, backend);
  }

  const n = 32;
  const matmul = compileSource(`
    function matmul(t: index, a: f32s, b: f32s, c: f32s, n: i32): void {
      const left: f32s = shared(256);
      const right: f32s = shared(256);
      const tiles = idiv(n, 16);
      const group = idiv(t, 256);
      const lane = t % 256;
      const tx = lane % 16;
      const ty = idiv(lane, 16);
      const row = idiv(group, tiles) * 16 + ty;
      const col = group % tiles * 16 + tx;
      let acc = 0.0;
      let k0 = 0;
      while (k0 < n) {
        left[lane] = a[row * n + k0 + tx];
        right[lane] = b[(k0 + ty) * n + col];
        barrier();
        for (let k = 0; k < 16; k += 1) {
          acc = acc + left[ty * 16 + k] * right[k * 16 + tx];
        }
        barrier();
        k0 += 16;
      }
      c[row * n + col] = acc;
    }
  `);
  const x = Float32Array.from({ length: n * n }, (_, i) => ((i * 37) % 101) / 17 - 2);
  const y = Float32Array.from({ length: n * n }, (_, i) => ((i * 53) % 89) / 13 - 3);
  const reference = new Float32Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    let acc = 0;      // like the kernel: start from 0.0, add the products in index order
    for (let k = 0; k < n; k++) acc = Math.fround(acc + Math.fround(x[i * n + k] * y[k * n + j]));
    reference[i * n + j] = acc;
  }
  for (const backend of backendsToTry) {
    const c = new Float32Array(n * n);
    run(matmul, n * n, { scalars: [n], arrays: [x, y, c], backend });
    assert.deepEqual(Array.from(c), Array.from(reference), backend);
  }

  const pyExe = path.join(repoRoot, ".venv", "Scripts", "python.exe");
  if (fs.existsSync(pyExe)) {
    const pyScript = `
import json
from dataclasses import asdict
import synbit
p = synbit.compile_source("""
def reverse(t: index, a: u32s) -> u32:
    tile: u32s = shared(256)
    tile[t % 256] = a[t]
    barrier()
    return tile[255 - t % 256]
""")
print(json.dumps(asdict(p)))
`;
    const pyProg = JSON.parse(execFileSync(pyExe, ["-c", pyScript], { cwd: repoRoot, encoding: "utf8" }));
    assert.deepEqual(reverse.code, pyProg.code);
    assert.deepEqual(reverse.shared, pyProg.shared);
  } else {
    t.diagnostic(".venv python not present: Python comparison skipped");
  }

  // Misuse is reported, not guessed at.
  assert.throws(() => compileSource(`function k(t: index): u32 { const tile: u32s = shared(n); return 0; }`), CompileSyntaxError);
  assert.throws(
    () => compileSource(`
      function helper(a: u32s): void { const tile: u32s = shared(4); }
      function k(t: index, a: u32s): void { helper(a); }
    `),
    DesugarError
  );
});

test("do...while, switch and ** lower to the same kernels as the equivalent loops, on every backend", () => {
  const backendsToTry = ["cpu", ...(CUDA_AVAILABLE ? ["gpu"] : []), ...(VULKAN_AVAILABLE ? ["vulkan"] : [])];
  const doWhile = compileSource(`
    function k(t: index, out: i32s): void {
      let n = 0;
      let i = 0;
      do {
        i += 1;
        if (i % 2 === 0) { continue; }
        n += i;
      } while (i < t);
      out[t] = n;
    }
  `);
  const sw = compileSource(`
    function k(t: index, out: i32s): void {
      let r = 0;
      switch (t % 6) {
        case 0:
        case 1:
          r = 10;
          break;
        default:
          r = -1;
          break;
        case 3:
          if (t > 5) { r = 33; } else { r = 3; }
          break;
        case 4:
          r = 4;
          return;
      }
      out[t] = r;
    }
  `);
  const power = compileSource(`
    function k(t: index, out: f32s): void {
      out[t] = 2.0 ** f32(t) + f32(t) ** 2.0 ** 1.0;
    }
  `);
  for (const backend of backendsToTry) {
    const a = new Int32Array(12);
    run(doWhile, 12, { arrays: [a], backend });
    // t = 0 runs the body once (i = 1); afterwards the odd numbers up to the first i >= t
    const wantDo = Array.from({ length: 12 }, (_, t) => {
      let n = 0, i = 0;
      do { i += 1; if (i % 2 === 0) continue; n += i; } while (i < t);
      return n;
    });
    assert.deepEqual(Array.from(a), wantDo, `do-while ${backend}`);

    const b = new Int32Array(12);
    run(sw, 12, { arrays: [b], backend });
    const wantSw = Array.from({ length: 12 }, (_, t) => {
      switch (t % 6) {
        case 0: case 1: return 10;
        case 3: return t > 5 ? 33 : 3;
        case 4: return 0;       // returned before the store
        default: return -1;
      }
    });
    assert.deepEqual(Array.from(b), wantSw, `switch ${backend}`);

    const c = new Float32Array(6);
    run(power, 6, { arrays: [c], backend });
    c.forEach((v, t) => assert.ok(Math.abs(v - (2 ** t + t ** 2)) <= 1e-5 * (2 ** t + t ** 2) + 1e-6, `${backend} ${t}: ${v}`));
  }
  assert.throws(
    () => compileSource(`function k(t: index, o: i32s): void { let r = 0; switch (t) { case 1: r = 1; case 2: r = 2; break; } o[t] = r; }`),
    CompileSyntaxError
  );
  assert.throws(
    () => compileSource(`function k(t: index, o: i32s): void { switch (t) { case 1: if (t > 0) { break; } o[t] = 1; break; } }`),
    CompileSyntaxError
  );
});

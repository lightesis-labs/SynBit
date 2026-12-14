// Arrays kept on the card: kernels and table operations on CUDA and Vulkan.
// Expected answers are recomputed here in plain TypeScript.
import assert from "node:assert/strict";
import test from "node:test";

import {
  CudaSession,
  SynBitError,
  VulkanSession,
  compileSource,
  type ResidentSession,
} from "../index.ts";

const sessions = [
  { name: "CUDA", open: (): ResidentSession => CudaSession.open(0) },
  { name: "Vulkan", open: (): ResidentSession => VulkanSession.open(0) },
].map((entry) => {
  try {
    entry.open().close();
    return { ...entry, skip: false as const };
  } catch (error) {
    return { ...entry, skip: `not available: ${(error as Error).message}` };
  }
});

const double = compileSource(`
  function twice(i: index, a: i32s): i32 { return a[i] * 2; }
`);
const readAt = compileSource(`
  function readAt(i: index, a: i32s, shift: i32): i32 { return a[i + shift]; }
`);

/** Small repeatable generator: many equal keys, negative values included. */
function numbers(n: number, range: number, seed: number): Int32Array {
  let state = seed;
  return Int32Array.from({ length: n }, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state >>> 8) % (2 * range) - range;
  });
}

const stableOrder = (keys: ArrayLike<number>, descending = false): number[] =>
  Array.from({ length: keys.length }, (_, i) => i).sort(
    (a, b) => (descending ? keys[b] - keys[a] : keys[a] - keys[b]) || a - b
  );

for (const { name, open, skip } of sessions) {
  test(`${name}: sort, argsort and take keep data on the card`, { skip }, () => {
    using s = open();
    const keys = numbers(1000, 40, 1);
    const k = s.upload(keys);
    for (const descending of [false, true]) {
      const order = stableOrder(keys, descending);
      const rows = s.argsort(k, "i32", { descending });
      assert.equal(rows.words, keys.length);
      assert.deepEqual(Array.from(s.download(rows, new Int32Array(rows.words))), order);
      const sorted = s.sort(k, "i32", { descending });
      const taken = s.take(k, rows);
      const expected = order.map((i) => keys[i]);
      assert.deepEqual(Array.from(s.download(sorted, new Int32Array(sorted.words))), expected);
      assert.deepEqual(Array.from(s.download(taken, new Int32Array(taken.words))), expected);
    }
    const floats = Float32Array.of(2.5, -1, Infinity, -Infinity, 0.25);
    const sorted = s.sort(s.upload(floats), "f32");
    assert.deepEqual(
      Array.from(s.download(sorted, new Float32Array(5))),
      [-Infinity, -1, 0.25, 2.5, Infinity]
    );
    const unsigned = s.sort(s.upload(Uint32Array.of(0xffffffff, 1, 0x80000000)), "u32");
    assert.deepEqual(Array.from(s.download(unsigned)), [1, 0x80000000, 0xffffffff]);
  });

  test(`${name}: group_by and join`, { skip }, () => {
    using s = open();
    const keys = numbers(3000, 25, 2);
    const values = numbers(3000, 1000, 3);
    const expected = new Map<number, number[]>();
    keys.forEach((key, i) => {
      expected.set(key, [...(expected.get(key) ?? []), values[i]]);
    });
    const ordered = [...expected.keys()].sort((a, b) => a - b);
    const k = s.upload(keys);
    const groups = s.groupBy(k, "i32", {
      values: s.upload(values),
      kind: "i32",
      folds: ["add", "min", "max", "add"],
    });
    const read = (buf: { id: number; words: number }) =>
      Array.from(s.download(buf, new Int32Array(buf.words)));
    const per = (fold: (v: number[]) => number) => ordered.map((key) => fold(expected.get(key)!));
    assert.deepEqual(read(groups.key), ordered);
    assert.deepEqual(read(groups.count), per((v) => v.length));
    assert.deepEqual(read(groups.add!), per((v) => v.reduce((a, b) => a + b, 0)));
    assert.deepEqual(read(groups.min!), per((v) => Math.min(...v)));
    assert.deepEqual(read(groups.max!), per((v) => Math.max(...v)));

    const counted = s.groupBy(k, "i32");
    assert.equal(counted.add, undefined);
    assert.deepEqual(read(counted.count), per((v) => v.length));

    const left = Int32Array.of(5, 1, 9, 5);
    const right = Int32Array.of(5, 7, 1, 5);
    for (const how of ["inner", "left"] as const) {
      const pairs: [number, number][] = [];
      left.forEach((key, i) => {
        const found = Array.from(right.keys()).filter((j) => right[j] === key);
        for (const j of found) pairs.push([i, j]);
        if (found.length === 0 && how === "left") pairs.push([i, -1]);
      });
      const joined = s.join(s.upload(left), s.upload(right), "i32", { how });
      assert.deepEqual(read(joined.left), pairs.map((p) => p[0]));
      assert.deepEqual(read(joined.right), pairs.map((p) => p[1]));
      if (how === "left") {
        const names = s.take(s.upload(right), joined.right, { value: -99, kind: "i32" });
        assert.deepEqual(read(names), pairs.map((p) => (p[1] < 0 ? -99 : right[p[1]])));
      }
    }
  });

  test(`${name}: kernels and table operations pass buffers to each other`, { skip }, () => {
    using s = open();
    const data = numbers(500, 100, 4);
    const input = s.upload(data);
    const doubled = s.alloc(data.length);
    s.run(double, data.length, { arrays: [input], out: doubled, defer: true });
    const sorted = s.sort(doubled, "i32");
    const again = s.alloc(0);
    s.run(double, sorted.words, { arrays: [sorted], out: again });
    assert.equal(again.words, data.length);
    const expected = Array.from(data, (v) => v * 4).sort((a, b) => a - b);
    assert.deepEqual(Array.from(s.download(again, new Int32Array(again.words))), expected);
    // A longer destination keeps its tail.
    const longer = new Int32Array(data.length + 1).fill(7);
    s.download(again, longer);
    assert.equal(longer[data.length], 7);
  });

  test(`${name}: empty arrays`, { skip }, () => {
    using s = open();
    const empty = s.upload(new Int32Array(0));
    assert.equal(s.sort(empty, "i32").words, 0);
    assert.equal(s.argsort(empty, "i32").words, 0);
    const groups = s.groupBy(empty, "i32", { values: empty, kind: "i32", folds: ["add"] });
    assert.deepEqual([groups.key.words, groups.count.words, groups.add!.words], [0, 0, 0]);
    const some = s.upload(Int32Array.of(1, 2));
    assert.equal(s.join(empty, some, "i32").left.words, 0);
    assert.equal(s.join(some, empty, "i32", { how: "left" }).right.words, 2);
    const out = s.alloc(4);
    s.run(double, 0, { arrays: [empty], out });
    assert.equal(out.words, 0);
    assert.equal(s.download(out).length, 0);
    assert.equal(s.sort(out, "i32").words, 0);
  });

  test(`${name}: refused calls leave the session usable`, { skip }, () => {
    using s = open();
    using other = open();
    const data = s.upload(Int32Array.of(3, 1, 2));
    const foreign = other.upload(Int32Array.of(3, 1, 2));
    assert.throws(() => s.sort(foreign, "i32"), SynBitError);
    assert.throws(() => s.download(foreign), SynBitError);
    assert.throws(() => s.free(foreign), SynBitError);
    const gone = s.upload(Int32Array.of(1));
    s.free(gone);
    assert.throws(() => s.sort(gone, "i32"), SynBitError);
    assert.throws(() => s.groupBy(data, "i32", { values: data, kind: "i32", folds: [] }), SynBitError);
    assert.throws(
      () => s.groupBy(data, "i32", { values: data, kind: "i32", folds: ["mean" as "add"] }),
      SynBitError
    );
    assert.throws(() => s.take(data, s.upload(Int32Array.of(0, 3))), SynBitError);
    assert.throws(() => s.join(data, data, "i32", { how: "outer" as "left" }), SynBitError);
    assert.throws(() => s.run(double, 3, { arrays: [data], out: data }), SynBitError);

    // Values the card could only store after changing them.
    assert.throws(() => s.alloc(-1), SynBitError);
    assert.throws(() => s.alloc(1.5), SynBitError);
    assert.throws(() => s.sort(null as never, "i32"), SynBitError);
    assert.throws(() => s.sort(data, "i32", { descending: "yes" as never }), SynBitError);
    assert.throws(() => s.download(data, new Float64Array(3) as never), SynBitError);
    for (const value of [NaN, 1.5, 2 ** 40]) {
      assert.throws(() => s.take(data, data, { value, kind: "i32" }), SynBitError);
    }
    assert.throws(() => s.take(data, data, { value: 0, kind: "zzz" as never }), SynBitError);

    // A kernel that faults on its first launch works on the next one.
    const out = s.alloc(3);
    for (let attempt = 0; attempt < 3; attempt++) {
      assert.throws(() => s.run(readAt, 3, { scalars: [1], arrays: [data], out }), SynBitError);
    }
    // The failed launch left `out` empty; the next one fills it again.
    assert.equal(out.words, 0);
    s.run(readAt, 3, { scalars: [0], arrays: [data], out });
    assert.deepEqual(Array.from(s.download(out, new Int32Array(3))), [3, 1, 2]);

    s.close();
    s.close();
    assert.throws(() => s.upload(Int32Array.of(1)), SynBitError);
    assert.deepEqual(Array.from(other.download(other.sort(foreign, "i32"))), [1, 2, 3]);
  });
}

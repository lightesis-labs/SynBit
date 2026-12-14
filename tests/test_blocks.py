"""Building blocks: every backend must give the bits of a plain Python model of the fixed order."""
import gc
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from unittest import mock

import numpy as np

from machine import BACKENDS, CARDS, needs
from synbit import rust_core
from synbit.blocks import BlockError, Flow, _device, collect_plan, put, reduce_plan, scan_plan

F32 = np.float32


def start(op, kind):
    """Identity of the fold, written independently of the module under test."""
    if op == "add":
        return kind(0)
    if kind is F32:
        return F32(np.inf if op == "min" else -np.inf)
    info = np.iinfo(kind)
    return kind(info.max if op == "min" else info.min)


def fold(op, acc, value):
    if op == "add":
        return acc + value
    if op == "min":
        return value if value < acc else acc
    return value if value > acc else acc


def model_reduce(values, op, kind, threads, fan):
    """values: the mapped value of each kept element (None when filtered out), in input order."""
    n = len(values)
    workers = min(n, threads)
    first = start(op, kind)
    partial = []
    for w in range(workers):
        acc = first
        for j in range(w, n, workers):
            if values[j] is not None:
                acc = fold(op, acc, values[j])
        partial.append(acc)
    while len(partial) > 1:
        groups = [partial[k:k + fan] for k in range(0, len(partial), fan)]
        partial = []
        for group in groups:
            acc = group[0]
            for value in group[1:]:
                acc = fold(op, acc, value)
            partial.append(acc)
    return partial[0]


def model_scan(values, op, kind, inclusive, chunk):
    first = start(op, kind)
    starts = range(0, len(values), chunk)
    if len(values) <= chunk:
        offsets = [first]
    else:
        totals = []
        for s in starts:
            acc = first
            for value in values[s:s + chunk]:
                acc = fold(op, acc, value)
            totals.append(acc)
        offsets = model_scan(totals, op, kind, False, chunk)
    out = []
    for offset, s in zip(offsets, starts):
        acc = offset
        for value in values[s:s + chunk]:
            if not inclusive:
                out.append(acc)
            acc = fold(op, acc, value)
            if inclusive:
                out.append(acc)
    return np.array(out, kind)


def same_bits(a, b):
    return np.array_equal(np.asarray(a).view(np.uint32), np.asarray(b).view(np.uint32))


class BlocksTest(unittest.TestCase):
    rng = np.random.default_rng(2026)

    def test_filter_map_reduce_matches_model_on_every_backend(self):
        flow = Flow("f32").filter("x > 0.0").map("x * x + f32(i) * 0.5")
        with np.errstate(all="ignore"):
            for n, threads, fan in ((1, 4, 2), (7, 4, 2), (300, 16, 3), (1000, 64, 32)):
                data = self.rng.standard_normal(n).astype(F32)
                values = [x * x + F32(i) * F32(0.5) if x > 0 else None for i, x in enumerate(data)]
                for op in ("add", "min", "max"):
                    if op != "add" and all(v is None for v in values):
                        continue
                    want = model_reduce(values, op, F32, threads, fan)
                    for backend in BACKENDS:
                        got = flow.reduce(data, op, backend, threads, fan)
                        self.assertTrue(same_bits(F32(got), want), (n, op, backend, got, want))

    def test_integer_reduce_wraps_like_the_hardware(self):
        data = self.rng.integers(-2**31, 2**31 - 1, 500, dtype=np.int32)
        flow = Flow("i32").map("x * 3 - i")
        with np.errstate(all="ignore"):
            values = [x * np.int32(3) - np.int32(i) for i, x in enumerate(data)]
            for op in ("add", "min", "max"):
                want = model_reduce(values, op, np.int32, 32, 4)
                for backend in BACKENDS:
                    self.assertEqual(flow.reduce(data, op, backend, 32, 4), int(want), (op, backend))

    def test_scan_inclusive_and_exclusive(self):
        with np.errstate(all="ignore"):
            for kind, flow, data in (
                    ("f32", Flow("f32").map("x * 2.0"), self.rng.standard_normal(531).astype(F32)),
                    ("u32", Flow("u32"), self.rng.integers(0, 2**32, 300, dtype=np.uint32)),
                    ("i32", Flow("i32").map("x - 5"), self.rng.integers(-50, 50, 70, dtype=np.int32))):
                dtype = {"f32": F32, "u32": np.uint32, "i32": np.int32}[kind]
                values = list(data * dtype(2)) if kind == "f32" else list(data - dtype(5)) if kind == "i32" else list(data)
                for op in ("add", "min", "max"):
                    for inclusive in (True, False):
                        want = model_scan(values, op, dtype, inclusive, 4)
                        for backend in BACKENDS:
                            got = flow.scan(data, op, inclusive, backend, chunk=4)
                            self.assertTrue(same_bits(got, want), (kind, op, inclusive, backend))

    def test_collect_keeps_input_order_without_atomics(self):
        data = self.rng.integers(-100, 100, 777, dtype=np.int32)
        flow = Flow("i32").filter("x % 3 == 0").map("f32(x) * 0.25", "f32").filter("x < 10.0")
        mapped = data.astype(F32) * F32(0.25)
        want = mapped[(data % 3 == 0) & (mapped < 10)]
        plan = collect_plan(flow, data.size, 8)
        self.assertNotIn("atomic", " ".join(plan.sources))
        for backend in BACKENDS:
            got = flow.collect(data, backend, chunk=8)
            self.assertTrue(same_bits(got, want), backend)
            self.assertEqual(flow.count(data, backend), want.size)

    def test_map_only_collect_changes_type(self):
        data = self.rng.uniform(-1000, 1000, 100).astype(F32)
        for backend in BACKENDS:
            got = Flow("f32").map("i32(x)", "i32").collect(data, backend)
            np.testing.assert_array_equal(got, data.astype(np.int32))

    def test_steps_are_fused_into_the_kernel_that_reads_the_input(self):
        flow = Flow("f32").filter("x > 0.0").map("x * x").map("x + 1.0")
        n = 1 << 20
        plan = reduce_plan(flow, n, "add")
        self.assertEqual(sum(0 in step[3] for step in plan.steps), 1)          # input read once
        self.assertTrue(all(size < n for size, _ in plan.buffers[1:]))       # no array of n written
        plan = scan_plan(Flow("f32").map("x * x"), n, "add", chunk=32)
        self.assertEqual(sum(0 in step[3] for step in plan.steps), 2)          # totals, then the scan
        self.assertLessEqual(len(plan.steps), 8)

    def test_empty_selection_and_empty_input(self):
        data = np.array([-1.0, -2.0], F32)
        for backend in BACKENDS:
            self.assertIsNone(Flow("f32").filter("x > 0.0").reduce(data, "min", backend))
            self.assertEqual(Flow("f32").filter("x > 0.0").reduce(data, "add", backend), 0.0)
            self.assertEqual(Flow("f32").filter("x > 0.0").collect(data, backend).size, 0)
        # a real value equal to the identity is not mistaken for "nothing left"
        inf = np.array([np.inf, -1.0], F32)
        self.assertEqual(Flow("f32").filter("x > 0.0").reduce(inf, "min", "cpu"), np.inf)
        empty = np.empty(0, F32)
        self.assertIsNone(Flow("f32").reduce(empty, "max"))
        self.assertEqual(Flow("f32").reduce(empty, "add"), 0.0)
        self.assertEqual(Flow("f32").scan(empty).size, 0)

    def test_nan_never_replaces_a_value(self):
        data = np.array([3.0, np.nan, 1.0, np.nan, 2.0], F32)
        for backend in BACKENDS:
            self.assertEqual(Flow("f32").reduce(data, "min", backend, threads=2, fan=2), 1.0)
            self.assertEqual(Flow("f32").reduce(data, "max", backend, threads=2, fan=2), 3.0)

    def test_bad_requests_are_refused_with_a_reason(self):
        for text in ("a[0]", "x; x", "y + 1", "lambda: 1", "x.real", "len(x)", "x if x else 0"):
            with self.assertRaises(BlockError, msg=text):
                Flow("i32").map(text)
        with self.assertRaises(BlockError):
            Flow("i32").filter("x > 0").scan([1, 2])
        with self.assertRaises(BlockError):
            Flow("i32").reduce(np.zeros(3, F32))
        with self.assertRaises(BlockError):
            Flow("i32").reduce([1], "mul")
        with self.assertRaises(ValueError):  # a comparison is i32, declared f32: the compiler says so
            Flow("f32").map("x > 0.0").collect([1.0])

    def test_arrays_left_on_the_card_give_the_same_bits(self):
        data = self.rng.standard_normal(3000).astype(F32)
        flow = Flow("f32").filter("x > 0.0").map("x * x")
        for backend in CARDS:
            with put(data, backend) as held:
                for _ in range(2):           # the input stays usable
                    self.assertTrue(same_bits(F32(flow.reduce(held)), F32(flow.reduce(data))), backend)
                    self.assertEqual(flow.count(held), flow.count(data))
                with flow.collect(held) as kept, Flow("f32").map("x * 2.0").scan(kept) as running:
                    want = flow.collect(data)
                    self.assertEqual((len(kept), kept.backend), (want.size, backend))
                    self.assertTrue(same_bits(kept.get(), want))
                    self.assertTrue(same_bits(running.get(), Flow("f32").map("x * 2.0").scan(want)))
                    self.assertTrue(same_bits(F32(Flow("f32").reduce(running, "max")),
                                              F32(Flow("f32").reduce(running.get(), "max"))))
                self.assertTrue(same_bits(held.get(), data))

    def test_empty_results_on_the_card(self):
        for backend in CARDS:
            with put(np.arange(10, dtype=np.int32), backend) as held, \
                    Flow("i32").filter("x > 100").collect(held) as none:
                self.assertEqual((len(none), none.get().size), (0, 0))
                self.assertEqual(Flow("i32").reduce(none), 0)
                self.assertIsNone(Flow("i32").reduce(none, "min"))
                self.assertEqual(len(Flow("i32").scan(none)), 0)

    @needs("gpu", "vulkan")
    def test_misuse_of_held_arrays_is_refused(self):
        for backend, other in (CARDS, CARDS[::-1]):
            held = put([1, 2, 3], backend, "i32")
            with self.assertRaises(BlockError):
                Flow("i32").reduce(held, backend=other)
            with self.assertRaises(BlockError):
                Flow("f32").reduce(held)
            held.free()
            held.free()
            for use in (held.get, lambda: Flow("i32").reduce(held)):
                with self.assertRaises(BlockError):
                    use()
        with self.assertRaises(BlockError):
            put([1.5, 2.5])                  # float64: the caller names the type
        with self.assertRaises(BlockError):
            put([1, 2], "cpu", "i32")

    def test_held_arrays_from_several_threads(self):
        data = self.rng.integers(0, 1000, 5000, dtype=np.int32)
        for backend in CARDS:
            with put(data, backend) as held, ThreadPoolExecutor(4) as pool:
                got = list(pool.map(lambda k: Flow("i32").map(f"x + {k}").reduce(held), range(8)))
            self.assertEqual(got, [int(data.sum()) + k * data.size for k in range(8)], backend)

    @needs("vulkan")
    def test_vulkan_refuses_an_output_that_is_also_an_argument(self):
        program = rust_core.compile_source("def copy(t: index, a: u32s) -> u32:\n    return a[t]\n")
        ctx = rust_core.vulkan_resident("open")["ctx"]
        try:
            rust_core.vulkan_resident("alloc", ctx=ctx, id=1, words=4)
            with self.assertRaisesRegex(rust_core.RustError, "also an argument"):
                rust_core.vulkan_resident("run", ctx=ctx, key=1, program=asdict(program), n=4,
                                          scalars=[], arrays=[1], out=1)
        finally:
            rust_core.vulkan_resident("close", ctx=ctx)

    def assert_bits(self, got, want, note):
        """Same type, length and bits; which NaN a card writes differs from the CPU's."""
        got, want = np.asarray(got), np.asarray(want)
        if got.dtype.kind == "f":
            got, want = (np.where(np.isnan(a), a.dtype.type(np.nan), a) for a in (got, want))
        self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape), note)
        self.assertEqual(got.tobytes(), want.tobytes(), note)

    def test_separate_calls_give_the_same_bits_on_every_backend(self):
        data = self.rng.standard_normal(3001).astype(F32)
        data[7] = np.nan
        firsts = {"map": Flow("f32").map("x * x + 0.1"),
                  "filter": Flow("f32").filter("x > 0.0").map("x * x"),
                  "none kept": Flow("f32").filter("x > 100.0")}
        nexts = {"sum": lambda a, b: Flow("f32").reduce(a, backend=b),
                 "int sum": lambda a, b: Flow("f32").map("i32(x * 7.0)", "i32").reduce(a, backend=b),
                 "min": lambda a, b: Flow("f32").reduce(a, "min", backend=b),
                 "count": lambda a, b: Flow("f32").filter("x > 0.5").count(a, backend=b),
                 "with position": lambda a, b: Flow("f32").map("x + f32(i)").reduce(a, backend=b),
                 "collect": lambda a, b: Flow("f32").filter("x > 0.5").map("x * 3.0").collect(a, backend=b),
                 "scan": lambda a, b: Flow("f32").map("x * 0.5").scan(a, backend=b)}
        for first, flow in firsts.items():
            host = flow.collect(data, backend="cpu")
            for name, call in nexts.items():
                want = call(host, "cpu")
                for backend in CARDS:
                    out = flow.collect(data, backend=backend)
                    for turn in range(2):            # the same intermediate is used twice
                        got = call(out, backend)
                        if want is None:
                            self.assertIsNone(got, (first, name, backend))
                        else:
                            self.assert_bits(got, want, (first, name, backend, turn))
                    self.assert_bits(out, host, (first, name, backend))

    def test_fused_calls_do_not_run_the_first_one(self):
        data = self.rng.standard_normal(3000).astype(F32)
        for backend in CARDS:
            mapped = Flow("f32").map("x * 2.0").collect(data, backend=backend)
            Flow("f32").reduce(mapped)
            Flow("f32").scan(mapped)
            self.assertEqual(len(mapped), data.size)
            self.assertIsNotNone(mapped._pending, backend)
            kept = Flow("f32").filter("x > 0.0").collect(data, backend=backend)
            Flow("f32").count(kept)
            self.assertIsNotNone(kept._pending, backend)
            Flow("f32").reduce(kept)                 # a float sum needs the kept array itself
            self.assertIsNone(kept._pending, backend)

    def test_long_chain_of_calls(self):
        data = np.arange(500, dtype=np.int32)
        for backend in CARDS:
            out = data
            for _ in range(20):
                out = Flow("i32").map("x + 1").collect(out, backend=backend)
            self.assertEqual(Flow("i32").reduce(out), int(data.sum()) + 20 * data.size, backend)
            self.assert_bits(out, data + 20, backend)

    def test_result_on_the_card_does_not_follow_later_changes(self):
        for backend in CARDS:
            data = np.arange(100, dtype=np.int32)
            out = Flow("i32").map("x * 2").collect(data, backend=backend)
            data[:] = 0
            self.assert_bits(out, np.arange(100, dtype=np.int32) * 2, backend)
            self.assertEqual(Flow("i32").reduce(data, backend=backend), 0, backend)
            with put(np.arange(5, dtype=np.int32), backend) as held:
                later = Flow("i32").map("x + 1").collect(held)
            self.assert_bits(later + 1, np.arange(2, 7, dtype=np.int32), backend)
            self.assertEqual((later[0], list(later)), (1, [1, 2, 3, 4, 5]))

    def test_card_memory_is_released_also_after_running_out(self):
        data = self.rng.integers(0, 100, 4000, dtype=np.int32)
        flow = Flow("i32").filter("x > 50")
        for backend in CARDS:
            device, live, calls = _device(backend), set(), []

            def made(name, limit, real=None):
                real = real or getattr(device, name)

                def wrapper(*args):
                    calls.append(name)
                    if limit and len(calls) == limit:
                        raise MemoryError("card is full")
                    buffer = real(*args)
                    live.add(buffer)
                    return buffer
                return wrapper

            real_free = device.free

            def free(buffer):
                live.discard(buffer)
                real_free(buffer)

            gc.collect()                                  # nothing else may be freed meanwhile
            alloc, output = device.alloc, device.output
            for limit in (2, 3, 4, 0):
                calls.clear()
                with mock.patch.object(device, "alloc", made("alloc", limit, alloc)), \
                        mock.patch.object(device, "output", made("output", limit, output)), \
                        mock.patch.object(device, "free", free):
                    kept = flow.collect(data, backend=backend)
                    if limit:
                        with self.assertRaises(MemoryError):
                            kept.get()                    # the failure shows when it is read
                    else:
                        self.assert_bits(kept, flow.collect(data), backend)
                    del kept
                    gc.collect()
                self.assertEqual(live, set(), (backend, limit))

    def test_bad_kernel_is_reported_by_the_call_that_wrote_it(self):
        for backend in CARDS:
            with self.assertRaises(rust_core.RustError):
                Flow("i32").map("x * 1.5").collect(np.arange(3, dtype=np.int32), backend=backend)

    def test_pending_result_read_from_several_threads(self):
        data = self.rng.integers(0, 100, 5000, dtype=np.int32)
        for backend in CARDS:
            kept = Flow("i32").filter("x > 50").collect(data, backend=backend)
            with ThreadPoolExecutor(4) as pool:
                got = list(pool.map(lambda _: Flow("i32").reduce(kept, "max") + len(kept), range(8)))
            self.assertEqual(got, [int(data.max()) + int((data > 50).sum())] * 8, backend)


if __name__ == "__main__":
    unittest.main()

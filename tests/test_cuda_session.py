"""Arrays and kernels kept on a CUDA card: same results as the Python reference,
and the same fault reporting as the Vulkan resident context."""
from dataclasses import asdict
import threading
import unittest

import numpy as np

from synbit import cpu_ref, rust_core

GATHER = """
def f(i: index, table: i32s, idx: i32s, k: i32) -> i32:
    return table[idx[i]] * k + i32(i)
"""
DOUBLE = "def f(i: index, a: i32s):\n    a[i] = a[i] * 2"
SPIN = """
def f(i: index, a: i32s):
    while a[i] == 7:
        pass
"""
GROUPED = """
def f(i: index, a: i32s) -> i32:
    tile: i32s = shared(256)
    tile[i % 256] = a[i]
    barrier()
    return tile[255 - i % 256]
"""
FLOATS = "def f(i: index, x: f32s, s: f32) -> f32:\n    return sqrt(x[i] * s + 0.1) / 3.0"


def has_cuda():
    try:
        rust_core.cuda_resident("close", ctx=rust_core.cuda_resident("open")["ctx"])
        return True
    except rust_core.RustError:
        return False


def words(values):
    return np.asarray(values, np.uint32)


@unittest.skipUnless(has_cuda(), "no CUDA device")
class CudaSession(unittest.TestCase):
    def setUp(self):
        self.ctx = rust_core.cuda_resident("open")["ctx"]
        self.next_id = 0

    def tearDown(self):
        rust_core.cuda_resident("close", ctx=self.ctx)

    def call(self, op, data=None, **args):
        return rust_core.cuda_resident(op, data, ctx=self.ctx, **args)

    def put(self, data):
        self.next_id += 1
        self.call("upload", words(data), id=self.next_id)
        return self.next_id

    def get(self, ident, length):
        out = np.zeros(length, np.uint32)
        self.call("download", out, id=ident)
        return out

    def run_kernel(self, key, program, n, scalars, arrays, out=100, defer=False):
        self.call("run", key=key, program=None if program is None else asdict(program),
                  n=n, scalars=scalars, arrays=arrays, out=out, defer=defer)

    def test_table_stays_on_the_card(self):
        p = rust_core.compile_source(GATHER)
        rng = np.random.default_rng(3)
        table = rng.integers(0, 1000, 5000, dtype=np.uint32)
        table_id, idx_id = self.put(table), self.put([0])
        for round_, n in enumerate((900, 1, 1300, 900)):
            idx = rng.integers(0, table.size, n, dtype=np.uint32)
            self.call("upload", idx, id=idx_id)
            self.run_kernel(1, p if round_ == 0 else None, n, [round_], [table_id, idx_id])
            np.testing.assert_array_equal(self.get(100, n), cpu_ref.run(p, n, [round_], [table, idx]))

    def test_written_arrays_keep_their_content(self):
        p = rust_core.compile_source(DOUBLE)
        a = self.put([1, 2, 3])
        self.run_kernel(1, p, 3, [], [a])
        self.run_kernel(1, None, 3, [], [a])
        np.testing.assert_array_equal(self.get(a, 3), [4, 8, 12])

    def test_queued_launches_keep_their_own_arguments(self):
        p = rust_core.compile_source(GATHER)
        table, idx = self.put([10, 20, 30]), self.put([2, 0, 1, 2])
        # More launches than the queue holds, each with its own scalar and output.
        for k in range(200):
            self.run_kernel(1, p if k == 0 else None, 4, [k], [table, idx], out=1000 + k, defer=True)
        self.call("flush")
        for k in range(200):
            np.testing.assert_array_equal(self.get(1000 + k, 4), [30 * k, 10 * k + 1, 20 * k + 2, 30 * k + 3])

    def test_shared_memory_and_floats_match_the_reference(self):
        grouped = rust_core.compile_source(GROUPED)
        a = np.arange(700, dtype=np.uint32)
        self.run_kernel(1, grouped, 512, [], [self.put(a)])
        np.testing.assert_array_equal(self.get(100, 512), cpu_ref.run(grouped, 512, [], [a.copy()]))
        floats = rust_core.compile_source(FLOATS)
        x = np.random.default_rng(4).random(400, dtype=np.float32)
        scale = int(np.float32(1.7).view(np.uint32))
        self.run_kernel(2, floats, 400, [scale], [self.put(x.view(np.uint32))], out=101)
        want = rust_core.run(floats, 400, [1.7], [x.view(np.uint32).copy()], backend="cpu")
        np.testing.assert_array_equal(self.get(101, 400), want)

    def test_fault_drops_the_output_and_keeps_the_session(self):
        p = rust_core.compile_source(GATHER)
        table, bad, good = self.put([10, 20, 30]), self.put([0, 3]), self.put([0, 1])
        self.run_kernel(1, p, 2, [1], [table, good])
        with self.assertRaisesRegex(rust_core.RustError, "index out of bounds"):
            self.run_kernel(1, None, 2, [1], [table, bad])
        with self.assertRaisesRegex(rust_core.RustError, "unknown device array"):
            self.get(100, 2)
        self.run_kernel(1, None, 2, [1], [table, good])
        np.testing.assert_array_equal(self.get(100, 2), [10, 21])
        spin = rust_core.compile_source(SPIN, budget=50)
        with self.assertRaisesRegex(rust_core.RustError, "loop budget exhausted"):
            self.run_kernel(2, spin, 2, [], [self.put([0, 7])])

    def test_queued_fault_is_reported_by_the_next_wait(self):
        p = rust_core.compile_source(GATHER)
        table, bad, good = self.put([10, 20, 30]), self.put([0, 9]), self.put([0, 1])
        self.run_kernel(1, p, 2, [1], [table, bad], out=100, defer=True)
        self.run_kernel(1, None, 2, [1], [table, good], out=101, defer=True)
        with self.assertRaisesRegex(rust_core.RustError, "index out of bounds"):
            self.call("flush")
        with self.assertRaisesRegex(rust_core.RustError, "unknown device array"):
            self.get(101, 2)
        self.call("flush")  # reported once
        self.run_kernel(1, None, 2, [1], [table, good])
        np.testing.assert_array_equal(self.get(100, 2), [10, 21])

    def test_growing_an_array_does_not_take_a_queued_fault_early(self):
        p = rust_core.compile_source(GATHER)
        table, one, two, bad = self.put([10, 20, 30]), self.put([0]), self.put([0, 1]), self.put([0, 9])
        self.run_kernel(1, p, 1, [1], [table, one], out=50)
        self.run_kernel(1, None, 2, [1], [table, bad], out=60, defer=True)
        # Output 50 must grow while the launch that will fail is still queued.
        with self.assertRaisesRegex(rust_core.RustError, "index out of bounds"):
            self.run_kernel(1, None, 2, [1], [table, 60], out=50)
        self.run_kernel(1, None, 2, [1], [table, two], out=50)
        np.testing.assert_array_equal(self.get(50, 2), [10, 21])

    def test_more_than_the_card_holds_is_refused_and_the_session_stays(self):
        # 16 GB of results: refused from the driver's free figure, nothing is allocated.
        with self.assertRaisesRegex(rust_core.RustError, "not enough card memory"):
            self.call("run", key=1, program=asdict(rust_core.compile_source("def f(i: index) -> u32:\n    return u32(i)")),
                      n=4_000_000_000, scalars=[], arrays=[], out=99)
        table = self.put([1, 2, 3])
        self.assertEqual(list(self.get(table, 3)), [1, 2, 3])

    def test_empty_arrays_and_no_threads(self):
        p = rust_core.compile_source(GATHER)
        table, empty = self.put([1]), self.put([])
        self.assertEqual(self.get(empty, 0).size, 0)
        self.run_kernel(1, p, 0, [1], [table, empty])
        with self.assertRaisesRegex(rust_core.RustError, "unknown device array"):
            self.get(100, 0)
        # Nothing was launched, so no kernel was built: the program is sent again.
        with self.assertRaisesRegex(rust_core.RustError, "index out of bounds"):
            self.run_kernel(1, p, 1, [1], [table, empty])
        # An empty array can grow again.
        self.call("upload", words([0]), id=empty)
        self.run_kernel(1, None, 1, [5], [table, empty])
        np.testing.assert_array_equal(self.get(100, 1), [5])

    def test_invalid_requests(self):
        p = rust_core.compile_source(DOUBLE)
        a = self.put([1, 2])
        for message, kwargs in (
            ("unknown kernel", dict(key=9, program=None, n=2, scalars=[], arrays=[a], out=100)),
            ("wrong number of arguments", dict(key=1, program=asdict(p), n=2, scalars=[1], arrays=[a], out=100)),
            ("also an argument", dict(key=1, program=asdict(p), n=2, scalars=[], arrays=[a], out=a)),
            ("unknown device array", dict(key=1, program=asdict(p), n=2, scalars=[], arrays=[55], out=100)),
            ("unknown opcode", dict(key=2, program={**asdict(p), "code": [200]}, n=2, scalars=[], arrays=[a], out=100)),
        ):
            with self.assertRaisesRegex(rust_core.RustError, message):
                self.call("run", **kwargs)
        with self.assertRaisesRegex(rust_core.RustError, "download length"):
            self.get(a, 3)
        with self.assertRaisesRegex(rust_core.RustError, "unknown operation"):
            self.call("resize")
        with self.assertRaisesRegex(rust_core.RustError, "CUDA error"):
            rust_core.cuda_resident("open", device=99)
        closed = rust_core.cuda_resident("open")["ctx"]
        rust_core.cuda_resident("close", ctx=closed)
        with self.assertRaisesRegex(rust_core.RustError, "unknown CUDA context"):
            rust_core.cuda_resident("flush", ctx=closed)
        np.testing.assert_array_equal(self.get(a, 2), [1, 2])

    def test_threads_share_a_session(self):
        p = rust_core.compile_source(GATHER)
        table = self.put(np.arange(100))
        self.run_kernel(1, p, 1, [1], [table, self.put([0])])
        failures = []

        def work(slot):
            try:
                idx_id, out_id = 2000 + slot, 3000 + slot
                for round_ in range(40):
                    self.call("upload", words([round_, slot]), id=idx_id)
                    self.run_kernel(1, None, 2, [3], [table, idx_id], out=out_id, defer=round_ % 2 == 0)
                    np.testing.assert_array_equal(self.get(out_id, 2), [3 * round_, 3 * slot + 1])
            except Exception as error:  # reported by the main thread
                failures.append(error)

        workers = [threading.Thread(target=work, args=(slot,)) for slot in range(4)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()

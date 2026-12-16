"""Runs of different threads overlap on a CUDA card: each gets its own queue and must still give
the bits of the reference, also after a fault in another thread."""
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from synbit import rust_core
from synbit.blocks import Flow, _device, put
from synbit.cpu_ref import Fault

THREADS = 6


def shapes():
    """Different flows, so the threads run different kernels at the same time."""
    return [
        (Flow("i32").map("x * 3 + 1"), "add"),
        (Flow("i32").filter("x % 3 == 0").map("x + 7"), "max"),
        (Flow("f32").map("x * x"), "min"),
        (Flow("i32").filter("x > 40"), "add"),
    ]


class OverlapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.device = _device("gpu")
        except Exception as error:        # no CUDA card on this machine
            raise unittest.SkipTest(f"no CUDA card: {error}")
        cls.rng = np.random.default_rng(5)

    def data(self, flow, n):
        if flow.dtype == "f32":
            return self.rng.standard_normal(n).astype(np.float32)
        return self.rng.integers(0, 100, n, dtype=np.int32)

    def test_threads_give_the_bits_of_the_reference(self):
        for n in (1, 777, 30_000):
            jobs = [(flow, op, self.data(flow, n)) for flow, op in shapes() * 2]
            want = [flow.reduce(data, op, backend="ref") for flow, op, data in jobs]
            for _ in range(3):
                with ThreadPoolExecutor(THREADS) as pool:
                    got = list(pool.map(lambda j: j[0].reduce(j[2], j[1], backend="gpu"), jobs))
                self.assertEqual(got, want, n)

    def test_one_thread_repeats_with_reused_buffers(self):
        data = self.rng.integers(0, 100, 30_000, dtype=np.int32)
        flow = Flow("i32").filter("x > 10").map("x * 2")
        want = flow.reduce(data, "add", backend="ref")
        for _ in range(20):
            self.assertEqual(flow.reduce(data, "add", backend="gpu"), want)

    def test_collect_and_scan_from_threads(self):
        data = self.rng.integers(0, 100, 20_000, dtype=np.int32)
        want_kept = Flow("i32").filter("x > 50").collect(data, backend="ref")
        want_scan = Flow("i32").scan(data, "add", backend="ref")

        def work(k):
            if k % 2:
                return Flow("i32").filter("x > 50").collect(data, backend="gpu").get()
            return Flow("i32").scan(data, "add", backend="gpu").get()

        with ThreadPoolExecutor(THREADS) as pool:
            got = list(pool.map(work, range(12)))
        for k, value in enumerate(got):
            self.assertEqual(value.tobytes(), (want_kept if k % 2 else want_scan).tobytes(), k)

    def test_a_held_array_is_read_from_every_lane(self):
        data = self.rng.integers(0, 1000, 60_000, dtype=np.int32)
        with put(data, "gpu") as held, ThreadPoolExecutor(THREADS) as pool:
            got = list(pool.map(lambda k: Flow("i32").map(f"x + {k}").reduce(held), range(12)))
        self.assertEqual(got, [int(data.sum()) + k * data.size for k in range(12)])

    def fault_run(self):
        """A run of its own whose kernel reads outside its array, so the card reports a fault."""
        source = "def broken(t: index, a: u32s) -> u32:\n    return a[t + 1000000]\n"
        program = rust_core.compile_source(source)
        device = self.device
        with device.session():
            device.begin()
            held, out = device.alloc(64, np.zeros(64, np.uint32)), device.output(64)
            try:
                device.launch(source, program, 64, [], [(held, 64)], out)
                device.check()
            finally:
                device.free(held)
                device.free(out)

    def test_a_fault_in_one_thread_does_not_reach_another(self):
        data = np.arange(1, 5000, dtype=np.int32)
        good = Flow("i32").map("x * 2")
        want = good.reduce(data, "add", backend="ref")
        stop, faults, broken = threading.Event(), [], []

        def noisy():
            try:
                while not stop.is_set():
                    with self.assertRaises(Fault):
                        self.fault_run()
                    faults.append(1)
            except BaseException as error:  # reported by the main thread
                broken.append(error)

        thread = threading.Thread(target=noisy)
        thread.start()
        try:
            for _ in range(30):
                self.assertEqual(good.reduce(data, "add", backend="gpu"), want)
        finally:
            stop.set()
            thread.join()
        self.assertEqual(broken, [])
        self.assertTrue(faults)
        with self.assertRaises(Fault):
            self.fault_run()
        self.assertEqual(good.reduce(data, "add", backend="gpu"), want)    # the lanes work after faults


if __name__ == "__main__":
    unittest.main()

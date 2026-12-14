"""What a run copies back and what the session recycles: results must not depend on either."""
import threading
import unittest

import numpy as np

from synbit import agent, progfile, rust_core

# Reads `a`, stores into `b`, updates `c` atomically and only reads `d`.
MIXED = """def mixed(t: index, a: i32s, b: i32s, c: i32s, d: i32s) -> i32:
    b[t] = a[t] + d[t]
    atomic_add(c, 0, a[t])
    return d[t] * 2
"""
BUMP = "def k(t: index, a: i32s) -> None:\n    a[t] = a[t] + 1\n"
TWICE = "def k(t: index, a: i32s) -> i32:\n    return a[t] * 2\n"


def words(values):
    return np.array(values, np.int32).view(np.uint32).copy()


def backends():
    found = ["cpu"]
    probe = rust_core.compile_source("def k(t: index) -> u32:\n    return u32(t)\n")
    for name in ("gpu", "vulkan"):
        try:
            rust_core.run(probe, 4, backend=name)
            found.append(name)
        except rust_core.RustError:
            pass
    return found


BACKENDS = backends()


class Copies(unittest.TestCase):
    """rust_core.run downloads only the arrays a kernel can change."""

    def setUp(self):
        self.program = rust_core.compile_source(MIXED)

    def inputs(self):
        return [words(range(100)), words([0] * 100), words([5]), words(range(100, 200))]

    def test_written_arrays_come_back_and_read_ones_are_untouched(self):
        want = self.inputs()
        out = rust_core.run(self.program, 100, (), want, backend="cpu")
        np.testing.assert_array_equal(want[1], words([2 * i + 100 for i in range(100)]))
        self.assertEqual(want[2][0], 5 + sum(range(100)))
        for backend in BACKENDS:
            # A program loaded from saved bytes goes through the same rule.
            for program in (self.program, rust_core.decode(progfile.encode(self.program))):
                got = self.inputs()
                result = rust_core.run(program, 100, (), got, backend=backend)
                np.testing.assert_array_equal(result, out, backend)
                for expected, array in zip(want, got):
                    np.testing.assert_array_equal(array, expected, backend)

    def test_overlapping_and_strided_arguments_match_the_reference(self):
        def call(backend):
            base = words(range(40))
            # The same memory as a written and a read argument, and a non-contiguous view.
            spaced = words([0] * 20)
            arrays = [base, spaced[::2], words([0]), base]
            rust_core.run(self.program, 10, (), arrays, backend=backend)
            return base, spaced, arrays[2]

        want = call("cpu")
        for backend in BACKENDS[1:]:
            for expected, array in zip(want, call(backend)):
                np.testing.assert_array_equal(array, expected, backend)

    def test_no_threads_and_empty_arrays(self):
        program = rust_core.compile_source(BUMP)
        for backend in BACKENDS:
            array = words([1, 2])
            self.assertEqual(rust_core.run(program, 0, (), [array], backend=backend).size, 0)
            np.testing.assert_array_equal(array, words([1, 2]), backend)
            self.assertEqual(rust_core.run(program, 0, (), [words([])], backend=backend).size, 0)

    def test_a_fault_is_reported_and_the_next_call_is_right(self):
        program = rust_core.compile_source(BUMP)
        for backend in BACKENDS:
            with self.assertRaises(rust_core.RustError, msg=backend):
                rust_core.run(program, 4, (), [words([1, 2])], backend=backend)
            array = words([1, 2])
            rust_core.run(program, 2, (), [array], backend=backend)
            np.testing.assert_array_equal(array, words([2, 3]), backend)


class Recycling(unittest.TestCase):
    """Buffers of freed handles are used again without leaking old contents."""

    def session(self):
        s = agent.Session()
        self.addCleanup(s.close)
        return s

    def test_free_then_run_reuses_buffers_and_gives_new_answers(self):
        for backend in BACKENDS[1:]:
            s = self.session()
            for turn in range(6):
                values = list(range(turn, turn + 64))
                h = s.put(values)["h"]
                reply = s.run(TWICE, 64, [h], backend, verify=False, stats=False)
                np.testing.assert_array_equal(s.read(reply["out"]), [2 * v for v in values], backend)
                s.free([h, reply["out"]])
            usage = s.usage()["gpu" if backend == "gpu" else "vulkan"]
            self.assertGreaterEqual(usage["reused"], 8, backend)
            self.assertEqual(usage["held"], 0, backend)

    def test_many_sizes_do_not_pile_up_spares(self):
        for backend in BACKENDS[1:]:
            s = self.session()
            for n in range(1, 101):
                h = s.put(list(range(n)))["h"]
                reply = s.run(TWICE, n, [h], backend, verify=False, stats=False)
                s.free([h, reply["out"]])
            usage = s.usage()["gpu" if backend == "gpu" else "vulkan"]
            self.assertLessEqual(usage["spare"], agent._Pool.MAX_SPARES, backend)

    def test_a_kernel_without_a_result_still_writes_its_arrays(self):
        for backend in BACKENDS:
            s = self.session()
            h = s.put([1, 2, 3])["h"]
            for check in (False, True):
                reply = s.run(BUMP, 3, [h], backend, verify=check, stats=False)
                self.assertTrue(reply["ok"], reply)
                np.testing.assert_array_equal(s.read(reply["arrays"][0]), [2, 3, 4], backend)

    def test_threads_running_and_freeing_together(self):
        for backend in BACKENDS[1:]:
            s, wrong = self.session(), []

            def work(start):
                try:
                    for turn in range(8):
                        values = list(range(start + turn, start + turn + 32))
                        h = s.put(values)["h"]
                        reply = s.run(TWICE, 32, [h], backend, verify=False, stats=False)
                        if list(s.read(reply["out"])) != [2 * v for v in values]:
                            wrong.append(values)
                        s.free([h, reply["out"]])
                except Exception as error:     # a failure in a thread must fail the test
                    wrong.append(error)

            threads = [threading.Thread(target=work, args=(1000 * i,)) for i in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(wrong, [], backend)


if __name__ == "__main__":
    unittest.main()

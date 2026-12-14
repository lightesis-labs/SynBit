"""More than 64 registers (program format v6): the same results on every backend,
faults, the version rules and damaged bytes. Python (cpu_ref) is the reference."""
from dataclasses import replace
import unittest

import numpy as np

from synbit import compiler, cpu_ref, ispc_cpu, progfile, rust_core
from synbit.backends import Runner
from synbit.cuda import Gpu
from synbit.isa import LEGACY_REGS, MAX_REGS
from machine import CARDS, MODES
from test_atomic import bytes_from_words


def wide(count, extra=""):
    """`count` values alive at the same time, added up at the end."""
    names = [f"v{k}" for k in range(count)]
    lines = ["def wide(i: index, a: u32s) -> u32:"]
    lines += [f"    {name} = a[(i + {k}) % len(a)] * u32({k + 3})" for k, name in enumerate(names)]
    lines += [extra] if extra else []
    lines += ["    total = u32(0)"] + [f"    total = total + {name}" for name in names]
    lines += ["    return total"]
    return "\n".join(lines) + "\n"


def deep(count):
    """`count` values alive together, each made from the one before (no constants)."""
    lines = ["def deep(i: index, a: u32s) -> u32:", "    v0 = a[i]"]
    lines += [f"    v{k} = v{k - 1} * v{k - 1} + v{k - 1}" for k in range(1, count)]
    lines += ["    total = u32(0)"] + [f"    total = total + v{k}" for k in range(count)]
    return "\n".join(lines + ["    return total"]) + "\n"


# 90 values alive across a loop, so nothing can share a register.
LOOP = """
def loop(i: index, n: i32, a: u32s) -> u32:
""" + "".join(f"    v{k} = a[(i + {k}) % len(a)] + u32({k})\n" for k in range(90)) + """    k = 0
    while k < n:
""" + "".join(f"        v{k} = v{k} * u32(3) + v{(k + 1) % 90}\n" for k in range(90)) + """        k += 1
    return """ + " ^ ".join(f"v{k}" for k in range(90)) + "\n"


class WideProgramBytes(unittest.TestCase):
    def test_limits(self):
        self.assertEqual((LEGACY_REGS, MAX_REGS), (64, 256))

    def test_version_follows_the_register_count(self):
        small = compiler.compile_source(wide(10))
        big = compiler.compile_source(wide(100))
        self.assertLessEqual(small.n_regs, LEGACY_REGS)
        self.assertGreater(big.n_regs, LEGACY_REGS)
        self.assertEqual(progfile.to_words(small)[1], 2)
        self.assertEqual(progfile.to_words(big)[1], progfile.REGS_VERSION)
        self.assertEqual(rust_core.encode(big), progfile.encode(big))
        for decode in (progfile.decode, rust_core.decode):
            q = decode(progfile.encode(big))
            self.assertEqual(replace(q, scalar_names=big.scalar_names, array_names=big.array_names), big)

    def test_old_versions_cannot_carry_more_registers(self):
        big = compiler.compile_source(wide(100))
        words = progfile.to_words(big)
        for decode in (progfile.decode, rust_core.decode):
            forged = list(words)
            forged[1] = 5     # same header as v6, so only the register count is wrong
            with self.assertRaisesRegex(ValueError, "v6"):
                decode(bytes_from_words(forged))
            for version in (2, 3, 4):   # the older headers have one word less
                forged = list(words)
                forged[1] = version
                with self.assertRaises(ValueError, msg=version):
                    decode(bytes_from_words(forged))
            for count in (0, 1, MAX_REGS + 1, 1 << 20):   # bad register count in the header
                forged = list(words)
                forged[4] = count
                with self.assertRaises(ValueError, msg=count):
                    decode(bytes_from_words(forged))
            damaged = bytearray(progfile.encode(big))
            damaged[4 * 20] ^= 1
            with self.assertRaisesRegex(ValueError, "checksum"):
                decode(damaged)

    def test_exactly_the_largest_count_is_accepted(self):
        big = compiler.compile_source(wide(100))
        for count, ok in ((MAX_REGS, True), (MAX_REGS + 1, False)):
            program = replace(big, n_regs=count)
            for encode in (progfile.encode, rust_core.encode):
                if ok:
                    encode(program)
                else:
                    with self.assertRaises(ValueError):
                        encode(program)

    def test_too_many_values_alive_together_are_refused(self):
        for compile_source in (compiler.compile_source, rust_core.compile_source):
            with self.assertRaisesRegex(ValueError, "too many registers"):
                compile_source(deep(MAX_REGS))


class WidePrograms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu() if "gpu" in CARDS else None

    def compile(self, src, budget=1 << 24):
        p = compiler.compile_source(src, budget)
        self.assertEqual(p, rust_core.compile_source(src, budget))   # both compilers agree
        self.assertGreater(p.n_regs, LEGACY_REGS)
        return p

    def execute(self, mode, p, n, scalars, data):
        if mode == "python":
            return cpu_ref.run(p, n, scalars, data)
        if mode in ("cpu", "gpu", "vulkan"):
            return rust_core.run(p, n, scalars, data, backend=mode)
        runner = Runner(self.gpu, p, mode)
        try:
            return runner.run(n, scalars, data)
        finally:
            runner.close()

    def compare(self, p, n, arrays, scalars=(), error=None):
        expected = None
        for mode in MODES:
            data = [a.copy() for a in arrays]
            if error:
                with self.assertRaisesRegex((cpu_ref.Fault, rust_core.RustError), error, msg=mode):
                    self.execute(mode, p, n, scalars, data)
                continue
            got = [self.execute(mode, p, n, scalars, data)] + data
            if expected is None:
                expected = got
            for want, have in zip(expected, got):
                np.testing.assert_array_equal(want, have, err_msg=mode)
        return expected

    def test_results_equal_on_every_backend_and_plain_python(self):
        p = self.compile(wide(100))
        a = np.arange(1, 500, dtype=np.uint32) * np.uint32(2654435761)
        for n in (1, 255, 256, 1000):
            out, = self.compare(p, n, [a])[:1]
            for t in range(0, n, max(1, n // 20)):
                want = sum(int(a[(t + k) % a.size]) * (k + 3) for k in range(100)) % (1 << 32)
                self.assertEqual(int(out[t]), want, (n, t))

    def test_values_alive_across_a_loop(self):
        p = self.compile(LOOP)
        self.assertGreaterEqual(p.n_regs, 90)
        a = np.arange(300, dtype=np.uint32) * np.uint32(40503)
        for rounds in (0, 1, 5):
            self.compare(p, 700, [a], [rounds])

    def test_the_largest_register_count_runs(self):
        p = compiler.compile_source(deep(MAX_REGS - 1))
        self.assertEqual(p.n_regs, MAX_REGS)
        self.assertEqual(p, rust_core.compile_source(deep(MAX_REGS - 1)))
        self.compare(p, 300, [np.arange(1, 400, dtype=np.uint32)])

    def test_ispc_path_equals_the_reference_when_available(self):
        p = self.compile(wide(100))
        a = np.arange(1, 5000, dtype=np.uint32)
        got = ispc_cpu.try_run(p, 20000, [], [a.copy()])
        if got is None:
            self.skipTest("the ISPC path is not available on this machine")
        np.testing.assert_array_equal(got, cpu_ref.run(p, 20000, [], [a.copy()]))

    def test_faults(self):
        out_of_bounds = self.compile(wide(100, "    v0 = a[i + 1000]"))
        self.compare(out_of_bounds, 8, [np.zeros(8, np.uint32)], error="out of bounds")
        stuck = self.compile(LOOP, 8)
        self.compare(stuck, 64, [np.zeros(8, np.uint32)], [1000], error="budget")


if __name__ == "__main__":
    unittest.main()

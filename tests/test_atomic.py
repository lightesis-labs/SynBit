"""Cross-check shared integer updates, their transport and conflict diagnostics."""
from dataclasses import asdict, replace
import shutil
import subprocess
import unittest
import zlib

import numpy as np

import kernels
from machine import BACKENDS, CARDS, CUDA_MODES, MODES, needs
from synbit import agent, compiler, cpu_ref, progfile, races, rust_core
from synbit.backends import Runner
from synbit.cuda import Gpu
from synbit.isa import CODE, Program, pack


PLAIN = "def count(i: index, c: u32s) -> None:\n c[0] += 1"
SAFE = "def count(i: index, c: u32s) -> None:\n atomic_add(c, 0, 1)"
MIXED = """
def collect(i: index, x: i32s, s: i32s, u: u32s) -> i32:
    v = x[i]
    atomic_min(s, 0, v)
    atomic_max(s, 1, v)
    atomic_min(u, 0, u32(v))
    atomic_max(u, 1, u32(v))
    if i % 3:
        for j in range(2):
            atomic_add(s, 2 + min(i % 4, 2), max(-3, min(v, 5)))
            atomic_add(u, 2 + j, u32(v))
    return v
"""


def bytes_from_words(words):
    # Rebuild the checksum so a forged header reaches the verifier.
    body = np.array(words[:-1], dtype="<u4").tobytes()
    return body + zlib.crc32(body).to_bytes(4, "little")


class AtomicPrograms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gpu = Gpu() if "gpu" in CARDS else None
        cls.validator = shutil.which("spirv-val")

    def compile(self, src, budget=1 << 24):
        p = compiler.compile_source(src, budget)
        self.assertEqual(p, rust_core.compile_source(src, budget))
        return p

    def execute(self, mode, p, n, data):
        if mode == "python":
            return cpu_ref.run(p, n, arrays=data)
        if mode in ("cpu", "gpu", "vulkan"):
            return rust_core.run(p, n, arrays=data, backend=mode)
        return Runner(self.gpu, p, mode).run(n, arrays=data)

    def compare(self, p, n, arrays, error=None):
        if self.validator:
            words = rust_core.request("spirv", program=asdict(p))
            subprocess.run([self.validator, "--target-env", "vulkan1.2", "-"],
                           input=np.asarray(words, dtype="<u4").tobytes(), check=True)
        for mode in MODES:
            data = [a.copy() for a in arrays]
            if error:
                with self.assertRaisesRegex((cpu_ref.Fault, rust_core.RustError), error, msg=mode):
                    self.execute(mode, p, n, data)
                continue
            out = self.execute(mode, p, n, data)
            if mode == "python":
                expected = [out] + data
            else:
                for want, got in zip(expected, [out] + data):
                    np.testing.assert_array_equal(want, got, err_msg=mode)
        if not error:
            return expected

    def test_lost_updates_and_atomic_counter(self):
        n = 65536
        plain = self.compile(PLAIN)
        c = np.zeros(1, np.uint32)
        report, = races.check(plain, n, arrays=[c])
        self.assertEqual((report.slot, report.index, report.first.thread, report.second.thread), (0, 0, 0, 1))
        self.assertEqual(c[0], 0)
        cpu_ref.run(plain, n, arrays=[c])
        self.assertEqual(c[0], n)
        c.fill(0)
        self.execute("cpu", plain, n, [c])
        self.assertEqual(c[0], n)
        # A race may occasionally produce the right count. Never require it to fail.
        for mode in CARDS + CUDA_MODES:
            c.fill(0)
            out = self.execute(mode, plain, n, [c])
            np.testing.assert_array_equal(out, np.arange(n, dtype=np.uint32))
        safe = self.compile(SAFE)
        c.fill(0)
        self.assertFalse(races.check(safe, n, arrays=[c]))
        self.assertEqual(self.compare(safe, n, [c])[1][0], n)

    def test_signed_unsigned_extrema_wrap_and_divergent_indices(self):
        p = self.compile(MIXED)
        x = np.tile(np.array([-2147483648, -1, 0, 1, 2147483647, 7, -12], np.int32), 129)
        s = np.array([0, 0, 2147483647, 2147483647, 2147483647], np.int32)
        u = np.array([0xffffffff, 0, 0xffffffff, 1], np.uint32)
        out, _, signed, unsigned = self.compare(p, len(x), [x.view(np.uint32), s.view(np.uint32), u])
        np.testing.assert_array_equal(out, x.view(np.uint32))
        want_s = [int(x.min()), int(x.max()), *map(int, s[2:])]
        want_u = [0, 0xffffffff, *map(int, u[2:])]
        for i, v in enumerate(map(int, x)):
            if i % 3:
                want_s[2 + min(i % 4, 2)] += 2 * max(-3, min(v, 5))
                want_u[2] += v
                want_u[3] += v
        np.testing.assert_array_equal(signed, np.array(want_s).astype(np.uint32))
        np.testing.assert_array_equal(unsigned, np.array(want_u).astype(np.uint32))

    def test_faults(self):
        for op in ("atomic_add", "atomic_min", "atomic_max"):
            src = f"def f(i: index, a: i32s) -> None:\n if i % 2:\n  {op}(a, i, -1)"
            self.compare(self.compile(src), 34, [np.zeros(33, np.uint32)], "bounds")
        self.compare(self.compile(SAFE.replace(", 0,", ", -1,")), 1, [np.zeros(1, np.uint32)], "bounds")
        self.compare(self.compile(SAFE), 32, [np.zeros(0, np.uint32)], "bounds")
        self.compare(self.compile(SAFE.replace(" atomic", " while 1:\n  atomic"), 2),
                     32, [np.zeros(1, np.uint32)], "budget")

    def test_irreducible_loop(self):
        # Odd threads enter after the update. Others enter at the update.
        code = [pack("CONST", 1, 0), pack("CONST", 2, 1), pack("AND", 3, 0, 2),
                pack("JZ", 3, 5), pack("JMP", 0, 6), pack("ATOMIC_ADD", 2, 0, 4),
                pack("SUB", 1, 1, 2), pack("JZ", 1, 9), pack("JMP", 0, 5), pack("RET", 2)]
        p = Program(code, [5, 1], 5, [], ["u32"], "u32", 100)
        self.assertEqual(self.compare(p, 8, [np.zeros(1, np.uint32)])[1][0], 36)
        self.compare(replace(p, budget=2), 8, [np.zeros(1, np.uint32)], "budget")

    @needs("vulkan")
    def test_resident_and_steps(self):
        session = agent.Session(verify_threads=4)
        handle = session.put([7], "u32")["h"]
        for mode in CARDS:
            for n in (1000, 999):
                result = session.run(SAFE, n, [handle], backend=mode)
                self.assertTrue(result["ok"], result)
                self.assertEqual(session.get(result["arrays"][0])["values"], [7 + n])
                self.assertEqual(session.get(handle)["values"], [7])
        p = self.compile(SAFE)
        c = np.array([7], np.uint32)
        step = (0, 1024, (), [0], 1)
        rust_core.vulkan_steps([p], [step, step], [c, np.zeros(1024, np.uint32)], repeats=2)
        self.assertEqual(c[0], 2055)

    def test_rejected_source(self):
        for stmt in ("atomic_add(c, 0)", "atomic_min(c, 0, value=1)", "atomic_max(i, 0, 1)",
                     "atomic_add(c, 0.0, 1)", "atomic_add(c, 0, 1.0)", "atomic_max(c, 0, i)",
                     "v = atomic_min(c, 0, 1)", "atomic_add(f, 0, 1.0)", "return atomic_add(c, 0, 1)"):
            src = f"def f1(i: index, c: u32s, f: f32s) -> None:\n {stmt}"
            for compile_fn in (compiler.compile_source, rust_core.compile_source):
                with self.assertRaises(ValueError, msg=stmt):
                    compile_fn(src)

    def test_v2_programs(self):
        self.assertEqual([CODE[k] for k in ("RET", "ATOMIC_ADD", "ATOMIC_MIN", "ATOMIC_MAX")],
                         [41, 42, 43, 44])
        for fn in kernels.ALL:
            for module in (compiler, rust_core):
                p = module.compile_kernel(fn)
                self.assertEqual(progfile.to_words(p)[1], 2)
                self.assertEqual(rust_core.encode(p), progfile.encode(p))

    def test_versions_damage_and_forgery(self):
        p = self.compile(SAFE)
        words = progfile.to_words(p)
        self.assertEqual(words[1], 3)
        saved = progfile.encode(p)
        self.assertEqual(rust_core.encode(p), saved)
        pc = next(i for i, w in enumerate(p.code) if w & 255 == CODE["ATOMIC_ADD"])
        column = 11 + len(p.consts) + pc
        damaged = bytearray(saved)
        damaged[4 * column] ^= 1
        old = progfile.to_words(self.compile(PLAIN))
        old[1] = 3
        for decode in (progfile.decode, rust_core.decode):
            loaded = decode(saved)
            self.assertEqual(loaded.code, p.code)
            self.assertEqual(self.compare(loaded, 513, [np.zeros(1, np.uint32)])[1][0], 513)
            self.assertEqual(progfile.to_words(decode(bytes_from_words(old)))[1], 2)
            with self.assertRaisesRegex(ValueError, "checksum"):
                decode(damaged)
            for offset, value in ((1, 2), (1, 5), (5, 1 << 31), (9, 0), (9, 3), (column, 255),
                                  (column, pack("ATOMIC_MAX", 0, 1, 0)),
                                  (column, pack("ATOMIC_MIN", 0, 0, p.n_regs)),
                                  (column, pack("ATOMIC_ADD", p.n_regs, 0, 0))):
                forged = words.copy()
                forged[offset] = value
                with self.assertRaises(ValueError):
                    decode(bytes_from_words(forged))


class Conflicts(unittest.TestCase):
    def check(self, body):
        p = compiler.compile_source("def f(i: index, a: i32s) -> None:\n " + body)
        a = np.zeros(4, np.uint32)
        result = races.check(p, 4, arrays=[a])
        np.testing.assert_array_equal(a, np.zeros_like(a))
        return result

    def test_conflicting_accesses(self):
        for body in ("a[0] = i", "a[0] = 1\n if i == 0:\n  a[0] = 2",
                     "if i:\n  a[0] = 1\n else:\n  v = a[0]",
                     "if i:\n  v = a[0]\n else:\n  a[0] = 1",
                     "if i:\n  atomic_min(a, 0, 1)\n else:\n  a[0] = 1",
                     "if i:\n  atomic_max(a, 0, 1)\n else:\n  v = a[0]"):
            self.assertEqual(len(self.check(body)), 1, body)
        self.assertEqual({r.index for r in self.check("a[i % 2] += 1")}, {0, 1})

    def test_no_conflict(self):
        for body in ("a[i] += 1", "v = a[0]", "a[0] = 5", "atomic_min(a, 0, i)",
                     "atomic_max(a, 0, i)", "atomic_add(a, 0, i)", "if not i:\n  a[0] += 1"):
            self.assertFalse(self.check(body), body)
        with self.assertRaisesRegex(cpu_ref.Fault, "bounds"):
            self.check("atomic_add(a, -1, i)")

"""Differential checks: Rust compiler/program bytes/CPU/Driver and direct PTX."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import numpy as np

import kernels
from machine import BACKENDS, CARDS, CUDA_MODES, needs
from synbit import cpu_ref, progfile, rust_core
from synbit.compiler import CompileError, compile_kernel, compile_source
from synbit.isa import NAMES, Program, pack
from synbit.backends import Runner
from synbit.cuda import Gpu
import test_synbit as reference

CLI = Path(rust_core.ROOT, "rust", "target", "release", "synbit.exe" if os.name == "nt" else "synbit")


# Every control flow shape the compiler can emit, nested in each other.
NESTED_FLOW = """
def f(i: index, bound: i32, out: u32s) -> u32:
    total = u32(0)
    a = 0
    while a < bound and (total < u32(1000) or i == 0):
        a += 1
        if a == 2:
            continue
        elif a == 7 and i % 3 == 0 or i == 11:
            break
        else:
            b = 0
            while 1:
                b += 1
                if b > a:
                    break
                if b == 4:
                    if i & 1:
                        continue
                    else:
                        total += u32(100)
                if i == 13 and b == 3:
                    return total + u32(7)
                total += u32(b)
        while a > 100:
            pass
    if i > 50:
        if i > 100:
            out[i] = total
        else:
            return total * u32(2)
    elif i:
        pass
    else:
        out[i] = u32(1)
    return total
"""


def uses_switch(program):
    """Whether the Vulkan module needed the general jump dispatch (OpSwitch)."""
    words = rust_core.request("spirv", program=asdict(program))
    at = 5
    while at < len(words):
        if words[at] & 0xFFFF == 251:
            return True
        at += words[at] >> 16
    return False


class RustPrograms(reference.Programs):
    MODES = ("rust",) if "gpu" in CARDS else ()

    @needs("gpu")
    def test_direct_ptx_does_not_require_nvrtc(self):
        with patch("synbit.cuda._load_nvrtc", side_effect=AssertionError("NVRTC must not be used")):
            gpu = Gpu()
            p = rust_core.compile_source("def f(i: index) -> i32:\n return i * 3")
            np.testing.assert_array_equal(Runner(gpu, p).run(17), np.arange(17, dtype=np.uint32) * 3)

    def all_backends(self, program, n, scalars, arrays):
        reference = super().all_backends(program, n, scalars, arrays)
        # The entire execution path runs inside Rust, including CUDA loading,
        # memory ownership, launch, fault checks and cleanup.
        for mode in BACKENDS:
            data = [a.copy() for a in arrays]
            out = rust_core.run(program, n, scalars, data, backend=mode)
            for want, got in zip(reference, [out] + data):
                np.testing.assert_array_equal(want, got, err_msg=f"Rust {mode}")
        return reference

    def test_standalone_faults_and_arguments(self):
        programs = [
            (compile_source("def f(i: index, a: i32s) -> i32:\n return a[i+5]"), [np.zeros(8, np.uint32)], "bounds"),
            (compile_source("def f(i: index) -> i32:\n while 1:\n  pass", budget=10), [], "budget"),
        ]
        for backend in BACKENDS:
            for p, arrays, message in programs:
                with self.assertRaisesRegex(rust_core.RustError, message):
                    rust_core.run(p, 8, arrays=arrays, backend=backend)
            with self.assertRaisesRegex(ValueError, "arguments"):
                rust_core.run(programs[0][0], 1, backend=backend)

    def test_aliased_registers_and_float_boundaries(self):
        # Exercise real instruction-level aliases, including r0, which the
        # source compiler usually avoids. Values cover signed overflow,
        # division by zero, subnormals, signed zero, infinities and NaNs.
        values = np.array([0, 1, 2, 31, 32, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF,
                           0x007FFFFF, 0x00800000, 0x3F800000, 0xBF800000,
                           0x7F800000, 0xFF800000, 0x7FC00001, 0x7F800001], np.uint32)
        x = np.repeat(values, len(values))
        y = np.tile(values, len(values))
        for op in list(range(2, 36)):
            for dest in range(4):
                name = NAMES[op]
                b = 0 if op == 2 or op >= 30 else 2
                p = Program([pack("LOAD", 1, 0, 0), pack("LOAD", 2, 1, 0),
                             pack(name, dest, 1, b), pack("RET", dest)],
                            [], 4, [], ["u32", "u32"], "u32")
                want = cpu_ref.run(p, len(x), arrays=[x, y])
                results = [(backend, rust_core.run(p, len(x), arrays=[x.copy(), y.copy()], backend=backend))
                           for backend in BACKENDS]
                if self.gpu:
                    results.append(("PTX", Runner(self.gpu, p).run(len(x), arrays=[x.copy(), y.copy()])))
                for label, got in results:
                    self.assert_same_bits(want, got, 10 <= op <= 13, f"{label} {name} d={dest}")

    @staticmethod
    def assert_same_bits(want, got, arithmetic, label):
        if arithmetic:
            # IEEE permits different payloads for arithmetic NaNs.
            nan = np.isnan(want.view(np.float32))
            np.testing.assert_array_equal(nan, np.isnan(got.view(np.float32)), err_msg=label)
            np.testing.assert_array_equal(want[~nan], got[~nan], err_msg=label)
        else:
            np.testing.assert_array_equal(want, got, err_msg=label)

    def test_nqueens_backtracking(self):
        p = rust_core.compile_kernel(kernels.nqueens)
        for n, split, solutions in ((6, 2, 4), (8, 3, 92), (9, 0, 352)):
            out = self.all_backends(p, n ** split, (n, split), [])[0]
            self.assertEqual(int(out.sum()), solutions)

    def test_nested_control_flow(self):
        # Vulkan gets real ifs and loops for everything the compiler emits.
        p = rust_core.compile_source(NESTED_FLOW)
        self.assertFalse(uses_switch(p))
        for bound in (0, 1, 5, 9):
            self.all_backends(p, 200, (bound,), [np.zeros(200, np.uint32)])

    def test_jumps_that_do_not_nest(self):
        # Damaged or hand-made bitmaps may jump anywhere; both GPU APIs must still
        # run them, with the same results and faults. NVIDIA's optimiser got this
        # one wrong, on both the direct PTX and the CUDA C path.
        def jump(op, register, target):
            return pack(op, register, target & 255, target >> 8)

        # r1 counts down; the loop is entered in the middle when r0 is odd.
        code = [pack("CONST", 1, 0), pack("CONST", 2, 1), pack("AND", 3, 0, 2),
                jump("JZ", 3, 5), jump("JMP", 0, 6),
                pack("ADD", 4, 4, 2), pack("SUB", 1, 1, 2),
                jump("JZ", 1, 9), jump("JMP", 0, 5), pack("RET", 4)]
        for budget, message in ((100, None), (2, "budget")):
            p = Program(code, [5, 1], 5, [], [], "u32", budget)
            self.assertTrue(uses_switch(p))
            for backend in BACKENDS:
                if message:
                    with self.assertRaisesRegex(rust_core.RustError, message):
                        rust_core.run(p, 8, backend=backend)
                else:
                    np.testing.assert_array_equal(rust_core.run(p, 8, backend=backend),
                                                  cpu_ref.run(p, 8), err_msg=backend)
            for mode in CUDA_MODES:
                runner = Runner(Gpu(), p, mode)
                if message:
                    with self.assertRaisesRegex(cpu_ref.Fault, message):
                        runner.run(8)
                else:
                    np.testing.assert_array_equal(runner.run(8), cpu_ref.run(p, 8), err_msg=mode)

    @needs("vulkan")
    def test_vulkan_steps_share_buffers(self):
        # Later steps must see what earlier ones wrote, and every repetition
        # starts again from the uploaded data.
        add = rust_core.compile_source("def f(i: index, a: u32s) -> None:\n a[i] += 1")
        double = rust_core.compile_source("def f(i: index, a: u32s) -> None:\n a[i] *= 2")
        data, out = np.arange(1000, dtype=np.uint32), np.zeros(1000, np.uint32)
        timing = rust_core.vulkan_steps([add, double], [(0, 1000, (), [0], 1), (1, 1000, (), [0], 1)],
                                        [data, out], repeats=3)
        np.testing.assert_array_equal(data, (np.arange(1000, dtype=np.uint32) + 1) * 2)
        self.assertEqual(len(timing["ms"]), 3)
        with self.assertRaisesRegex(rust_core.RustError, "bounds"):
            rust_core.vulkan_steps([add], [(0, 1001, (), [0], 1)], [data, np.zeros(1001, np.uint32)])
        with self.assertRaisesRegex(rust_core.RustError, "output buffer"):
            rust_core.vulkan_steps([add], [(0, 1001, (), [0], 1)], [data, out])
        with self.assertRaisesRegex(ValueError, "overlap"):
            rust_core.vulkan_steps([add], [(0, 1, (), [0], 1)], [data, data[:1]])

    @needs("vulkan")
    def test_vulkan_resident_reuses_the_output(self):
        # The same output id across runs: same size, smaller, larger, after a fault.
        pick = rust_core.compile_source("def f(t: index, a: u32s, k: i32) -> u32:\n return a[t + k]")
        ctx = rust_core.vulkan_resident("open")["ctx"]

        def call(op, data=None, **args):
            return rust_core.vulkan_resident(op, data, ctx=ctx, **args)

        def run(n, k):
            call("run", key=1, program=asdict(pick), n=n, scalars=[k], arrays=[1], out=2)
            got = np.empty(n, np.uint32)
            call("download", got, id=2)
            return got

        try:
            data = np.arange(100, 108, dtype=np.uint32)
            call("upload", data, id=1)
            for n, k in ((8, 0), (8, 0), (4, 4), (4, 0), (8, 0)):
                np.testing.assert_array_equal(run(n, k), data[k:k + n])
            with self.assertRaisesRegex(rust_core.RustError, "bounds"):
                run(8, 1)
            with self.assertRaisesRegex(rust_core.RustError, "unknown device array"):
                call("download", np.empty(8, np.uint32), id=2)
            np.testing.assert_array_equal(run(8, 0), data)
        finally:
            call("close")

    def test_random_float_bits(self):
        # Vulkan float division is emulated and comparisons are done on bits;
        # check both against the Python reference on random and subnormal inputs.
        rng = np.random.default_rng(7)
        n = 1 << 16
        raw = rng.integers(0, 1 << 32, size=(2, n), dtype=np.uint64).astype(np.uint32)
        small = raw & np.uint32(0x80FFFFFF)  # subnormals and the smallest normals
        x = np.concatenate([raw[0], small[0], raw[0], small[0]])
        y = np.concatenate([raw[1], small[1], small[1], raw[1]])
        for op in (10, 11, 12, 13, 20, 21, 22, 23, 31, 32, 33):
            name = NAMES[op]
            p = Program([pack("LOAD", 1, 0, 0), pack("LOAD", 2, 1, 0),
                         pack(name, 3, 1, 0 if op >= 30 else 2), pack("RET", 3)],
                        [], 4, [], ["u32", "u32"], "u32")
            want = cpu_ref.run(p, len(x), arrays=[x, y])
            for backend in BACKENDS:
                got = rust_core.run(p, len(x), arrays=[x.copy(), y.copy()], backend=backend)
                self.assert_same_bits(want, got, op <= 13, f"{backend} {name}")


class RustCore(unittest.TestCase):
    def test_compiled_kernels_need_no_jump_dispatch(self):
        for fn in kernels.ALL:
            self.assertFalse(uses_switch(rust_core.compile_kernel(fn)), fn.__name__)

    def test_compiler_matches_reference_words(self):
        for fn in kernels.ALL:
            self.assertEqual(asdict(rust_core.compile_kernel(fn)), asdict(compile_kernel(fn)), fn.__name__)
        for source in (reference.INT_OPS, reference.FLOAT_OPS,
                       "def f(i: index) -> u32:\n return u32(18446744073709551615)",
                       "def f(i: index) -> u32:\n return 18446744073709551617",
                       "def f(i: index) -> i32:\n return -18446744073709551617",
                       "def f(i: index) -> i32:\n return -9223372036854775808",
                       "def f(i: index, x: f32) -> f32:\n return x + 1e999 - -1e999 + -0.0 + 3.4028235e38"):
            self.assertEqual(asdict(rust_core.compile_source(source)), asdict(compile_source(source)))

    def test_compiler_rejects_invalid_source(self):
        for source in (
            "def f(i: index, x: f32) -> i32:\n return x + i",
            "def f(i: index) -> i32:\n return unknown",
            "def f(i: index) -> i32:\n return i < 2 < 3",
            "def f(i: index) -> i32:\n for x in [3]:\n  pass",  # only range() loops are supported (synbit/desugar.py)
            "def f(i: index, *args) -> i32:\n return i",
            "def f(i: index) -> i32:\n return i32(i, ignored=1)",
        ):
            with self.assertRaises(rust_core.RustError):
                rust_core.compile_source(source)
        for source in ("def f(i: index, x: f32) -> f32:\n return x + 3.4028235677973366e38",
                       f"def f(i: index, x: f32) -> f32:\n return x + {10**39}"):
            with self.assertRaisesRegex(CompileError, "exceeds f32 range"):
                compile_source(source)
            with self.assertRaisesRegex(rust_core.RustError, "exceeds f32 range"):
                rust_core.compile_source(source)
        for budget in (-1, "invalid", 1.5, 2**31):
            with self.assertRaises(rust_core.RustError):
                rust_core.compile_source("def f(i: index) -> i32:\n return i", budget=budget)

    def test_program_bytes_cross_read(self):
        for fn in kernels.ALL:
            p = compile_kernel(fn)
            self.assertEqual(rust_core.encode(p), progfile.encode(p))
            for decoder in (progfile.decode, rust_core.decode):
                q = decoder(rust_core.encode(p))
                self.assertEqual((q.code, q.consts, q.scalars, q.arrays, q.budget), (p.code, p.consts, p.scalars, p.arrays, p.budget))

    def test_every_damaged_bit_is_rejected(self):
        saved = progfile.encode(compile_kernel(kernels.mandelbrot))
        for i in range(8 * len(saved)):
            bad = bytearray(saved)
            bad[i // 8] ^= 1 << (i % 8)
            with self.assertRaises(rust_core.RustError):
                rust_core.decode(bad)
        for bad in (saved[:-1], saved[:-4], saved + bytes(4)):
            with self.assertRaises(rust_core.RustError):
                rust_core.decode(bad)

    def test_verifier_and_malformed_transport(self):
        p = compile_kernel(kernels.lookup)
        for field, value in (("n_regs", 300), ("budget", 2**31), ("code", [255]),
                             ("arrays", ["none"]), ("returns", "bad"), ("code", [pack("MOV")])):
            payload = asdict(p); payload[field] = value
            with self.assertRaises(rust_core.RustError):
                rust_core.request("verify", program=payload)
            for backend in ("cpu", "gpu", "vulkan"):
                with self.assertRaises(rust_core.RustError):
                    rust_core.request(backend, program=payload, n=3, scalars=[], arrays=[[1, 3, 5], [0, 3, 6]])
        for data in ([], [0], [0] * 64):
            with self.assertRaises(rust_core.RustError):
                rust_core.request("decode", data=data)
        for device in (2**32, "invalid", 1.5):
            for backend in CARDS:
                with self.assertRaisesRegex(rust_core.RustError, "device index"):
                    rust_core.request(backend, program=asdict(p), n=0, scalars=[], arrays=[[], []], device=device)

    @unittest.skipUnless(CLI.is_file(), "the Rust command is not built")
    def test_cli_has_no_python_runtime_dependency(self):
        p = compile_kernel(kernels.lookup)
        payload = {"op": "cpu", "program": asdict(p), "n": 3, "scalars": [], "arrays": [[1, 3, 5], [0, 3, 6]]}
        proc = subprocess.run([str(CLI)],input=json.dumps(payload), text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(proc.stdout)["ok"]["out"], [0, 1, 3])

    def test_compile_errors_report_line_numbers(self):
        cases = [
            ("def k(t: index) -> i32:\n    x = 1\n    x = 1.5\n    return 0\n", 3),
            ("def k(t: index, a: i32s) -> i32:\n    return a[0] + 1.0\n", 2),
            ("def k(t: index) -> i32:\n    if t < 1 < 2:\n        return 1\n    return 0\n", 2),
            ("def k(t: index) -> f32:\n    return (\n        1e40\n    )\n", 3),
            ("def k(t: index) -> i32:\n    return b'abc'\n", 2),
            ("def k(t: index) -> i32:\n    return -1j\n", 2),
            ("def k(t: index) -> i32:\n    return -'abc'\n", 2),
        ]
        for src, expected_line in cases:
            with self.assertRaises(CompileError) as py_err:
                compile_source(src)
            self.assertEqual(py_err.exception.lineno, expected_line)
            with self.assertRaises(rust_core.RustError) as rs_err:
                rust_core.compile_source(src)
            self.assertEqual(rs_err.exception.lineno, expected_line)
            self.assertIn(f"line {expected_line}:", str(rs_err.exception))

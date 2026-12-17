"""ISPC through the Rust core, without the Python execution shortcut."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as C
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from synbit import cpu_ref, ispc_cpu, ispc_translate, rust_core
from tests.test_ispc_cpu import FAULTS, SAXPY, check, random_kernel


class Translation(unittest.TestCase):
    def test_same_source_as_python(self):
        rng = random.Random(20261217)
        translated = 0
        for i in range(150):
            if i % 3 == 0:
                p = rust_core.compile_source(random_kernel(rng, together=i % 2 == 0))
            else:
                p = (check.program if i % 3 == 1 else check.nested_program)(rng)
            try:
                expected = ispc_translate.translate(p) if ispc_cpu.independent(p) else None
            except ispc_translate.Unstructured:
                expected = None
            actual = rust_core.request("ispc", program=asdict(p))
            self.assertEqual(actual, expected, i)
            translated += actual is not None
        self.assertGreater(translated, 40)


class Native(unittest.TestCase):
    def setUp(self):
        why = ispc_cpu._setup()[2]
        if why:
            self.skipTest(why)
        temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temp.cleanup)
        self.cache = Path(temp.name)
        env = patch.dict(os.environ, SYNBIT_CACHE_DIR=temp.name)
        env.start()
        self.addCleanup(env.stop)

    def compiled(self):
        return len(list(self.cache.glob("rust-*")))

    def test_concurrent_first_call_and_float_bits(self):
        n = 4099
        p = rust_core.compile_source(SAXPY)
        x, y = np.random.default_rng(42).integers(0, 2**32, (2, n), dtype=np.uint32)
        expected = y.copy()
        want = cpu_ref.run(p, n, [1.5], [x, expected])

        def run(_):
            a = y.copy()
            out, _ = rust_core.run_timed(p, n, [1.5], [x.copy(), a], backend="cpu")
            np.testing.assert_array_equal(out, want)
            np.testing.assert_array_equal(a, expected)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(run, range(8)))
        self.assertEqual(self.compiled(), 1)

    def test_auto_and_threshold(self):
        p = rust_core.compile_source("def k(t: index) -> i32:\n    return t + 21")
        for n, settings in [(1023, {}), (1024, {"SYNBIT_CPU_ISPC": "0"}),
                            (1024, {"SYNBIT_ISPC": str(self.cache / "missing")})]:
            with patch.dict(os.environ, settings):
                out, _ = rust_core.run_timed(p, n, backend="cpu")
            np.testing.assert_array_equal(out, np.arange(n) + 21)
            self.assertEqual(self.compiled(), 0)
        out = rust_core.run(p, 1024, backend="auto")
        np.testing.assert_array_equal(out, np.arange(1024) + 21)
        self.assertEqual(self.compiled(), 1)

    def test_dependent_writes_stay_ordered(self):
        p = rust_core.compile_source("def k(t: index, a: i32s):\n    a[t] = a[0] + 1")
        a = np.zeros(1025, np.uint32)
        rust_core.run_timed(p, len(a), arrays=[a], backend="cpu")
        np.testing.assert_array_equal(a, [1] + [2] * 1024)
        self.assertEqual(self.compiled(), 0)

    def test_loops_and_masked_load(self):
        p = rust_core.compile_source("""
            def k(t: index, a: i32s) -> i32:
                x = 0
                if t > 0:
                    x = a[t - 1]
                for j in range(t % 13):
                    if j == 2:
                        continue
                    if x > 8000:
                        break
                    x = x * 3 + j
                return x
        """)
        n = 4099
        data = np.arange(n - 1, dtype=np.uint32)
        expected = cpu_ref.run(p, n, arrays=[data])
        for workers in ("1", "3"):
            with patch.dict(os.environ, SYNBIT_CPU_THREADS=workers):
                out, _ = rust_core.run_timed(p, n, arrays=[data], backend="cpu")
            np.testing.assert_array_equal(out, expected)
        self.assertEqual(self.compiled(), 1)

    def test_partial_arrays_and_return_buffer(self):
        p = rust_core.compile_source(FAULTS, budget=5)
        n = 10003
        lib = rust_core._load()

        def direct(limit, size, enabled):
            text = json.dumps(dict(backend="cpu", program=asdict(p), scalars=[limit])).encode()
            a = np.arange(size, dtype=np.uint32)
            b = np.full(n + 1, 999, np.uint32)
            out = np.full(n, 777, np.uint32)
            ptrs = (C.c_void_p * 2)(a.ctypes.data, b.ctypes.data)
            lens = (C.c_size_t * 2)(size, len(b))
            with patch.dict(os.environ, SYNBIT_CPU_ISPC=enabled):
                with self.assertRaises(rust_core.RustError) as fault:
                    rust_core._reply(lib, lib.synbit_run(text, ptrs, lens, 2, out.ctypes.data, n))
            return str(fault.exception), out, b

        for limit, size in ((9000, n), (n, 9987), (n, 0)):
            error, out, b = direct(limit, size, "0")
            actual, values, writes = direct(limit, size, "1")
            self.assertEqual(error, actual)
            np.testing.assert_array_equal(values, out)
            np.testing.assert_array_equal(writes, b)
        self.assertEqual(self.compiled(), 1)

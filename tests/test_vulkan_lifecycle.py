"""Vulkan sessions share a device while keeping their buffers and work separate."""
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np

from machine import needs
from synbit import cpu_ref, rust_core
from synbit.compiler import compile_source


@needs("vulkan")
class VulkanLifecycleTest(unittest.TestCase):
    def test_repeated_close_leaves_other_contexts_alive(self):
        resident = rust_core.vulkan_resident
        kept = resident("open")["ctx"]
        payload = np.arange(128, dtype=np.uint32)
        try:
            resident("upload", payload, ctx=kept, id=1)
            with self.assertRaisesRegex(rust_core.RustError, "device index"):
                resident("open", device=-1)
            for _ in range(100):
                temporary = resident("open")["ctx"]
                try:
                    resident("upload", payload[::-1].copy(), ctx=temporary, id=1)
                finally:
                    resident("close", ctx=temporary)
            with self.assertRaisesRegex(rust_core.RustError, "unknown Vulkan context"):
                resident("budget", ctx=temporary)
            pending = resident("open")["ctx"]
            try:
                resident("upload", payload, ctx=pending, id=1)
                program = compile_source("def bump(t: index, a: u32s) -> u32:\n    return a[t] + u32(1)")
                resident("run", ctx=pending, key=1, program=asdict(program), n=payload.size,
                         scalars=[], arrays=[1], out=2, defer=True)
            finally:
                resident("close", ctx=pending)
            actual = np.empty_like(payload)
            resident("download", actual, ctx=kept, id=1)
            np.testing.assert_array_equal(actual, payload)
        finally:
            resident("close", ctx=kept)

    def test_concurrent_standalone_submissions(self):
        p = compile_source("def twice(t: index, a: u32s) -> u32:\n    return a[t] * u32(2)")
        source = np.arange(1024, dtype=np.uint32)
        expected = cpu_ref.run(p, source.size, arrays=[source])

        def run(offset):
            values = source + np.uint32(offset)
            return rust_core.run(p, values.size, arrays=[values], backend="vulkan")

        with ThreadPoolExecutor(4) as pool:
            for offset, got in enumerate(pool.map(run, range(12))):
                np.testing.assert_array_equal(got, expected + np.uint32(2 * offset))


if __name__ == "__main__":
    unittest.main()

"""Kiểm tra số học Vulkan trong cả phiên giữ lại và phiên đo thời gian."""
from concurrent.futures import ThreadPoolExecutor
import unittest

import numpy as np

from machine import needs
from synbit import cpu_ref, rust_core
from synbit.isa import Program, pack


@needs("vulkan")
class VulkanFeatures(unittest.TestCase):
    def test_concurrent_device_selection(self):
        def features(index):
            return rust_core.vulkan_resident("features", device=index)

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(features, [0] * 8))
        self.assertEqual(set(results[0]), {"fast_div", "native_compare"})
        self.assertTrue(all(isinstance(flag, bool) for flag in results[0].values()))
        self.assertEqual(results, [results[0]] * 8)
        with self.assertRaisesRegex(rust_core.RustError, "device index"):
            features(-1)
        self.assertEqual(features(0), results[0])

    def test_boundaries(self):
        # Hai phía của luỹ thừa hai, làm tròn đúng giữa hai số rất nhỏ,
        # tràn, vô cực, cả hai dấu của 0 và các kiểu NaN.
        v = np.array([0, 1, 2, 3, 5, 0x007FFFFF, 0x00800000, 0x00800001,
                      0x00FFFFFF, 0x01000000, 0x3EAAAAAB, 0x3F7FFFFF, 0x3F800000,
                      0x3F800001, 0x3FFFFFFF, 0x40000000, 0x40000001, 0x40400000,
                      0x7F000000, 0x7F7FFFFF, 0x7F800000, 0x7FA01234, 0x7FC01234], np.uint32)
        v = np.concatenate([v, v | np.uint32(0x80000000)])
        x, y = np.repeat(v, v.size), np.tile(v, v.size)
        for op in ("FDIV", "FEQ", "FNE", "FLT", "FLE"):
            p = Program([pack("LOAD", 1, 0, 0), pack("LOAD", 2, 1, 0),
                         pack(op, 3, 1, 2), pack("RET", 3)], [], 4, [], ["u32", "u32"], "u32")
            expected = cpu_ref.run(p, x.size, arrays=[x, y])
            for timed in (False, True):
                with self.subTest(op=op, timed=timed):
                    run = rust_core.run_timed if timed else rust_core.run
                    result = run(p, x.size, arrays=[x.copy(), y.copy()], backend="vulkan")
                    np.testing.assert_array_equal(result[0] if timed else result, expected)

"""Thiết bị Vulkan phải chạy hết vòng lặp, hoặc bị từ chối bằng lỗi rõ ràng.

Trình điều khiển Mesa cho CPU (llvmpipe/lavapipe) bản cũ tự dừng mọi vòng lặp sau 65535 bước
mỗi luồng mà không báo. Các kiểm thử này đúng trên mọi thiết bị: hoặc kết quả khớp bản
tham chiếu, hoặc có lỗi nói rõ lý do; đáp số sai thì hỏng.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import unittest

import numpy as np

from machine import needs
from synbit import cpu_ref, rust_core
from synbit.compiler import compile_source
from synbit.isa import Program, pack

REFUSED = "stops long loops early"

COUNT = """
def count(t: index, n: i32) -> i32:
    s = 0
    for i in range(n + t % 3):
        s = s * 5 + i
    return s
"""
NESTED = """
def nested(t: index, n: i32) -> i32:
    s = 0
    for i in range(300):
        for j in range(n):
            s = s * 3 + j
    for k in range(n):
        s = s + k
    return s
"""
# Vòng ngắn trước và sau điểm chờ chung của nhóm.
WAITING = """
def waiting(t: index, n: i32) -> u32:
    tile: u32s = shared(256)
    for i in range(n):
        tile[t % 256] += u32(i + t)
    barrier()
    s = u32(0)
    for i in range(n):
        s = s * u32(3) + tile[(t + i) % 256]
    return s
"""
FOREVER = """
def forever(t: index) -> i32:
    s = 0
    while s >= 0:
        s = (s + 1) % 7
    return s
"""


def irreducible():
    """Hai lối nhảy vào giữa một vòng lặp: không dựng lại được thành vòng có cấu trúc."""
    return Program([
        pack("CONST", 2, 0, 0),
        pack("JZ", 0, 4, 0),
        pack("JMP", 0, 3, 0),
        pack("ADD", 3, 3, 2),
        pack("ADD", 3, 3, 2),
        pack("SUB", 1, 1, 2),
        pack("JZ", 1, 8, 0),
        pack("JMP", 0, 3, 0),
        pack("RET", 3),
    ], [1], 4, ["u32"], [], "u32")


@needs("vulkan")
class VulkanLongLoops(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.whole = True
        try:
            rust_core.run(compile_source(COUNT), 1, scalars=[1], backend="vulkan")
        except rust_core.RustError as error:
            if REFUSED not in str(error):
                raise
            cls.whole = False

    def check(self, p, n, scalars):
        for timed in (False, True):
            run = rust_core.run_timed if timed else rust_core.run
            with self.subTest(n=n, scalars=scalars, timed=timed):
                if not self.whole and n:
                    with self.assertRaisesRegex(rust_core.RustError, REFUSED):
                        run(p, n, scalars=scalars, backend="vulkan")
                    continue
                got = run(p, n, scalars=scalars, backend="vulkan")
                # Lõi CPU đã được đối chiếu với bản Python; bản Python quá chậm cho vòng dài.
                want = rust_core.run(p, n, scalars=scalars, backend="cpu")
                np.testing.assert_array_equal(got[0] if timed else got, want)

    def test_one_loop(self):
        p = compile_source(COUNT)
        for n in (0, 1, 65534, 65535, 65536, 200_000):
            self.check(p, 9, [n])
        self.check(p, 0, [70_000])

    def test_total_over_nested_and_following_loops(self):
        p = compile_source(NESTED)
        for n in (2, 217, 219, 1000):
            self.check(p, 5, [n])

    def test_jumps_that_do_not_nest(self):
        p = irreducible()
        np.testing.assert_array_equal(rust_core.run(p, 4, scalars=[9], backend="cpu"),
                                      cpu_ref.run(p, 4, scalars=[9]))
        for n in (1, 9, 70_000):
            self.check(p, 4, [n])

    def test_loops_around_a_group_barrier(self):
        self.check(compile_source(WAITING), 256, [20])

    def test_budget_fault_is_still_reported(self):
        p = compile_source(FOREVER)
        p.budget = 100_000
        expected = "loop budget" if self.whole else REFUSED
        with self.assertRaisesRegex(rust_core.RustError, expected):
            rust_core.run(p, 3, backend="vulkan")

    def test_program_without_loops_always_runs(self):
        p = compile_source("def f(t: index, a: u32s) -> u32:\n"
                           "    if t > 3:\n        return a[t] * u32(3)\n    return a[t]")
        a = np.arange(100, dtype=np.uint32)
        np.testing.assert_array_equal(rust_core.run(p, a.size, arrays=[a], backend="vulkan"),
                                      cpu_ref.run(p, a.size, arrays=[a]))

    def test_several_steps(self):
        p = compile_source(COUNT)
        out = np.zeros(4, np.uint32)
        steps = [(0, 4, [70_000], [], 0)]
        if self.whole:
            rust_core.vulkan_steps([p], steps, [out])
            np.testing.assert_array_equal(
                out, rust_core.run(p, 4, scalars=[70_000], backend="cpu"))
        else:
            with self.assertRaisesRegex(rust_core.RustError, REFUSED):
                rust_core.vulkan_steps([p], steps, [out])

    def test_kept_session_survives_a_refusal(self):
        resident = rust_core.vulkan_resident
        ctx = resident("open")["ctx"]
        try:
            a = np.arange(8, dtype=np.uint32)
            resident("upload", a, ctx=ctx, id=1)
            looping = dict(ctx=ctx, key=1, program=asdict(compile_source(COUNT)), n=8,
                           scalars=[70_000], arrays=[], out=2)
            for _ in range(2):
                if self.whole:
                    resident("run", **looping)
                else:
                    with self.assertRaisesRegex(rust_core.RustError, REFUSED):
                        resident("run", **looping)
            plain = compile_source("def f(t: index, a: u32s) -> u32:\n    return a[t] + u32(1)")
            resident("run", ctx=ctx, key=2, program=asdict(plain), n=8, scalars=[], arrays=[1], out=3)
            got = np.zeros(8, np.uint32)
            resident("download", got, ctx=ctx, id=3)
            np.testing.assert_array_equal(got, a + 1)
        finally:
            resident("close", ctx=ctx)

    def test_concurrent_first_runs(self):
        p = compile_source(COUNT)

        def run(n):
            try:
                return rust_core.run(p, 3, scalars=[n], backend="vulkan")
            except rust_core.RustError as error:
                self.assertIn(REFUSED, str(error))
                return None

        with ThreadPoolExecutor(4) as pool:
            for n, got in zip(range(70_000, 70_008), pool.map(run, range(70_000, 70_008))):
                self.assertEqual(got is not None, self.whole)
                if self.whole:
                    np.testing.assert_array_equal(
                        got, rust_core.run(p, 3, scalars=[n], backend="cpu"))


if __name__ == "__main__":
    unittest.main()

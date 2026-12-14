"""Closing a Runner gives back what it loaded; thread counts may be NumPy integers."""
import unittest

import numpy as np

from synbit.backends import Runner
from synbit.compiler import compile_source
from synbit.cuda import Gpu


KERNEL = """
def kernel(i: index, a: u32s) -> u32:
    return a[i] + 1
"""


class RunnerClose(unittest.TestCase):
    def setUp(self):
        try:
            self.gpu = Gpu()
        except Exception as error:
            self.skipTest(f"no CUDA: {error}")
        self.program = compile_source(KERNEL)

    def check(self, runner, n):
        data, out = self.gpu.alloc(16).upload(np.arange(4, dtype=np.uint32)), self.gpu.alloc(16)
        try:
            runner.reset_status()
            runner.launch(n, out, arrays=[(data, 4)])
            runner.check()
            self.assertEqual(out.download(4, np.uint32).tolist(), [1, 2, 3, 4])
        finally:
            data.free()
            out.free()

    def test_modules_are_unloaded_once_and_forks_leave_them_alone(self):
        before = len(self.gpu._modules)
        runner = Runner(self.gpu, self.program)
        stream = self.gpu.stream()
        twin = runner.fork(stream)
        twin.close()
        self.gpu.free_stream(stream)
        self.check(runner, np.int64(4))
        runner.close()
        self.assertEqual(len(self.gpu._modules), before)
        again = Runner(self.gpu, self.program)
        self.check(again, 4)
        again.close()


if __name__ == "__main__":
    unittest.main()

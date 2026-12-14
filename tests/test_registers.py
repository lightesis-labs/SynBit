"""Kernels too big for one register per name must still compile and run the same."""
import unittest

import numpy as np

import synbit
from synbit import compiler, cpu_ref, rust_core
from synbit.isa import LEGACY_REGS, MAX_REGS

OFFSETS = 8


def chain(count):
    """Short-lived locals, one after another, inside a loop with a branch."""
    lines = ["def chain(i: index, rounds: i32, data: i32s) -> i32:",
             "    total = 0",
             "    r = 0",
             "    while r < rounds:",
             # never runs, but names the variables before the loop body reads them
             "        if r < 0:",
             "            carried = 1",
             "            unset = 1"]
    for k in range(count):
        # few distinct constants: every constant holds its own register while in use
        lines += [f"        v{k} = data[(i + {k % OFFSETS}) % len(data)] + r",
                  f"        if v{k} % 3 == 0:",
                  f"            v{k} = v{k} * 2",
                  f"        total = total + v{k}"]
    # both are read before anything wrote them, so both must start at 0
    lines += ["        total = total + carried + unset",
              "        carried = r * 7",
              "        r = r + 1",
              "    return total"]
    return "\n".join(lines) + "\n"


class Registers(unittest.TestCase):
    def test_both_compilers_share_registers_identically(self):
        source = chain(80)
        python, rust = compiler.compile_source(source), rust_core.compile_source(source)
        self.assertLessEqual(python.n_regs, LEGACY_REGS)
        self.assertEqual((python.code, python.consts, python.n_regs), (rust.code, rust.consts, rust.n_regs))

    def test_results_match_plain_python(self):
        count, rounds, n = 80, 4, 37
        data = np.arange(n, dtype=np.int32) * 5 - 60

        def expected(i):
            total, carried = 0, 0
            for r in range(rounds):
                for k in range(count):
                    v = int(data[(i + k % OFFSETS) % n]) + r
                    total += v * 2 if v % 3 == 0 else v
                total += carried
                carried = r * 7
            return total

        want = np.array([expected(i) for i in range(n)], np.int32)
        program = rust_core.compile_source(chain(count))
        words = data.view(np.uint32)
        got = {"python": cpu_ref.run(program, n, [rounds], [words.copy()])}
        for backend in ("cpu", "gpu", "vulkan"):
            try:
                got[backend] = rust_core.run(program, n, [rounds], [words.copy()], backend=backend)
            except rust_core.RustError as error:
                if backend == "cpu":
                    raise
                print(f"{backend} skipped: {error}")
        for backend, out in got.items():
            np.testing.assert_array_equal(out.view(np.int32), want, err_msg=backend)

    def test_values_alive_together_are_still_refused(self):
        names = [f"v{k}" for k in range(MAX_REGS)]
        source = ("def wide(i: index) -> i32:\n"
                  + "".join(f"    {name} = i + {k}\n" for k, name in enumerate(names))
                  + "    total = i\n" + "".join(f"    total = total + {name}\n" for name in names)
                  + "    return total\n")
        for compile_source in (compiler.compile_source, rust_core.compile_source):
            with self.assertRaisesRegex(ValueError, "too many registers"):
                compile_source(source)

    def test_small_kernels_keep_one_register_per_name(self):
        program = synbit.compile_source("def f(i: index) -> i32:\n    a = i\n    b = a\n    return b\n")
        self.assertEqual(program.n_regs, 3)


if __name__ == "__main__":
    unittest.main()

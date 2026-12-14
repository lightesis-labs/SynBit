"""The `synbit` command line. Needs the built Rust core; runs on the CPU backend."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from synbit import cli, toolkit

ROOT = Path(__file__).resolve().parent.parent
TWICE = "def k(t: index, a: i32s) -> i32:\n    return a[t] * 2\n"
SQUARES = "def k(t: index) -> i32:\n    return t * t\n"


class CommandLine(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def kernel(self, source, encoding="utf8"):
        path = self.folder / f"k{len(list(self.folder.glob('*.py')))}.py"
        path.write_text(source, encoding=encoding)
        return str(path)

    def npy(self, name, values):
        path = str(self.folder / name)
        np.save(path, values)
        return path

    def run_cli(self, *words):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(words))
        return code, out.getvalue(), err.getvalue()

    def run_json(self, *words):
        code, out, _ = self.run_cli("run", *words, "--backend", "cpu", "--json")
        return code, json.loads(out)

    def test_inline_values_helpers_and_a_bom(self):
        source = "def twice(v: i32) -> i32:\n    return v * 2\n\n" + TWICE.replace("a[t] * 2", "twice(a[t])")
        code, reply = self.run_json(self.kernel(source, "utf-8-sig"), "1,2,0x10")
        self.assertEqual((code, reply["n"], reply["out"]["head"]), (0, 3, [2, 4, 32]))

    def test_npy_input_output_and_written_arrays(self):
        source = "def k(t: index, a: i32s, b: f32s, s: f32) -> None:\n    b[t] = f32(a[t]) * s\n"
        data = self.npy("a.npy", np.arange(4))   # int64 whose values fit
        target = str(self.folder / "b.npy")
        code, reply = self.run_json(self.kernel(source), data, "zeros:4", "0.5", "--save", f"b={target}")
        self.assertEqual(code, 0)
        self.assertNotIn("out", reply)
        self.assertEqual(list(reply["arrays"]), ["b"])
        np.testing.assert_array_equal(np.load(target), np.array([0, 0.5, 1, 1.5], np.float32))

    def test_thread_count_without_arrays(self):
        path = self.kernel(SQUARES)
        self.assertEqual(self.run_json(path, "-n", "4")[1]["out"]["head"], [0, 1, 4, 9])
        self.assertEqual(self.run_json(path, "-n", "0")[1]["out"]["stats"], {"n": 0})
        for words, part in ((("-n", "-1"), "non-negative"), ((), "-n")):
            code, reply = self.run_json(path, *words)
            self.assertEqual(code, 1)
            self.assertIn(part, reply["err"])

    def test_empty_array_and_negative_numbers(self):
        path = self.kernel(TWICE)
        self.assertEqual(self.run_json(path, "zeros:0")[1]["n"], 0)
        code, out, _ = self.run_cli("run", "--backend", "cpu", path, "--", "-1,2")
        self.assertEqual(code, 0)
        self.assertIn("head=[-2, 4]", out)

    def test_refusals_name_the_argument(self):
        path = self.kernel(TWICE)
        floats = self.npy("f.npy", np.ones(3))
        grid = self.npy("g.npy", np.ones((2, 2), np.int32))
        wide = self.npy("w.npy", np.array([2 ** 40]))
        pickled = self.npy("p.npy", np.array([{}], dtype=object))
        for words, part in (((), "takes 1 arguments (a: i32s)"), (("1", "2"), "got 2"),
                            (("x",), "argument a"), (("1.5",), "argument a"), ((floats,), "float64"),
                            ((grid,), "one-dimensional"), ((wide,), "do not fit"), ((pickled,), "argument a"),
                            ((str(self.folder / "no.npy"),), "argument a"), (("zeros:-1",), "argument a")):
            with self.subTest(words=words):
                code, reply = self.run_json(path, *words)
                self.assertEqual((code, reply["ok"]), (1, False))
                self.assertIn(part, reply["err"])

    def test_compile_errors_and_faults_say_where(self):
        code, _, err = self.run_cli("run", self.kernel("def k(t: index) -> i32:\n    return (\n"), "-n", "1")
        self.assertEqual(code, 1)
        self.assertIn("error (parse, line", err)
        past_end = self.kernel("def k(t: index, a: i32s) -> i32:\n    return a[t + 1]\n")
        code, _, err = self.run_cli("run", past_end, "1,2,3", "--backend", "cpu")
        self.assertEqual(code, 1)
        self.assertIn("error (run, thread 2): index out of bounds", err)

    def test_save_is_checked_before_running_and_never_overwrites(self):
        path, kept = self.kernel(TWICE), self.npy("kept.npy", np.arange(3))
        for target, part in ((f"out={kept}", "already exists"), ("nothing=x.npy", "NAME"), ("out", "NAME")):
            code, reply = self.run_json(path, "1", "--save", target)
            self.assertEqual(code, 1)
            self.assertIn(part, reply["err"])
        np.testing.assert_array_equal(np.load(kept), np.arange(3))
        with self.assertRaises(FileExistsError):
            toolkit.save_array(kept, np.zeros(1))

    def test_missing_kernel_file(self):
        code, _, err = self.run_cli("run", str(self.folder / "absent.py"))
        self.assertEqual(code, 1)
        self.assertIn("absent.py", err)

    def test_auto_backend_is_named(self):
        code, out, _ = self.run_cli("run", self.kernel(SQUARES), "-n", "3")
        self.assertEqual(code, 0)
        self.assertRegex(out, "^ran 3 threads on (%s)" % "|".join(toolkit.PREFERRED))

    def test_module_entry_prints_the_guide_on_a_non_utf8_pipe(self):
        env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "cp1252"}
        done = subprocess.run([sys.executable, "-m", "synbit", "guide"], capture_output=True, env=env,
                              cwd=self.folder)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.decode("utf8").strip().replace("\r\n", "\n"), toolkit.language_guide())


if __name__ == "__main__":
    unittest.main()

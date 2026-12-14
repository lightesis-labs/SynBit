"""Tests for synbit.checker: static checks, line numbers, hints, and equivalence verification."""
from __future__ import annotations  # kernel annotations (index, f32s) are names Python < 3.14 cannot resolve

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from machine import BACKENDS
from synbit import checker


class StaticCheckTests(unittest.TestCase):
    def test_valid_kernel_reports_signature_and_stats(self):
        src = """
        def saxpy(t: index, a: f32, x: f32s, y: f32s) -> f32:
            return a * x[t] + y[t]
        """
        res = checker.check_source(src)
        self.assertTrue(res.ok)
        self.assertIsNone(res.stage)
        self.assertEqual(res.signature["scalars"], ["f32"])
        self.assertEqual(res.signature["arrays"], ["f32", "f32"])
        self.assertEqual(res.signature["returns"], "f32")
        self.assertGreater(res.stats["instructions"], 0)

    def test_syntax_error_reports_parse_stage_and_line(self):
        src = "def k(t: index) -> i32:\n    x = (\n    return 1\n"
        res = checker.check_source(src)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "parse")
        self.assertEqual(res.line, 2)

    def test_compile_error_reports_exact_line_and_hint(self):
        src = """
        def k(t: index, a: i32s) -> i32:
            x = 1
            x = 1.5
            return x
        """
        res = checker.check_source(src)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "compile")
        self.assertEqual(res.line, 4)
        self.assertEqual(res.error, "x changes type")
        self.assertIsNotNone(res.hint)

    def test_docstring_and_range_have_no_static_issues(self):
        src = '''
        def k(t: index) -> i32:
            """Count to t."""
            count = 0
            for i in range(t):
                count += 1
            return count
        '''
        res = checker.check_source(src)
        self.assertTrue(res.ok, res.as_dict())
        self.assertEqual(res.issues, [])

    def test_desugar_and_inline_errors_report_line(self):
        src = """
        def bad_helper(x: i32) -> i32:
            if x > 0:
                return 1

        def k(t: index) -> i32:
            return bad_helper(t)
        """
        res = checker.check_source(src)
        self.assertFalse(res.ok)
        self.assertEqual(res.stage, "compile")
        self.assertEqual(res.line, 2)

    def test_scan_issues_collects_multiple_subset_violations(self):
        src = """
        def k(t: index, a: f32s) -> f32:
            vals = [1.0, 2.0]
            for v in a:
                vals.append(v)
            return a[t] ** 2.0
        """
        res = checker.check_source(src)
        self.assertFalse(res.ok)
        lines = {i.line for i in res.issues}
        self.assertIn(3, lines)
        self.assertIn(4, lines)
        self.assertIn(5, lines)
        self.assertIn(6, lines)

    def test_cli_json_and_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "kernel.py"
            p.write_text("def k(t: index) -> i32:\n    return t + 1\n", encoding="utf-8")
            self.assertEqual(checker.main([str(p)]), 0)

            bad = Path(tmp) / "bad.py"
            bad.write_text("def k(t: index) -> i32:\n    x = 1\n    x = 2.0\n    return 0\n", encoding="utf-8")
            self.assertEqual(checker.main([str(bad), "--json"]), 1)


class EquivalenceCheckTests(unittest.TestCase):
    def test_matching_per_thread_kernel_and_inplace_array(self):
        def ref(t, scale, data, out_arr):
            v = data[t] * scale
            out_arr[t] = v + np.float32(1.0)
            return v

        def kern(t: index, scale: f32, data: f32s, out_arr: f32s) -> f32:
            v = data[t] * scale
            out_arr[t] = v + 1.0
            return v

        x = np.array([1.0, -2.5, 3.0, 0.25], dtype=np.float32)
        y = np.zeros(4, dtype=np.float32)
        res = checker.check_equivalence(ref, kern, [(4, [2.0], [x, y])])
        self.assertTrue(res.ok, res.as_dict())
        self.assertEqual(res.cases_run, 1)
        self.assertEqual(res.mismatches, [])

    def test_mismatch_in_output_and_array_is_reported(self):
        def ref(t, data):
            data[t] = data[t] + 10
            return data[t]

        def kern(t: index, data: i32s) -> i32:
            if t == 2:
                data[t] = data[t] + 99
            else:
                data[t] = data[t] + 10
            return data[t]

        arr = np.array([1, 2, 3, 4], dtype=np.int32)
        res = checker.check_equivalence(ref, kern, [{"n": 4, "arrays": [arr]}])
        self.assertFalse(res.ok)
        targets = {(m.target, m.index, m.expected, m.actual) for m in res.mismatches}
        self.assertIn(("out", 2, 13, 102), targets)
        self.assertIn(("array[0]", 2, 13, 102), targets)

    def test_batch_mode_equivalence(self):
        def ref_batch(n, bias, x):
            return x[:n] + np.int32(bias)

        def kern(t: index, bias: i32, x: i32s) -> i32:
            return x[t] + bias

        x = np.array([10, 20, 30, 40], dtype=np.int32)
        res = checker.check_equivalence(ref_batch, kern, [(4, [5], [x])], mode="batch")
        self.assertTrue(res.ok, res.as_dict())

    def test_raw_words_remain_unchanged_across_backends_and_cases(self):
        def ref(t, data):
            data[t] += 1
            return data[t]

        src = "def k(t: index, data: i32s) -> i32:\n    data[t] += 1\n    return data[t]\n"
        words = np.array([-3, 4], dtype=np.int32).view(np.uint32)
        original = words.copy()
        case = (len(words), [], [words])
        res = checker.check_equivalence(ref, src, [case, case], backends=BACKENDS)
        self.assertTrue(res.ok, res.as_dict())
        self.assertEqual(res.cases_run, 2)
        np.testing.assert_array_equal(words, original)

    def test_batch_return_shape_must_match(self):
        src = "def k(t: index) -> i32:\n    return 7\n"
        res = checker.check_equivalence(lambda n: [7], src, [(3, [], [])], mode="batch")
        self.assertFalse(res.ok)
        self.assertIn("shape (3,)", res.error)

    def test_exact_float_comparison_checks_signed_zero(self):
        src = "def k(t: index) -> f32:\n    return -0.0\n"
        case = [(1, [], [])]
        self.assertTrue(checker.check_equivalence(lambda t: 0.0, src, case).ok)
        res = checker.check_equivalence(lambda t: 0.0, src, case, exact=True)
        self.assertFalse(res.ok)
        self.assertEqual(res.mismatches[0].index, 0)


if __name__ == "__main__":
    unittest.main()

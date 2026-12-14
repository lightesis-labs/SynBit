"""Self-measured host/card limit: the crossover rule, the saved file and its precedence."""
import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np

from synbit import calibrate, tables

SIZES = (10, 20, 30, 40)


class CrossoverTest(unittest.TestCase):
    def test_limit_is_the_size_before_the_card_wins_for_good(self):
        self.assertEqual(calibrate.crossover(SIZES, [1, 2, 9, 9], [5, 5, 5, 5]), 20)

    def test_a_noisy_early_win_does_not_count(self):
        # the card wins at 20, loses at 30, wins from 40: only 40 is "for good"
        self.assertEqual(calibrate.crossover(SIZES, [1, 6, 4, 9], [5, 5, 5, 5]), 30)

    def test_card_always_faster_sends_everything_to_the_card(self):
        self.assertEqual(calibrate.crossover(SIZES, [9, 9, 9, 9], [1, 1, 1, 1]), 0)

    def test_card_never_faster_is_the_last_size_measured(self):
        self.assertEqual(calibrate.crossover(SIZES, [1, 1, 1, 1], [5, 5, 5, 5]), 40)

    def test_equal_time_stays_on_the_host(self):
        self.assertEqual(calibrate.crossover(SIZES, [5, 5, 5, 5], [5, 5, 5, 5]), 40)


class SavedFileTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "nested" / "host_rows.json"
        patcher = mock.patch.dict(os.environ, {"SYNBIT_CALIBRATION": str(self.file)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("SYNBIT_HOST_ROWS", None)

    def test_round_trip_on_this_machine(self):
        calibrate.save({"machine": calibrate.platform.node(), "rows": {"gpu": 123, "vulkan": 456}})
        self.assertEqual(calibrate.saved_limits(), {"gpu": 123, "vulkan": 456})

    def test_a_file_from_another_machine_is_not_used(self):
        calibrate.save({"machine": calibrate.platform.node() + "-other", "rows": {"gpu": 123}})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(calibrate.saved_limits(), {})

    def test_no_file_means_no_limits(self):
        self.assertEqual(calibrate.saved_limits(), {})

    def test_a_damaged_file_warns_and_is_not_used(self):
        self.file.parent.mkdir(parents=True)
        self.file.write_text("{not json", encoding="utf8")
        with self.assertWarnsRegex(UserWarning, "ignoring the calibration file"):
            self.assertEqual(calibrate.saved_limits(), {})

    def test_precedence_environment_then_file_then_built_in(self):
        built_in = tables._host_limits()
        calibrate.save({"machine": calibrate.platform.node(), "rows": {"gpu": 777}})
        self.assertEqual(tables._host_limits(), built_in | {"gpu": 777})
        with mock.patch.dict(os.environ, {"SYNBIT_HOST_ROWS": "5"}):
            self.assertEqual(tables._host_limits(), dict.fromkeys(tables._BUILT_IN_LIMITS, 5))


class MeasureTest(unittest.TestCase):
    def test_a_backend_that_cannot_run_is_reported_not_given_a_limit(self):
        with mock.patch("synbit.blocks.put", side_effect=RuntimeError("no card")):
            result = calibrate.measure(("gpu",), repeats=1, scale=1 << 6)
        self.assertEqual(result["rows"], {})
        self.assertIn("no card", result["skipped"]["gpu"])

    def test_measuring_a_card_gives_both_limits_and_restores_the_ones_in_use(self):
        before = dict(tables.HOST_ROWS)
        result = calibrate.measure(("gpu",), repeats=1, scale=1 << 13)
        if "gpu" in result["skipped"]:
            self.skipTest(result["skipped"]["gpu"])
        self.assertEqual(tables.HOST_ROWS, before)
        data = result["backends"]["gpu"]
        self.assertEqual(set(data["crossovers"]), {"sort", "group_by", "join", "top_k"})
        self.assertEqual(set(result["rows"]), {"gpu", "top_k:gpu"})
        for operation, timing in data["timings_ms"].items():
            self.assertEqual(timing["sizes"], [1 << 12, 1 << 13], operation)
            self.assertEqual(len(timing["host"]), len(timing["card"]), operation)
        for rows in result["rows"].values():
            self.assertIn(rows, (0, 1 << 12, 1 << 13))
        self.assertEqual(json.loads(json.dumps(result)), result)

    def test_resident_inputs_are_measured_and_freed(self):
        from synbit import blocks
        before, freed = dict(tables.HOST_ROWS), []
        original = blocks.DeviceArray.free
        blocks.DeviceArray.free = lambda self: (freed.append(1), original(self))[1]
        try:
            result = calibrate.measure(("gpu",), repeats=1, scale=1 << 12, resident=True)
        finally:
            blocks.DeviceArray.free = original
        if "gpu" in result["skipped"]:
            self.skipTest(result["skipped"]["gpu"])
        self.assertTrue(result["resident"])
        self.assertEqual(tables.HOST_ROWS, before)
        timings = result["backends"]["gpu"]["timings_ms"]
        self.assertTrue(all(t["sizes"] == [1 << 12] and len(t["card"]) == 1 for t in timings.values()))
        self.assertGreaterEqual(len(freed), 6)   # sort 1 + group_by 2 + join 2 + top_k 1 inputs


class TopKLimitTest(unittest.TestCase):
    def test_top_k_is_decided_by_its_own_limit(self):
        from synbit import selection
        values = np.arange(1000, dtype=np.uint32)
        with mock.patch.object(selection, "_top_k_card", side_effect=AssertionError("went to the card")):
            with mock.patch.dict(tables.HOST_ROWS, {"gpu": 0, "top_k:gpu": 10_000}):
                np.testing.assert_array_equal(selection.top_k(values, 3, "gpu"), [999, 998, 997])
            with mock.patch.dict(tables.HOST_ROWS, {"gpu": 10_000, "top_k:gpu": 0}):
                with self.assertRaises(AssertionError):
                    selection.top_k(values, 3, "gpu")


if __name__ == "__main__":
    unittest.main()

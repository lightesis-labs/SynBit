import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from synbit import agent, cpu_ref, diagnostics, rust_core
from synbit.backends import Runner
from synbit.cuda import Gpu
from synbit.isa import NAMES, unpack

LOAD = "def f(i: index, a: u32s) -> u32:\n    return a[i]"
SCALED = "def f(i: index, s: f32, a: f32s) -> f32:\n    return a[i] * s"
FOREVER = "def f(i: index) -> i32:\n    while 1:\n        pass\n    return 0"


def compile_with_budget(source, budget=1 << 24):
    return rust_core.compile_source(source, budget)


class FaultLocation(unittest.TestCase):
    def test_fault_names_thread_and_instruction(self):
        p = compile_with_budget(LOAD)
        with self.assertRaisesRegex(cpu_ref.Fault, "index out of bounds at pc") as caught:
            cpu_ref.run(p, 8, (), [np.arange(5, dtype=np.uint32)])
        fault = caught.exception
        self.assertEqual(fault.thread, 5)
        self.assertEqual(NAMES[unpack(p.code[fault.pc])[0]], "LOAD")

    def test_budget_fault_is_located(self):
        p = compile_with_budget(FOREVER, 100)
        fault, _ = diagnostics.locate_fault(p, 4, (), [])
        self.assertEqual((str(fault), fault.thread), ("loop budget exhausted", 0))

    def test_locate_checks_only_the_limit_and_keeps_inputs(self):
        p = compile_with_budget(LOAD)
        data = np.arange(5, dtype=np.uint32)
        fault, checked = diagnostics.locate_fault(p, 8, (), [data], limit=5)
        self.assertEqual((fault, checked), (None, 5))
        fault, checked = diagnostics.locate_fault(p, 8, (), [data], limit=100)
        self.assertEqual((fault.thread, checked), (5, 8))
        np.testing.assert_array_equal(data, np.arange(5))

    def test_no_fault_and_empty_run(self):
        p = compile_with_budget(LOAD)
        self.assertEqual(diagnostics.locate_fault(p, 3, (), [np.arange(5, dtype=np.uint32)])[0], None)
        self.assertEqual(diagnostics.locate_fault(p, 0, (), [np.zeros(0, np.uint32)]), (None, 0))

    def test_step_hook_and_thread_filter(self):
        p = compile_with_budget(LOAD)
        seen = []
        cpu_ref.run(p, 4, (), [np.arange(5, dtype=np.uint32)], threads=[2],
                    on_step=lambda t, pc, name, r: seen.append((t, pc, name)))
        self.assertTrue(seen and {t for t, _, _ in seen} == {2})
        self.assertEqual([pc for _, pc, _ in seen], list(range(len(seen))))

    def test_is_fault(self):
        self.assertTrue(diagnostics.is_fault(cpu_ref.Fault("x")))
        self.assertTrue(diagnostics.is_fault(rust_core.RustError("index out of bounds at pc 3")))
        self.assertTrue(diagnostics.is_fault(rust_core.RustError("loop budget exhausted")))
        self.assertFalse(diagnostics.is_fault(rust_core.RustError("wrong number of arguments")))


class Bundles(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.p = compile_with_budget(SCALED)
        self.arrays = [np.array([1.5, 2.5], np.float32).view(np.uint32)]

    def save(self, **env):
        with mock.patch.dict(os.environ, {"SYNBIT_DEBUG_DIR": self.folder.name, **env}):
            return diagnostics.save_bundle(self.p, 4, [0.1], self.arrays, "cpu", "index out of bounds")

    def test_round_trip_keeps_float_scalars_exactly(self):
        path = self.save()
        p, n, scalars, arrays, meta = diagnostics.load_bundle(path)
        self.assertEqual((p, n, meta["backend"], meta["error"]), (self.p, 4, "cpu", "index out of bounds"))
        self.assertEqual(np.float32(scalars[0]), np.float32(0.1))
        np.testing.assert_array_equal(arrays[0], self.arrays[0])
        self.assertIn("numpy", meta)

    def test_off_without_a_folder(self):
        with mock.patch.dict(os.environ, clear=False):
            os.environ.pop("SYNBIT_DEBUG_DIR", None)
            self.assertIsNone(diagnostics.save_bundle(self.p, 4, [0.1], self.arrays, "cpu", "x"))

    def test_size_cap_skips_the_bundle(self):
        self.assertIsNone(self.save(SYNBIT_DEBUG_BUNDLE_BYTES="4"))
        self.assertEqual(list(Path(self.folder.name).iterdir()), [])

    def test_old_bundles_are_removed(self):
        paths = [self.save(SYNBIT_DEBUG_KEEP="2") for _ in range(4)]
        left = sorted(os.listdir(self.folder.name))
        self.assertEqual(left, sorted(Path(p).name for p in paths[-2:]))

    def test_unknown_format_and_damaged_files_are_rejected(self):
        path = self.save()
        with np.load(path) as data:
            contents = {k: data[k] for k in data.files}
        meta = str(contents["meta"]).replace('"format": 1', '"format": 99')
        newer = Path(self.folder.name) / "newer.npz"
        np.savez(newer, **{**contents, "meta": np.array(meta)})
        with self.assertRaisesRegex(ValueError, "format 99"):
            diagnostics.load_bundle(newer)
        broken = Path(self.folder.name) / "broken.npz"
        broken.write_bytes(b"not a bundle")
        with self.assertRaises(Exception):
            diagnostics.load_bundle(broken)

    def test_replay_reproduces_and_traces_one_thread(self):
        p = compile_with_budget(LOAD)
        with mock.patch.dict(os.environ, {"SYNBIT_DEBUG_DIR": self.folder.name}):
            path = diagnostics.save_bundle(p, 8, (), [np.arange(5, dtype=np.uint32)], "gpu", "index out of bounds")
        lines = []
        fault = diagnostics.replay(path, out=lines.append)
        self.assertEqual(fault.thread, 5)
        lines.clear()
        fault = diagnostics.replay(path, trace=5, out=lines.append)
        self.assertEqual(fault.thread, 5)
        self.assertTrue(any(line.startswith("thread 5 pc") for line in lines))
        self.assertFalse(any(line.startswith("thread 4 ") for line in lines))
        self.assertIsNone(diagnostics.replay(path, trace=1, out=lines.append))

    def test_replay_can_look_for_races(self):
        racy = compile_with_budget("def f(i: index, a: i32s) -> None:\n    a[0] = i")
        with mock.patch.dict(os.environ, {"SYNBIT_DEBUG_DIR": self.folder.name}):
            path = diagnostics.save_bundle(racy, 4, (), [np.zeros(2, np.uint32)], "gpu", "x")
        lines = []
        self.assertIsNone(diagnostics.replay(path, check_races=True, out=lines.append))
        self.assertTrue(any(line.startswith("conflict at array 0[0]") for line in lines))


class Counting(unittest.TestCase):
    def test_counters_add_per_backend(self):
        c = diagnostics.Counters()
        c.add("cpu", calls=1, threads=10)
        c.add("cpu", calls=1, threads=5, faults=1)
        c.add("gpu", calls=1)
        self.assertEqual(c.snapshot(), {"cpu": {"calls": 2, "threads": 15, "faults": 1}, "gpu": {"calls": 1}})
        c.snapshot()["cpu"]["calls"] = 99   # a copy: callers cannot corrupt the totals
        self.assertEqual(c.snapshot()["cpu"]["calls"], 2)
        c.reset()
        self.assertEqual(c.snapshot(), {})


class Labels(unittest.TestCase):
    def test_launch_numbers_are_unique_across_threads(self):
        seen = []
        workers = [threading.Thread(target=lambda: seen.extend(diagnostics.next_launch() for _ in range(500)))
                   for _ in range(4)]
        for w in workers:
            w.start()
        for w in workers:
            w.join()
        self.assertEqual(len(set(seen)), 2000)

    def test_bundle_keeps_device_and_launches_and_old_bundles_still_replay(self):
        p = compile_with_budget(LOAD)
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"SYNBIT_DEBUG_DIR": folder}):
            path = diagnostics.save_bundle(p, 8, (), [np.arange(5, dtype=np.uint32)], "gpu:1/rust", "x",
                                           device="Card A", launches=(3, 7))
            meta = diagnostics.load_bundle(path)[4]
            self.assertEqual((meta["backend"], meta["device"], meta["launches"]), ("gpu:1/rust", "Card A", [3, 7]))
            lines = []
            diagnostics.replay(path, out=lines.append)
            self.assertIn("device Card A, launches [3, 7]", lines[0])
            with np.load(path) as data:   # a bundle written before these keys existed
                contents = {k: data[k] for k in data.files}
            old = json.loads(str(contents["meta"]))
            del old["device"], old["launches"]
            legacy = Path(folder) / "legacy.npz"
            np.savez(legacy, **{**contents, "meta": np.array(json.dumps(old))})
            self.assertEqual(diagnostics.replay(legacy, out=lambda line: None).thread, 5)

    def test_cards_are_counted_apart(self):
        c = diagnostics.Counters()
        c.add("gpu:0", calls=1)
        c.add("gpu:1", calls=2)
        self.assertEqual(c.snapshot(), {"gpu:0": {"calls": 1}, "gpu:1": {"calls": 2}})

    def test_runner_fault_names_card_and_launch_range(self):
        try:
            gpu = Gpu()
        except Exception as e:   # no CUDA device on this machine
            self.skipTest(f"no CUDA: {e}")
        p = compile_with_budget(LOAD)
        runner = Runner(gpu, p, "rust")
        data = gpu.alloc(20).upload(np.arange(5, dtype=np.uint32))
        out = gpu.alloc(32).zero()
        self.addCleanup(lambda: (data.free(), out.free(), runner.close()))
        runner.reset_status()
        runner.launch(8, out, (), [(data, 5)])
        runner.launch(8, out, (), [(data, 5)])
        with self.assertRaises(cpu_ref.Fault) as caught:
            runner.check()
        first, last = caught.exception.launches
        self.assertEqual(last, first + 1)
        with self.assertRaises(cpu_ref.Fault) as annotated:
            runner.run(8, (), [np.arange(5, dtype=np.uint32)])
        self.assertEqual(annotated.exception.thread, 5)
        self.assertEqual(annotated.exception.launches[0], annotated.exception.launches[1])
        self.assertTrue(gpu.label.startswith("gpu:"))


class AgentReports(unittest.TestCase):
    def setUp(self):
        self.s = agent.Session()
        self.addCleanup(self.s.close)
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        diagnostics.COUNTERS.reset()

    def test_fault_reports_thread_pc_and_bundle(self):
        h = self.s.put(list(range(5)), "u32")["h"]
        with mock.patch.dict(os.environ, {"SYNBIT_DEBUG_DIR": self.folder.name}):
            r = self.s.run(LOAD, 8, [h], backend="cpu")
        self.assertEqual((r["ok"], r["stage"], r["thread"]), (False, "run", 5))
        self.assertIn("pc", r)
        self.assertEqual(r["device"], "cpu")
        self.assertEqual(len(r["launches"]), 2)
        self.assertEqual(r["launches"][0], r["launches"][1])
        replayed = diagnostics.replay(r["bundle"], out=lambda line: None)
        self.assertEqual(replayed.thread, 5)
        self.assertEqual(diagnostics.COUNTERS.snapshot()["cpu"]["faults"], 1)

    def test_fault_without_a_folder_still_names_the_thread_and_writes_nothing(self):
        h = self.s.put(list(range(5)), "u32")["h"]
        with mock.patch.dict(os.environ, clear=False):
            os.environ.pop("SYNBIT_DEBUG_DIR", None)
            r = self.s.run(LOAD, 8, [h], backend="cpu")
        self.assertEqual(r["thread"], 5)
        self.assertNotIn("bundle", r)

    def test_other_errors_are_not_replayed(self):
        h = self.s.put(list(range(5)), "u32")["h"]
        with mock.patch.object(diagnostics, "locate_fault") as locate:
            self.assertFalse(self.s.run(LOAD, -1, [h])["ok"])
            locate.assert_not_called()

    def test_good_runs_are_counted_and_reported_by_an_op(self):
        h = self.s.put(list(range(5)), "u32")["h"]
        self.assertTrue(self.s.run(LOAD, 5, [h], backend="cpu", verify=False)["ok"])
        row = self.s.handle({"op": "counters"})["counters"]["cpu"]
        self.assertEqual((row["calls"], row["threads"]), (1, 5))
        self.assertNotIn("faults", row)


if __name__ == "__main__":
    unittest.main()

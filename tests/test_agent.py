import io
import json
import unittest

import numpy as np

from synbit import agent

DOUBLE = "def k(t: index, a: i32s) -> i32:\n    return a[t] * 2\n"


class AgentLayer(unittest.TestCase):
    def setUp(self):
        self.s = agent.Session()

    def put(self, values, dtype="i32"):
        return self.s.put(values, dtype)["h"]

    def test_run_returns_small_summary_and_caches(self):
        h = self.put(list(range(100)))
        r = self.s.run(DOUBLE, 100, [h])
        self.assertTrue(r["ok"])
        self.assertEqual(r["head"], [0, 2, 4, 6, 8, 10, 12, 14])
        self.assertEqual(r["stats"], {"n": 100, "min": 0, "max": 198, "sum": 9900})
        self.assertFalse(r["cached"])
        self.assertTrue(self.s.run(DOUBLE, 100, [h])["cached"])
        self.assertEqual(self.s.get(r["out"], 98, 5)["values"], [196, 198])

    def test_summary_is_left_out_on_request_and_read_only_inputs_keep_their_handle(self):
        read, target = self.put([1, 2, 3]), self.put([0, 0, 0])
        src = "def k(t: index, a: i32s, b: i32s) -> i32:\n    b[t] = a[t]\n    return a[t] * 2\n"
        bare = self.s.run(src, 3, [read, target], stats=False)
        self.assertEqual(bare["arrays"], [read, read])          # written content equals `a`
        self.assertNotIn("stats", bare)
        self.assertNotIn("head", bare)
        full = self.s.run(src, 3, [read, target])               # cached, summary added on demand
        self.assertTrue(full["cached"])
        self.assertEqual((full["head"], full["stats"]["sum"]), ([2, 4, 6], 12))
        self.assertEqual(self.s.get(target)["values"], [0, 0, 0])

    def test_handles_are_content_addressed_and_immutable(self):
        a, b = self.put([1, 2, 3]), self.put([1, 2, 3])
        self.assertEqual(a, b)
        self.assertNotEqual(a, self.put([1, 2, 3], "u32"))
        self.assertFalse(self.s._array(a)[0].flags.writeable)

    def test_kernel_writes_become_new_handles_and_inputs_stay(self):
        h = self.put([5, 6, 7, 8])
        src = "def k(t: index, a: i32s) -> None:\n    a[t] = a[t] + 10\n"
        r = self.s.run(src, 4, [h])
        self.assertEqual(self.s.get(r["arrays"][0])["values"], [15, 16, 17, 18])
        self.assertEqual(self.s.get(h)["values"], [5, 6, 7, 8])
        self.assertNotIn("out", r)

    def test_errors_are_short_and_staged(self):
        h = self.put([1])
        self.assertEqual(self.s.run("def k(t: index) -> i32:\n    return (\n", 1)["stage"], "parse")
        self.assertEqual(self.s.run("def k(t: index) -> i32:\n    return (\n", 1)["line"], 2)
        bad = self.s.run("def k(t: index) -> i32:\n    return foo\n", 1)
        self.assertEqual((bad["stage"], bad["err"]), ("compile", 'unknown variable "foo"'))
        fault = self.s.run("def k(t: index, a: i32s) -> i32:\n    return a[t + 5]\n", 1, [h])
        self.assertEqual(fault["stage"], "run")
        self.assertIn("bounds", fault["err"])
        self.assertIn("expected 1 args", self.s.run(DOUBLE, 1, [])["err"])
        self.assertIn("unknown handle", self.s.run(DOUBLE, 1, ["nope"])["err"])
        self.assertIn("wants i32", self.s.run(DOUBLE, 1, [self.put([1], "u32")])["err"])
        self.assertEqual(self.s.run(DOUBLE, 1, [h], backend="tpu")["stage"], "request")
        self.assertIn("non-negative", self.s.run(DOUBLE, -1, [h])["err"])

    def test_scalar_arguments_and_floats(self):
        src = "def k(t: index, x: f32, a: f32s) -> f32:\n    return a[t] * x\n"
        h = self.put([1.5, -2.0, float("inf")], "f32")
        r = self.s.run(src, 3, [2.0, h])
        self.assertEqual(r["head"], [3.0, -4.0, "inf"])
        self.assertEqual(r["stats"]["nonfinite"], 1)
        json.dumps(r, allow_nan=False)

    def test_batch_runs_candidates_over_one_snapshot(self):
        h = self.put(list(range(64)))
        cands = [{"src": f"def k(t: index, a: i32s) -> i32:\n    return a[t] * {m}\n"} for m in range(1, 7)]
        cands.append({"src": "def k(t: index) -> i32:\n    return bogus\n"})
        results = self.s.batch(cands, 64, [h])
        self.assertEqual([r.get("stats", {}).get("sum") for r in results[:6]], [2016 * m for m in range(1, 7)])
        self.assertEqual(results[6]["stage"], "compile")
        self.assertEqual(self.s.get(h)["values"][:3], [0, 1, 2])

    def test_reduce_matches_numpy_in_fixed_order(self):
        rng = np.random.default_rng(7)
        ints = rng.integers(-1000, 1000, 1001, dtype=np.int32)
        h = self.put(ints)
        self.assertEqual(self.s.reduce(h, "add")["value"], int(ints.sum()))
        self.assertEqual(self.s.reduce(h, "min")["value"], int(ints.min()))
        self.assertEqual(self.s.reduce(h, "max")["value"], int(ints.max()))
        floats = (rng.random(777, dtype=np.float32) - 0.5) * 1e4
        hf = self.put(floats, "f32")
        level = floats
        while level.size > 1:  # same pairwise order as the kernel, in float32
            pairs = level[: level.size // 2 * 2].reshape(-1, 2)
            level = np.concatenate([pairs[:, 0] + pairs[:, 1], level[level.size // 2 * 2:]])
        self.assertEqual(self.s.reduce(hf, "add", "f32")["value"], float(level[0]))
        self.assertEqual(self.s.reduce(self.put([9]), "add")["value"], 9)
        with self.assertRaises(agent.Failure):
            self.s.reduce(self.put([], "i32"), "add")

    def test_reduce_keeps_the_pairwise_tree_bits_at_every_length(self):
        def tree(values, combine):
            level = values
            while level.size > 1:
                even = level.size // 2 * 2
                level = np.concatenate([combine(level[:even:2], level[1:even:2]), level[even:]])
            return level[0]

        combines = {"add": lambda x, y: x + y,
                    "min": lambda x, y: np.where(y < x, y, x),
                    "max": lambda x, y: np.where(y > x, y, x)}
        def bits(value):                                   # a NaN's payload is not compared
            return None if np.isnan(value) else np.float32(value).tobytes()

        rng = np.random.default_rng(11)
        for n in [*range(1, 20), 63, 64, 65, 511, 513]:
            floats = ((rng.random(n, dtype=np.float32) - 0.5) * 10.0 ** rng.integers(-3, 7, n)).astype(np.float32)
            floats[rng.random(n) < 0.05] = np.nan          # order decides what min / max keep
            floats[rng.random(n) < 0.05] = -0.0
            handle = self.put(floats, "f32")
            for fn, combine in combines.items():
                for backend in agent.BACKENDS:
                    got = self.s.reduce(handle, fn, "f32", backend=backend)["value"]
                    self.assertEqual(bits(float(got)), bits(tree(floats, combine)), (n, fn, backend))

    def test_gpu_backends_match_cpu_and_reduce_is_bit_equal(self):
        h = self.put(np.arange(5000, dtype=np.int32))
        for backend in ("gpu", "vulkan"):
            r = self.s.run(DOUBLE, 5000, [h], backend=backend)
            self.assertTrue(r["ok"], r)
        hf = self.put((np.arange(900, dtype=np.float32) * 0.1), "f32")
        values = {self.s.reduce(hf, "add", "f32", backend=b)["value"] for b in ("cpu", "gpu", "vulkan")}
        self.assertEqual(len(values), 1)

    def test_batch_on_gpu_in_parallel(self):
        h = self.put(list(range(256)))
        cands = [{"src": f"def k(t: index, a: i32s) -> i32:\n    return a[t] + {m}\n"} for m in range(8)]
        for backend in ("gpu", "vulkan"):
            results = self.s.batch(cands, 256, [h], backend=backend)
            self.assertTrue(all(r["ok"] for r in results), results)
            self.assertEqual([r["stats"]["sum"] for r in results], [32640 + 256 * m for m in range(8)])

    def test_resident_inputs_survive_writes_faults_and_eviction(self):
        h = self.put(list(range(1000)))
        bump = "def k(t: index, a: i32s) -> None:\n    a[t] = a[t] + 1\n"
        first = self.s.run(bump, 1000, [h], backend="gpu", verify=False)
        self.assertEqual(self.s.get(first["arrays"][0], 0, 3)["values"], [1, 2, 3])
        again = self.s.run(DOUBLE, 1000, [h], backend="gpu", verify=False)  # input must be unchanged on the device
        self.assertEqual(again["stats"]["sum"], 999000)
        dev = self.s._device
        self.assertIn(h, dev._held)
        fault = self.s.run("def k(t: index, a: i32s) -> i32:\n    return a[t + 5000]\n", 4, [h], backend="gpu")
        self.assertEqual((fault["stage"], "bounds" in fault["err"]), ("run", True))
        self.assertTrue(self.s.run(DOUBLE, 4, [h], backend="gpu")["ok"])  # fault state is cleared
        self.assertEqual(self.s.run(DOUBLE, 0, [h], backend="gpu")["stats"], {"n": 0})
        small = agent.Session(resident_bytes=4096)
        handles = [small.put(list(range(i, i + 1000)))["h"] for i in range(4)]
        for x in handles:
            self.assertTrue(small.run(DOUBLE, 1000, [x], backend="gpu", verify=False)["ok"])
        self.assertLessEqual(len(small._device._held), 2)
        self.assertEqual(small.run(DOUBLE, 1000, [handles[0]], backend="gpu")["stats"]["sum"], 999000)

    def test_verify_accepts_nan_whatever_payload_the_backend_writes(self):
        inf = self.put([float("inf"), 1.0, float("nan")], "f32")
        src = "def k(t: index, a: f32s) -> f32:\n    return a[t] - a[0]\n"      # inf - inf is NaN
        for backend in ("cpu", "gpu", "vulkan"):
            r = self.s.run(src, 3, [inf], backend=backend)
            if backend != "cpu" and not r["ok"] and r["stage"] == "run":
                continue                                    # no such card here
            self.assertTrue(r["ok"], (backend, r))
            self.assertEqual(r["head"], ["nan", "-inf", "nan"])

    def test_verify_still_rejects_a_real_difference_in_floats(self):
        self.assertFalse(agent._same_bits(np.array([1], np.uint32), np.array([2], np.uint32), "f32"))
        self.assertFalse(agent._same_bits(np.array([1], np.uint32), np.array([1, 1], np.uint32), "f32"))
        nan_a, nan_b = np.array([0x7FC00000], np.uint32), np.array([0x7FFFFFFF], np.uint32)
        self.assertTrue(agent._same_bits(nan_a, nan_b, "f32"))
        self.assertFalse(agent._same_bits(nan_a, nan_b, "u32"))      # as integers they differ

    def test_vulkan_resident_matches_cpu_survives_writes_faults_and_eviction(self):
        h = self.put(list(range(1000)))
        bump = "def k(t: index, a: i32s) -> None:\n    a[t] = a[t] + 1\n"
        first = self.s.run(bump, 1000, [h], backend="vulkan", verify=False)
        self.assertEqual(self.s.get(first["arrays"][0], 0, 3)["values"], [1, 2, 3])
        again = self.s.run(DOUBLE, 1000, [h], backend="vulkan", verify=False)  # cached input unchanged
        self.assertEqual(again["stats"]["sum"], 999000)
        self.assertIn(h, self.s._vulkan._held)
        fault = self.s.run("def k(t: index, a: i32s) -> i32:\n    return a[t + 5000]\n", 4, [h], backend="vulkan")
        self.assertEqual((fault["stage"], "bounds" in fault["err"]), ("run", True))
        self.assertTrue(self.s.run(DOUBLE, 4, [h], backend="vulkan")["ok"])  # fault state is cleared
        self.assertEqual(self.s.run(DOUBLE, 0, [h], backend="vulkan")["stats"], {"n": 0})
        loop = "def k(t: index) -> i32:\n    while True:\n        t = t + 1\n    return t\n"
        self.assertIn("budget", self.s.run(loop, 2, [], backend="vulkan")["err"])
        small = agent.Session(resident_bytes=8192)  # Vulkan keeps half of it
        handles = [small.put(list(range(i, i + 1000)))["h"] for i in range(4)]
        for x in handles:
            self.assertTrue(small.run(DOUBLE, 1000, [x], backend="vulkan", verify=False)["ok"])
        self.assertLessEqual(len(small._vulkan._held), 2)
        self.assertEqual(small.run(DOUBLE, 1000, [handles[0]], backend="vulkan")["stats"]["sum"], 999000)
        cpu = self.s.run(DOUBLE, 1000, [h], backend="cpu")
        self.assertEqual(self.s.run(DOUBLE, 1000, [h], backend="vulkan")["out"], cpu["out"])

    def test_sampled_verification_is_cheap_cached_and_honest(self):
        s = agent.Session(verify_threads=16)
        h = s.put(list(range(100)))["h"]
        real, calls = s._call, []

        def corrupt(at):
            def call(program, phash, n, scalars, arrays, backend, keep=None, fast=False):
                got = real(program, phash, n, scalars, arrays, backend, keep, fast)
                calls.append((backend, n))
                if backend == "gpu" and at < n:
                    got[0] = got[0].copy()
                    got[0][at] ^= 1
                return got
            return call

        s._call = corrupt(50)  # beyond the sample: only the full replay can see it
        self.assertTrue(s.run(DOUBLE, 100, [h], backend="gpu", verify=True)["ok"])
        self.assertEqual(calls, [("gpu", 100), ("cpu", 16)])
        self.assertEqual(s.run(DOUBLE, 100, [h], backend="gpu", verify="full")["stage"], "verify")
        s._call = corrupt(3)  # inside the sample (new inputs, so the earlier match is not reused)
        h2 = s.put(list(range(100, 200)))["h"]
        self.assertEqual(s.run(DOUBLE, 99, [h2], backend="gpu", verify=True)["stage"], "verify")
        s._call = real
        calls.clear()
        s._call = corrupt(1000)
        h3 = s.put(list(range(200, 300)))["h"]
        for n in (100, 80):  # same program and inputs: the CPU replay is reused
            self.assertTrue(s.run(DOUBLE, n, [h3], backend="gpu", verify=True)["ok"])
        self.assertEqual([c for c in calls if c[0] == "cpu"], [("cpu", 16)])
        s._call = corrupt(60)  # kernels that write arrays are replayed in full
        write = "def k(t: index, a: i32s) -> i32:\n    a[t] = 1\n    return t\n"
        s.run(write, 100, [h], backend="gpu", verify=True)
        self.assertEqual(calls[-1], ("cpu", 100))

    def test_scan_matches_numpy_and_is_bit_equal_across_backends(self):
        rng = np.random.default_rng(3)
        ints = rng.integers(-5000, 5000, 1000, dtype=np.int32)
        h = self.put(ints)
        inc = self.s.scan(h)["h"]
        np.testing.assert_array_equal(self.s._array(inc)[0].view(np.int32), np.cumsum(ints, dtype=np.int32))
        exc = self.s.scan(h, inclusive=False)["h"]
        np.testing.assert_array_equal(self.s._array(exc)[0].view(np.int32), np.cumsum(ints, dtype=np.int32) - ints)
        for fn, ufunc in (("min", np.minimum), ("max", np.maximum)):
            got = self.s._array(self.s.scan(h, fn)["h"])[0].view(np.int32)
            np.testing.assert_array_equal(got, ufunc.accumulate(ints))
        floats = self.put((rng.random(333, dtype=np.float32) - 0.5) * 100, "f32")
        results = {self.s._array(self.s.scan(floats, "add", "f32", backend=b)["h"])[0].tobytes()
                   for b in ("cpu", "gpu", "vulkan")}
        self.assertEqual(len(results), 1)
        self.assertEqual(self.s.scan(self.put([7]))["head"], [7])
        self.assertEqual(self.s.scan(self.put([7]), inclusive=False)["head"], [0])
        with self.assertRaises(agent.Failure):
            self.s.scan(h, "min", inclusive=False)
        with self.assertRaises(agent.Failure):
            self.s.scan(self.put([], "i32"))

    def test_pipe_chains_steps_with_names_and_reports_the_failing_step(self):
        h = self.put(list(range(8)))
        steps = [
            {"src": DOUBLE, "n": 8, "args": ["$x"], "out": "y"},
            {"src": "def k(t: index, a: i32s) -> None:\n    a[t] = a[t] + 1\n", "n": 8, "args": ["$y"], "arrays": ["z"]},
            {"src": "def k(t: index, a: i32s, b: i32s) -> i32:\n    return a[t] + b[t]\n", "n": 8, "args": ["$y", "$z"]},
        ]
        r = self.s.pipe(steps, {"x": h})
        self.assertEqual(r["last"]["head"][:3], [1, 5, 9])
        self.assertEqual(set(r["names"]), {"x", "y", "z"})
        for broken, text in (([steps[0], {"src": DOUBLE, "n": 8, "args": ["$nope"]}], "step 1: unknown name"),
                             ([{"src": "def k(t: index) -> i32:\n    return foo\n", "n": 1}], "step 0"),
                             ([dict(steps[1], out="q")], "no out")):
            with self.assertRaisesRegex(agent.Failure, text):
                self.s.pipe(broken, {"x": h, "y": h})
        with self.assertRaises(agent.Failure):
            self.s.pipe([])
        reply = self.s.handle({"op": "pipe", "steps": steps[:1], "bind": {"x": h}})
        self.assertTrue(reply["ok"])

    def test_task_suite_grades_references_failures_and_repairs(self):
        import os
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
        import agent_tasks
        reference = agent_tasks.grade({k: [v] for k, v in agent_tasks.REFERENCE.items()})
        self.assertEqual((reference["pass_at_1"], reference["pass_after_repairs"]), (1.0, 1.0))
        wrong_value = agent_tasks.REFERENCE["square"].replace("*", "+")
        answers = {
            "square": [wrong_value, agent_tasks.REFERENCE["square"]],      # repaired in one round
            "clamp": ["def clamp(t: index, a: i32s, lo: i32, hi: i32) -> i32:\n    return nope\n"],
            "gcd": ["def gcd(t: index, a: i32s, b: i32s) -> i32:\n    return (\n"],
            "popcount": [agent_tasks.REFERENCE["popcount"]],
        }
        report = agent_tasks.grade(answers)
        self.assertEqual(report["per_task"]["square"], ["wrong", "pass"])
        self.assertEqual(report["per_task"]["clamp"], ["compile"])
        self.assertEqual(report["per_task"]["gcd"], ["parse"])
        self.assertEqual(report["per_task"]["divisor_count"], ["missing"])
        total = len(agent_tasks.task_ids("base"))  # one task right at once, two after one repair round
        self.assertEqual((report["pass_at_1"], report["pass_after_repairs"]), (1 / total, 2 / total))
        self.assertEqual(report["mean_repair_rounds_when_passed"], 0.5)

    def test_json_session_keeps_handles_between_lines(self):
        lines = [
            {"op": "put", "values": [3, 4]},
            {"op": "nope"},
            {"op": "run"},
        ]
        stdin = io.StringIO("\n".join(json.dumps(x) for x in lines) + "\nnot json\n\n")
        stdout = io.StringIO()
        agent.serve(stdin, stdout)
        replies = [json.loads(x) for x in stdout.getvalue().splitlines()]
        self.assertTrue(replies[0]["ok"])
        self.assertEqual(replies[1]["stage"], "request")
        self.assertEqual(replies[2]["stage"], "request")
        self.assertIn("invalid JSON", replies[3]["err"])

    def test_scan_keeps_input_and_result_drops_steps_and_repeats_without_runs(self):
        x = np.ones(1 << 10, np.int32)
        for backend in agent.BACKENDS:
            s = agent.Session()
            h = s.put(x)["h"]
            held = s.put([1] + [2] * (x.size - 1))["h"]  # equals the first step's result
            out = s.scan(h, backend=backend)["h"]
            np.testing.assert_array_equal(s._array(out)[0].view(np.int32), np.cumsum(x))
            self.assertEqual(set(s._values), {h, held, out}, backend)
            self.assertEqual(s.get(held, 0, 3)["values"], [1, 2, 2])
            calls = []
            s._run = lambda *a, **k: calls.append(a)
            self.assertEqual(s.scan(h, backend=backend)["h"], out)
            self.assertEqual(calls, [])
            del s._run
            self.assertEqual(s.reduce(h, backend=backend)["value"], x.size)
            self.assertEqual(set(s._values), {h, held, out}, backend)
            s.close()

    def test_free_forgets_arrays_device_copies_and_cached_results(self):
        for backend in ("gpu", "vulkan"):
            s = agent.Session()
            h = s.put(list(range(1000)))["h"]
            first = s.run(DOUBLE, 1000, [h], backend=backend)
            pool = s._device if backend == "gpu" else s._vulkan
            self.assertIn(h, pool._held)
            self.assertEqual(s.free([h, first["out"], "bmissing"]), {"freed": 2})
            self.assertNotIn(h, pool._held)
            self.assertEqual(s.run(DOUBLE, 1000, [h], backend=backend)["stage"], "request")
            with self.assertRaises(agent.Failure):
                s.get(first["out"])
            self.assertEqual(s.put(list(range(1000)))["h"], h)
            again = s.run(DOUBLE, 1000, [h], backend=backend)
            self.assertEqual((again["cached"], again["out"]), (False, first["out"]))
            out = s.scan(h, backend=backend)["h"]
            s.free([out])
            self.assertEqual(s.scan(h, backend=backend)["h"], out)  # recomputed, not a dangling hit
            self.assertEqual(s.get(out, 999, 1)["values"], [499500])
            s.close()

    def test_close_returns_device_memory_and_is_idempotent(self):
        import ctypes as C
        s = agent.Session()
        h = s.put(list(range(1 << 16)))["h"]
        self.assertTrue(s.run(DOUBLE, 1 << 16, [h], backend="gpu")["ok"])
        self.assertTrue(s.run(DOUBLE, 1 << 16, [h], backend="vulkan")["ok"])
        cu, ptr = s._device.gpu.cu, s._device._held[h][0].ptr.value
        base, size = C.c_uint64(), C.c_size_t()
        self.assertEqual(cu.cuMemGetAddressRange_v2(C.byref(base), C.byref(size), C.c_uint64(ptr)), 0)
        ctx = s._vulkan.ctx
        with s:
            pass
        s.close()
        self.assertNotEqual(cu.cuMemGetAddressRange_v2(C.byref(base), C.byref(size), C.c_uint64(ptr)), 0)
        with self.assertRaises(agent.rust_core.RustError):
            agent.rust_core.vulkan_resident("budget", ctx=ctx)
        self.assertIn("closed", s.run(DOUBLE, 4, [h])["err"])
        self.assertIn("closed", s.handle({"op": "put", "values": [1]})["err"])

    def test_ram_limit_moves_old_arrays_to_a_temporary_file_and_back(self):
        import os
        s = agent.Session(ram_bytes=3 * 4096)
        arrays = [np.arange(i, i + 1024, dtype=np.int32) for i in range(8)]
        handles = [s.put(a)["h"] for a in arrays]
        self.assertLessEqual(s.usage()["ram"], 3 * 4096)
        self.assertEqual(s.usage()["files"], 5)
        folder = s._spill
        for a, h in zip(arrays, handles):
            np.testing.assert_array_equal(s._array(h)[0].view(np.int32), a)
        self.assertEqual(s.run(DOUBLE, 1024, [handles[0]], backend="vulkan")["stats"]["sum"], 2 * int(arrays[0].sum()))
        s.free(handles[:1])
        self.assertEqual(s.usage()["files"], len(os.listdir(folder)))
        s.close()
        self.assertFalse(os.path.exists(folder))

    def test_scratch_buffers_are_reused_and_a_failed_call_does_not_return_one(self):
        bump = "def k(t: index, a: i32s) -> None:\n    a[t] = a[t] + 1\n"
        for backend in ("gpu", "vulkan"):
            s = agent.Session()
            for i in range(4):
                h = s.put(list(range(i, i + 500)))["h"]
                r = s.run(bump, 500, [h], backend=backend, verify=False)
                self.assertEqual(s.get(r["arrays"][0], 0, 2)["values"], [i + 1, i + 2])
            pool = s._device if backend == "gpu" else s._vulkan
            self.assertGreaterEqual(pool.usage()["reused"], 6, backend)
            spare = len(pool._spare)
            fault = "def k(t: index, a: i32s) -> i32:\n    a[t] = 1\n    return a[t + 5000]\n"
            self.assertEqual(s.run(fault, 500, [h], backend=backend)["stage"], "run")
            self.assertLess(len(pool._spare), spare)
            s.close()

    def test_device_cache_gives_way_when_the_driver_reports_little_free_memory(self):
        for backend in ("gpu", "vulkan"):
            s = agent.Session()
            handles = [s.put(list(range(i, i + 1000)))["h"] for i in range(3)]
            for h in handles[:2]:
                self.assertTrue(s.run(DOUBLE, 1000, [h], backend=backend)["ok"])
            pool = s._device if backend == "gpu" else s._vulkan
            self.assertEqual(len(pool._held), 2)
            before = pool.used
            pool._free_bytes = lambda: 0   # the card is full: reuse or evict, never grow
            self.assertEqual(s.run(DOUBLE, 1000, [handles[2]], backend=backend)["stats"]["sum"], 2 * sum(range(2, 1002)))
            self.assertLessEqual(pool.used, before)
            self.assertEqual(list(pool._held), handles[1:])
            s.close()

    def test_compile_failure_includes_line_number(self):
        with agent.Session() as s:
            bad = "def k(t: index) -> i32:\n    x = 1\n    x = 2.0\n    return 0\n"
            run = {"src": bad, "n": 4, "args": []}
            for res in (s.handle({"op": "run", **run}),
                        s.handle({"op": "pipe", "steps": [run]})):
                self.assertFalse(res["ok"])
                self.assertEqual(res["stage"], "compile")
                self.assertEqual(res["line"], 3)
            self.assertTrue(res["err"].startswith("step 0: "))


if __name__ == "__main__":
    unittest.main()

"""Compare every word and every fault field to the independently generated D2 data."""
from dataclasses import asdict
import json
from pathlib import Path
import re
import struct
import unittest

import numpy as np

from machine import CARDS
from synbit import cpu_ref, progfile, rust_core
from synbit.backends import Runner
from synbit.cuda import Gpu
from synbit.isa import Program, pack
from synbit.multi import listed_devices


DATA = json.loads(Path(__file__).with_name("isa_vectors.json").read_text(encoding="utf8"))
CASES = {c["id"]: c for c in DATA["vectors"]}

# F-NAN, D3 run 49703815507. These are observed deviations, never the oracle.
LAVAPIPE = "llvmpipe (LLVM 20.1.2, 256 bits)"
_NAN_WORDS = [0x7FC12345, 0xFFC00001] * 3 + [0xFFC00000] * 2
LAVAPIPE_NAN = {
    "fadd": _NAN_WORDS, "fsub": _NAN_WORDS, "fmul": _NAN_WORDS,
    "nan_const_fadd": [0x7FC00000], "nan_const_fsub": [0x7FC12345],
    "nan_const_fmul": [0x7FC00000],
}


def targets():
    yield "python", 0, "cpu_ref"
    yield "cpu", 0, "Rust"
    for backend in CARDS:
        for index, item in enumerate(listed_devices(backend)):
            yield backend, index, item["name"]
            if backend == "gpu":
                for mode in ("rust", "native", "interp"):
                    yield mode, index, item["name"]


def execute(target, program, n, arrays):
    backend, index, _ = target
    if backend == "python":
        return cpu_ref.run(program, n, arrays=arrays)
    if backend == "cpu":
        # The untimed shortcut can silently route CPU calls to ISPC.
        return rust_core.run_timed(program, n, arrays=arrays, backend="cpu")[0]
    if backend in ("gpu", "vulkan"):
        return rust_core.run(program, n, arrays=arrays, backend=backend, device=index)
    runner = Runner(Gpu(index), program, mode=backend)
    try:
        return runner.run(n, arrays=arrays)
    finally:
        runner.close()


def fault_fields(error):
    match = re.fullmatch(r"(index out of bounds|loop budget exhausted)"
                         r"(?: at pc (\d+)| \(thread (\d+), pc (\d+)\))?", str(error))
    if not match:
        raise error  # driver, setup, or translation failure
    pc = getattr(error, "pc", None)
    tid = getattr(error, "thread", None)
    if pc is None and match[2]:
        pc = int(match[2])
    return {"kind": match[1], "tid": tid, "pc": pc}


def observe(case, target):
    arrays = [np.array(a, np.uint32) for a in case["arrays"]]
    program = Program(**case["program"])
    try:
        result = execute(target, program, case["n"], arrays)
    except (cpu_ref.Fault, rust_core.RustError) as error:
        fault = fault_fields(error)
        out = []
    else:
        if result.dtype != np.uint32 or result.shape != (case["n"],):
            raise AssertionError((result.dtype, result.shape))
        out, fault = result.tolist(), None
    return {"out": out, "after": [a.tolist() for a in arrays], "fault": fault}


def differences(case, actual):
    changes = {}
    for field in ("out", "after"):
        if actual[field] != case[field]:
            changes[field] = [case[field], actual[field]]
    if actual["fault"] != case["fault"]:
        for field in ("kind", "pc", "tid"):
            pair = [(row["fault"] or {}).get(field) for row in (case, actual)]
            if pair[0] != pair[1]:
                changes[field] = pair
    return changes


class Format(unittest.TestCase):
    def test_versions_and_roundtrips(self):
        self.assertEqual(len(CASES), len(DATA["vectors"]))
        ops = set()
        for name, case in CASES.items():
            if name == "spirv_limit":
                continue
            with self.subTest(name=name):
                self.assertTrue(0 < case["n"] < 2**30)
                self.assertIn(case["source"], DATA["sources"])
                program = Program(**case["program"])
                ops.update(w & 255 for w in program.code)
                data = progfile.encode(program)
                self.assertEqual(struct.unpack_from("<I", data, 4)[0], case["version"])
                self.assertEqual(data, rust_core.encode(program))
                self.assertEqual(program, progfile.decode(data))
                self.assertEqual(program, rust_core.decode(data))
        self.assertEqual(ops, set(range(51)))


class OversizedInstruction(unittest.TestCase):
    def setUp(self):
        row = CASES["spirv_limit"]
        p = Program([pack("BARRIER")] * row["barriers"] + [pack("RET")],
                    [], 1, [], [], "u32")
        self.assertTrue(rust_core.request("verify", program=asdict(p)))
        try:
            rust_core.request("spirv", program=asdict(p))
        except rust_core.RustError as error:
            if not re.search("word count|too (large|long|many)|65535|instruction size", str(error), re.I):
                raise
            self.rejected = True
        else:
            self.rejected = False

    @unittest.expectedFailure
    def test_m6_no_module(self):
        self.assertEqual(CASES["spirv_limit"]["expect_error"], self.rejected)


def known_fields(case, target):
    """D1–D3 regressions. Never mark an entire backend as an expected failure."""
    mode, _, device = target
    name = case["id"]
    fields = set()
    if case["fault"]:
        # M1-META: the raw Rust interface has no tid, and often no pc.
        if mode in ("gpu", "vulkan", "cpu"):
            fields.add("tid")
            if (mode != "cpu" or case["fault"]["kind"] == "loop budget exhausted"
                    or name == "fault_deferred_low_tid"):
                fields.add("pc")
        if name == "fault_deferred_low_tid":  # M1-BARRIER
            fields.update(("kind", "tid", "pc"))
        if name == "fault_mixed_bounds_first" and mode not in ("python", "cpu"):
            fields.add("kind")  # M1
        if mode in ("python", "cpu") and name in (
            "fault_write_bounds", "fault_write_budget", "fault_atomic_bounds"
        ):
            fields.add("after")  # M2
    if mode == "vulkan" and device == "Intel(R) UHD Graphics" and name in (
        "idiv", "fadd", "fsub", "fmul", "nan_const_fadd", "nan_const_fsub", "nan_const_fmul"
    ):
        fields.add("out")  # I-DIV and F-NAN
    if mode == "vulkan" and device == LAVAPIPE and name in LAVAPIPE_NAN:
        fields.add("out")  # F-NAN
    return fields


def test_for(case, target):
    def setUp(self):
        self.diff = differences(case, observe(case, target))
        if self.diff:
            print("ISA_DIFF", self.id(), json.dumps(self.diff, separators=(",", ":")), flush=True)
        # setUp errors are never swallowed by expectedFailure.
        if expected and self.diff:
            self.assertEqual(set(self.diff), expected)
            if "out" in expected:
                lanes = [i for i, (x, y) in enumerate(zip(*self.diff["out"])) if x != y]
                known = {"idiv": [5, 7, 9, 11, 12, 13, 15, 18, 25, 27, 30],
                         "fadd": [0, 1, 2, 3, 4, 5, 12, 13],
                         "fsub": [0, 1, 2, 3, 4, 5, 14, 15],
                         "fmul": [0, 1, 2, 3, 4, 5, 16, 17]}
                self.assertEqual(lanes, known.get(case["id"], [0]))
                if target[2] == LAVAPIPE:
                    before, after = self.diff["out"]
                    self.assertEqual([before[i] for i in lanes], [0x7FFFFFFF] * len(lanes))
                    self.assertEqual([after[i] for i in lanes], LAVAPIPE_NAN[case["id"]])

    def compare(self):
        self.assertEqual(self.diff, {})

    mode, index, _ = target
    expected = known_fields(case, target)
    name = f"test_{mode}_{index}_{case['id']}"
    method = unittest.expectedFailure(compare) if expected else compare
    return type("Vector", (unittest.TestCase,), {"setUp": setUp, name: method})(name)


def load_tests(loader, tests, pattern):
    for target in targets():
        print("ISA_TARGET", *target, flush=True)
        for name, case in CASES.items():
            if name != "spirv_limit":
                tests.addTest(test_for(case, target))
    return tests

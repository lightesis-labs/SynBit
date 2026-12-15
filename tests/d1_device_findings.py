"""D1 hardware reproducers, run explicitly per device (docs/ISA_SPEC.md).

Only equality assertions are expected failures. Missing hardware, unrelated
errors and changes to the reproduction conditions must surface as errors.
"""
import os
import unittest

import numpy as np

from synbit import cpu_ref, rust_core
from synbit.isa import Program, pack


def run(program, n, arrays, backend, device):
    if backend == "ref":
        return cpu_ref.run(program, n, arrays=arrays)
    return rust_core.run(program, n, arrays=arrays, backend=backend, device=device)


def fault(program, n, backend, device):
    array = np.zeros(1, np.uint32)
    try:
        run(program, n, [array], backend, device)
    except (cpu_ref.Fault, rust_core.RustError) as error:
        message = str(error)
        if message not in ("index out of bounds at pc 3", "index out of bounds at pc 2",
                           "index out of bounds", "loop budget exhausted"):
            raise
        return message, int(array[0])
    raise AssertionError("fault was not reported")


class FaultAgreement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        backend, device = os.environ["D1_BACKEND"], int(os.environ["D1_DEVICE"])
        if backend not in ("gpu", "vulkan"):
            raise ValueError("select gpu or vulkan")
        mixed = Program([pack("JZ", 0, 2), pack("JMP", 0, 1), pack("LEN", 1),
                         pack("LOAD", 1, 0, 1), pack("RET", 1)],
                        [], 2, [], ["u32"], "u32", 0)
        partial = Program([pack("CONST", 1), pack("STORE", 1, 0, 0),
                           pack("LOAD", 1, 0, 1), pack("RET", 1)],
                          [1], 2, [], ["u32"], "u32")
        cls.kinds, cls.words = [], []
        for name, index in (("ref", 0), ("cpu", 0), (backend, device)):
            message, word = fault(mixed, 2, name, index)
            if word != 0 or message == "index out of bounds at pc 2":
                raise AssertionError((message, word))
            cls.kinds.append(message.split(" at pc ")[0])
            message, word = fault(partial, 1, name, index)
            if message not in ("index out of bounds", "index out of bounds at pc 2"):
                raise AssertionError(message)
            cls.words.append(word)
        print(backend, device, "M1", cls.kinds, "M2", cls.words)

    @unittest.expectedFailure
    def test_mixed_fault_kind(self):
        # M1 compares the fault category, independently of diagnostic metadata.
        self.assertEqual(len(set(self.kinds)), 1, self.kinds)

    @unittest.expectedFailure
    def test_partial_host_write(self):
        # M2 compares the whole host array after the same bounds fault.
        self.assertEqual(len(set(self.words)), 1, self.words)


class VulkanPayload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        device = int(os.environ["D1_DEVICE"])
        cls.bits = {}
        for op in ("FADD", "FSUB", "FMUL", "FDIV"):
            p = Program([pack("CONST", 1, 0), pack("CONST", 2, 1),
                         pack(op, 1, 1, 2), pack("RET", 1)],
                        [0x7fc12345, 0x3f800000], 3, [], [], "f32")
            cls.bits[op] = [int(run(p, 1, [], name, index)[0])
                            for name, index in (("ref", 0), ("cpu", 0),
                                                ("gpu", 0), ("vulkan", device))]
            print("F-NAN", device, op, [hex(x) for x in cls.bits[op]])

    @unittest.expectedFailure
    def test_fadd(self):
        self.assertEqual(len(set(self.bits["FADD"])), 1, self.bits["FADD"])

    @unittest.expectedFailure
    def test_fsub(self):
        self.assertEqual(len(set(self.bits["FSUB"])), 1, self.bits["FSUB"])

    @unittest.expectedFailure
    def test_fmul(self):
        self.assertEqual(len(set(self.bits["FMUL"])), 1, self.bits["FMUL"])

    def test_fdiv(self):
        self.assertEqual(len(set(self.bits["FDIV"])), 1, self.bits["FDIV"])

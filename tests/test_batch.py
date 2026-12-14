from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from synbit import compiler, cpu_ref
from synbit.backends import Runner, _single_entry_loops
from synbit.batch import BatchRunner, Job
from synbit.cuda import CudaError, Gpu
from synbit.isa import Program, VerifyError, pack


_STORE = """
def f(i: index, x: u32, a: u32s, b: u32s) -> u32:
    b[i] = a[i] + x
    return b[i]
"""

_FLOAT = """
def f(i: index, x: f32) -> f32:
    return x * f32(i) + f32(0.25)
"""


def _odd_entry(budget):
    def jump(op, register, target):
        return pack(op, register, target & 255, target >> 8)

    code = [pack("CONST", 1, 0), pack("CONST", 2, 1), pack("AND", 3, 0, 2),
            jump("JZ", 3, 5), jump("JMP", 0, 6),
            pack("ADD", 4, 4, 2), pack("SUB", 1, 1, 2),
            jump("JZ", 1, 9), jump("JMP", 0, 5), pack("RET", 4)]
    return Program(code, [5, 1], 5, [], [], "u32", budget)


class BatchValidationTests(unittest.TestCase):
    def test_empty_and_invalid_jobs_without_cuda(self):
        identity = Program([pack("RET", 0)], [], 1, [], [], "u32")
        with BatchRunner(None) as runner:
            self.assertEqual(runner.run([]), [])
            self.assertEqual(runner.run([Job(identity, 0)])[0].output.size, 0)
            for job in (Job(identity, -1), Job(identity, 1, (1,)),
                        Job(replace(identity, budget=1 << 31), 1)):
                with self.assertRaises(ValueError):
                    runner.run([job])
            with self.assertRaises(VerifyError):
                runner.run([Job(replace(identity, code=[pack("RET", 9)]), 1)])
        with self.assertRaisesRegex(RuntimeError, "closed"):
            runner.run([])


class BatchCudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.gpu = Gpu()
            cls.gpu.compile('extern "C" __global__ void probe() {}', "probe")
        except (CudaError, OSError) as exc:
            raise unittest.SkipTest(f"CUDA/NVRTC unavailable: {exc}") from exc

    def assert_matches_reference(self, job, result, originals):
        arrays = [a.copy() for a in originals]
        expected = cpu_ref.run(job.program, job.threads, job.scalars, arrays)
        self.assertIsNone(result.fault)
        self.assertIsNone(result.compile_error)
        np.testing.assert_array_equal(result.output, expected)
        other_arrays = [a.copy() for a in originals]
        other = Runner(self.gpu, job.program)
        np.testing.assert_array_equal(other.run(job.threads, job.scalars, other_arrays), expected)
        for got, want, runner_array in zip(job.arrays, arrays, other_arrays):
            np.testing.assert_array_equal(got, want)
            np.testing.assert_array_equal(runner_array, want)

    def test_mixed_programs_one_launch_and_independent_faults(self):
        store = compiler.compile_source(_STORE)
        floats = compiler.compile_source(_FLOAT)
        arrays = (np.arange(301, dtype=np.uint32), np.full(301, 11, dtype=np.uint32))
        before = [a.copy() for a in arrays]
        empty = np.empty(0, dtype=np.uint32)
        bad_arrays = (np.arange(2, dtype=np.uint32), np.full(3, 99, dtype=np.uint32))
        jobs = [Job(store, 301, (19,), arrays), Job(store, 0, (1,), (empty, empty)),
                Job(store, 3, (7,), bad_arrays), Job(_odd_entry(1), 9),
                Job(floats, 15, (-0.75,)), Job(_odd_entry(5), 23)]
        with BatchRunner(self.gpu) as runner:
            # Dựng VM trước khi đếm launch của lô.
            runner.run([jobs[-1]])
            with patch.object(self.gpu, "launch", wraps=self.gpu.launch) as launch:
                results = runner.run(jobs)
            self.assertEqual(launch.call_count, 1)
            self.assert_matches_reference(jobs[0], results[0], before)
            self.assertEqual(results[1].output.size, 0)
            for index, message in ((2, "index out of bounds"), (3, "loop budget exhausted")):
                job, result = jobs[index], results[index]
                self.assertIsNone(result.output)
                self.assertIsInstance(result.fault, cpu_ref.Fault)
                self.assertEqual(str(result.fault), message)
                with self.assertRaisesRegex(cpu_ref.Fault, message):
                    cpu_ref.run(job.program, job.threads, job.scalars, [a.copy() for a in job.arrays])
                with self.assertRaisesRegex(cpu_ref.Fault, message):
                    Runner(self.gpu, job.program).run(
                        job.threads, job.scalars, [a.copy() for a in job.arrays])
            np.testing.assert_array_equal(bad_arrays[1], np.full(3, 99, dtype=np.uint32))
            for index in (4, 5):
                self.assert_matches_reference(jobs[index], results[index], [])
            self.assert_matches_reference(jobs[-1], runner.run([jobs[-1]])[0], [])

    def test_background_cubin_handles_irreducible_jumps_and_mixed_launch(self):
        program = _odd_entry(5)
        self.assertFalse(_single_entry_loops(program))
        native = Job(program, 17)
        small = Job(compiler.compile_source(_FLOAT), 3, (1.5,))
        store = compiler.compile_source(_STORE)
        arrays = (np.arange(26, dtype=np.uint32), np.zeros(26, dtype=np.uint32))
        data_job = Job(store, 26, (12,), arrays)
        bad_job = Job(store, 27, (1,), (arrays[0].copy(), arrays[1].copy()))
        before = [a.copy() for a in arrays]
        with BatchRunner(self.gpu, workers=2, min_work=100) as runner:
            first = runner.run([native, small, data_job])
            self.assert_matches_reference(native, first[0], [])
            runner.wait_for_compilation()
            for a, original in zip(arrays, before):
                a[:] = original
            with patch.object(self.gpu, "launch", wraps=self.gpu.launch) as launch:
                mixed = runner.run([small, native, data_job, bad_job])
            for i, job, inputs in ((0, small, []), (1, native, []), (2, data_job, before)):
                self.assert_matches_reference(job, mixed[i], inputs)
            self.assertEqual(str(mixed[3].fault), "index out of bounds")
            self.assertIsNone(mixed[3].compile_error)
            self.assertEqual(launch.call_count, 4)
            self.assertEqual(launch.call_args_list[0].args[0], self.gpu._batch_vm)
            self.assertNotEqual(launch.call_args_list[1].args[0], self.gpu._batch_vm)

    def test_atomic_signedness_is_private_to_each_program(self):
        code = [pack("CONST", 1, 0), pack("CONST", 2, 1),
                pack("ATOMIC_MIN", 1, 0, 2), pack("RET", 0)]
        unsigned = Program(code, [0xFFFFFFFF, 0], 3, [], ["u32"], "u32")
        signed = replace(unsigned, arrays=["i32"])
        jobs = [Job(p, 16, arrays=(np.array([9], dtype=np.uint32),))
                for p in (unsigned, signed)]
        with BatchRunner(self.gpu) as runner:
            results = runner.run(jobs)
        for job, result in zip(jobs, results):
            self.assert_matches_reference(job, result, [np.array([9], dtype=np.uint32)])
        self.assertEqual(int(jobs[0].arrays[0][0]), 9)
        self.assertEqual(int(jobs[1].arrays[0][0]), 0xFFFFFFFF)

    def test_reader_of_shared_input_cannot_overwrite_writer_copyback(self):
        store = compiler.compile_source(_STORE)
        load = compiler.compile_source("def f(i: index, a: u32s) -> u32:\n return a[i]")
        source = np.arange(7, dtype=np.uint32)
        shared = np.zeros(7, dtype=np.uint32)
        jobs = [Job(store, 7, (2,), (source, shared)), Job(load, 7, arrays=(shared,))]
        with BatchRunner(self.gpu) as runner:
            writer, reader = runner.run(jobs)
        np.testing.assert_array_equal(writer.output, source + 2)
        np.testing.assert_array_equal(reader.output, np.zeros_like(shared))
        np.testing.assert_array_equal(shared, source + 2)

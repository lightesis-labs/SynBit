"""Chạy một lô chương trình CUDA với dữ liệu và lỗi riêng cho từng chương trình."""

from concurrent.futures import ProcessPoolExecutor, wait
import ctypes as C
from dataclasses import dataclass
import multiprocessing
import operator

import numpy as np

from . import backends, rust_core
from .cpu_ref import Fault
from .cuda import CudaError, Gpu
from .isa import GROUP, NAMES, WRITES, Program, grouped, unpack, verify


_BLOCK = GROUP
_U32_MAX = (1 << 32) - 1
_worker_gpu = None


@dataclass(frozen=True)
class Job:
    program: Program
    threads: int
    scalars: tuple = ()
    arrays: tuple = ()


@dataclass(frozen=True)
class Result:
    output: np.ndarray | None
    fault: Fault | None = None
    compile_error: Exception | None = None


def _source(with_shared=False):
    return backends._VM_HELPERS + r"""
struct JobInfo {
  u32 end_block, threads, output, status, code, constants;
  u32 arrays, scalars, n_scalars, n_regs, budget, signed_slots;
};
extern "C" __global__ void batch_vm(
    u32* outputs, int* statuses, u32* const* pointers, const u32* lengths,
    const u32* scalar_data, const u32* instructions, const u32* constants,
    const JobInfo* jobs, u32 n_jobs) {
  // Mỗi khối luồng thuộc đúng một chương trình.
  u32 low = 0, high = n_jobs;
  while (low < high) {
    u32 mid = low + (high - low) / 2;
    if (blockIdx.x < jobs[mid].end_block) high = mid;
    else low = mid + 1;
  }
  JobInfo job = jobs[low];
  u32 first = low ? jobs[low - 1].end_block : 0;
  u32 tid = (blockIdx.x - first) * blockDim.x + threadIdx.x;
  u32 local = tid, count = job.threads;
  u32* out = outputs + job.output;
  int* status = statuses + job.status;
  u32* const* arr = pointers + job.arrays;
  const u32* lens = lengths + job.arrays;
  const u32* scalars = scalar_data + job.scalars;
  const u32* code = instructions + job.code;
  const u32* consts = constants + job.constants;
  u32 signed_slots = job.signed_slots;
  u32 n_regs = job.n_regs, n_scalars = job.n_scalars;
  int max_back = (int)job.budget;
""" + backends._vm_body(with_shared)


def _init_worker(device):
    global _worker_gpu
    _worker_gpu = Gpu(device)


def _build_cubin(program):
    gpu = _worker_gpu
    arch = int(gpu.arch.removeprefix("compute_"))
    ptx = rust_core.translate(program, arch).encode("utf8") + b"\0"
    optimise = backends._single_entry_loops(program)
    option = (C.c_int * 1)(7)  # CU_JIT_OPTIMIZATION_LEVEL
    value = (C.c_void_p * 1)(0)
    cu, state = gpu.cu, C.c_void_p()
    gpu._ck(cu.cuLinkCreate_v2(0 if optimise else 1, option, value, C.byref(state)))
    try:
        data, size = C.c_void_p(), C.c_size_t()
        gpu._ck(cu.cuLinkAddData_v2(state, 1, ptx, C.c_size_t(len(ptx)), b"kernel", 0, None, None))
        gpu._ck(cu.cuLinkComplete(state, C.byref(data), C.byref(size)))
        return C.string_at(data, size.value)
    finally:
        gpu._ck(cu.cuLinkDestroy(state))


def _key(p):
    return (tuple(p.code), tuple(p.consts), p.n_regs, tuple(p.scalars), tuple(p.arrays),
            p.returns, p.budget, tuple(p.shared))


def _prepare(job):
    p, n = verify(job.program), operator.index(job.threads)
    if not 0 <= n <= _U32_MAX:
        raise ValueError("thread count does not fit u32")
    if not 0 <= operator.index(p.budget) < (1 << 31):
        raise ValueError("loop budget does not fit a non-negative i32")
    if len(job.scalars) != len(p.scalars) or len(job.arrays) != len(p.arrays):
        raise ValueError("wrong number of arguments")
    for array in job.arrays:
        if (not isinstance(array, np.ndarray) or array.dtype != np.uint32 or array.ndim != 1
                or not array.flags.writeable or array.size > _U32_MAX):
            raise ValueError("expected writable one-dimensional uint32 arrays with u32 lengths")
    scalars = [int(np.float32(v).view(np.uint32)) if t == "f32" else int(v) & _U32_MAX
               for t, v in zip(p.scalars, job.scalars)]
    return n, scalars


def _pointer(buffer, index, item_bytes):
    return C.c_uint64(buffer.ptr.value + index * item_bytes)


class BatchRunner:
    """Dùng theo khối with khi bật dịch nền. Gọi trên luồng giữ context của GPU."""

    def __init__(self, gpu, *, workers=0, min_work=1 << 22):
        self.gpu = gpu
        self.workers = operator.index(workers)
        self.min_work = operator.index(min_work)
        if self.workers < 0 or self.min_work < 0:
            raise ValueError("workers and min_work must be non-negative")
        self._pool = None
        self._pending = {}
        self._native = {}
        self._errors = {}
        self._closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._closed = True
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None
        self._pending.clear()
        self._errors.clear()
        while self._native:
            _, (module, _) = self._native.popitem()
            self.gpu._ck(self.gpu.cu.cuModuleUnload(module))

    def wait_for_compilation(self):
        """Đợi các việc đã gửi đi. Lần run kế tiếp sẽ nạp kết quả."""
        wait(tuple(self._pending.values()))

    def _load_finished(self, key):
        future = self._pending.get(key)
        if future is None or not future.done():
            return
        del self._pending[key]
        try:
            binary = future.result()
            module, fn = C.c_void_p(), C.c_void_p()
            cu = self.gpu.cu
            self.gpu._ck(cu.cuModuleLoadData(C.byref(module), binary))
            try:
                self.gpu._ck(cu.cuModuleGetFunction(C.byref(fn), module, b"kernel"))
            except CudaError:
                self.gpu._ck(cu.cuModuleUnload(module))
                raise
            self._native[key] = module, fn
        except Exception as exc:
            self._errors[key] = exc

    def _submit(self, key):
        try:
            if self._pool is None:
                device = C.c_int()
                self.gpu._ck(self.gpu.cu.cuCtxGetDevice(C.byref(device)))
                self._pool = ProcessPoolExecutor(
                    self.workers, mp_context=multiprocessing.get_context("spawn"),
                    initializer=_init_worker, initargs=(device.value,),
                )
            self._pending[key] = self._pool.submit(_build_cubin, Program(*key[:-1], shared=key[-1]))
        except (OSError, RuntimeError) as exc:
            self._errors[key] = exc

    def run(self, jobs):
        """Trả Result theo thứ tự đầu vào, chỉ chép mảng về khi việc đó thành công."""
        if self._closed:
            raise RuntimeError("batch runner is closed")
        jobs = tuple(jobs)
        prepared = [_prepare(job) for job in jobs]
        total = sum(n for n, _ in prepared)
        if total > _U32_MAX:
            raise ValueError("batch output offset does not fit u32")
        if not total:
            return [Result(np.empty(0, dtype=np.uint32)) for _ in jobs]
        keys = [_key(job.program) if self.workers and n else None
                for job, (n, _) in zip(jobs, prepared)]
        for key in dict.fromkeys(keys):
            self._load_finished(key)
        results = self._run(jobs, prepared, keys, total)
        for key, (n, _) in zip(keys, prepared):
            if (key is not None and n * len(key[0]) >= self.min_work
                    and key not in self._pending and key not in self._native and key not in self._errors):
                self._submit(key)
        return [Result(result.output, result.fault, self._errors.get(key))
                for result, key in zip(results, keys)]

    def _run(self, jobs, prepared, keys, total):
        gpu, buffers = self.gpu, []

        def alloc(size):
            buffer = gpu.alloc(size)
            buffers.append(buffer)
            return buffer

        def upload(data, dtype=np.uint32):
            values = np.asarray(data, dtype=dtype)
            return alloc(values.nbytes).upload(values)

        try:
            out, status = alloc(4 * total).zero(), alloc(4 * len(jobs)).zero()
            pointers, lengths, scalar_data, code, constants, info = [], [], [], [], [], []
            spans, native = [], []
            with_shared = any(n and key not in self._native and grouped(job.program)
                              for job, (n, _), key in zip(jobs, prepared, keys))
            offset = end_block = 0
            for index, (job, (n, scalars), key) in enumerate(zip(jobs, prepared, keys)):
                spans.append((offset, len(pointers), len(scalar_data)))
                if not n:
                    continue
                p = job.program
                if key in self._native:
                    native.append((self._native[key][1], index))
                else:
                    end_block += (n + _BLOCK - 1) // _BLOCK
                    signed_slots = backends.signed_slots(p)
                    info.append((end_block, n, offset, index, len(code), len(constants),
                                 len(pointers), len(scalar_data), len(scalars), p.n_regs,
                                 p.budget, signed_slots))
                    code.extend(p.code)
                    constants.extend(backends._vm_constants(p, with_shared))
                offset += n
                pointers.extend(upload(array, np.uint32) for array in job.arrays)
                lengths.extend(array.size for array in job.arrays)
                scalar_data.extend(scalars)
            table = upload([b.ptr.value for b in pointers], np.uint64)
            lens, scalars = upload(lengths), upload(scalar_data)
            if info:
                vm = "_batch_vm_shared" if with_shared else "_batch_vm"
                if not hasattr(gpu, vm):
                    setattr(gpu, vm, gpu.compile(_source(with_shared), "batch_vm"))
                args = [out, status, table, lens, scalars, upload(code), upload(constants),
                        upload(info), C.c_uint32(len(info))]
                gpu.launch(getattr(gpu, vm), end_block * _BLOCK, args, block=_BLOCK)
            for fn, index in native:
                offset, array_start, scalar_start = spans[index]
                n, _ = prepared[index]
                args = [_pointer(out, offset, 4), _pointer(status, index, 4),
                        _pointer(table, array_start, 8), _pointer(lens, array_start, 4),
                        _pointer(scalars, scalar_start, 4),
                        C.c_uint32(0), C.c_uint32(n)]
                gpu.launch(fn, n, args, block=_BLOCK)
            gpu.sync()
            output, statuses = out.download(total), status.download(len(jobs), np.int32)
            results = []
            for job, (n, _), (offset, array_start, _), error in zip(jobs, prepared, spans, statuses):
                if error:
                    results.append(Result(None, Fault(backends.FAULTS.get(error, f"fault {error}"))))
                else:
                    if n and job.arrays:
                        written = {slot for op, _, slot, _ in map(unpack, job.program.code)
                                   if NAMES[op] in WRITES}
                        for slot in sorted(written):
                            array = job.arrays[slot]
                            if array.size:
                                array[:] = pointers[array_start + slot].download(array.size)
                    results.append(Result(output[offset:offset + n]))
            return results
        finally:
            for buffer in reversed(buffers):
                buffer.free()

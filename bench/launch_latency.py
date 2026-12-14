"""How long from "the program exists" to "the GPU has run it", for many programs.

    PYTHONPATH=. python bench/launch_latency.py [--programs 64] [--json out.json]

The driver's shader cache is switched off and every program has its own
constants, so each JIT is a cold one. `many-in-one` is a prototype that exists
only here: one launch of the interpreter in which every program gets its own
range of threads.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import ctypes as C
import json
import os
import statistics
import time

os.environ["CUDA_CACHE_DISABLE"] = "1"

import numpy as np

from synbit import backends, rust_core
from synbit.cuda import Gpu
from synbit.isa import C_HELPERS, CODE, CSTMT

SOURCE = """
def k(t: index, a: u32s) -> u32:
    s = u32(t) + u32({k})
    for j in range(16):
        s = s * u32({m}) + a[(t + j) % len(a)]
    if s > u32({limit}):
        s = s - u32({limit})
    return s
"""


def source(i, salt):
    return SOURCE.format(k=salt * 1000 + i, m=2 * (salt * 1000 + i) + 1, limit=4000000000 - salt * 1000 - i)


def now():
    return time.perf_counter()


def timed(fn):
    t = now()
    value = fn()
    return value, (now() - t) * 1000


def each(fn, items):
    """Apply fn to every item; return the results and the median milliseconds."""
    pairs = [timed(lambda: fn(x)) for x in items]
    return [v for v, _ in pairs], statistics.median(ms for _, ms in pairs)


def one_module(texts):
    """Many single-kernel PTX texts -> one module with kernels k0, k1, ..."""
    head, parts = None, []
    for i, text in enumerate(texts):
        cut = text.index(".visible .entry kernel(")
        head = head or text[:cut]
        assert text[:cut] == head
        parts.append(text[cut:].replace(".entry kernel(", f".entry k{i}(", 1))
    return head + "\n".join(parts)


_worker = None


def start_worker():
    global _worker
    _worker = Gpu()


def to_binary(text):
    """In a worker process: PTX -> GPU machine code, to be loaded elsewhere."""
    cu, state, data, size = _worker.cu, C.c_void_p(), C.c_void_p(), C.c_size_t()
    raw = text.encode() + b"\0"
    _worker._ck(cu.cuLinkCreate_v2(0, None, None, C.byref(state)))
    _worker._ck(cu.cuLinkAddData_v2(state, 1, raw, C.c_size_t(len(raw)), b"k", 0, None, None))
    _worker._ck(cu.cuLinkComplete(state, C.byref(data), C.byref(size)))
    binary = C.string_at(data, size.value)
    _worker._ck(cu.cuLinkDestroy(state))
    return binary


def many_source():
    """The interpreter, changed so one launch runs `nprog` different programs."""
    text = backends._interpreter_source()
    cases = text[text.index("    switch (w & 255u) {"):text.index("    }\n  }\n}")]
    cases = (cases.replace("consts[a]", "cs[a]").replace("out[tid]", "out[local]")
             .replace("atomicMax(status, 1)", "atomicMax(status + prog, 1)")
             .replace("atomicMax(status, 2)", "atomicMax(status + prog, 2)"))
    return C_HELPERS + r"""
#define R(x) r[x]
#define A_SLOT a
extern "C" __global__ void vmm(u32* out, int* status, u32* const* arr, const u32* lens,
    const u32* code, const u32* consts, const u32* info, u32 per, u32 nprog, u32 n_regs, int max_back) {
  u32 local = blockIdx.x * blockDim.x + threadIdx.x;
  if (local >= per * nprog) return;
  u32 prog = local / per, tid = local % per;
  const u32* cd = code + info[3 * prog];
  const u32* cs = consts + info[3 * prog + 1];
  u32 signed_slots = info[3 * prog + 2];
  u32 r[64];
  for (u32 i = 0; i < n_regs; ++i) r[i] = 0u;
  r[0] = tid;
  u32 pc = 0; int budget = max_back;
  for (;;) {
    u32 w = cd[pc], here = pc++;
    u32 d = (w >> 8) & 255u, a = (w >> 16) & 255u, b = w >> 24;
""" + cases + "    }\n  }\n}\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", type=int, default=64)
    ap.add_argument("--json")
    args = ap.parse_args()
    count = args.programs
    salt = [int(time.time()) % 100000]

    def fresh():
        salt[0] += 1
        return [source(i, salt[0]) for i in range(count)]

    res = {}
    gpu, res["cuda_context_ms"] = timed(Gpu)
    res["gpu"] = gpu.name
    arch = int(gpu.arch.removeprefix("compute_"))
    data = np.arange(4096, dtype=np.uint32)

    # --- stages of one program, one after another -------------------------
    programs, res["compile_ms"] = each(rust_core.compile_source, fresh())
    saved, res["encode_ms"] = each(rust_core.encode, programs)
    decoded, res["decode_ms"] = each(rust_core.decode, saved)
    assert [p.code for p in decoded] == [p.code for p in programs]
    texts, res["translate_ms"] = each(lambda p: rust_core.translate(p, arch), programs)
    res["instructions"] = len(programs[0].code)

    def load(text):
        return gpu.load_ptx(text, "kernel")

    _, res["jit_each_ms"] = each(load, texts)

    def load_noopt(text):
        return gpu.load_ptx(text, "kernel", False)

    _, res["jit_each_noopt_ms"] = each(load_noopt, [rust_core.translate(rust_core.compile_source(s), arch)
                                                    for s in fresh()])

    # --- JIT of the whole set ---------------------------------------------
    def translated():
        return [rust_core.translate(rust_core.compile_source(s), arch) for s in fresh()]

    batch = translated()
    fns, res["jit_serial_total_ms"] = timed(lambda: [load(t) for t in batch])

    ctx = C.c_void_p()
    gpu._ck(gpu.cu.cuCtxGetCurrent(C.byref(ctx)))

    def bind():
        gpu._ck(gpu.cu.cuCtxSetCurrent(ctx))

    for threads in (4, 16):
        batch = translated()
        with ThreadPoolExecutor(threads, initializer=bind) as pool:
            fns, res[f"jit_{threads}threads_total_ms"] = timed(lambda: list(pool.map(load, batch)))

    merged = one_module(translated())

    def load_merged():
        first = gpu.load_ptx(merged, "k0")
        return first

    _, res["jit_one_module_total_ms"] = timed(load_merged)

    # Other processes have their own driver: do they JIT at the same time?
    with ProcessPoolExecutor(8, initializer=start_worker) as pool:
        list(pool.map(to_binary, translated()))  # workers are up and warm
        worker_programs = [rust_core.compile_source(s) for s in fresh()]
        batch = [rust_core.translate(p, arch) for p in worker_programs]
        binaries, res["jit_8processes_total_ms"] = timed(lambda: list(pool.map(to_binary, batch)))

    def load_binary(binary):
        module, fn = C.c_void_p(), C.c_void_p()
        gpu._ck(gpu.cu.cuModuleLoadData(C.byref(module), binary))
        gpu._ck(gpu.cu.cuModuleGetFunction(C.byref(fn), module, b"kernel"))
        return fn

    loaded, res["load_binary_each_ms"] = each(load_binary, binaries)
    # A kernel that came from another process gives the CPU reference's answer.
    check = backends.Runner(gpu, worker_programs[-1], mode="rust")
    check.fn = loaded[-1]
    assert (check.run(256, arrays=[data.copy()])
            == rust_core.run(worker_programs[-1], 256, arrays=[data.copy()], backend="cpu")).all()

    # --- launching compiled kernels ----------------------------------------
    n = 4096
    batch = translated()
    fns = [load(t) for t in batch]
    a = gpu.alloc(data.nbytes).upload(data)
    table = gpu.alloc(8).upload(np.array([a.ptr.value], np.uint64))
    lens = gpu.alloc(4).upload(np.array([data.size], np.uint32))
    scalars = gpu.alloc(64).zero()
    status = gpu.alloc(4 * count).zero()
    outs = [gpu.alloc(4 * n).zero() for _ in range(count)]

    def start(i):
        gpu.launch(fns[i], n, [outs[i], status, table, lens, scalars, C.c_uint32(0), C.c_uint32(n)])

    for i in range(count):
        start(i)
    gpu.sync()

    def sync_each():
        for i in range(count):
            start(i)
            gpu.sync()

    def sync_once():
        for i in range(count):
            start(i)
        gpu.sync()

    res["run_wait_each_total_ms"] = statistics.median(timed(sync_each)[1] for _ in range(5))
    res["run_wait_once_total_ms"] = statistics.median(timed(sync_once)[1] for _ in range(5))

    streams = [C.c_void_p() for _ in range(16)]
    for s in streams:
        gpu._ck(gpu.cu.cuStreamCreate(C.byref(s), 1))

    def on_streams():
        for i in range(count):
            values = [outs[i].ptr, status.ptr, table.ptr, lens.ptr, scalars.ptr, C.c_uint32(0), C.c_uint32(n)]
            params = (C.c_void_p * len(values))(*[C.cast(C.byref(v), C.c_void_p) for v in values])
            gpu._ck(gpu.cu.cuLaunchKernel(fns[i], (n + 255) // 256, 1, 1, 256, 1, 1, 0,
                                          streams[i % len(streams)], params, None))
        gpu.sync()

    res["run_16streams_total_ms"] = statistics.median(timed(on_streams)[1] for _ in range(5))

    # --- interpreter: nothing to compile per program -----------------------
    vm_text = backends._interpreter_source()
    vm, res["interpreter_build_once_ms"] = timed(lambda: gpu.compile(vm_text, "vm"))
    gpu._vm = vm
    programs = [rust_core.compile_source(s) for s in fresh()]

    def interp_prepare_and_run():
        runners = [backends.Runner(gpu, p, mode="interp") for p in programs]
        for i, r in enumerate(runners):
            r.launch(n, outs[i], (), [(a, data.size)])
        gpu.sync()

    res["interpreter_all_total_ms"] = statistics.median(timed(interp_prepare_and_run)[1] for _ in range(5))
    expected = [outs[i].download(n) for i in range(count)]

    many, res["many_build_once_ms"] = timed(lambda: gpu.compile(many_source(), "vmm"))
    big_out = gpu.alloc(4 * n * count).zero()

    def many_in_one():
        code, consts, info = [], [], []
        for p in programs:
            info += [len(code), len(consts), backends.signed_slots(p)]
            code += p.code
            consts += p.consts
        buffers = [gpu.alloc(4 * len(x)).upload(np.array(x, np.uint32)) for x in (code, consts, info)]
        gpu.launch(many, n * count, [big_out, status, table, lens, *buffers, C.c_uint32(n), C.c_uint32(count),
                                     C.c_uint32(max(p.n_regs for p in programs)), C.c_int32(programs[0].budget)])
        gpu.sync()
        for b in buffers:
            b.free()

    res["many_in_one_total_ms"] = statistics.median(timed(many_in_one)[1] for _ in range(5))
    got = big_out.download(n * count).reshape(count, n)
    assert all((got[i] == expected[i]).all() for i in range(count)), "many-in-one differs from the interpreter"
    for i in (0, count - 1):
        cpu = rust_core.run(programs[i], 256, arrays=[data.copy()], backend="cpu")
        assert (cpu == got[i][:256]).all(), "differs from the CPU reference"
    assert not status.download(count).any()

    # --- how much slower the interpreter runs ------------------------------
    p = programs[0]
    native = backends.Runner(gpu, p, mode="rust")
    interp = backends.Runner(gpu, p, mode="interp")
    quick = backends.Runner(gpu, p, mode="rust")
    quick.fn = load_noopt(rust_core.translate(p, arch))
    for threads in (4096, 1 << 20):
        out = gpu.alloc(4 * threads).zero()
        for name, runner in (("compiled", native), ("compiled_noopt", quick), ("interp", interp)):
            def go():
                runner.launch(threads, out, (), [(a, data.size)])
                gpu.sync()
            go()
            res[f"run_{name}_{threads}_ms"] = statistics.median(timed(go)[1] for _ in range(5))
        out.free()

    res["programs"] = count
    for key, value in res.items():
        print(f"{key:32s} {value:.3f}" if isinstance(value, float) else f"{key:32s} {value}")
    if args.json:
        with open(args.json, "w", encoding="utf8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()

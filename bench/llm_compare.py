"""Which GPU tool does a language model write most reliably, and at what token cost?

  .venv-duel\\Scripts\\python bench\\llm_compare.py selfcheck
  .venv-duel\\Scripts\\python bench\\llm_compare.py run [--suite dev|heldout] [--out DIR] [--models ...]
                                                    [--targets ...] [--runs 3] [--repairs 2]
  .venv-duel\\Scripts\\python bench\\llm_compare.py report [--out DIR]

Each suite has 16 tasks (llm_compare_tasks.py; llm_compare_heldout.py was written before the
language fixes). Test data, oracle and repair loop are the same for every target; only the kernel
contract differs. Each answer runs on the GPU in its own process, so a crash or a hang fails that
attempt only. `run` skips configurations already saved. Set SYNBIT_SOURCE to a copy of the
project (synbit/ with its core library, and the spec file) to measure an older language version.
"""
import argparse
import ctypes as C
import importlib.util
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SOURCE = os.path.abspath(os.environ.get("SYNBIT_SOURCE", ROOT))
sys.path[:0] = [SOURCE, HERE]

import llm_compare_heldout as heldout  # noqa: E402
import llm_compare_tasks as dev  # noqa: E402

SUITES = {"dev": dev.TASKS, "heldout": heldout.TASKS}
ALL_TASKS = {**dev.TASKS, **heldout.TASKS}
SYNBIT_REFERENCE = {**dev.SYNBIT_REFERENCE, **heldout.SYNBIT_REFERENCE}
DEFAULT_OUT = os.path.join(ROOT, "results", "llm_compare")
SPEC_PATH = os.path.join(SOURCE, "results", "llm_write", "spec_with_library.md")
MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5"]
TARGETS = ["synbit-doc", "synbit", "cuda", "warp", "taichi"]
TIMEOUT = 120
ERROR_CHARS = 1500

SYSTEM = {
    "synbit": "SynBit is a GPU language: one Python function, run once per thread t; the return value goes to out[t].",
    "cuda": "Write one CUDA C++ kernel, compiled at run time with NVRTC (no headers to include). It is launched with "
            "at least n threads in blocks of 256; the thread index is blockIdx.x * blockDim.x + threadIdx.x and "
            "threads with index >= n must do nothing. Each array pointer is followed by its length.",
    "warp": "Write one NVIDIA Warp kernel in Python (the module already has `import warp as wp`). It is launched on "
            "CUDA with dim=n and t = wp.tid().",
    "taichi": "Write one Taichi kernel in Python (the module already has `import taichi as ti` and ti.init(arch=ti.cuda) "
              "has been called). It receives NumPy arrays as ndarrays and the thread count n; loop `for t in range(n)`, "
              "which runs in parallel.",
}
CTYPE = {"i32": "int", "u32": "unsigned int"}


def signature(target, task):
    name, params, out = task["id"], task["params"], task["out"]
    if target.startswith("synbit"):
        args = "".join(f", {p}: {k}" for p, k in params)
        return f"def {name}(t: index{args}) -> {out if task['result'] == 'out' else 'None'}:"
    args = []
    if target == "cuda":
        for p, k in params:
            args += [f"{CTYPE[k[:-1]]}* {p}", f"int {p}_len"] if k.endswith("s") else [f"{CTYPE[k]} {p}"]
        args += ([f"{CTYPE[out]}* out"] if task["result"] == "out" else []) + ["int n"]
        return f'extern "C" __global__ void {name}({", ".join(args)})'
    if target == "warp":
        kind = {"i32": "wp.int32", "u32": "wp.uint32"}
        args = [f"{p}: wp.array(dtype={kind[k[:-1]]})" if k.endswith("s") else f"{p}: {kind[k]}" for p, k in params]
        args += [f"out: wp.array(dtype={kind[out]})"] if task["result"] == "out" else []
        return f"@wp.kernel\ndef {name}({', '.join(args)}):"
    kind = {"i32": "ti.i32", "u32": "ti.u32"}
    args = [f"{p}: ti.types.ndarray(dtype={kind[k[:-1]]}, ndim=1)" if k.endswith("s") else f"{p}: {kind[k]}"
            for p, k in params]
    args += [f"out: ti.types.ndarray(dtype={kind[out]}, ndim=1)"] if task["result"] == "out" else []
    return f"@ti.kernel\ndef {name}({', '.join(args + ['n: ti.i32'])}):"


def system_prompt(target):
    if target == "synbit-doc":
        with open(SPEC_PATH, encoding="utf8") as f:
            return f.read()
    return SYSTEM[target]


def prompt(target, task):
    return (f"{task['prompt']}\nSignature:\n{signature(target, task)}\n"
            "Reply with the code only: any helper functions, then the kernel.")


# ---------------------------------------------------------------- execution (child process)

def _exec_synbit(task, source, arrays, scalars):
    from synbit import agent
    session = agent.Session()
    names = {np.dtype(np.int32): "i32", np.dtype(np.uint32): "u32"}
    handles = iter([session.put(a, names[a.dtype])["h"] for a in arrays])
    values = iter(scalars)
    args = [next(handles) if k.endswith("s") else next(values) for _, k in task["params"]]
    result = session.run(source, task["n"], args, "gpu")
    if not result["ok"]:
        line = f" (line {result['line']})" if result.get("line") else ""
        raise RuntimeError(f"{result.get('stage')}: {result.get('err')}{line}")
    got = session._array(result["out"] if task["result"] == "out" else result["arrays"][-1])[0]
    return np.asarray(got)


def _exec_cuda(task, source, arrays, scalars):
    from synbit.cuda import Gpu
    gpu = Gpu()
    kernel = gpu.compile(source, task["id"])

    def buffer(a):
        b = gpu.alloc(a.nbytes)
        b.upload(a)
        return b

    buffers, values, args = [], iter(scalars), []
    it = iter(arrays)
    for _, k in task["params"]:
        if k.endswith("s"):
            a = next(it)
            buffers.append((buffer(a), a))
            args += [buffers[-1][0], C.c_int(len(a))]
        else:
            args.append((C.c_int if k == "i32" else C.c_uint)(next(values)))
    if task["result"] == "out":
        a = np.zeros(task["n"], np.int32)
        buffers.append((buffer(a), a))
        args.append(buffers[-1][0])
    args.append(C.c_int(task["n"]))
    gpu.launch(kernel, task["n"], args)
    gpu.sync()
    b, a = buffers[-1]
    return b.download(len(a))


def _load_module(header, source, folder):
    path = os.path.join(folder, "answer_module.py")
    with open(path, "w", encoding="utf8") as f:
        f.write(header + source)
    spec = importlib.util.spec_from_file_location("answer_module", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["answer_module"] = module
    spec.loader.exec_module(module)
    return module


def _exec_warp(task, source, arrays, scalars):
    import warp as wp
    wp.config.quiet = True
    wp.config.kernel_cache_dir = tempfile.mkdtemp(prefix="llm_warp_")
    wp.init()
    with tempfile.TemporaryDirectory() as folder:
        kernel = getattr(_load_module("import warp as wp\n", source, folder), task["id"])
        kind = {np.dtype(np.int32): wp.int32, np.dtype(np.uint32): wp.uint32}
        on_gpu = [wp.array(a, dtype=kind[a.dtype], device="cuda") for a in arrays]
        it, values = iter(on_gpu), iter(scalars)
        args = [next(it) if k.endswith("s") else next(values) for _, k in task["params"]]
        if task["result"] == "out":
            out = wp.zeros(task["n"], dtype=wp.int32 if task["out"] == "i32" else wp.uint32, device="cuda")
            args.append(out)
        else:
            out = on_gpu[-1]
        wp.launch(kernel, dim=task["n"], inputs=args, device="cuda")
        wp.synchronize()
        return out.numpy()


def _exec_taichi(task, source, arrays, scalars):
    import taichi as ti
    ti.init(arch=ti.cuda, offline_cache=False, log_level=ti.ERROR)
    with tempfile.TemporaryDirectory() as folder:
        kernel = getattr(_load_module("import taichi as ti\n", source, folder), task["id"])
        arrays = [a.copy() for a in arrays]
        it, values = iter(arrays), iter(scalars)
        args = [next(it) if k.endswith("s") else next(values) for _, k in task["params"]]
        if task["result"] == "out":
            out = np.zeros(task["n"], np.int32 if task["out"] == "i32" else np.uint32)
            args.append(out)
        else:
            out = arrays[-1]
        kernel(*args, task["n"])
        ti.sync()
        return out


EXEC = {"synbit": _exec_synbit, "synbit-doc": _exec_synbit, "cuda": _exec_cuda, "warp": _exec_warp,
        "taichi": _exec_taichi}


def child():
    """stdin: {target, task, source}; last stdout line: {ok, error?}."""
    job = json.load(sys.stdin)
    task = ALL_TASKS[job["task"]]
    try:
        arrays, scalars = task["make"]()
        want = np.ascontiguousarray(task["oracle"](*arrays, *scalars)).view(np.uint32)
        got = np.ascontiguousarray(EXEC[job["target"]](task, job["source"], arrays, scalars)).view(np.uint32)
        if got.shape != want.shape:
            raise RuntimeError(f"wrong result length {got.size}, expected {want.size}")
        bad = np.flatnonzero(got != want)
        answer = {"ok": True} if not bad.size else {"ok": False, "error": f"wrong: first wrong thread/index {bad[0]}"}
    except Exception as error:
        text = f"{type(error).__name__}: {error}"
        answer = {"ok": False, "error": text[-ERROR_CHARS:]}
    print("\n@@RESULT " + json.dumps(answer), flush=True)


def attempt(target, task_id, source):
    with tempfile.TemporaryDirectory() as folder:
        try:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), "child"],
                                  input=json.dumps({"target": target, "task": task_id, "source": source}),
                                  cwd=folder, capture_output=True, encoding="utf8", errors="replace", timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"timeout: no result after {TIMEOUT} s"}
    for line in reversed(done.stdout.splitlines()):
        if line.startswith("@@RESULT "):
            return json.loads(line[9:])
    return {"ok": False, "error": ("crash: " + (done.stderr or done.stdout))[-ERROR_CHARS:]}


# ---------------------------------------------------------------- measuring

def ask_one(model, target, task_id, repairs):
    """One task from first answer to pass or give-up."""
    from agent_tasks import call_model, extract_code
    task = ALL_TASKS[task_id]
    record = {"attempts": [], "input": 0, "output": 0}
    history = ""
    for _ in range(repairs + 1):
        for retry in range(4):  # the CLI can fail transiently; that is not the model's mistake
            try:
                reply, usage = call_model(model, system_prompt(target), prompt(target, task) + history)
                break
            except (RuntimeError, subprocess.TimeoutExpired):
                if retry == 3:
                    raise
                time.sleep(20 * (retry + 1))
        record["input"] += sum(usage.get(k, 0) for k in
                               ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        record["output"] += usage["output_tokens"]
        source = extract_code(reply)
        result = attempt(target, task_id, source)
        record["attempts"].append({"source": source, **result})
        if result["ok"]:
            break
        history += f"\n\nYour attempt:\n{source}\nError: {result['error']}"
    return record


def run(options):
    tasks = SUITES[options.suite]
    with ThreadPoolExecutor(options.workers) as pool:
        for number in range(1, options.runs + 1):
            for model in options.models:
                for target in options.targets:
                    path = os.path.join(options.out, f"{model}-{target}-run{number}.json")
                    if os.path.exists(path):
                        continue
                    records = dict(zip(tasks, pool.map(
                        lambda i: ask_one(model, target, i, options.repairs), tasks)))
                    with open(path, "w", encoding="utf8") as f:
                        json.dump({"model": model, "target": target, "run": number, "repairs": options.repairs,
                                   "tasks": records}, f, indent=1)
                    first = sum(r["attempts"][0]["ok"] for r in records.values())
                    final = sum(r["attempts"][-1]["ok"] for r in records.values())
                    print(f"run {number} {model} {target}: {first}/{len(tasks)} first, {final} after repairs", flush=True)


def summarise(folder):
    groups = {}
    for name in sorted(os.listdir(folder)):
        if not (name.endswith(".json") and "-run" in name):     # summaries of sub-folders live here too
            continue
        with open(os.path.join(folder, name), encoding="utf8") as f:
            data = json.load(f)
        g = groups.setdefault((data["model"], data["target"]),
                              {"runs": 0, "tasks": 0, "first": 0, "final": 0, "calls": 0, "input": 0, "output": 0,
                               "failed": {}})
        g["runs"] += 1
        for task_id, r in data["tasks"].items():
            g["tasks"] += 1
            g["first"] += r["attempts"][0]["ok"]
            g["final"] += r["attempts"][-1]["ok"]
            g["calls"] += len(r["attempts"])
            g["input"] += r["input"]
            g["output"] += r["output"]
            if not r["attempts"][0]["ok"]:
                g["failed"][task_id] = g["failed"].get(task_id, 0) + 1
    return groups


def report(folder):
    groups = summarise(folder)
    rows = [{"model": m, "target": t, **g} for (m, t), g in groups.items()]
    with open(folder + ".json", "w", encoding="utf8") as f:
        json.dump(rows, f, indent=1)
    for m, t in sorted(groups, key=lambda k: (k[0], TARGETS.index(k[1]))):
        g = groups[m, t]
        print(f"| {m} | {t} | {g['runs']} | {g['first']}/{g['tasks']} | {g['final']}/{g['tasks']} | {g['calls']} "
              f"| {g['input'] // g['runs']} | {g['output'] // g['runs']} | "
              + ", ".join(f"{k}×{v}" for k, v in sorted(g["failed"].items(), key=lambda x: -x[1])) + " |")


def selfcheck():
    """SynBit references must all pass; two hand-written kernels per other target prove its runner works."""
    bad = [i for i, s in SYNBIT_REFERENCE.items() if not (r := attempt("synbit", i, s))["ok"] and not print(i, r)]
    smoke = {
        "cuda": {
            "morton": 'static __device__ unsigned s(unsigned v){v&=65535;v=(v|(v<<8))&0x00FF00FF;v=(v|(v<<4))&0x0F0F0F0F;'
                      'v=(v|(v<<2))&0x33333333;return (v|(v<<1))&0x55555555;}\n'
                      'extern "C" __global__ void morton(unsigned* x,int xl,unsigned* y,int yl,unsigned* out,int n){'
                      'int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n)out[t]=s(x[t])|(s(y[t])<<1);}',
            "group_argmax": 'extern "C" __global__ void group_argmax(int* keys,int kl,int* values,int vl,int* best,int bl,'
                            'int n){int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n)atomicMax(&best[keys[t]],'
                            'values[t]*32768+32767-t);}',
        },
        "warp": {
            "inversions_row": "@wp.kernel\ndef inversions_row(a: wp.array(dtype=wp.int32), out: wp.array(dtype=wp.int32)):\n"
                              "    t = wp.tid()\n    c = int(0)\n    for i in range(16):\n        for j in range(i + 1, 16):\n"
                              "            if a[t * 16 + i] > a[t * 16 + j]:\n                c += 1\n    out[t] = c\n",
            "group_argmax": "@wp.kernel\ndef group_argmax(keys: wp.array(dtype=wp.int32), values: wp.array(dtype=wp.int32), "
                            "best: wp.array(dtype=wp.int32)):\n    t = wp.tid()\n"
                            "    wp.atomic_max(best, keys[t], values[t] * 32768 + 32767 - t)\n",
        },
        "taichi": {
            "inversions_row": "@ti.kernel\ndef inversions_row(a: ti.types.ndarray(dtype=ti.i32, ndim=1), "
                              "out: ti.types.ndarray(dtype=ti.i32, ndim=1), n: ti.i32):\n    for t in range(n):\n"
                              "        c = 0\n        for i in range(16):\n            for j in range(i + 1, 16):\n"
                              "                if a[t * 16 + i] > a[t * 16 + j]:\n                    c += 1\n"
                              "        out[t] = c\n",
            "group_argmax": "@ti.kernel\ndef group_argmax(keys: ti.types.ndarray(dtype=ti.i32, ndim=1), "
                            "values: ti.types.ndarray(dtype=ti.i32, ndim=1), best: ti.types.ndarray(dtype=ti.i32, ndim=1), "
                            "n: ti.i32):\n    for t in range(n):\n"
                            "        ti.atomic_max(best[keys[t]], values[t] * 32768 + 32767 - t)\n",
        },
    }
    for target, sources in smoke.items():
        for task_id, source in sources.items():
            r = attempt(target, task_id, source)
            if not r["ok"]:
                print(target, task_id, r)
                bad.append(f"{target}:{task_id}")
    print("selfcheck:", "OK" if not bad else f"FAILED {bad}")
    return 1 if bad else 0


def environment():
    from importlib.metadata import version
    def command(*args):
        return subprocess.run(args, capture_output=True, encoding="utf8").stdout.strip()
    return {"python": platform.python_version(), "seed": dev.SEED, "synbit_source": SOURCE,
            "gpu": command("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"),
            "cli": command(os.environ.get("CLAUDE_CODE_EXECPATH") or "claude", "--version"),
            "versions": {p: version(p) for p in ("numpy", "warp-lang", "taichi", "nvidia-cuda-nvrtc-cu12")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("selfcheck", "run", "report", "child"))
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--targets", nargs="+", default=TARGETS, choices=TARGETS)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--repairs", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--suite", default="dev", choices=tuple(SUITES))
    parser.add_argument("--out", default=DEFAULT_OUT, help="folder of saved answers")
    options = parser.parse_args()
    options.out = os.path.abspath(options.out)
    if options.command == "child":
        child()
    elif options.command == "selfcheck":
        return selfcheck()
    elif options.command == "run":
        os.makedirs(options.out, exist_ok=True)
        with open(os.path.join(options.out, "environment.json"), "w", encoding="utf8") as f:
            json.dump(environment(), f, indent=1)
        run(options)
    else:
        report(options.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Task suite for measuring how well a language model writes SynBit kernels.

  python bench/agent_tasks.py prompts            # JSON: the spec plus one prompt per task, to give to a model
  python bench/agent_tasks.py grade answers.json [backend]  # grade a model's answers
  python bench/agent_tasks.py ask --model ID --out answers.json [--no-spec] [--repairs 2]
                                 [--suite base|library|all] [--spec-file PATH]
                                                 # ask a model through the Claude Code CLI and grade it
  python bench/agent_tasks.py selfcheck          # grade the built-in reference solutions (must be 100%)

`ask` starts one tool-less CLI call per task in an empty folder, so the model sees only the
system prompt and the task (plus the failed attempts and their errors when repairing). The CLI
is taken from CLAUDE_CODE_EXECPATH, else `claude` on PATH.

answers.json maps a task id to a list of attempts (source text); the first is the first try,
later ones are repairs after the error returned for the previous attempt. Output (stdout) is a
JSON summary: pass@1, pass after repairs, repair rounds used, and size of prompts and answers
in characters and words. Characters and words are only a proxy: no tokenizer is bundled, so
run your model's own token counter over the same text for real token numbers.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from synbit import agent  # noqa: E402

DTYPE_NAMES = {np.dtype(np.int32): "i32", np.dtype(np.uint32): "u32", np.dtype(np.float32): "f32"}
SPEC_PATH = os.path.join(ROOT, "docs", "AGENT_SPEC.md")


def _task(name, prompt, signature, make, oracle, dtype="i32", n=None, result="out", tol=None, suite="base"):
    """result: "out" grades the returned values, "array" grades what the last array holds afterwards.
    tol: None demands exact bits; (rtol, atol) accepts f32 results close enough (library functions are not exact).
    suite: "base" is the 16 tasks of results/llm_write.md; "library" needs helper functions or the math library."""
    return {"id": name, "prompt": prompt, "signature": signature, "make": make, "oracle": oracle, "dtype": dtype, "n": n,
            "result": result, "tol": tol, "suite": suite}


def _rng():
    return np.random.default_rng(2024)


def _ints(size, low=0, high=1000):
    return _rng().integers(low, high, size, dtype=np.int32)


def _build_tasks():
    tasks = []
    tasks.append(_task(
        "square", "Output the square of each element of a.", "def square(t: index, a: i32s) -> i32",
        lambda: ([_ints(500, -1000, 1000)], []), lambda a: a * a, n=500))
    tasks.append(_task(
        "clamp", "Output a[t] limited to the range lo..hi.", "def clamp(t: index, a: i32s, lo: i32, hi: i32) -> i32",
        lambda: ([_ints(500, -1000, 1000)], [-100, 250]), lambda a, lo, hi: np.minimum(np.maximum(a, lo), hi), n=500))
    tasks.append(_task(
        "digit_sum", "Output the sum of the decimal digits of a[t] (a[t] >= 0).", "def digit_sum(t: index, a: i32s) -> i32",
        lambda: ([_ints(500, 0, 10**9)], []),
        lambda a: np.array([sum(map(int, str(int(v)))) for v in a], np.int32), n=500))
    tasks.append(_task(
        "popcount", "Output the number of 1 bits in a[t].", "def popcount(t: index, a: u32s) -> u32",
        lambda: ([np.random.default_rng(5).integers(0, 1 << 32, 500, dtype=np.uint32)], []),
        lambda a: np.array([bin(int(v)).count("1") for v in a], np.uint32), dtype="u32", n=500))
    tasks.append(_task(
        "lower_bound", "data is sorted ascending. Output the index of the first element of data that is >= queries[t] "
        "(len(data) if none).", "def lower_bound(t: index, data: i32s, queries: i32s) -> i32",
        lambda: ([np.sort(_ints(300, 0, 10**6)), _ints(400, 0, 10**6)], []),
        lambda d, q: np.searchsorted(d, q, side="left").astype(np.int32), n=400))
    tasks.append(_task(
        "window_sum", "Output the sum of a[t], a[t+1], ... a[t+k-1], stopping at the end of a.",
        "def window_sum(t: index, a: i32s, k: i32) -> i32",
        lambda: ([_ints(300, 0, 100)], [7]),
        lambda a, k: np.array([a[i:i + k].sum() for i in range(len(a))], np.int32), n=300))
    tasks.append(_task(
        "gcd", "Output the greatest common divisor of a[t] and b[t] (both > 0).", "def gcd(t: index, a: i32s, b: i32s) -> i32",
        lambda: ([_ints(400, 1, 10**6), _ints(400, 1, 10**6)], []), lambda a, b: np.gcd(a, b).astype(np.int32), n=400))
    tasks.append(_task(
        "axpy_f32", "Output a[t] * x + b[t] in 32-bit floats.", "def axpy_f32(t: index, a: f32s, b: f32s, x: f32) -> f32",
        lambda: ([_rng().random(400, dtype=np.float32), _rng().random(400, dtype=np.float32) + 1], [1.5]),
        lambda a, b, x: a * np.float32(x) + b, dtype="f32", n=400))
    tasks.append(_task(
        "collatz_steps", "Output how many Collatz steps (x even: x/2, odd: 3x+1) take x = t+1 to reach 1.",
        "def collatz_steps(t: index) -> i32",
        lambda: ([], []), lambda: np.array(_collatz(range(1, 1001)), np.int32), n=1000))
    tasks.append(_task(
        "divisor_count", "Output how many positive integers divide t+1.", "def divisor_count(t: index) -> i32",
        lambda: ([], []), lambda: np.array([sum(1 for d in range(1, v + 1) if v % d == 0) for v in range(1, 301)], np.int32), n=300))
    # harder: types, wraparound, float order and shared writes
    tasks.append(_task(
        "saturating_add", "Output a[t] + b[t], but clamped to the i32 range instead of wrapping around.",
        "def saturating_add(t: index, a: i32s, b: i32s) -> i32",
        lambda: ([_wide(400, 1), _wide(400, 2)], []),
        lambda a, b: np.clip(a.astype(np.int64) + b, -2**31, 2**31 - 1).astype(np.int32), n=400))
    tasks.append(_task(
        "isqrt", "Output the largest integer r with r*r <= a[t] (exact for every u32 value).",
        "def isqrt(t: index, a: u32s) -> u32",
        lambda: ([np.concatenate([np.array([0, 1, 3, 4, 2**32 - 1, 65535**2, 65535**2 - 1], np.uint32),
                                  np.random.default_rng(7).integers(0, 1 << 32, 393, dtype=np.uint32)])], []),
        lambda a: np.array([math.isqrt(int(v)) for v in a], np.uint32), dtype="u32", n=400))
    tasks.append(_task(
        "fnv1a", "Output the 32-bit FNV-1a hash (offset 2166136261, prime 16777619) of the four bytes of a[t], "
        "lowest byte first.", "def fnv1a(t: index, a: u32s) -> u32",
        lambda: ([np.random.default_rng(11).integers(0, 1 << 32, 400, dtype=np.uint32)], []),
        lambda a: np.array([_fnv1a(int(v)) for v in a], np.uint32), dtype="u32", n=400))
    tasks.append(_task(
        "matmul", "a is an m-by-k matrix and b a k-by-c matrix, both row-major. Output element t (row-major) of a times b. "
        "Add the k products in order of increasing inner index, starting from 0.0.",
        "def matmul(t: index, a: f32s, b: f32s, k: i32, c: i32) -> f32",
        lambda: ([_rng().random(12 * 7, dtype=np.float32), _rng().random(7 * 9, dtype=np.float32)], [7, 9]),
        lambda a, b, k, c: _matmul(a.reshape(-1, k), b.reshape(k, c)), dtype="f32", n=12 * 9))
    tasks.append(_task(
        "mandelbrot", "c = cx[t] + i*cy[t]. Start z = 0 and repeat z = z*z + c while the step count is below limit and "
        "x*x + y*y <= 4.0 (z = x + i*y, new x = x*x - y*y + cx, new y = 2.0*x*y + cy). Output the number of steps done.",
        "def mandelbrot(t: index, cx: f32s, cy: f32s, limit: i32) -> i32",
        lambda: ([_rng().random(300, dtype=np.float32) * 3 - 2, np.random.default_rng(3).random(300, dtype=np.float32) * 2 - 1],
                 [50]),
        lambda cx, cy, limit: np.array([_mandel(x, y, limit) for x, y in zip(cx, cy)], np.int32), n=300))
    tasks.append(_task(
        "histogram", "Count how often each value occurs in a: afterwards h[v] must be the number of i with a[i] == v. "
        "h starts as zeros; every a[i] is a valid index of h. One thread per element of a.",
        "def histogram(t: index, a: i32s, h: i32s) -> None",
        lambda: ([_ints(5000, 0, 16), np.zeros(16, np.int32)], []),
        lambda a, h: np.bincount(a, minlength=len(h)).astype(np.int32), n=5000, result="array"))
    return tasks + _library_tasks()


def _library_tasks():
    """Tasks where the math library or a helper function is the natural tool. f32 results are compared
    with a tolerance because the library is accurate to a few ulp, not exact."""
    def floats(size, low, high, seed=2024):
        return np.random.default_rng(seed).uniform(low, high, size).astype(np.float32)

    def f64(fn):
        return lambda *args: fn(*(a.astype(np.float64) for a in args)).astype(np.float32)

    def primes_up_to(limit):
        sieve = np.ones(limit + 1, bool)
        sieve[:2] = False
        for p in range(2, math.isqrt(limit) + 1):
            if sieve[p]:
                sieve[p * p::p] = False
        return np.cumsum(sieve)

    lib = dict(suite="library", dtype="f32")
    return [
        _task("hypot", "Output the length sqrt(a[t]^2 + b[t]^2).", "def hypot(t: index, a: f32s, b: f32s) -> f32",
              lambda: ([floats(400, -100, 100, 1), floats(400, -100, 100, 2)], []),
              lambda a, b: np.sqrt(a * a + b * b), n=400, tol=(1e-6, 0), **lib),
        _task("sigmoid", "Output 1 / (1 + e^(-x[t])).", "def sigmoid(t: index, x: f32s) -> f32",
              lambda: ([floats(400, -10, 10)], []), f64(lambda x: 1 / (1 + np.exp(-x))), n=400, tol=(2e-6, 1e-7), **lib),
        _task("softplus", "Output ln(1 + e^(x[t])).", "def softplus(t: index, x: f32s) -> f32",
              lambda: ([floats(400, -5, 5)], []), f64(lambda x: np.log(1 + np.exp(x))), n=400, tol=(1e-5, 1e-6), **lib),
        _task("rotate_x", "Rotate the point (x[t], y[t]) by angle radians and output its new x coordinate.",
              "def rotate_x(t: index, x: f32s, y: f32s, angle: f32) -> f32",
              lambda: ([floats(400, -10, 10, 3), floats(400, -10, 10, 4)], [0.7]),
              lambda x, y, angle: (x.astype(np.float64) * np.cos(angle) - y.astype(np.float64) * np.sin(angle)).astype(np.float32),
              n=400, tol=(1e-5, 1e-5), **lib),
        _task("cube_root", "Output the cube root of a[t] (a[t] > 0).", "def cube_root(t: index, a: f32s) -> f32",
              lambda: ([floats(400, 0.1, 1000)], []), f64(np.cbrt), n=400, tol=(2e-6, 0), **lib),
        _task("ceil_div", "Output the smallest integer that is >= a[t] / b[t], as an f32.",
              "def ceil_div(t: index, a: f32s, b: f32s) -> f32",
              lambda: ([floats(400, 1, 1000, 5), floats(400, 1, 50, 6)], []), lambda a, b: np.ceil(a / b), n=400, **lib),
        _task("prime_count", "Write a helper function is_prime(v: i32) -> i32 (1 if v is prime, else 0) and use it: "
              "output how many primes are <= t+1.", "def prime_count(t: index) -> i32",
              lambda: ([], []), lambda: primes_up_to(300)[1:301].astype(np.int32), n=300, suite="library"),
        _task("scale_clamp", "Write a helper function clamp01(v: f32) -> f32 that limits v to 0.0..1.0 and use it: "
              "output clamp01(a[t] * s).", "def scale_clamp(t: index, a: f32s, s: f32) -> f32",
              lambda: ([floats(400, -2, 2)], [0.8]), lambda a, s: np.minimum(np.maximum(a * np.float32(s), np.float32(0)), np.float32(1)),
              n=400, **lib),
    ]


def _wide(size, seed):
    return np.random.default_rng(seed).integers(-2**31, 2**31, size, dtype=np.int32)


def _fnv1a(value):
    h = 2166136261
    for shift in range(0, 32, 8):
        h = ((h ^ ((value >> shift) & 255)) * 16777619) & 0xFFFFFFFF
    return h


def _matmul(a, b):
    out = np.zeros(len(a) * b.shape[1], np.float32)
    for row in range(len(a)):
        for col in range(b.shape[1]):
            total = np.float32(0)
            for i in range(b.shape[0]):
                total = total + a[row, i] * b[i, col]
            out[row * b.shape[1] + col] = total
    return out


def _mandel(cx, cy, limit):
    x, y, steps = np.float32(0), np.float32(0), 0
    while steps < limit and x * x + y * y <= np.float32(4):
        x, y = x * x - y * y + cx, np.float32(2) * x * y + cy
        steps += 1
    return steps


def _collatz(values):
    out = []
    for x in values:
        steps = 0
        while x != 1:
            x = x // 2 if x % 2 == 0 else 3 * x + 1
            steps += 1
        out.append(steps)
    return out


TASKS = {t["id"]: t for t in _build_tasks()}

REFERENCE = {
    "square": "def square(t: index, a: i32s) -> i32:\n    return a[t] * a[t]\n",
    "clamp": "def clamp(t: index, a: i32s, lo: i32, hi: i32) -> i32:\n    x = a[t]\n    if x < lo:\n        x = lo\n    if x > hi:\n        x = hi\n    return x\n",
    "digit_sum": "def digit_sum(t: index, a: i32s) -> i32:\n    x = a[t]\n    s = 0\n    while x > 0:\n        s += x % 10\n        x = x // 10\n    return s\n",
    "popcount": "def popcount(t: index, a: u32s) -> u32:\n    x = a[t]\n    c = u32(0)\n    while x != 0:\n        c += x & 1\n        x = x >> 1\n    return c\n",
    "lower_bound": "def lower_bound(t: index, data: i32s, queries: i32s) -> i32:\n    q = queries[t]\n    lo = 0\n    hi = len(data)\n    while lo < hi:\n        mid = (lo + hi) >> 1\n        if data[mid] < q:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo\n",
    "window_sum": "def window_sum(t: index, a: i32s, k: i32) -> i32:\n    s = 0\n    j = t\n    while j < t + k and j < len(a):\n        s += a[j]\n        j += 1\n    return s\n",
    "gcd": "def gcd(t: index, a: i32s, b: i32s) -> i32:\n    x = a[t]\n    y = b[t]\n    while y != 0:\n        r = x % y\n        x = y\n        y = r\n    return x\n",
    "axpy_f32": "def axpy_f32(t: index, a: f32s, b: f32s, x: f32) -> f32:\n    return a[t] * x + b[t]\n",
    "collatz_steps": "def collatz_steps(t: index) -> i32:\n    x = t + 1\n    s = 0\n    while x != 1:\n        if x % 2 == 0:\n            x = x // 2\n        else:\n            x = 3 * x + 1\n        s += 1\n    return s\n",
    "divisor_count": "def divisor_count(t: index) -> i32:\n    v = t + 1\n    c = 0\n    d = 1\n    while d <= v:\n        if v % d == 0:\n            c += 1\n        d += 1\n    return c\n",
    "saturating_add": "def saturating_add(t: index, a: i32s, b: i32s) -> i32:\n    x = a[t]\n    y = b[t]\n    s = x + y\n    if x > 0 and y > 0 and s < 0:\n        return 2147483647\n    if x < 0 and y < 0 and s >= 0:\n        return -2147483648\n    return s\n",
    "isqrt": "def isqrt(t: index, a: u32s) -> u32:\n    x = a[t]\n    lo = u32(0)\n    hi = u32(65535)\n    while lo < hi:\n        mid = (lo + hi + 1) >> 1\n        if mid * mid <= x:\n            lo = mid\n        else:\n            hi = mid - 1\n    return lo\n",
    "fnv1a": "def fnv1a(t: index, a: u32s) -> u32:\n    x = a[t]\n    h = u32(2166136261)\n    for i in range(4):\n        h = (h ^ (x & 255)) * 16777619\n        x = x >> 8\n    return h\n",
    "matmul": "def matmul(t: index, a: f32s, b: f32s, k: i32, c: i32) -> f32:\n    row = t // c\n    col = t % c\n    s = 0.0\n    for i in range(k):\n        s += a[row * k + i] * b[i * c + col]\n    return s\n",
    "mandelbrot": "def mandelbrot(t: index, cx: f32s, cy: f32s, limit: i32) -> i32:\n    x = 0.0\n    y = 0.0\n    s = 0\n    while s < limit and x * x + y * y <= 4.0:\n        nx = x * x - y * y + cx[t]\n        y = 2.0 * x * y + cy[t]\n        x = nx\n        s += 1\n    return s\n",
    "histogram": "def histogram(t: index, a: i32s, h: i32s) -> None:\n    atomic_add(h, a[t], 1)\n",
    "hypot": "def hypot(t: index, a: f32s, b: f32s) -> f32:\n    return sqrt(a[t] * a[t] + b[t] * b[t])\n",
    "sigmoid": "def sigmoid(t: index, x: f32s) -> f32:\n    return 1.0 / (1.0 + exp(-x[t]))\n",
    "softplus": "def softplus(t: index, x: f32s) -> f32:\n    return log(1.0 + exp(x[t]))\n",
    "rotate_x": "def rotate_x(t: index, x: f32s, y: f32s, angle: f32) -> f32:\n    return x[t] * cos(angle) - y[t] * sin(angle)\n",
    "cube_root": "def cube_root(t: index, a: f32s) -> f32:\n    return pow(a[t], 1.0 / 3.0)\n",
    "ceil_div": "def ceil_div(t: index, a: f32s, b: f32s) -> f32:\n    return ceil(a[t] / b[t])\n",
    "prime_count": "def is_prime(v: i32) -> i32:\n    if v < 2:\n        return 0\n    d = 2\n    while d * d <= v:\n        if v % d == 0:\n            return 0\n        d += 1\n    return 1\n\ndef prime_count(t: index) -> i32:\n    c = 0\n    for v in range(2, t + 2):\n        c += is_prime(v)\n    return c\n",
    "scale_clamp": "def clamp01(v: f32) -> f32:\n    if v < 0.0:\n        return 0.0\n    if v > 1.0:\n        return 1.0\n    return v\n\ndef scale_clamp(t: index, a: f32s, s: f32) -> f32:\n    return clamp01(a[t] * s)\n",
}


def task_ids(suite):
    """suite: "base" (the 16 original tasks), "library" (helpers and math functions), or "all"."""
    if suite not in ("base", "library", "all"):
        raise ValueError(f"unknown suite: {suite}")
    return [i for i, t in TASKS.items() if suite == "all" or t["suite"] == suite]


def prompts(spec_path=SPEC_PATH, suite="base"):
    with open(spec_path, encoding="utf8") as f:
        spec = f.read()
    reply = {"base": "Reply with the function only.", "library": "Reply with the code only: any helper functions, then the kernel."}
    return {"spec": spec, "tasks": {i: f"{TASKS[i]['prompt']}\nSignature: {TASKS[i]['signature']}:\n{reply[TASKS[i]['suite']]}"
                                    for i in task_ids(suite)}}


def attempt(session, task_id, source, backend="cpu"):
    """Run one answer against its oracle. Returns {"ok": bool, ...} with the short error a model would see."""
    task = TASKS[task_id]
    arrays, scalars = task["make"]()
    handles = [session.put(a, DTYPE_NAMES[a.dtype])["h"] for a in arrays]
    # kernel parameters are arrays first in every task's signature, then scalars
    kinds = agent._param_kinds(f"{task['signature']}:\n    pass\n")
    args, a_iter, s_iter = [], iter(handles), iter(scalars)
    for kind in kinds:
        args.append(next(s_iter) if kind in agent.DTYPES else next(a_iter))
    result = session.run(source, task["n"], args, backend)
    if not result["ok"]:
        return result
    want = task["oracle"](*arrays, *scalars)
    got = session._array(result["out"] if task["result"] == "out" else result["arrays"][-1])[0]
    want_bits = np.ascontiguousarray(want).view(np.uint32)
    if task["tol"]:
        rtol, atol = task["tol"]
        close = np.isclose(got.view(np.float32), want, rtol=rtol, atol=atol, equal_nan=True)
        good = close
    else:
        good = got == want_bits
    if not good.all():
        bad = int(np.flatnonzero(~good)[0])
        return {"ok": False, "stage": "wrong", "err": f"first wrong thread {bad}"}
    return {"ok": True}


def grade(answers, backend="cpu", suite="base", spec_path=SPEC_PATH):
    session = agent.Session()
    report, first, final, rounds = {}, 0, 0, []
    size = {"answer_chars": 0, "answer_words": 0}
    for task_id in task_ids(suite):
        attempts = answers.get(task_id, [])
        history = []
        for source in attempts:
            result = attempt(session, task_id, source, backend)
            history.append(result.get("stage") if not result["ok"] else "pass")
            size["answer_chars"] += len(source)
            size["answer_words"] += len(source.split())
            if result["ok"]:
                break
        report[task_id] = history or ["missing"]
        first += history[:1] == ["pass"]
        passed = "pass" in history
        final += passed
        if passed:
            rounds.append(history.index("pass"))
    p = prompts(spec_path, suite)
    total = len(p["tasks"])
    return {"tasks": total, "pass_at_1": first / total, "pass_after_repairs": final / total,
            "mean_repair_rounds_when_passed": (sum(rounds) / len(rounds)) if rounds else None,
            "per_task": report,
            "prompt_chars": len(p["spec"]) + sum(len(v) for v in p["tasks"].values()),
            "prompt_words": len(p["spec"].split()) + sum(len(v.split()) for v in p["tasks"].values()),
            **size}


NO_SPEC = "SynBit is a GPU language: one Python function, run once per thread t; the return value goes to out[t]."


def call_model(model, system, prompt, timeout=300):
    """One isolated, tool-less CLI call. Returns (reply text, token usage)."""
    cli = os.environ.get("CLAUDE_CODE_EXECPATH") or "claude"
    with tempfile.TemporaryDirectory() as empty:
        done = subprocess.run(
            [cli, "-p", "--model", model, "--system-prompt", system, "--tools", "", "--setting-sources", "",
             "--strict-mcp-config", "--no-session-persistence", "--output-format", "json"],
            input=prompt, cwd=empty, capture_output=True, encoding="utf8", timeout=timeout)
    if done.returncode:
        raise RuntimeError(f"model CLI failed ({done.returncode}): {done.stderr.strip() or done.stdout.strip()}")
    reply = json.loads(done.stdout)
    if reply.get("is_error"):
        raise RuntimeError(f"model CLI error: {reply.get('result')}")
    return reply["result"], reply["usage"]


def extract_code(reply):
    """The fenced block if the model used one, else the whole reply."""
    parts = reply.split("```")
    if len(parts) < 3:
        return reply.strip() + "\n"
    return parts[1].split("\n", 1)[1]


def ask(model, spec=True, repairs=2, workers=4, suite="base", spec_path=SPEC_PATH):
    """Let the model solve every task, repairing from the returned error. Returns (answers, token totals)."""
    p = prompts(spec_path, suite)
    system = p["spec"] if spec else NO_SPEC
    answers = {i: [] for i in p["tasks"]}
    tokens = {"calls": 0, "input": 0, "output": 0}
    open_tasks, errors = list(p["tasks"]), {}
    session = agent.Session()
    with ThreadPoolExecutor(workers) as pool:
        for _ in range(repairs + 1):
            requests = []
            for i in open_tasks:
                history = "".join(f"\n\nYour attempt:\n{source}\nError: {error}"
                                  for source, error in zip(answers[i], errors.get(i, [])))
                requests.append(p["tasks"][i] + history)
            replies = pool.map(lambda text: call_model(model, system, text), requests)
            failed = []
            for i, (reply, usage) in zip(open_tasks, replies):
                tokens["calls"] += 1
                tokens["input"] += sum(usage.get(k, 0) for k in
                                       ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
                tokens["output"] += usage["output_tokens"]
                source = extract_code(reply)
                answers[i].append(source)
                result = attempt(session, i, source)
                if not result["ok"]:
                    errors.setdefault(i, []).append(f"{result.get('stage')}: {result.get('err')}")
                    failed.append(i)
            open_tasks = failed
            if not open_tasks:
                break
    return answers, tokens


def main(argv):
    command = argv[1] if len(argv) > 1 else ""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--suite", default="base", choices=("base", "library", "all"))
    common.add_argument("--spec-file", default=SPEC_PATH, help="the system prompt that describes the language")
    if command == "prompts":
        options = common.parse_args(argv[2:])
        print(json.dumps(prompts(options.spec_file, options.suite), indent=1))
    elif command == "grade" and len(argv) > 2:
        parser = argparse.ArgumentParser(prog="agent_tasks.py grade", parents=[common])
        parser.add_argument("answers")
        parser.add_argument("backend", nargs="?", default="cpu")
        options = parser.parse_args(argv[2:])
        with open(options.answers, encoding="utf8") as f:
            print(json.dumps(grade(json.load(f), options.backend, options.suite, options.spec_file), indent=1))
    elif command == "ask":
        parser = argparse.ArgumentParser(prog="agent_tasks.py ask", parents=[common])
        parser.add_argument("--model", required=True)
        parser.add_argument("--out", required=True)
        parser.add_argument("--no-spec", action="store_true")
        parser.add_argument("--repairs", type=int, default=2)
        options = parser.parse_args(argv[2:])
        answers, tokens = ask(options.model, not options.no_spec, options.repairs, suite=options.suite,
                              spec_path=options.spec_file)
        with open(options.out, "w", encoding="utf8") as f:
            json.dump(answers, f, indent=1)
        print(json.dumps({"model": options.model, "spec": not options.no_spec, "spec_file": options.spec_file,
                          "suite": options.suite, "tokens": tokens,
                          **grade(answers, suite=options.suite, spec_path=options.spec_file)}, indent=1))
    elif command == "selfcheck":
        options = common.parse_args(argv[2:])
        summary = grade({k: [v] for k, v in REFERENCE.items()}, suite=options.suite, spec_path=options.spec_file)
        print(json.dumps(summary, indent=1))
        return 0 if summary["pass_at_1"] == 1.0 else 1
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))

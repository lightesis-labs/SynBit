"""Static and behavioral checker for converting Python algorithms into SynBit kernels.

Two main checks:
1. `check_source` / `check_kernel`: parses and compiles a kernel, reporting exact
   source line numbers, actionable hints, and a multi-issue static scan so an AI
   or developer can fix multiple subset violations in a single pass.
2. `check_equivalence`: runs an original Python reference function alongside a
   SynBit kernel on test cases and reports exact element mismatches (output and
   in-place arrays) across CPU, CUDA, or Vulkan.

CLI: `python -m synbit.checker FILE [--json]`
"""
import argparse
import ast
from dataclasses import asdict, dataclass, field
import inspect
import json
from pathlib import Path
import sys
import textwrap

import numpy as np

from . import inline, mathlib, rust_core
from .isa import ATOMICS, Program

ALLOWED_CALLS = (
    set(inline.SCALARS)
    | set(mathlib.FUNCTIONS)
    | {"len", "min", "max", "shared", "barrier"}
    | {op.lower() for op in ATOMICS}
)

_NP_DTYPES = {"i32": np.int32, "u32": np.uint32, "f32": np.float32}

_UNSUPPORTED_NODES = {
    ast.List: ("list literals are not supported", "Use pre-allocated array parameters (i32s, u32s, f32s) instead."),
    ast.Tuple: ("tuple literals are not supported", "Assign values to separate scalar variables."),
    ast.Dict: ("dict literals are not supported", "Use flat arrays indexed by integer keys."),
    ast.Set: ("set literals are not supported", "Use arrays or bitmasks instead."),
    ast.ListComp: ("comprehensions are not supported", "Rewrite as a `for i in range(...)` loop."),
    ast.DictComp: ("comprehensions are not supported", "Rewrite as a `for i in range(...)` loop."),
    ast.SetComp: ("comprehensions are not supported", "Rewrite as a `for i in range(...)` loop."),
    ast.GeneratorExp: ("generator expressions are not supported", "Rewrite as a `for i in range(...)` loop."),
    ast.Lambda: ("lambda expressions are not supported", "Define a typed helper function beside the kernel."),
    ast.ClassDef: ("classes are not supported", "Use flat arrays and scalar variables."),
    ast.Import: ("imports are not allowed inside kernels", "Remove imports; use built-in math functions directly."),
    ast.ImportFrom: ("imports are not allowed inside kernels", "Remove imports; use built-in math functions directly."),
    ast.Try: ("try/except is not supported", "Guard bounds or divisors with explicit `if` checks."),
    ast.With: ("with statements are not supported", "Remove context managers from the kernel."),
    ast.Raise: ("raise is not supported", "Return an error code or write a status flag to an array."),
    ast.Assert: ("assert is not supported", "Use explicit `if` checks and return/store a flag."),
    ast.JoinedStr: ("f-strings and strings are not supported", "SynBit kernels operate on 32-bit numbers only."),
}


@dataclass
class Issue:
    line: int | None
    message: str
    hint: str | None = None

    def as_dict(self):
        out = {"line": self.line, "message": self.message}
        if self.hint:
            out["hint"] = self.hint
        return out


@dataclass
class CheckResult:
    ok: bool
    stage: str | None = None
    line: int | None = None
    error: str | None = None
    hint: str | None = None
    issues: list[Issue] = field(default_factory=list)
    signature: dict | None = None
    stats: dict | None = None
    program: Program | None = None

    def as_dict(self):
        out = {"ok": self.ok}
        if not self.ok:
            out["stage"] = self.stage
            if self.line is not None:
                out["line"] = self.line
            out["error"] = self.error
            if self.hint:
                out["hint"] = self.hint
        if self.issues:
            out["issues"] = [i.as_dict() for i in self.issues]
        if self.signature is not None:
            out["signature"] = self.signature
        if self.stats is not None:
            out["stats"] = self.stats
        return out


@dataclass
class Mismatch:
    case_index: int
    backend: str
    target: str
    index: int
    expected: float | int
    actual: float | int
    count: int

    def as_dict(self):
        return asdict(self)


@dataclass
class EquivalenceResult:
    ok: bool
    cases_run: int = 0
    mismatches: list[Mismatch] = field(default_factory=list)
    check: CheckResult | None = None
    error: str | None = None

    def as_dict(self):
        out = {"ok": self.ok, "cases_run": self.cases_run}
        if self.error:
            out["error"] = self.error
        if self.check is not None and not self.check.ok:
            out["check"] = self.check.as_dict()
        if self.mismatches:
            out["mismatches"] = [m.as_dict() for m in self.mismatches]
        return out


def _hint_for_error(msg: str) -> str | None:
    if "first parameter must be annotated `index`" in msg or "exactly one kernel" in msg:
        return "Annotate the kernel's first parameter as `t: index`."
    if "changes type" in msg:
        return "Keep each variable's type fixed (use i32(), u32(), or f32() to cast)."
    if "type mismatch" in msg:
        return "Cast operands to the same type with i32(), u32(), or f32()."
    if "chained comparisons" in msg:
        return "Split `a < b < c` into `a < b and b < c`."
    if "recursion" in msg:
        return "Rewrite recursive helpers as an explicit `while` or `for ... range` loop."
    if "every path must end in a return" in msg:
        return "Ensure all branches in a value-returning helper end with `return`."
    if "inside and/or" in msg or "inside a conditional expression" in msg:
        return "Assign the value to a local variable first, or write an if statement."
    if "returns a value, so it may not write arrays" in msg:
        return "Either return `None` from the helper or return a value without writing arrays."
    if "unknown variable" in msg:
        return "Assign the variable before reading it on all control-flow paths."
    if "too many registers" in msg or "too many constants" in msg:
        return "Simplify expressions or split the work into multiple smaller kernel launches."
    return None


def scan_issues(tree: ast.Module) -> list[Issue]:
    """Scan a parsed module for common Python-to-SynBit conversion issues."""
    issues = []
    seen = set()

    def add(node, msg, hint=None):
        line = getattr(node, "lineno", None)
        key = (line, msg)
        if key not in seen:
            seen.add(key)
            issues.append(Issue(line=line, message=msg, hint=hint))

    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    helper_names = {f.name for f in funcs}
    kernels = inline.kernel_candidates(funcs)
    if len(kernels) == 0:
        add(funcs[0] if funcs else tree, "missing kernel function",
            "Define one function whose first parameter is annotated `index`.")
    elif len(kernels) > 1:
        add(kernels[1], "multiple kernel functions found",
            "Only one function may have `index` as its first parameter; others must be typed helpers.")

    for fn in funcs:
        nodes = list(ast.walk(fn))
        loop_iterators = {node.iter for node in nodes if isinstance(node, ast.For)}
        ignored_constants = {node.value for node in nodes if isinstance(node, ast.Expr)
                             and isinstance(node.value, ast.Constant)}
        for node in nodes:
            node_type = type(node)
            if node_type in _UNSUPPORTED_NODES:
                msg, hint = _UNSUPPORTED_NODES[node_type]
                add(node, msg, hint)
            elif isinstance(node, ast.Constant) and node not in ignored_constants and isinstance(node.value, (str, bytes, complex)):
                add(node, f"unsupported constant type {type(node.value).__name__}",
                    "SynBit only supports i32, u32, f32, and bool constants.")
            elif isinstance(node, ast.For):
                is_range = (isinstance(node.iter, ast.Call) and isinstance(node.iter.func, ast.Name)
                            and node.iter.func.id == "range")
                if not is_range:
                    add(node, "`for` loop must iterate over `range(...)`",
                        "Use `for i in range(n):` and index arrays as `a[i]`.")
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                add(node, "`**` operator is not supported", "Use `pow(x, y)` for f32 or multiply explicitly.")
            elif isinstance(node, ast.Compare) and len(node.ops) > 1:
                add(node, "chained comparisons are not supported", "Split into `a < b and b < c`.")
            elif isinstance(node, ast.Compare) and any(isinstance(op, (ast.In, ast.NotIn, ast.Is, ast.IsNot)) for op in node.ops):
                add(node, "`in` / `is` comparisons are not supported", "Use numeric comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`).")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    add(node, f"method/module call `.{node.func.attr}()` is not supported",
                        "Use built-in SynBit functions (`abs`, `floor`, `sqrt`, `exp`, `log`, `sin`, `cos`, `pow`, `min`, `max`).")
                elif isinstance(node.func, ast.Name):
                    name = node.func.id
                    if name == "range" and node in loop_iterators:
                        continue
                    if name not in ALLOWED_CALLS and name not in helper_names:
                        add(node, f"unsupported call `{name}()`",
                            "Define it as a typed helper beside the kernel or replace with supported built-ins.")

    issues.sort(key=lambda i: (i.line or 0, i.message))
    return issues


def check_source(source: str, budget: int = 1 << 24) -> CheckResult:
    """Parse and compile a SynBit kernel source string, returning structured diagnostics."""
    dedented = textwrap.dedent(source)
    try:
        tree = ast.parse(dedented)
    except SyntaxError as e:
        return CheckResult(
            ok=False,
            stage="parse",
            line=e.lineno,
            error=e.msg or str(e),
            hint="Fix Python syntax before compiling.",
        )

    issues = scan_issues(tree)
    try:
        program = rust_core.compile_source(dedented, budget=budget)
    except rust_core.RustError as e:
        msg = str(e).removeprefix(f"line {e.lineno}: ") if e.lineno is not None else str(e)
        return CheckResult(
            ok=False,
            stage="compile",
            line=e.lineno,
            error=msg,
            hint=_hint_for_error(msg),
            issues=issues,
        )

    sig = {
        "scalars": list(program.scalars),
        "scalar_names": list(program.scalar_names),
        "arrays": list(program.arrays),
        "array_names": list(program.array_names),
        "returns": program.returns,
    }
    stats = {
        "instructions": len(program.code),
        "registers": program.n_regs,
        "constants": len(program.consts),
    }
    return CheckResult(ok=True, issues=issues, signature=sig, stats=stats, program=program)


def check_kernel(fn, budget: int = 1 << 24) -> CheckResult:
    """Check a Python function object as a SynBit kernel."""
    return check_source(inspect.getsource(fn), budget=budget)


def _to_host_typed(arr, dtype_name: str) -> np.ndarray:
    """Interpret raw uint32 words or host values as the kernel's declared element dtype."""
    np_dt = _NP_DTYPES[dtype_name]
    a = np.asarray(arr)
    if a.dtype == np.uint32 and dtype_name != "u32":
        return a.view(np_dt).copy()
    return np.asarray(a, dtype=np_dt).copy()


def _compare_arrays(expected: np.ndarray, actual_words: np.ndarray, dtype_name: str,
                    rtol: float, atol: float, exact: bool):
    """Compare expected typed array against actual uint32 words; return (first_idx, exp, act, count) or None."""
    np_dt = _NP_DTYPES[dtype_name]
    actual = np.asarray(actual_words, dtype=np.uint32).view(np_dt)
    if dtype_name == "f32":
        if exact:
            equal = actual_words == expected.view(np.uint32)
        else:
            equal = np.isclose(actual, expected, rtol=rtol, atol=atol, equal_nan=True)
    else:
        equal = actual == expected
    if np.all(equal):
        return None
    bad = np.flatnonzero(~equal)
    idx = int(bad[0])
    exp_val = float(expected[idx]) if dtype_name == "f32" else int(expected[idx])
    act_val = float(actual[idx]) if dtype_name == "f32" else int(actual[idx])
    return idx, exp_val, act_val, int(bad.size)


def check_equivalence(
    reference,
    kernel,
    cases,
    backends=("cpu",),
    rtol: float = 1e-5,
    atol: float = 1e-6,
    exact: bool = False,
    mode: str = "per_thread",
    budget: int = 1 << 24,
) -> EquivalenceResult:
    """Verify that a converted SynBit kernel matches a Python reference across test cases.

    `cases` is a sequence of dicts `{"n": N, "scalars": [...], "arrays": [...]}` or tuples
    `(n, scalars, arrays)`.
    `mode`:
      - `"per_thread"` (default): `reference(t, *scalars, *arrays)` runs for each `t` in `0..n-1`.
      - `"batch"`: `reference(n, *scalars, *arrays)` runs once for all threads and returns `out` (or None).
    """
    if mode not in ("per_thread", "batch"):
        raise ValueError("mode must be 'per_thread' or 'batch'")
    backends = tuple(backends)
    if not backends:
        raise ValueError("at least one backend is required")

    source = kernel if isinstance(kernel, str) else inspect.getsource(kernel)
    checked = check_source(source, budget=budget)
    if not checked.ok:
        return EquivalenceResult(ok=False, check=checked, error=checked.error)

    program = checked.program
    mismatches = []
    cases_run = 0

    for case_idx, case in enumerate(cases):
        if isinstance(case, dict):
            n = int(case["n"])
            scalars = list(case.get("scalars", ()))
            raw_arrays = list(case.get("arrays", ()))
        else:
            n, scalars, raw_arrays = case
            n, scalars, raw_arrays = int(n), list(scalars), list(raw_arrays)

        if len(scalars) != len(program.scalars) or len(raw_arrays) != len(program.arrays):
            return EquivalenceResult(
                ok=False,
                cases_run=cases_run,
                error=f"case {case_idx}: expected {len(program.scalars)} scalars and {len(program.arrays)} arrays",
            )

        if n < 0:
            return EquivalenceResult(ok=False, cases_run=cases_run, error=f"case {case_idx}: n must be nonnegative")
        inputs = [_to_host_typed(a, dt) for a, dt in zip(raw_arrays, program.arrays)]
        if any(a.ndim != 1 for a in inputs):
            return EquivalenceResult(ok=False, cases_run=cases_run, error=f"case {case_idx}: arrays must be one-dimensional")
        ref_arrays = [a.copy() for a in inputs]
        ref_scalars = [float(s) if dt == "f32" else int(s) for s, dt in zip(scalars, program.scalars)]

        if mode == "per_thread":
            ref_out = np.zeros(n, dtype=_NP_DTYPES[program.returns]) if program.returns != "none" else None
            for t in range(n):
                val = reference(t, *ref_scalars, *ref_arrays)
                if ref_out is not None:
                    ref_out[t] = val
        else:
            val = reference(n, *ref_scalars, *ref_arrays)
            ref_out = np.asarray(val, dtype=_NP_DTYPES[program.returns]) if program.returns != "none" else None
            if ref_out is not None and ref_out.shape != (n,):
                return EquivalenceResult(ok=False, cases_run=cases_run,
                                         error=f"case {case_idx}: reference output must have shape ({n},), got {ref_out.shape}")

        for backend in backends:
            work_arrays = [a.view(np.uint32).copy() for a in inputs]
            try:
                got_out = rust_core.run(program, n, scalars, work_arrays, backend=backend)
            except rust_core.RustError as e:
                return EquivalenceResult(ok=False, cases_run=cases_run, error=f"case {case_idx} ({backend}): {e}")

            if ref_out is not None:
                diff = _compare_arrays(ref_out, got_out, program.returns, rtol, atol, exact)
                if diff is not None:
                    idx, exp_v, act_v, cnt = diff
                    mismatches.append(Mismatch(case_idx, backend, "out", idx, exp_v, act_v, cnt))

            for slot, (exp_arr, got_arr, dt) in enumerate(zip(ref_arrays, work_arrays, program.arrays)):
                diff = _compare_arrays(exp_arr, got_arr, dt, rtol, atol, exact)
                if diff is not None:
                    idx, exp_v, act_v, cnt = diff
                    mismatches.append(Mismatch(case_idx, backend, f"array[{slot}]", idx, exp_v, act_v, cnt))

        cases_run += 1

    return EquivalenceResult(ok=cases_run > 0 and not mismatches, cases_run=cases_run,
                             mismatches=mismatches, check=checked,
                             error=None if cases_run else "at least one test case is required")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check a SynBit kernel file for syntax, types, and subset rules.")
    parser.add_argument("file", help="Path to the Python file containing the SynBit kernel")
    parser.add_argument("--json", action="store_true", help="Output result as JSON")
    args = parser.parse_args(argv)

    source = Path(args.file).read_text(encoding="utf-8")
    result = check_source(source)
    if args.json:
        print(json.dumps(result.as_dict(), ensure_ascii=False))
    elif result.ok:
        s = result.stats
        print(f"OK: {s['instructions']} instructions, {s['registers']} registers, {s['constants']} constants")
    else:
        loc = f"line {result.line}: " if result.line is not None else ""
        print(f"{result.stage} error: {loc}{result.error}", file=sys.stderr)
        if result.hint:
            print(f"hint: {result.hint}", file=sys.stderr)
        for issue in result.issues:
            if issue.line != result.line or issue.message != result.error:
                iloc = f"line {issue.line}: " if issue.line is not None else ""
                print(f"  issue: {iloc}{issue.message}", file=sys.stderr)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

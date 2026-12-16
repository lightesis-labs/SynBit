"""The `synbit` command: run a kernel file, check the machine, serve AI tools.

    synbit run kernel.py ARG... [-n N] [--backend auto|gpu|vulkan|cpu] [--save NAME=FILE.npy]
    synbit doctor | setup-cpu | guide | mcp
"""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from . import ispc_cpu, ispc_setup, toolkit
from .agent import ARRAY_TYPES, BACKENDS, DTYPES, Failure, Session

VERIFY = {"sample": True, "full": "full", "off": False}


def _number(text, dtype):
    return float(text) if dtype == "f32" else int(text, 0)


def _array(session, text, dtype):
    """Handle of an array argument: a .npy file, zeros:N, or comma separated numbers."""
    if text.endswith(".npy"):
        values = toolkit.load_array(text, dtype)[0]
    elif text.startswith("zeros:"):
        return session.blank(int(text.removeprefix("zeros:")), dtype)["h"]
    else:
        values = toolkit.as_dtype(np.asarray([_number(part, dtype) for part in text.split(",")]), dtype)
    return session.put(values, dtype)["h"]


def _bind(session, params, texts):
    """(arguments of the run, {array parameter: handle}) from the command line words."""
    if len(texts) != len(params):
        expected = ", ".join(f"{name}: {kind}" for name, kind in params) or "none"
        raise Failure("request", f"the kernel takes {len(params)} arguments ({expected}), got {len(texts)}")
    args, arrays = [], {}
    for (name, kind), text in zip(params, texts):
        try:
            if kind in DTYPES:
                args.append(toolkit.as_dtype(np.asarray([_number(text, kind)]), kind)[0].item())
            else:
                arrays[name] = _array(session, text, ARRAY_TYPES[kind])
                args.append(arrays[name])
        except (ValueError, OSError, Failure) as e:
            raise Failure("request", f"argument {name} ({kind}): {e}")
    return args, arrays


def _targets(pairs, names):
    """{name: path} of --save, refused before the kernel runs when it cannot be honoured."""
    targets = {}
    for pair in pairs:
        name, found, path = pair.partition("=")
        if not found or not path or name not in names:
            raise Failure("request", f"--save wants NAME=FILE.npy with NAME in {names}, got {pair!r}")
        if os.path.exists(path):
            raise Failure("request", f"{path} already exists; it is not overwritten")
        targets[name] = path
    return targets


def _array_report(session, handle):
    values = session.get(handle)
    return {"n": values["n"], "head": values["values"], "stats": session.stats(handle)}


def run_file(options):
    """Compile and run one kernel file; the reply describes the results by parameter name."""
    source = Path(options.file).read_text(encoding="utf-8-sig")
    with Session() as session:
        program, _ = session.compile(source)
        params = toolkit.kernel_params(source)
        args, arrays = _bind(session, params, options.args)
        if options.n is not None:
            n = options.n
        elif arrays:
            n = session.get(next(iter(arrays.values())), count=0)["n"]
        else:
            raise Failure("request", "the kernel has no array argument, so give the thread count with -n")
        names = [*arrays, *(["out"] if program.returns != "none" else [])]
        targets = _targets(options.save, names)
        backend = toolkit.pick_backend(session) if options.backend == toolkit.AUTO else options.backend
        reply = session.run(source, n, args, backend, VERIFY[options.verify])
        if not reply["ok"]:
            details = {k: v for k, v in reply.items() if k not in ("ok", "stage", "err", "line")}
            raise Failure(reply["stage"], reply["err"], reply.get("line"), details)
        report = {"ok": True, "backend": backend, "n": n,
                  "verify": options.verify if backend != "cpu" else "off", "arrays": {}}
        handles = dict(arrays)
        if "out" in reply:
            handles["out"] = reply["out"]
            report["out"] = {"dtype": program.returns, "stats": reply["stats"], "head": reply["head"]}
        kinds = dict(params)
        for (name, before), after in zip(arrays.items(), reply["arrays"]):
            handles[name] = after
            if after != before:   # the kernel changed it
                report["arrays"][name] = {"dtype": ARRAY_TYPES[kinds[name]], **_array_report(session, after)}
        for name, path in targets.items():
            toolkit.save_array(path, session.read(handles[name]))
        report["saved"] = targets
    return report


def _describe(name, result):
    stats = " ".join(f"{key}={value}" for key, value in result["stats"].items() if key != "n")
    return f"{name}: {result['dtype']}[{result['stats']['n']}] head={result['head']} {stats}".rstrip()


def _print_report(report):
    check = {"sample": ", spot-checked on the CPU", "full": ", fully checked on the CPU", "off": ""}
    print(f"ran {report['n']} threads on {report['backend']}{check[report['verify']]}")
    if "out" in report:
        print(_describe("out", report["out"]))
    for name, result in report["arrays"].items():
        print(_describe(name, result))
    for name, path in report["saved"].items():
        print(f"saved {name} -> {path}")


def _print_failure(failure):
    where = "".join(f", {label} {value}" for label, value in
                    (("line", failure.line), ("thread", failure.details.get("thread"))) if value is not None)
    print(f"error ({failure.stage}{where}): {failure.err}", file=sys.stderr)


def doctor(options):
    """Say which parts of this installation work; exit status 1 when no kernel can run."""
    working = 0
    with Session() as session:
        for backend in BACKENDS:
            error = toolkit.backend_error(session, backend)
            working += error is None
            print(f"{backend}: {'ok' if error is None else error}")
    print(f"cpu fast path (ISPC): {ispc_cpu.status()}")
    try:
        import mcp   # noqa: F401  (only asks whether the optional package is there)
        print("mcp server: ok")
    except ImportError:
        print("mcp server: not installed (pip install \"synbit[mcp]\")")
    return 0 if working else 1


def setup_cpu(options):
    """Download ISPC now, rather than on the first CPU run that can use it."""
    print(ispc_setup.install())
    print(f"cpu fast path (ISPC): {ispc_cpu.status()}")
    return 0


def guide(options):
    print(toolkit.language_guide())
    return 0


def serve_mcp(options):
    try:
        from . import mcp_server
    except ModuleNotFoundError as e:
        if e.name is None or e.name.split(".")[0] != "mcp":
            raise
        print("error: the MCP server needs an extra package: pip install \"synbit[mcp]\"", file=sys.stderr)
        return 1
    mcp_server.main()
    return 0


def run_command(options):
    try:
        report = run_file(options)
    except Failure as f:
        if options.json:
            print(json.dumps(f.as_dict(), allow_nan=False))
        else:
            _print_failure(f)
        return 1
    if options.json:
        print(json.dumps(report, allow_nan=False))
    else:
        _print_report(report)
    return 0


def _parsers():
    run = argparse.ArgumentParser(
        prog="synbit run", description="Run the kernel in FILE once per thread.",
        epilog="An array argument is FILE.npy, zeros:N or numbers like 1,2,3. Put -- before "
               "arguments that start with a minus sign and are not a single number.")
    run.add_argument("file", help="Python file holding the kernel and its helper functions")
    run.add_argument("args", nargs="*", help="one per kernel parameter after the thread index")
    run.add_argument("-n", type=int, help="thread count (default: length of the first array)")
    run.add_argument("--backend", choices=[toolkit.AUTO, *BACKENDS], default=toolkit.AUTO)
    run.add_argument("--verify", choices=list(VERIFY), default="sample", help="compare with the CPU reference")
    run.add_argument("--save", action="append", default=[], metavar="NAME=FILE.npy",
                     help="write 'out' or an array parameter to a new file")
    run.add_argument("--json", action="store_true", help="one JSON object instead of text")

    top = argparse.ArgumentParser(prog="synbit", description="Run small Python kernels on the GPU.")
    commands = top.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="run a kernel file (synbit run -h)")
    commands.add_parser("doctor", help="check what works on this machine").set_defaults(action=doctor)
    commands.add_parser("setup-cpu", help="download ISPC for fast CPU runs").set_defaults(action=setup_cpu)
    commands.add_parser("guide", help="print the kernel language rules").set_defaults(action=guide)
    commands.add_parser("mcp", help="serve the tools to an AI assistant").set_defaults(action=serve_mcp)
    return top, run


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
        sys.stdout.reconfigure(encoding="utf-8")   # redirected Windows output is not UTF-8 by default
    top, run = _parsers()
    if argv[:1] == ["run"]:
        options = run.parse_intermixed_args(argv[1:])
        options.action = run_command
    else:
        options = top.parse_args(argv)
    try:
        return options.action(options)
    except (OSError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

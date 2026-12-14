"""SynBit as an MCP server over stdin/stdout (`synbit mcp`), so an AI assistant sees it as a
set of tools. Every tool works on one agent.Session; data stays behind handles."""
import json
from pathlib import Path
import threading
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
import numpy as np

from . import toolkit
from .agent import DTYPES, Failure, Session

Backend = Literal["auto", "gpu", "vulkan", "cpu"]
Dtype = Literal["i32", "u32", "f32"]
Fold = Literal["add", "min", "max"]
Verify = bool | Literal["full"]

INSTRUCTIONS = """\
SynBit runs one small typed Python kernel once per thread on a GPU (CUDA or Vulkan) or the CPU. \
Use it for the same calculation over many elements. Replies carry handles, statistics and the \
first values, never bulk data.

1. put (inline values) or load (.npy file) gives a handle. Kernels can also generate data.
2. run(src, n, args): args are the kernel parameters after t, in order: a number for a scalar, \
a handle for an array. It returns "out" (handle of the return values), "arrays" (a handle per \
array parameter after the run), "stats" and "head".
3. Pass handles on to chain work; pipe does several runs in one call. reduce and scan fold a \
handle, get reads a few values, save writes a .npy file, free releases handles.

A failure has "stage" (parse, compile, run, verify, request), "err" and often "line" or \
"thread": correct the source and call again. The kernel language is described by the run tool. \
backend "auto" picks a GPU when one works; each reply says which backend ran. verify=true \
spot-checks GPU results on the CPU."""


def _reply(reply):
    text = json.dumps(reply, separators=(",", ":"), allow_nan=False)
    if not reply["ok"]:
        raise ToolError(text)
    return text


def build_server(session):
    server = MCPServer("synbit", instructions=INSTRUCTIONS, log_level="WARNING")
    picked, lock = [], threading.Lock()

    def resolve(backend):
        if backend != toolkit.AUTO:
            return backend
        with lock:   # probe the machine once, on the first call that needs it
            if not picked:
                try:
                    picked.append(toolkit.pick_backend(session))
                except (OSError, RuntimeError) as e:
                    raise ToolError(str(e))
        return picked[0]

    def call(op, backend=None, **request):
        """Forward to the JSON protocol of the session, saying where a launch ran."""
        if backend is None:
            return _reply(session.handle({"op": op, **request}))
        backend = resolve(backend)
        return _reply({**session.handle({"op": op, "backend": backend, **request}), "backend": backend})

    def tool(description=None):
        return server.tool(description=description, structured_output=False)

    def stored(values, dtype):
        return _reply({"ok": True, **session.put(values, dtype), "dtype": dtype})

    @tool(toolkit.language_guide())
    def run(src: str, n: int, args: list[int | float | str] = [], backend: Backend = "auto",
            verify: Verify = True) -> str:
        return call("run", backend, src=src, n=n, args=args, verify=verify)

    @tool("Run several candidate kernels on the same n and inputs. cands: [{src, args?}].")
    def batch(cands: list[dict], n: int, args: list[int | float | str] = [], backend: Backend = "auto",
              verify: Verify = True) -> str:
        return call("batch", backend, cands=cands, n=n, args=args, verify=verify)

    @tool("Several kernel runs in one call. steps: [{src, n, args?, out?, arrays?}]; an argument "
          "\"$name\" reads a handle named in bind or by an earlier step; out names the returned "
          "array, arrays names the array parameters after the step, in order.")
    def pipe(steps: list[dict], bind: dict[str, str] | None = None, backend: Backend = "auto",
             verify: Verify = True) -> str:
        return call("pipe", backend, steps=steps, bind=bind, verify=verify)

    @tool("Store inline numbers and return their handle. Without dtype: f32 if any value has a "
          "fraction part or decimal point, else i32.")
    def put(values: list[int | float], dtype: Dtype | None = None) -> str:
        if dtype is None:
            dtype = "f32" if any(isinstance(v, float) for v in values) else "i32"
        try:
            array = toolkit.as_dtype(np.asarray(values), dtype) if values else np.empty(0, DTYPES[dtype])
        except (ValueError, OverflowError) as e:
            raise ToolError(str(e))
        return stored(array, dtype)

    @tool("Load a one-dimensional .npy file from this computer and return its handle. Without "
          "dtype it follows the file (float: f32, unsigned: u32, else i32).")
    def load(path: str, dtype: Dtype | None = None) -> str:
        try:
            values, dtype = toolkit.load_array(path, dtype)
        except (OSError, ValueError) as e:
            raise ToolError(str(e))
        return stored(values, dtype)

    @tool("Write a handle to a new .npy file. An existing file is not overwritten.")
    def save(h: str, path: str) -> str:
        try:
            values = session.read(h)
            toolkit.save_array(path, values)
        except (Failure, OSError) as e:
            raise ToolError(str(e))
        return _reply({"ok": True, "path": str(Path(path).resolve()), "n": int(values.size)})

    @tool("Read a few values of a handle.")
    def get(h: str, start: int = 0, count: int = 8) -> str:
        return call("get", h=h, start=start, count=count)

    @tool("Fold a whole array into one value (fixed pairwise order, same bits everywhere).")
    def reduce(h: str, fn: Fold = "add", dtype: Dtype = "i32", backend: Backend = "auto") -> str:
        return call("reduce", backend, h=h, fn=fn, dtype=dtype)

    @tool("Prefix scan of an array; inclusive=false only for add.")
    def scan(h: str, fn: Fold = "add", dtype: Dtype = "i32", inclusive: bool = True,
             backend: Backend = "auto") -> str:
        return call("scan", backend, h=h, fn=fn, dtype=dtype, inclusive=inclusive)

    @tool("Release handles you no longer need.")
    def free(hs: list[str]) -> str:
        return call("free", hs=hs)

    return server


def main():
    with Session() as session:
        build_server(session).run("stdio")


if __name__ == "__main__":
    main()

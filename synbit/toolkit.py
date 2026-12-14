"""What the command line and the MCP server share: the kernel language guide, choosing where
to run, and reading / writing array files."""
import ast
from pathlib import Path
import textwrap

import numpy as np

from .agent import DTYPES
from .desugar import kernel_of

AUTO = "auto"
PREFERRED = ("gpu", "vulkan", "cpu")   # what "auto" tries, fastest hardware first
_PROBE = "def probe(t: index) -> i32:\n    return 0\n"
_GUIDE_END = "\nTool protocol"


def language_guide():
    """The kernel language rules: the part of docs/AGENT_SPEC.md before the JSON protocol.
    An installed package carries a copy next to this file."""
    packaged = Path(__file__).with_name("AGENT_SPEC.md")
    spec = packaged if packaged.is_file() else Path(__file__).parent.parent / "docs" / "AGENT_SPEC.md"
    guide, found, _ = spec.read_text(encoding="utf8").partition(_GUIDE_END)
    if not found:
        raise RuntimeError(f"{spec} no longer has a 'Tool protocol' section after the language rules")
    return guide.strip()


def backend_error(session, backend):
    """None when a trivial kernel runs on `backend`, else the reason it cannot."""
    reply = session.run(_PROBE, 1, backend=backend, verify=False)
    return None if reply["ok"] else reply["err"]


def pick_backend(session):
    """The first backend of PREFERRED that works on this machine."""
    errors = []
    for backend in PREFERRED:
        error = backend_error(session, backend)
        if error is None:
            return backend
        errors.append(f"{backend}: {error}")
    raise RuntimeError("no backend can run a kernel; " + "; ".join(errors))


def kernel_params(source):
    """[(name, type)] of a kernel's parameters after the thread index. The source must compile."""
    fn = kernel_of(ast.parse(textwrap.dedent(source)))
    return [(a.arg, a.annotation.id) for a in fn.args.args[1:]]


def as_dtype(values, dtype):
    """`values` as a 1-D array of `dtype`. Integers must fit; floats never become integers."""
    if values.ndim != 1:
        raise ValueError(f"need a one-dimensional array, got shape {values.shape}")
    kind = values.dtype.kind
    if dtype == "f32":
        if kind not in "fiub":
            raise ValueError(f"cannot use {values.dtype} values as f32")
    elif kind not in "iub":
        raise ValueError(f"cannot use {values.dtype} values as {dtype}")
    elif values.size:
        limits = np.iinfo(DTYPES[dtype])
        if int(values.min()) < limits.min or int(values.max()) > limits.max:
            raise ValueError(f"values do not fit in {dtype}")
    return values.astype(DTYPES[dtype])


def load_array(path, dtype=None):
    """(values, dtype) of a .npy file. Without `dtype` it follows the file: floats are f32,
    unsigned integers u32, other integers i32. Pickled objects are refused."""
    values = np.load(path, allow_pickle=False)
    if not isinstance(values, np.ndarray):
        raise ValueError(f"{path} is not a single .npy array")
    if dtype is None:
        dtype = {"f": "f32", "u": "u32"}.get(values.dtype.kind, "i32")
    elif dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {sorted(DTYPES)}")
    return as_dtype(values, dtype), dtype


def save_array(path, values):
    """Write a new .npy file; an existing file is never overwritten."""
    with open(path, "xb") as file:
        np.save(file, values, allow_pickle=False)

"""Building blocks over one array: map and filter, ended by reduce, count, scan or collect.

A Flow is a chain of small expressions in `x` (the current value) and `i` (its position in
the input), for example

    Flow("f32").filter("x > 0.0").map("x * x").reduce(data, "add", backend="vulkan")

Consecutive map/filter steps are fused into the kernel of the final block, so the input is
read once and no in-between array is written. The blocks are ordinary SynBit kernels
(bitmap v2, no new opcodes), so they run on the Python reference ("ref"), the Rust CPU
("cpu"), CUDA ("gpu") and Vulkan ("vulkan"), always in the same order of operations: float
results are the same bits on every backend.

On "gpu" and "vulkan", `scan` and `collect` answer with an array that stays on the card (a
DeviceArray). It is copied back only when read (np.asarray, indexing, arithmetic, `.get()`), and
a `collect` runs only when something needs its values: a block that takes one as input fuses the
two chains into one kernel whenever that cannot change a single bit. `put()` sends an input once.

Fixed order of operations (what the tests check against a plain Python model):
  reduce   T = min(n, threads) workers; worker w folds elements w, w+T, w+2T, ... into the
           identity in increasing order (neighbouring workers read neighbouring elements);
           then groups of `fan` partials are folded left to right until one value is left.
  scan     chunks of `chunk` elements. Each chunk total is folded from the identity; the
           totals get an exclusive scan by the same rule (recursively); element i is the
           chunk's offset folded with the chunk's elements up to i, left to right.
  collect  after a filter: a keep flag per element, an inclusive add-scan of the flags gives
           each kept element its place. No atomics, so the output keeps the input order.
  min/max  `if y < x: x = y` (max: `>`), like the agent layer, so a NaN never replaces a value.
"""
import ast
import copy
import math
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin

TYPES = ("i32", "u32", "f32")
DTYPES = {"i32": np.int32, "u32": np.uint32, "f32": np.float32}
OPS = ("add", "min", "max")
BACKENDS = ("ref", "cpu", "gpu", "vulkan")
CARDS = ("gpu", "vulkan")
# map/filter steps fused into one kernel at most: every longer chain is a kernel the driver has
# to build again, so a loop of calls would build one per turn
_FUSE_STAGES = 8
_CALLS = ("i32", "u32", "f32", "min", "max")


class BlockError(ValueError):
    pass


def identity(op, dtype):
    """Start value of a fold: adding it or comparing with it never changes a value."""
    if op == "add":
        return 0.0 if dtype == "f32" else 0
    low, high = {"i32": (-2**31, 2**31 - 1), "u32": (0, 2**32 - 1), "f32": (-math.inf, math.inf)}[dtype]
    return high if op == "min" else low


def _bits(value, dtype):
    return np.array([value], DTYPES[dtype]).view(np.uint32)


# ---- user expressions ------------------------------------------------------------------
class _Rename(ast.NodeTransformer):
    def __init__(self, value, index):
        self.names = {"x": value, "i": index}

    def visit_Name(self, node):
        return ast.copy_location(ast.Name(self.names.get(node.id, node.id), node.ctx), node)


@lru_cache(maxsize=None)
def _parse(text):
    """Check that `text` is one expression over x and i, and return its tree."""
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as error:
        raise BlockError(f"bad expression {text!r}: {error.msg}") from None
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            allowed = _CALLS if id(node) in called else ("x", "i")
            if node.id not in allowed:
                raise BlockError(f"{text!r}: only x, i and {', '.join(_CALLS)}() may be used, not {node.id}")
        elif isinstance(node, (ast.Subscript, ast.Attribute, ast.Lambda, ast.NamedExpr, ast.IfExp,
                               ast.comprehension, ast.Starred, ast.keyword)):
            raise BlockError(f"{text!r}: {type(node).__name__} is not allowed in a block expression")
    return tree


def _uses_position(text):
    return any(isinstance(n, ast.Name) and n.id == "i" for n in ast.walk(_parse(text)))


@lru_cache(maxsize=None)
def _expr(text, value, index):
    return ast.unparse(_Rename(value, index).visit(copy.deepcopy(_parse(text))))


@dataclass(frozen=True)
class Flow:
    """Element type of the input plus the map/filter steps applied to each element."""
    dtype: str
    stages: tuple = ()      # ("map", expression, result type) or ("filter", expression)

    def __post_init__(self):
        if self.dtype not in TYPES:
            raise BlockError(f"element type must be one of {TYPES}")

    @property
    def out_type(self):
        maps = [s[2] for s in self.stages if s[0] == "map"]
        return maps[-1] if maps else self.dtype

    @property
    def filters(self):
        return any(s[0] == "filter" for s in self.stages)

    @property
    def positional(self):
        """Whether a step reads the position `i`."""
        return any(_uses_position(s[1]) for s in self.stages)

    def map(self, expression, to=None):
        """New value of each element; `to` names its type when it changes."""
        to = to or self.out_type
        if to not in TYPES:
            raise BlockError(f"map type must be one of {TYPES}")
        _parse(expression)
        return Flow(self.dtype, self.stages + (("map", expression, to),))

    def filter(self, condition):
        """Keep only the elements where the condition is true (non-zero)."""
        _parse(condition)
        return Flow(self.dtype, self.stages + (("filter", condition),))

    # ---- final blocks ------------------------------------------------------------------
    def reduce(self, data, op="add", backend=None, threads=65536, fan=32):
        """One value; None for min/max when no element is left."""
        _check_reduce(op, threads, fan)
        flow, source, backend, plan = self._prepare(
            data, backend, "reduce", lambda flow, n: reduce_plan(flow, n, op, threads, fan))
        value_bits = None if plan is None else execute(plan, source, backend)
        return _reduced(flow, op, value_bits,
                        lambda: self.count(data, backend, threads, fan))

    def count(self, data, backend=None, threads=65536, fan=32):
        """Number of elements that pass every filter."""
        return self._counter().reduce(data, "add", backend, threads, fan)

    def _counter(self):
        """The flow whose "add" reduce is the number of kept elements."""
        last = max((k + 1 for k, s in enumerate(self.stages) if s[0] == "filter"), default=0)
        counter = Flow(self.dtype, self.stages[:last])   # later filters may test mapped values
        return counter.map("u32(1)", "u32")

    def scan(self, data, op="add", inclusive=True, backend=None, chunk=8):
        """Running add/min/max of the mapped values (filters: use collect first)."""
        self._check_scan(op, chunk)
        flow, source, backend, plan = self._prepare(
            data, backend, "scan", lambda flow, n: scan_plan(flow, n, op, inclusive, chunk))
        kind = flow.out_type
        if backend in CARDS:
            stored = execute(plan, source, backend, keep=True) if plan else _Stored(source.device, None, 0)
            return DeviceArray(source.device, kind, stored)
        return execute(plan, source, backend).view(DTYPES[kind]) if plan else np.empty(0, DTYPES[kind])

    def collect(self, data, backend=None, chunk=8):
        """The mapped values of the kept elements, in input order. On a card nothing runs
        until the values are needed."""
        _check_chunk(chunk)
        flow, source, backend, plan = self._prepare(
            data, backend, "collect", lambda flow, n: collect_plan(flow, n, chunk))
        kind = flow.out_type
        if backend in CARDS:
            if plan:
                return DeviceArray(source.device, kind, pending=(flow, source, chunk))
            return DeviceArray(source.device, kind, _Stored(source.device, None, 0))
        return execute(plan, source, backend).view(DTYPES[kind]) if plan else np.empty(0, DTYPES[kind])

    def _prepare(self, data, backend, final, build):
        """(flow to run, its input, backend, plan or None for an empty input). On a card the
        kernels are built here, so a bad expression is reported by the call that wrote it."""
        flow, source, backend = self._input(data, backend, final)
        plan = build(flow, source.size) if source.size else None
        if plan and backend in CARDS:
            from .rust_core import RustError
            try:
                _programs(plan, backend)
            except RustError:
                if flow is self:
                    raise
                flow, source = self, data._materialize()     # too much for one kernel: two parts
                plan = build(flow, source.size) if source.size else None
                if plan:
                    _programs(plan, backend)
        return flow, source, backend, plan

    def _input(self, data, backend, final):
        """(flow, input, backend). The input is a uint32 view of host data for "ref"/"cpu" and
        a stored buffer for a card; a collect that has not run yet is fused into the flow."""
        if isinstance(data, DeviceArray):
            if data.dtype != self.dtype:
                raise BlockError(f"input is {data.dtype}, the flow reads {self.dtype}")
            if backend not in (None, data.backend):
                raise BlockError(f"the array is on {data.backend}, not {backend}")
            pending = data._pending
            if pending and self._fuses(pending[0], final):
                upstream, source, _ = pending
                return Flow(upstream.dtype, upstream.stages + self.stages), source, data.backend
            return self, data._materialize(), data.backend
        bits = self._host_bits(data)
        backend = backend or "cpu"
        # sent now, so a later change to the caller's array cannot reach a deferred result
        return self, _upload(_device(backend), bits) if backend in CARDS else bits, backend

    def _check_scan(self, op, chunk):
        if op not in OPS:
            raise BlockError(f"op must be one of {OPS}")
        if self.filters:
            raise BlockError("scan after a filter is not defined: collect the kept elements first")
        _check_chunk(chunk)

    def _host_bits(self, data):
        """Host input of this flow as a uint32 view, refusing what it cannot read."""
        if isinstance(data, np.ndarray) and data.dtype != DTYPES[self.dtype]:
            raise BlockError(f"input is {data.dtype}, the flow reads {self.dtype}")
        array = np.asarray(data, DTYPES[self.dtype])
        if array.ndim != 1:
            raise BlockError("input must be one-dimensional")
        return np.ascontiguousarray(array).view(np.uint32)

    def _fuses(self, upstream, final):
        """Whether `upstream` and this flow in one kernel give the same bits as one after
        the other."""
        if len(upstream.stages) + len(self.stages) > _FUSE_STAGES:
            return False
        if not upstream.filters:
            return True                  # same positions and the same order of folding
        # after a filter the positions move: nothing may read `i` or depend on the fold order
        if final == "scan" or any(_uses_position(s[1]) for s in self.stages):
            return False
        return not (final == "reduce" and self.out_type == "f32")


def _check_reduce(op, threads, fan):
    if op not in OPS:
        raise BlockError(f"op must be one of {OPS}")
    if threads < 1 or fan < 2:
        raise BlockError("threads must be >= 1 and fan >= 2")


def _check_chunk(chunk):
    if chunk < 2:    # chunks of one never get fewer: the scan of their totals would not end
        raise BlockError("chunk must be >= 2")


# ---- kernel sources ----------------------------------------------------------------------
def _combine(op, acc, value):
    if op == "add":
        return [f"{acc} = {acc} + {value}"]
    return [f"if {value} {'<' if op == 'min' else '>'} {acc}:", f"    {acc} = {value}"]


def _body(flow, array, index, leaf):
    """Load element `index`, apply the steps (a filter opens an `if`), then `leaf(value)`."""
    lines, depth, value = [f"v0 = {array}[{index}]"], 0, "v0"
    for number, stage in enumerate(flow.stages, 1):
        pad = "    " * depth
        if stage[0] == "map":
            lines.append(f"{pad}v{number} = {_expr(stage[1], value, index)}")
            value = f"v{number}"
        else:
            lines.append(f"{pad}if {_expr(stage[1], value, index)}:")
            depth += 1
    return lines + ["    " * depth + line for line in leaf(value)]


def _kernel(header, lines):
    return header + "\n" + "\n".join("    " + line for line in lines) + "\n"


def _indent(lines, depth=1):
    return ["    " * depth + line for line in lines]


@lru_cache(maxsize=None)
def _reduce_source(flow, op):
    kind, out = flow.dtype, flow.out_type
    loop = _body(flow, "a", "j", lambda v: _combine(op, "acc", v)) + ["j = j + step"]
    return _kernel(f"def reduce_first(t: index, a: {kind}s, ident: {out}, step: i32) -> {out}:",
                   ["acc = ident", "j = t", "while j < len(a):"] + _indent(loop) + ["return acc"])


@lru_cache(maxsize=None)
def _fold_source(op, kind):
    return _kernel(f"def fold(t: index, p: {kind}s, fan: i32) -> {kind}:",
                   ["j = t * fan", "acc = p[j]", "end = min(j + fan, len(p))", "j = j + 1",
                    "while j < end:"] + _indent(["y = p[j]"] + _combine(op, "acc", "y") + ["j = j + 1"])
                   + ["return acc"])


@lru_cache(maxsize=None)
def _chunk_total_source(flow, op):
    kind, out = flow.dtype, flow.out_type
    loop = _body(flow, "a", "j", lambda v: _combine(op, "acc", v)) + ["j = j + 1"]
    return _kernel(f"def chunk_total(t: index, a: {kind}s, ident: {out}, chunk: i32) -> {out}:",
                   ["acc = ident", "j = t * chunk", "end = min(j + chunk, len(a))", "while j < end:"]
                   + _indent(loop) + ["return acc"])


@lru_cache(maxsize=None)
def _chunk_scan_source(flow, op, inclusive):
    kind, out = flow.dtype, flow.out_type

    def leaf(v):
        step = _combine(op, "acc", v)
        return step + ["dst[j] = acc"] if inclusive else ["dst[j] = acc"] + step

    loop = _body(flow, "a", "j", leaf) + ["j = j + 1"]
    return _kernel(f"def chunk_scan(t: index, a: {kind}s, off: {out}s, dst: {out}s, chunk: i32) -> None:",
                   ["acc = off[t]", "j = t * chunk", "end = min(j + chunk, len(a))", "while j < end:"]
                   + _indent(loop))


@lru_cache(maxsize=None)
def _map_source(flow):
    return _kernel(f"def map_all(t: index, a: {flow.dtype}s) -> {flow.out_type}:",
                   _body(flow, "a", "t", lambda v: [f"return {v}"]))


_LAST_SOURCE = "def last(t: index, a: u32s) -> u32:\n    return a[len(a) - 1]\n"


@lru_cache(maxsize=None)
def _keep_source(flow):
    return _kernel(f"def keep(t: index, a: {flow.dtype}s) -> u32:",
                   _body(flow, "a", "t", lambda v: ["return u32(1)"]) + ["return u32(0)"])


@lru_cache(maxsize=None)
def _place_source(flow):
    return _kernel(f"def place(t: index, a: {flow.dtype}s, pos: u32s, dst: {flow.out_type}s) -> None:",
                   _body(flow, "a", "t", lambda v: [f"dst[pos[t] - 1] = {v}"]))


# ---- plans: kernels, buffers and launches, decided before any data is read -------------------
@dataclass
class Plan:
    sources: list = field(default_factory=list)
    buffers: list = field(default_factory=list)   # (size, initial uint32 bits or None); 0 = input
    steps: list = field(default_factory=list)     # (kernel, threads, scalars, array buffers, out buffer)
    result: int = 0
    count: int = None                             # one word: the result holds that many elements

    def kernel(self, source):
        if source not in self.sources:
            self.sources.append(source)
        return self.sources.index(source)

    def buffer(self, size, init=None):
        self.buffers.append((size, init))
        return len(self.buffers) - 1

    def step(self, source, threads, scalars, arrays, out):
        self.steps.append((self.kernel(source), threads, list(scalars), list(arrays), out))


def partials_plan(flow, n, op, workers):
    """First step of a reduce: one partial value per worker."""
    plan = Plan()
    data, kind = plan.buffer(n), flow.out_type
    plan.result = plan.buffer(workers)
    plan.step(_reduce_source(flow, op), workers, [identity(op, kind), workers], [data], plan.result)
    return plan


def _fold_down(plan, current, size, kind, op, fan):
    """Fold groups of `fan` values until one is left."""
    while size > 1:
        size = -(-size // fan)
        folded = plan.buffer(size)
        plan.step(_fold_source(op, kind), size, [fan], [current], folded)
        current = folded
    plan.result = current
    return plan


def fold_plan(kind, size, op, fan=32):
    """The rest of a reduce, over the partial values of all workers."""
    plan = Plan()
    return _fold_down(plan, plan.buffer(size), size, kind, op, fan)


def reduce_plan(flow, n, op, threads=65536, fan=32):
    workers = min(n, threads)
    plan = partials_plan(flow, n, op, workers)
    return _fold_down(plan, plan.result, workers, flow.out_type, op, fan)


def _chunk_totals(plan, flow, source, chunks, op, chunk):
    totals = plan.buffer(chunks)
    plan.step(_chunk_total_source(flow, op), chunks, [identity(op, flow.out_type), chunk], [source], totals)
    return totals


def _fill_chunks(plan, flow, source, offsets, n, op, inclusive, chunk):
    """The running values of every chunk, each started from its offset."""
    chunks = -(-n // chunk)
    dst, unused = plan.buffer(n), plan.buffer(chunks)
    plan.step(_chunk_scan_source(flow, op, inclusive), chunks, [chunk], [source, offsets, dst], unused)
    return dst


def _scan_into(plan, flow, source, n, op, inclusive, chunk):
    kind = flow.out_type
    chunks = -(-n // chunk)
    if chunks == 1:
        offsets = plan.buffer(1, _bits(identity(op, kind), kind))
    else:
        totals = _chunk_totals(plan, flow, source, chunks, op, chunk)
        offsets = _scan_into(plan, Flow(kind), totals, chunks, op, False, chunk)
    return _fill_chunks(plan, flow, source, offsets, n, op, inclusive, chunk)


def scan_plan(flow, n, op, inclusive=True, chunk=8):
    plan = Plan()
    plan.result = _scan_into(plan, flow, plan.buffer(n), n, op, inclusive, chunk)
    return plan


def totals_plan(flow, n, op, chunk=8):
    """First step of a scan: the total of every chunk."""
    plan = Plan()
    plan.result = _chunk_totals(plan, flow, plan.buffer(n), -(-n // chunk), op, chunk)
    return plan


def offset_scan_plan(flow, n, op, inclusive, chunk, offsets):
    """Last step of a scan, when the offset of every chunk is already known."""
    plan = Plan()
    data = plan.buffer(n)
    known = plan.buffer(offsets.size, offsets)
    plan.result = _fill_chunks(plan, flow, data, known, n, op, inclusive, chunk)
    return plan


def collect_plan(flow, n, chunk=8):
    plan = Plan()
    data = plan.buffer(n)
    if not flow.filters:
        plan.result = plan.buffer(n)
        plan.step(_map_source(flow), n, [], [data], plan.result)
        return plan
    flags = plan.buffer(n)
    plan.step(_keep_source(flow), n, [], [data], flags)
    places = _scan_into(plan, Flow("u32"), flags, n, "add", True, chunk)
    plan.count = plan.buffer(1)
    plan.step(_LAST_SOURCE, 1, [], [places], plan.count)
    plan.result = plan.buffer(n)     # on the card it is made with exactly the kept length
    # the flags are no longer needed, so they take the unused per-thread output
    plan.step(_place_source(flow), n, [], [data, places, plan.result], flags)
    return plan


# ---- execution -----------------------------------------------------------------------
@lru_cache(maxsize=None)
def _program(source, python):
    if python:
        from .compiler import compile_source
    else:
        from .rust_core import compile_source
    return compile_source(source)


def _reduced(flow, op, value_bits, count):
    """The answer of a reduce from the bits its plan left (None: the input was empty).
    `count()` is only asked when min/max may have seen no element at all."""
    kind = flow.out_type
    if value_bits is None:
        return None if op != "add" else DTYPES[kind](0).item()
    if op != "add" and flow.filters and value_bits[0] == _bits(identity(op, kind), kind)[0] \
            and not count():
        return None
    return value_bits.view(DTYPES[kind])[0].item()


def _programs(plan, backend):
    return [_program(s, backend == "ref") for s in plan.sources]


def execute(plan, source, backend="cpu", keep=False):
    """Run every launch of the plan and return the result as a uint32 array.

    `source` is the input as a uint32 array, or what _upload() stored on the card. With
    `keep` the result stays on the card and comes back stored the same way.
    """
    if backend not in BACKENDS:
        raise BlockError(f"backend must be one of {BACKENDS}")
    programs = _programs(plan, backend)
    if backend in ("ref", "cpu"):
        return _execute_host(plan, programs, source, backend)
    if isinstance(source, np.ndarray):
        source = _upload(_device(backend), source)
    device = source.device
    with device.session():
        run = DeviceRun(device, plan, programs, source.buffer)
        try:
            run.run()
            size = run.size(plan.result)
            if keep:
                return _Stored(device, run.take(plan.result), size)
            return device.download(run.buffer(plan.result), size) if size else np.empty(0, np.uint32)
        finally:
            run.free()


def _execute_host(plan, programs, data_bits, backend):
    from .cpu_ref import run as python_run
    from .rust_core import run as rust_run
    buffers = [np.array(init, np.uint32) if init is not None else np.zeros(size, np.uint32)
               for size, init in plan.buffers]
    buffers[0] = np.array(data_bits, np.uint32)
    for kernel, threads, scalars, arrays, out in plan.steps:
        args = [buffers[a] for a in arrays]
        if backend == "ref":
            result = python_run(programs[kernel], threads, scalars, args)
        else:
            result = rust_run(programs[kernel], threads, scalars, args, backend="cpu")
        buffers[out][:threads] = result
    result = buffers[plan.result]
    return result if plan.count is None else result[:int(buffers[plan.count][0])]


# ---- arrays on the card ----------------------------------------------------------------
class _Stored:
    """A buffer on the card (None when empty), released with the last reference to it."""

    def __init__(self, device, buffer, size):
        self.device, self.buffer, self.size = device, buffer, size

    def __del__(self):
        if self.buffer is not None:
            with self.device.lock:
                self.device.free(self.buffer)


def _upload(device, bits):
    with device.lock:
        return _Stored(device, device.alloc(bits.size, bits) if bits.size else None, bits.size)


class DeviceArray(NDArrayOperatorsMixin):
    """A one-dimensional array on the card, made by put(), scan() or collect().

    A small table result (synbit/tables.py) may still be in host memory: it is sent to the
    card only when a kernel needs it.

    It is copied back only when read (`get()`, np.asarray, indexing, arithmetic). The card
    memory is released with the last reference, or at `free()` / the end of a `with` block.
    """

    def __init__(self, device, dtype, stored=None, pending=None, host=None):
        self.device, self.dtype = device, dtype
        self._stored = stored
        self._host = host                # values computed on the host, not yet (only) on the card
        self._pending = pending          # (flow, input, chunk) of a collect that has not run

    @property
    def backend(self):
        return self.device.backend

    def _materialize(self):
        """What is stored on the card, running the pending collect first."""
        with self.device.lock:
            if self._pending:
                flow, source, chunk = self._pending
                self._stored = execute(collect_plan(flow, source.size, chunk), source,
                                       self.backend, keep=True)
                self._pending = None
            if self._stored is None and self._host is not None:
                self._stored = _upload(self.device, self._host.view(np.uint32))
            if self._stored is None:
                raise BlockError("the array has been freed")
            return self._stored

    @property
    def size(self):
        return len(self)

    def __len__(self):
        if self._host is not None:
            return self._host.size
        pending = self._pending
        if pending and not pending[0].filters:
            return pending[1].size       # a map keeps the length: nothing has to run
        return self._materialize().size

    def get(self):
        """Copy the values back to the host."""
        if self._host is not None:
            return self._host.copy()
        stored = self._materialize()
        if not stored.size:
            return np.empty(0, DTYPES[self.dtype])
        with self.device.lock:
            return self.device.download(stored.buffer, stored.size).view(DTYPES[self.dtype])

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("an array on the card can only be copied back")
        values = self.get()
        return values if dtype is None else values.astype(dtype)

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        inputs = [x.get() if isinstance(x, DeviceArray) else x for x in inputs]
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __getitem__(self, key):
        return self.get()[key]

    def __iter__(self):
        return iter(self.get())

    def free(self):
        self._stored = self._pending = self._host = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.free()


def put(data, backend="gpu", dtype=None):
    """Leave a one-dimensional array on the card ("gpu": CUDA, "vulkan")."""
    array = np.asarray(data, DTYPES[dtype] if dtype else None)
    kind = next((name for name, t in DTYPES.items() if array.dtype == t), None)
    if kind is None or array.ndim != 1:
        raise BlockError(f"put takes a one-dimensional i32, u32 or f32 array, not {array.dtype}")
    device = _device(backend)
    return DeviceArray(device, kind, _upload(device, np.ascontiguousarray(array).view(np.uint32)))


class DeviceRun:
    """One plan over an input on the card. Buffers are made when first needed and kept, so
    `run()` can be repeated (and timed) before `free()`."""

    def __init__(self, device, plan, programs, data):
        self.device, self.plan, self.programs = device, plan, programs
        self.held = {0: data}
        self.kept = None

    def size(self, number):
        if number != self.plan.result or self.plan.count is None:
            return self.plan.buffers[number][0]
        if self.kept is None:
            self.device.check()
            self.kept = int(self.device.download(self.held[self.plan.count], 1)[0])
        return self.kept

    def buffer(self, number):
        if number not in self.held:
            init = self.plan.buffers[number][1]
            self.held[number] = self.device.alloc(self.size(number), init)
        return self.held[number]

    def run(self, inside=False):
        """Launch every step and wait for faults. `inside` another sequence of launches
        neither: its owner reads the faults of all of them once."""
        self.kept = None
        if not inside:
            self.device.begin()
        for kernel, threads, scalars, arrays, out in self.plan.steps:
            if self.plan.result in arrays and not self.size(self.plan.result):
                continue                 # nothing was kept, so there is nothing to place
            args = [(self.buffer(a), self.size(a)) for a in arrays]
            if out not in self.held:
                self.held[out] = self.device.output(self.size(out))
            self.device.launch(self.plan.sources[kernel], self.programs[kernel], threads, scalars,
                               args, self.held[out])
        if not inside:
            self.device.check()

    def take(self, number):
        """Hand a buffer over to the caller: free() will leave it alone."""
        return self.held.pop(number, None)

    def free(self):
        for number, buffer in list(self.held.items()):
            if number:                   # the input belongs to the caller
                self.device.free(buffer)
                del self.held[number]


_LANE_SPARE_BYTES = 64 << 20     # buffers one lane keeps for its next run (freeing waits for every stream)


class _Lane:
    """The queue (stream) of one run on a CUDA card, with the argument blocks of its own
    launches. Runs on different lanes overlap on the card."""

    def __init__(self, stream):
        self.stream = stream
        self.runners = {}                # kernel source -> Runner forked for this stream
        self.pending = []
        self.spare, self.spare_bytes = {}, 0   # bytes -> buffers ready for reuse

    def take(self, nbytes):
        buffers = self.spare.get(max(nbytes, 4))
        if not buffers:
            return None
        self.spare_bytes -= buffers[-1].nbytes
        return buffers.pop().zero(self.stream)   # new memory was zeroed on the host, so is this

    def give(self, buffer):
        """Keep the buffer for this lane's next run; False when it is over the limit."""
        if self.spare_bytes + buffer.nbytes > _LANE_SPARE_BYTES:
            return False
        self.spare.setdefault(buffer.nbytes, []).append(buffer)
        self.spare_bytes += buffer.nbytes
        return True


class _Cuda:
    """Runs from `session()` use a lane of their own, so threads do not wait for each other's
    kernels. Everything else (put, get, the table kernels) shares the default queue under `lock`."""
    backend = "gpu"
    stream = None

    def __init__(self, index=0):
        from .agent import _Device       # one CUDA context, usable from any thread
        self.shared = _Device(0, 0.0, index=index)    # blocks own their buffers: nothing is cached there
        self.lock = self.shared.lock
        self.runners, self.pending = {}, []
        self._lanes, self._guard, self._local = [], threading.Lock(), threading.local()

    @contextmanager
    def session(self):
        """One run on a lane of its own; a run started inside another one shares its lane."""
        if getattr(self._local, "lane", None) is not None:
            yield
            return
        with self._guard:
            lane = self._lanes.pop() if self._lanes else None
        if lane is None:
            self.shared.bind()
            lane = _Lane(self.shared.gpu.stream())
        self._local.lane = lane
        try:
            yield
        finally:
            self._local.lane = None
            with self._guard:
                self._lanes.append(lane)

    def _scope(self):
        return getattr(self._local, "lane", None) or self

    def alloc(self, words, init=None):
        self.shared.bind()
        lane = getattr(self._local, "lane", None)
        buffer = lane.take(4 * words) if lane else None
        buffer = buffer or self.shared.gpu.alloc(4 * words)
        if init is None:
            return buffer
        return buffer.upload(init) if lane is None else buffer.upload_in_order(init, lane.stream)

    output = alloc

    def launch(self, source, program, threads, scalars, arrays, out):
        self.shared.bind()
        scope = self._scope()
        runner = scope.runners.get(source)
        if runner is None:
            runner = scope.runners[source] = self._runner(source, program, scope)
        if runner not in scope.pending:
            runner.reset_status()
            scope.pending.append(runner)
        runner.launch(threads, out, scalars, arrays)

    def _runner(self, source, program, scope):
        from .backends import Runner
        with self._guard:
            master = self.runners.get(source)
            if master is None:
                master = self.runners[source] = Runner(self.shared.gpu, program, "rust")
        return master if scope is self else master.fork(scope.stream)

    def begin(self):
        self._scope().pending = []       # forget launches of a run that did not finish

    def check(self):
        """Wait for the launches and raise the first fault."""
        self.shared.bind()
        scope = self._scope()
        pending, scope.pending = scope.pending, []
        for runner in pending:
            runner.check()

    def download(self, buffer, words):
        self.shared.bind()
        return buffer.download(words, stream=self._scope().stream)

    def free(self, buffer):
        self.shared.bind()
        lane = getattr(self._local, "lane", None)
        if lane is None or not lane.give(buffer):
            buffer.free()


class _Vulkan:
    backend = "vulkan"

    def __init__(self, index=0):
        from .agent import _VulkanDevice
        self.shared = _VulkanDevice(0, 0.0, index=index)
        self.lock = self.shared.lock
        self._keys = {}                  # kernel source -> key of its program
        self._built = set()              # keys whose pipeline the device already holds

    def session(self):
        """One run: Vulkan runs take turns (one queue, one recorded batch of launches)."""
        return self.lock

    def _call(self, op, data=None, **args):
        from .rust_core import RustError
        try:
            return self.shared.call(op, data, **args)
        except RustError as error:
            raise BlockError(f"vulkan: {error}") from error

    def alloc(self, words, init=None):
        number = self.shared._new(4 * words)
        if init is None:
            self._call("alloc", id=number, words=words)
        else:
            self._call("upload", init, id=number)
        return number

    def output(self, words):
        return self.shared._new(4 * words)   # a fresh id; the launch makes the array itself

    def launch(self, source, program, threads, scalars, arrays, out):
        bits = [int(_bits(v, t)[0]) for t, v in zip(program.scalars, scalars)]
        key = self._keys.get(source)
        if key is None:
            from .agent import _program_hash
            key = self._keys[source] = int(_program_hash(program)[:13], 16)
        args = dict(key=key, n=threads, scalars=bits, arrays=[buffer for buffer, _ in arrays], out=out,
                    defer=True)    # sent with the launches after it, at the next check or read
        if key in self._built:
            # the device keeps the kernel: sending the program again costs more than a small kernel
            try:
                return self._call("run", **args)
            except BlockError as error:
                if "unknown kernel" not in str(error):
                    raise
                self._built.discard(key)
        self._call("run", program=asdict(program), **args)
        self._built.add(key)

    def begin(self):
        self._call("begin")              # forget the faults of a run that already failed

    def check(self):
        self._call("flush")              # send the recorded launches, wait, raise the first fault

    def download(self, buffer, words):
        result = np.empty(words, np.uint32)
        self._call("download", result, id=buffer)
        return result

    def free(self, buffer):
        self._call("free", id=buffer)


@lru_cache(maxsize=None)
def _open_card(backend, index):
    kinds = {"gpu": _Cuda, "vulkan": _Vulkan}
    if backend not in kinds:
        raise BlockError(f"only {tuple(kinds)} keep arrays on a card")
    return kinds[backend](index)


def _device(backend, index=0):
    """The one object per card that blocks run on."""
    return _open_card(backend, index)

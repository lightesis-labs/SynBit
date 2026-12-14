"""A NumPy-like layer over the agent Session: one-dimensional i32 / u32 / f32 / bool arrays.

    import synbit.array as sb
    x = sb.array([1.0, 2.0, 3.0])
    y = sb.where(x > 1.5, x * 2 + 1, 0.0)        # nothing has run yet
    print(y.sum(), np.asarray(y))                 # one fused kernel, checked against the CPU reference

Arrays are immutable values. Element-wise expressions are lazy: they are recorded as a graph
and compiled into ONE kernel when a value is needed (reduction, indexing, np.asarray, print).
Data lives in the Session as content-hashed handles, so the card keeps it between calls
(backend "gpu" = CUDA, "vulkan"), and a handle is freed with the last array that names it.
The differences from NumPy that matter (types, no broadcasting, float sums) are in docs/ARRAY.md.
"""
import builtins
import collections
from concurrent.futures import ThreadPoolExecutor
import functools
import operator
import threading

import numpy as np

from . import card_order, tables
from .agent import REDUCE_LEVELS, Failure, Session, pairwise_fold
from .multi import _default_devices, listed_devices

KINDS = ("i32", "u32", "f32", "bool")
NUMPY = {"i32": np.int32, "u32": np.uint32, "f32": np.float32, "bool": np.bool_}
STORED = {"i32": "i32", "u32": "u32", "f32": "f32", "bool": "i32"}   # how the Session holds it
PARAM = {"i32": "i32s", "u32": "u32s", "f32": "f32s", "bool": "i32s"}
SCALAR = {"i32": "i32", "u32": "u32", "f32": "f32", "bool": "i32"}
SPELLING = {"i32": "i32", "int32": "i32", "u32": "u32", "uint32": "u32", "f32": "f32",
            "float32": "f32", "bool": "bool", "bool_": "bool"}
MAX_FUSED_OPS = 24      # longer chains are cut: the first part runs, the rest reads its result
INT32 = np.iinfo(np.int32)
UINT32 = np.iinfo(np.uint32)

# symbol, kinds it accepts. Comparisons give bool; shifts and bit operations never touch f32.
ARITHMETIC = {"add": "+", "sub": "-", "mul": "*"}
NUMERIC = ("i32", "u32", "f32")
INTEGER = ("i32", "u32")
BITWISE = {"and": "&", "or": "|", "xor": "^"}
SHIFTS = {"lshift": "<<", "rshift": ">>"}
COMPARE = {"eq": "==", "ne": "!=", "lt": "<", "le": "<=", "gt": ">", "ge": ">="}


class SynbitError(RuntimeError):
    """The Session refused or failed a request: `stage` says where (compile, run, verify)."""

    def __init__(self, failure):
        super().__init__(f"{failure.stage}: {failure.err}")
        self.stage, self.err, self.details = failure.stage, failure.err, failure.details


# ---- context ----------------------------------------------------------------------------
def devices(backend="gpu"):
    """Available devices for `backend`: list of {"name", "kind"} dicts."""
    if backend == "cpu":
        return [{"name": "cpu", "kind": "cpu"}]
    if backend in ("gpu", "vulkan"):
        return listed_devices(backend)
    raise ValueError(f"backend must be 'cpu', 'gpu', or 'vulkan', got {backend!r}")


def _shard_spans(n, num_cards, min_part):
    """Power-of-two aligned [lo, hi) spans for multi-card runs, or [] when not worth splitting."""
    if num_cards < 2 or n < min_part * num_cards:
        return []
    target = builtins.max(min_part, n // (num_cards * 2))
    shift = builtins.max(1, (target - 1).bit_length())
    part = 1 << shift
    if part >= n:
        part >>= 1
    return [(lo, builtins.min(lo + part, n)) for lo in range(0, n, part)] if part >= 1 and n > part else []


class Context:
    """A Session plus the backend and verification mode every array of this context uses.

    verify: True replays a sample of every kernel on the CPU reference, "full" replays all of
    it, False trusts the backend (see docs/AGENT_SPEC.md).

    Threads may share a context; their calls run one at a time (separate contexts do not wait).
    Pass `device` to pick one card, or `devices=[...]` / `"all"` to split large arrays across cards.
    """

    def __init__(self, backend="cpu", verify=True, session=None, device=0, devices=None,
                 min_part=1 << 18, **session_options):
        if min_part < 1:
            raise ValueError("min_part must be >= 1")
        self.backend, self.verify = backend, verify
        self._min_part = int(min_part)
        self._cards = None
        self._pool = None
        self._launches = 0
        self._thread_gen = None
        self._closed = False
        self._refs = {}                # handle -> arrays holding it
        # Held from the request that makes a handle until its reference is counted, so another
        # thread cannot free equal content (same handle) in between.
        self._lock = threading.RLock()
        # Handles whose arrays died. __del__ only appends here: it can run inside any allocation,
        # also while the Session holds its own locks, so it must not call into the Session.
        self._dropped = collections.deque()

        if devices is not None:
            if session is not None:
                raise ValueError("cannot pass a session when specifying multiple devices")
            if devices == "all":
                if backend == "cpu":
                    picked = [0]
                else:
                    found = listed_devices(backend)
                    picked = _default_devices(found)
                    if not picked:
                        raise SynbitError(Failure("request", f"no {backend} device found"))
            else:
                picked = list(devices)
                if not picked:
                    raise ValueError("devices must not be empty")
                for idx in picked:
                    if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)) or idx < 0:
                        raise ValueError(f"invalid device index {idx!r}")
                picked = [int(idx) for idx in picked]
                if backend in ("gpu", "vulkan"):
                    found = listed_devices(backend)
                    for idx in picked:
                        if idx >= len(found):
                            raise SynbitError(Failure("request", f"no {backend} card {idx}: {len(found)} listed"))
            if len(picked) == 1:
                device = picked[0]
            else:
                self.devices = tuple(picked)
                with ThreadPoolExecutor(1) as setup:
                    self._cards = setup.submit(
                        lambda: [Context(backend, verify=verify, device=0 if backend == "cpu" else idx,
                                         **session_options) for idx in picked]
                    ).result()
                self._pool = ThreadPoolExecutor(max_workers=len(self._cards), thread_name_prefix="synbit-multi")
                self.session = self._cards[0].session
                self._owns = True
                return

        self.devices = (int(device),)
        self.session = session or Session(device=device, **session_options)
        self._owns = session is None

    @property
    def launches(self):
        if self._cards is not None:
            return builtins.sum(card.launches for card in self._cards)
        return self._launches

    @launches.setter
    def launches(self, value):
        self._launches = value

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Give back every handle; arrays of this context cannot be read afterwards."""
        gen = self._thread_gen
        with self._lock:
            self._closed = True
            if self._cards is not None:
                pool, self._pool = self._pool, None
                cards, self._cards = self._cards, None
            else:
                pool, cards = None, None
                if self._owns:
                    self.session.close()
            self._refs.clear()
            self._dropped.clear()
        if pool is not None:
            pool.shutdown(wait=True)
        if cards is not None:
            for card in cards:
                card.close()
        if gen is not None:
            _close_thread_generation(gen, exclude=self)

    def usage(self):
        if self._cards is not None:
            totals = {"ram": 0, "values": 0, "files": 0, "remote": 0, "disk": 0, "cached": 0, "verified": 0}
            per_card = []
            for card in self._cards:
                u = card.usage()
                per_card.append(u)
                for key in totals:
                    totals[key] += u.get(key, 0)
            totals["cards"] = per_card
            return totals
        with self._lock:
            self._collect()
        return self.session.usage()

    # ---- handles ---------------------------------------------------------------------
    def _call(self, request, *args):
        """Run a Session method; a refusal, by exception or by an {"ok": False} reply, is a SynbitError."""
        if self._closed:
            raise SynbitError(Failure("request", "context is closed"))
        try:
            result = request(*args)
        except Failure as failure:
            raise SynbitError(failure) from failure
        if isinstance(result, dict) and result.get("ok") is False:
            raise SynbitError(Failure(result["stage"], result["err"], result.get("line"), result))
        return result

    def _produce(self, pick, request, *args):
        """Run a request that stores an array and take a reference to the handle `pick` chooses
        from its reply. Returns (reference, reply)."""
        with self._lock:
            self._collect()
            reply = self._call(request, *args)
            handle = pick(reply)
            self._refs[handle] = self._refs.get(handle, 0) + 1
            return _Held(self, handle), reply

    def _produce_many(self, pick_many, request, *args):
        """Run a request storing several arrays and take a reference to each handle."""
        with self._lock:
            self._collect()
            reply = self._call(request, *args)
            handles = list(pick_many(reply))
            for handle in handles:
                self._refs[handle] = self._refs.get(handle, 0) + 1
            return [_Held(self, handle) for handle in handles], reply

    def _collect(self):
        """Called under the lock: free the handles whose last array died. A Session passed in by
        the caller keeps them, since the caller may hold the same content."""
        unused = []
        while self._dropped:
            handle = self._dropped.popleft()
            left = self._refs.get(handle, 0) - 1
            if left > 0:
                self._refs[handle] = left
            elif self._refs.pop(handle, None) is not None:
                unused.append(handle)
        if unused and self._owns and not self._closed:
            self.session.free(unused)

    def _put(self, values, kind):
        held, stored = self._produce(lambda r: r["h"], self.session.put, values, STORED[kind])
        return Array._leaf(self, kind, held, int(stored["n"]))

    def _blank(self, n, kind):
        """An array of zeros for a kernel to write into; nothing is uploaded or downloaded."""
        held = self._produce(lambda r: r["h"], self.session.blank, n, STORED[kind])[0]
        return Array._leaf(self, kind, held, n)

    def _run(self, src, n, args, pick=lambda reply: reply["out"]):
        """One kernel; the reference to the array it made (by default its return values)."""
        self.launches += 1
        return self._produce(pick, self.session.run, src, n, args, self.backend, self.verify, False)[0]

    def _run_many(self, src, n, args, pick_many):
        """One kernel writing several arrays; references to each output handle."""
        self.launches += 1
        return self._produce_many(pick_many, self.session.run, src, n, args, self.backend, self.verify, False)[0]

    def eval(self, *arrays):
        """Evaluate one or more arrays, fusing independent pending expressions into one kernel."""
        if not arrays:
            return ()
        for item in arrays:
            if not isinstance(item, Array):
                raise TypeError(f"eval expected Array, got {type(item).__name__}")
            item._same_context(self)
        if len(arrays) == 1:
            arrays[0].eval()
            return arrays[0]
        seen, pending = set(), []
        for item in arrays:
            if id(item) not in seen:
                seen.add(id(item))
                pending.append(item)
        with self._lock:
            _eval_many(self, pending)
        return arrays

    # ---- creation --------------------------------------------------------------------
    def asarray(self, data, dtype=None):
        """An Array from a list, a NumPy array or an Array.

        Without `dtype`: bool stays bool, integers become i32 (u32 when they only fit that),
        every float type becomes f32. With `dtype` the values must fit, or OverflowError.
        """
        if isinstance(data, Array):
            data._same_context(self)
            return data if dtype is None else data.astype(dtype)
        values = np.asarray(data)
        if values.ndim != 1:
            raise ValueError(f"only one-dimensional arrays are supported, got {values.ndim} dimensions")
        kind = kind_of(dtype) if dtype is not None else _infer(values)
        converted = _convert(values, kind)
        if self._cards is not None:
            if self._closed:
                raise SynbitError(Failure("request", "context is closed"))
            spans = _shard_spans(int(converted.size), len(self._cards), self._min_part)
            if spans:
                shards = self._map_cards(
                    [(i, lo, hi) for i, (lo, hi) in enumerate(spans)],
                    lambda card, item: card.asarray(converted[item[1]:item[2]], kind),
                )
                return Array._sharded(self, kind, int(converted.size), spans, shards)
            return Array._on_primary(self, self._cards[0]._put(converted, kind))
        return self._put(converted, kind)

    def _map_cards(self, items, fn):
        """Run fn(card, item) across self._cards in parallel, preserving order and raising on first error."""
        if self._closed:
            raise SynbitError(Failure("request", "context is closed"))
        num_cards = len(self._cards)
        futures = [self._pool.submit(fn, self._cards[i % num_cards], item) for i, item in enumerate(items)]
        return [f.result() for f in futures]

    def arange(self, start, stop=None, step=1, dtype="i32"):
        if stop is None:
            start, stop = 0, start
        kind = kind_of(dtype)
        if kind not in INTEGER or builtins.any(not isinstance(v, (int, np.integer)) for v in (start, stop, step)):
            raise TypeError("arange takes integer bounds and an i32 or u32 dtype; use .astype('f32') for floats")
        if step == 0:
            raise ValueError("arange step cannot be zero")
        n = builtins.max(0, -(-(stop - start) // step))
        if n and not (_fits(start, kind) and _fits(start + (n - 1) * step, kind)):
            raise OverflowError(f"arange values do not fit {kind}")
        return Array._new(self, "iota", (int(start), int(step)), kind, n)

    def full(self, n, value, dtype=None):
        kind = kind_of(dtype) if dtype is not None else _scalar_kind(value)
        if n < 0:
            raise ValueError("negative dimensions are not allowed")
        return Array._new(self, "full", (_scalar(value, kind),), kind, int(n))

    array = asarray

    def zeros(self, n, dtype="f32"):
        return self.full(n, False if kind_of(dtype) == "bool" else 0, dtype)

    def ones(self, n, dtype="f32"):
        return self.full(n, True if kind_of(dtype) == "bool" else 1, dtype)


class _Held:
    """One reference to a Session handle; the handle is freed with the last one."""

    def __init__(self, context, handle):
        self.context, self.handle = context, handle

    def __del__(self):
        self.context._dropped.append(self.handle)


_default = None
_default_lock = threading.Lock()
_default_spec = None
_default_gen = 0
_thread_local = threading.local()
_thread_contexts = []


def _close_thread_generation(gen, exclude=None):
    with _default_lock:
        stay = []
        to_close = []
        for c_gen, ctx in _thread_contexts:
            if c_gen == gen:
                if ctx is not exclude and not ctx._closed:
                    to_close.append(ctx)
            elif not ctx._closed:
                stay.append((c_gen, ctx))
        _thread_contexts[:] = stay
    for ctx in to_close:
        ctx.close()


def context():
    """The context the module-level functions use (a CPU one until `use` says otherwise)."""
    global _default
    with _default_lock:
        spec = _default_spec
        gen = _default_gen
        if spec is None:
            if _default is None or _default._closed:
                _default = Context()
            return _default
    ctx = getattr(_thread_local, "ctx", None)
    ctx_gen = getattr(_thread_local, "gen", None)
    if ctx is not None and ctx_gen == gen and not ctx._closed:
        return ctx
    backend, verify, device, devices, min_part, session_options = spec
    ctx = Context(backend, verify=verify, device=device, devices=devices,
                  min_part=min_part, **session_options)
    ctx._thread_gen = gen
    with _default_lock:
        if _default_gen != gen:
            ctx.close()
            return context()
        _thread_contexts.append((gen, ctx))
    _thread_local.ctx = ctx
    _thread_local.gen = gen
    return ctx


def use(backend="cpu", verify=True, per_thread=False, device=0, devices=None,
        min_part=1 << 18, **session_options):
    """Replace the default context; the previous one is closed. Returns the new one.

    per_thread=True gives each thread its own Context (and Session/stream) lazily when it calls
    module-level functions, so threads run truly in parallel without sharing locks.
    """
    global _default, _default_spec, _default_gen
    with _default_lock:
        old_default, _default = _default, None
        old_contexts, _thread_contexts[:] = list(_thread_contexts), []
        _default_gen += 1
        gen = _default_gen
        if per_thread:
            _default_spec = (backend, verify, device, devices, min_part, session_options)
        else:
            _default_spec = None
            _default = Context(backend, verify=verify, device=device, devices=devices,
                               min_part=min_part, **session_options)
            new_ctx = _default
    if old_default is not None:
        old_default.close()
    for _, ctx in old_contexts:
        if not ctx._closed:
            ctx.close()
    if not per_thread:
        return new_ctx
    return context()


# ---- types -------------------------------------------------------------------------------
def kind_of(dtype):
    """'i32' | 'u32' | 'f32' | 'bool' for a name, a NumPy dtype or a Python type."""
    if dtype is bool:
        return "bool"
    if dtype is int:
        return "i32"
    if dtype is float:
        return "f32"
    name = SPELLING.get(getattr(dtype, "__name__", None) or str(dtype))
    if name is None:
        try:
            name = SPELLING.get(np.dtype(dtype).name)
        except TypeError:
            name = None
    if name is None:
        raise TypeError(f"unsupported dtype {dtype!r}: use int32, uint32, float32 or bool (i32, u32, f32)")
    return name


def _fits(value, kind):
    low, high = (INT32.min, INT32.max) if kind == "i32" else (0, UINT32.max)
    return low <= value <= high


def _infer(values):
    if values.dtype == np.bool_:
        return "bool"
    if values.dtype.kind in "iu":
        if not values.size or (values.min() >= INT32.min and values.max() <= INT32.max):
            return "i32"
        if values.min() >= 0 and values.max() <= UINT32.max:
            return "u32"
        raise OverflowError("integers do not fit i32 or u32; give dtype= or reduce them first")
    if values.dtype.kind == "f":
        return "f32"
    raise TypeError(f"unsupported element type {values.dtype}")


def _convert(values, kind):
    """The values as the NumPy type of `kind`; integers that do not fit are an error."""
    if kind in INTEGER and values.dtype.kind in "iu" and values.size \
            and not (_fits(values.min(), kind) and _fits(values.max(), kind)):
        raise OverflowError(f"values do not fit {kind}")
    if kind in INTEGER and values.dtype.kind == "f" and values.size:
        if not np.isfinite(values).all():
            raise ValueError(f"cannot convert NaN or infinity to {kind}")
        whole = np.trunc(values)
        if not (_fits(float(whole.min()), kind) and _fits(float(whole.max()), kind)):
            raise OverflowError(f"values do not fit {kind}")
    if kind == "bool":
        return values.astype(np.bool_)
    return values.astype(NUMPY[kind])


class _Scalar:
    """A Python number meant for a kernel parameter (never a node of its own)."""

    def __init__(self, value, kind):
        self.value, self.kind = value, kind


def _scalar_kind(value):
    if isinstance(value, (bool, np.bool_)):
        return "bool"
    if isinstance(value, (int, np.integer)):
        return "i32" if _fits(value, "i32") else "u32"
    if isinstance(value, (float, np.floating)):
        return "f32"
    raise TypeError(f"expected a number, got {type(value).__name__}")


def _scalar(value, kind):
    """`value` as a parameter of `kind` (NumPy's rule for a Python scalar next to an array)."""
    own = _scalar_kind(value)
    if kind == "bool":
        if own != "bool":
            raise TypeError("bool arrays combine with bool values; convert with astype first")
        return _Scalar(int(value), kind)
    if own == "bool":
        value, own = int(value), "i32"
    if own == "f32" and kind != "f32":
        raise TypeError(f"a float does not fit {kind} arrays: convert with astype('f32') first")
    if kind == "f32":
        return _Scalar(float(value), kind)
    if not _fits(int(value), kind):
        raise OverflowError(f"{value} does not fit {kind}")
    return _Scalar(int(value), kind)


# ---- the array ---------------------------------------------------------------------------
def _locked(method):
    """Evaluation rewrites a lazy array in place, so threads sharing one take turns."""
    @functools.wraps(method)
    def guarded(self, *args):
        with self._ctx._lock:
            return method(self, *args)
    return guarded


def _whole_array(method):
    """Accept the arguments np.sum(a), np.max(a) ... pass along, when they mean the whole array."""
    @functools.wraps(method)
    def reduction(self, axis=None, dtype=None, out=None):
        if axis not in (None, 0, -1) or dtype is not None or out is not None:
            raise TypeError(f"{method.__name__} takes the whole one-dimensional array: no dtype or out")
        return method(self)
    return reduction


class Array:
    """A one-dimensional array. Operators build a graph; reading a value runs it."""

    __array_priority__ = 1000
    __array_ufunc__ = None          # NumPy operators defer to ours instead of converting
    __hash__ = None

    def __init__(self, *_):
        raise TypeError("make arrays with synbit.array.array(), arange(), zeros() ...")

    @classmethod
    def _new(cls, ctx, op, args, kind, n):
        """A node. Children that are still lazy count towards MAX_FUSED_OPS: past it they run
        first, so a kernel stays small and a long chain never recurses deep."""
        self = object.__new__(cls)
        self._ctx, self._op, self._args, self._kind, self._n = ctx, op, args, kind, n
        self._held, self._start, self._step, self._size = None, 0, 1, 0
        self._shards = None
        children = [a for a in args if isinstance(a, Array)]
        self._cost = 1 + builtins.sum(c._cost for c in children)
        if self._cost > MAX_FUSED_OPS:
            for child in children:
                child._eval()
            self._cost = 1
        return self

    @classmethod
    def _leaf(cls, ctx, kind, held, n, start=0, step=1, size=None):
        self = object.__new__(cls)
        self._ctx, self._op, self._args, self._kind, self._n = ctx, "leaf", (), kind, n
        self._held, self._start, self._step, self._size = held, start, step, n if size is None else size
        self._shards = None
        self._cost = 0
        return self

    @classmethod
    def _sharded(cls, ctx, kind, n, spans, shards):
        """An array whose slices live on ctx._cards instead of a single handle."""
        self = object.__new__(cls)
        self._ctx, self._op, self._args, self._kind, self._n = ctx, "sharded", (), kind, n
        self._held, self._start, self._step, self._size = None, 0, 1, n
        self._shards = (tuple(spans), list(shards))
        self._cost = 0
        return self

    @classmethod
    def _on_primary(cls, ctx, card_array):
        """Wrap an Array living on ctx._cards[0] as an Array belonging to multi-card `ctx`."""
        return cls._leaf(ctx, card_array._kind, card_array._held, card_array._n,
                         card_array._start, card_array._step, card_array._size)

    # ---- properties ------------------------------------------------------------------
    @property
    def dtype(self):
        return np.dtype(NUMPY[self._kind])

    @property
    def kind(self):
        return self._kind

    shape = property(lambda self: (self._n,))
    size = property(lambda self: self._n)
    ndim = 1

    def __len__(self):
        return self._n

    def _same_context(self, ctx):
        if self._ctx is not ctx:
            raise ValueError("arrays belong to different contexts")

    # ---- evaluation ------------------------------------------------------------------
    def _primary_ctx(self):
        return self._ctx._cards[0] if self._ctx._cards is not None else self._ctx

    def _is_ready(self):
        return (self._op == "leaf" and self._contiguous()) or self._op == "sharded"

    @_locked
    def _eval(self):
        """Run the graph (once) onto a single handle on the primary context."""
        if self._op == "leaf" and self._contiguous():
            return self._held.handle
        primary = self._primary_ctx()
        if self._op == "sharded":
            spans, shards = self._shards
            parts = self._ctx._map_cards(shards, lambda card, shard: shard.to_numpy())
            values = np.concatenate(parts) if parts else np.empty(0, NUMPY[STORED[self._kind]])
            leaf = primary._put(values, self._kind)
            self._op, self._held, self._start, self._step, self._size, self._cost = (
                "leaf", leaf._held, leaf._start, leaf._step, leaf._size, 0)
            return self._held.handle
        if self._n == 0:
            self._become(primary._put(np.empty(0, NUMPY[STORED[self._kind]]), self._kind))
            return self._held.handle
        if self._ctx._cards is not None:
            _materialize_leaves(self)
        try:
            held = _compute(self, primary)
        except SynbitError as error:
            children = [a for a in self._args if isinstance(a, Array) and a._cost]
            if error.stage != "compile" or not children:
                raise
            for child in children:      # too much for one kernel: run the parts first
                child._eval()
            self._cost = 1
            held = _compute(self, primary)
        self._become(Array._leaf(primary, self._kind, held, self._n))
        return self._held.handle

    def _become(self, leaf):
        self._op, self._args, self._held = "leaf", (), leaf._held
        self._start, self._step, self._size, self._cost = leaf._start, leaf._step, leaf._size, 0

    def _become_sharded(self, spans, shards):
        self._op, self._args, self._held = "sharded", (), None
        self._start, self._step, self._size, self._cost = 0, 1, self._n, 0
        self._shards = (tuple(spans), list(shards))

    def _contiguous(self):
        return self._held is not None and self._start == 0 and self._step == 1 and self._size == self._n

    @_locked
    def eval(self):
        """Run the pending graph now (reading a value does it anyway)."""
        if self._ctx._cards is not None:
            spans = _shard_spans(self._n, len(self._ctx._cards), self._ctx._min_part)
            if spans and not self._is_ready() and _splittable(self):
                _eval_sharded(self._ctx, [self], spans)
                return self
            if self._op == "sharded":
                return self
        self._eval()
        return self

    @_locked
    def to_numpy(self):
        """The values as a NumPy array (a copy)."""
        if self._ctx._cards is not None:
            if self._op == "sharded":
                parts = self._ctx._map_cards(self._shards[1], lambda card, shard: shard.to_numpy())
                return np.concatenate(parts) if parts else np.empty(0, NUMPY[self._kind])
            if self._op != "leaf":
                spans = _shard_spans(self._n, len(self._ctx._cards), self._ctx._min_part)
                if spans and _splittable(self):
                    host_cache = {}
                    groups = _build_shard_graphs(self._ctx, [self], spans, host_cache)
                    parts = self._ctx._map_cards(groups, lambda card, exprs: exprs[0].to_numpy())
                    return np.concatenate(parts) if parts else np.empty(0, NUMPY[self._kind])
        handle = self._eval()
        primary = self._primary_ctx()
        values = primary._call(primary.session.read, handle)
        if not self._contiguous():
            values = values[self._start + self._step * np.arange(self._n)]
        return values.astype(np.bool_) if self._kind == "bool" else np.array(values)

    def __array__(self, dtype=None, copy=None):
        values = self.to_numpy()
        return values if dtype is None else values.astype(dtype)

    def tolist(self):
        return self.to_numpy().tolist()

    def item(self):
        if self._n != 1:
            raise ValueError("item() needs an array with exactly one element")
        return self.to_numpy().item()

    def __iter__(self):
        return iter(self.to_numpy())

    def __bool__(self):
        if self._n != 1:
            raise ValueError("the truth value of an array with several elements is ambiguous: use any() or all()")
        return bool(self.item())

    def __repr__(self):
        return f"synbit.array({np.array2string(self.to_numpy(), separator=', ')}, dtype={self._kind})"

    __str__ = __repr__

    def copy(self):
        return self

    # ---- types -----------------------------------------------------------------------
    def astype(self, dtype):
        kind = kind_of(dtype)
        return self if kind == self._kind else Array._new(self._ctx, "cast", (self,), kind, self._n)

    # ---- operators -------------------------------------------------------------------
    def _operands(self, other, name, reflected):
        """(left, right, kind of the operands) for a binary operator."""
        if isinstance(other, Array):
            other._same_context(self._ctx)
        elif isinstance(other, (list, tuple, np.ndarray)):
            other = self._ctx.asarray(other)
        elif isinstance(other, (bool, int, float, np.bool_, np.integer, np.floating)):
            other = _scalar(other, self._kind)
        else:
            return None
        if isinstance(other, Array):
            if other._kind != self._kind:
                raise TypeError(f"{name} of {self._kind} and {other._kind} arrays: convert one with astype")
            if other._n != self._n:
                raise ValueError(f"shapes ({self._n},) and ({other._n},) differ; only equal lengths or a number combine")
        return (other, self) if reflected else (self, other)

    def _binary(self, name, other, reflected=False):
        pair = self._operands(other, name, reflected)
        if pair is None:
            return NotImplemented
        symbol = {**ARITHMETIC, **BITWISE, **SHIFTS, **COMPARE, "truediv": "/", "floordiv": "//", "mod": "%"}[name]
        allowed = (NUMERIC if name in ARITHMETIC else ("f32",) if name == "truediv"
                   else INTEGER if name in ("floordiv", "mod", *SHIFTS)
                   else INTEGER + ("bool",) if name in BITWISE else KINDS)
        if self._kind not in allowed:
            hint = " (use // for integers, or astype('f32'))" if name == "truediv" and self._kind in INTEGER else ""
            raise TypeError(f"{name} is not defined for {self._kind} arrays{hint}")
        kind = "bool" if name in COMPARE else self._kind
        return Array._new(self._ctx, "bin", (symbol, *pair), kind, self._n)

    def __neg__(self):
        if self._kind == "bool":
            raise TypeError("negation of a bool array: use ~ or astype")
        return Array._new(self._ctx, "neg", (self,), self._kind, self._n)

    def __pos__(self):
        return self

    def __abs__(self):
        if self._kind in ("u32", "bool"):
            return self
        return Array._new(self._ctx, "abs", (self,), self._kind, self._n)

    def __invert__(self):
        if self._kind == "f32":
            raise TypeError("~ is not defined for f32 arrays")
        return Array._new(self._ctx, "invert", (self,), self._kind, self._n)

    def __pow__(self, power):
        if not isinstance(power, (int, np.integer)) or isinstance(power, bool) or not 0 <= power <= 8:
            raise TypeError("only integer powers 0..8 are supported: x ** 2 is x * x")
        if self._kind == "bool":
            raise TypeError("power of a bool array: astype first")
        if power == 0:
            return self._ctx.full(self._n, 1, self._kind)
        result = self
        for _ in range(power - 1):
            result = result * self
        return result

    # ---- indexing --------------------------------------------------------------------
    def __getitem__(self, key):
        if isinstance(key, slice):
            return self._view(key)
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            return self._element(int(key))
        if isinstance(key, list) and not key:
            key = np.empty(0, np.int32)         # NumPy: a[[]] selects nothing
        index = self._ctx.asarray(key)
        if index._n != self._n and index._kind == "bool":
            raise IndexError(f"mask has {index._n} elements, the array {self._n}")
        if index._kind == "bool":
            return _compress(self, index)
        if index._kind == "f32":
            raise IndexError("indices must be integers or a bool mask")
        return Array._new(self._ctx, "gather", (self._flat(), index), self._kind, index._n)

    def __setitem__(self, key, value):
        raise TypeError("arrays are immutable: build a new one, e.g. where(mask, value, a)")

    @_locked
    def _flat(self):
        """This array as a contiguous leaf (what a kernel indexes at random)."""
        self._eval()
        if not self._contiguous():
            primary = self._primary_ctx()
            self._become(primary._put(self.to_numpy(), self._kind))
        return self

    def _view(self, key):
        self._eval()
        start, stop, step = key.indices(self._n)
        n = len(range(start, stop, step))
        return Array._leaf(self._ctx, self._kind, self._held, n,
                           self._start + start * self._step, self._step * step, self._size)

    @_locked
    def _element(self, i):
        if not -self._n <= i < self._n:
            raise IndexError(f"index {i} is out of bounds for an array of {self._n}")
        i %= self._n
        handle = self._eval()
        primary = self._primary_ctx()
        got = primary._call(primary.session.get, handle, self._start + i * self._step, 1)
        return NUMPY[self._kind](float(got["values"][0]) if self._kind == "f32" else got["values"][0])

    # ---- reductions ------------------------------------------------------------------
    @_whole_array
    def sum(self):
        """Sum with 32-bit wrap-around for integers (NumPy widens to 64 bits). Floats add in a
        fixed pairwise order, the same bits on every backend but not NumPy's order."""
        if self._n == 0:
            return NUMPY[self._kind if self._kind != "bool" else "i32"](0)
        return _reduce(self, "add")

    @_whole_array
    def min(self):
        return self._extreme("min")

    @_whole_array
    def max(self):
        return self._extreme("max")

    def _extreme(self, fn):
        if self._n == 0:
            raise ValueError(f"zero-size array to reduction operation {fn}imum which has no identity")
        if self._kind == "f32" and _count(self != self):
            return np.float32("nan")
        return _reduce(self, fn)

    @_whole_array
    def mean(self):
        if self._kind != "f32":
            raise TypeError("mean needs an f32 array: use astype('f32')")
        if self._n == 0:
            return np.float32("nan")
        return np.float32(self.sum() / np.float32(self._n))

    @_whole_array
    def any(self):
        return np.bool_(self._n > 0 and _reduce(self.astype("bool"), "max") != 0)

    @_whole_array
    def all(self):
        return np.bool_(self._n == 0 or _reduce(self.astype("bool"), "min") != 0)

    @_whole_array
    def argmax(self):
        return self._arg("max")

    @_whole_array
    def argmin(self):
        return self._arg("min")

    def _arg(self, fn):
        if self._n == 0:
            raise ValueError(f"attempt to get arg{fn} of an empty sequence")
        values = self.astype("i32") if self._kind == "bool" else self
        if values._kind == "f32":                    # NumPy: the first NaN wins
            first_nan = (values != values)._first_true()
            if first_nan < self._n:
                return np.int32(first_nan)
        return np.int32((values == values._extreme(fn))._first_true())

    def _first_true(self):
        """Position of the first True of a bool array; its length when there is none."""
        return where(self, self._ctx.arange(self._n), self._n).min()

    def _scan(self, fn, inclusive=True):
        """Running add / min / max; exclusive (add only) starts from 0."""
        ctx = self._ctx
        primary = self._primary_ctx()
        kind = "i32" if self._kind == "bool" else self._kind
        source = self.astype(kind)       # kept alive: its handle is freed with the last array
        if ctx._cards is not None and (fn != "add" or kind != "f32") and inclusive:
            spans = _shard_spans(self._n, len(ctx._cards), ctx._min_part)
            if spans and _splittable(source):
                return _scan_sharded(ctx, source, fn, kind, spans)
        held, _ = primary._produce(lambda r: r["h"], primary.session.scan,
                                   source._eval(), fn, STORED[kind], inclusive, primary.backend)
        primary.launches += 1
        return Array._leaf(ctx, kind, held, self._n)

    @_whole_array
    def cumsum(self):
        return self._scan("add") if self._n else self

    def _running_extreme(self, fn):
        """cummax / cummin with NumPy's NaN rule: from the first NaN on, every value is NaN."""
        if not self._n:
            return self
        result = self._scan(fn)
        if self._kind == "f32":
            first_nan = (self != self)._first_true()
            if first_nan < self._n:
                return where(self._ctx.arange(self._n) >= int(first_nan), np.nan, result)
        return result

    def cummax(self):
        return self._running_extreme("max")

    def cummin(self):
        return self._running_extreme("min")

    # ---- reordering ------------------------------------------------------------------
    def sort(self, descending=False):
        """The values in order (a new array; NumPy's in-place sort does not exist here)."""
        return _tabled(self, tables.sort, self._kind, descending=descending)

    def argsort(self, descending=False):
        return _tabled(self, tables.argsort, "i32", descending=descending)

    def clip(self, low=None, high=None):
        result = self
        if low is not None:
            result = maximum(result, low)
        if high is not None:
            result = minimum(result, high)
        return result


def _install_operators():
    for name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "and", "or", "xor",
                 "lshift", "rshift", "eq", "ne", "lt", "le", "gt", "ge"):
        setattr(Array, f"__{name}__", lambda self, other, _n=name: self._binary(_n, other))
        if name in ARITHMETIC or name in ("truediv", "floordiv", "mod", "and", "or", "xor", "lshift", "rshift"):
            setattr(Array, f"__r{name}__", lambda self, other, _n=name: self._binary(_n, other, True))


_install_operators()


# ---- kernel generation -------------------------------------------------------------------
class _Kernel:
    """Source of the one kernel that computes a graph."""

    def __init__(self):
        self.params, self.args, self.lines = [], [], []
        self.names = {}       # id(node) -> variable
        self.shared = {}      # parameter key -> name
        self.counter = 0
        self.index = "t"      # the element position the lines being written compute
        self.mark = ""        # ends every local name while a template is being written

    def fresh(self, prefix="v"):
        self.counter += 1
        shared = prefix in ("s", "a")       # parameters: one name for the whole kernel
        return f"{prefix}{self.counter}{'' if shared else self.mark}"

    def scalar(self, kind, value):
        key = (kind, value if kind != "f32" else np.float32(value).tobytes())
        if key not in self.shared:
            name = self.fresh("s")
            self.shared[key] = name
            self.params.append(f"{name}: {SCALAR[kind]}")
            self.args.append(value)
        return self.shared[key]

    def array(self, kind, handle):
        key = ("array", handle)
        if key not in self.shared:
            name = self.fresh("a")
            self.shared[key] = name
            self.params.append(f"{name}: {PARAM[kind]}")
            self.args.append(handle)
        return self.shared[key]

    def emit(self, *lines):
        self.lines.extend(lines)

    def operand(self, item):
        return self.scalar(item.kind, item.value) if isinstance(item, _Scalar) else self.value(item)

    def value(self, node):
        name = self.names.get(id(node))
        if name is None:
            name = self.names[id(node)] = self.fresh()
            _EMIT[node._op](self, name, node)
        return name


def _emit_leaf(k, out, node):
    array = k.array(node._kind, node._held.handle)
    if node._start == 0 and node._step == 1:
        k.emit(f"{out} = {array}[{k.index}]")
    else:
        start, step = k.scalar("i32", node._start), k.scalar("i32", node._step)
        k.emit(f"{out} = {array}[{start} + {k.index} * {step}]")


def _emit_iota(k, out, node):
    start, step = node._args
    counted = f"{k.scalar('i32', start)} + {k.index} * {k.scalar('i32', step)}"
    k.emit(f"{out} = u32({counted})" if node._kind == "u32" else f"{out} = {counted}")


def _emit_full(k, out, node):
    k.emit(f"{out} = {k.operand(node._args[0])}")


def _emit_binary(k, out, node):
    symbol, left, right = node._args
    k.emit(f"{out} = {k.operand(left)} {symbol} {k.operand(right)}")


def _emit_neg(k, out, node):
    k.emit(f"{out} = -{k.value(node._args[0])}")


def _emit_invert(k, out, node):
    x = k.value(node._args[0])
    if node._kind == "bool":
        k.emit(f"{out} = {x} ^ 1")
    else:
        k.emit(f"{out} = {x} ^ {k.scalar(node._kind, -1 if node._kind == 'i32' else UINT32.max)}")


def _emit_abs(k, out, node):
    x = k.value(node._args[0])
    if node._kind == "f32":      # 0.0 - x turns -0.0 into 0.0 and keeps NaN
        k.emit(f"{out} = 0.0 - {x}", f"if {x} > 0.0:", f"    {out} = {x}")
    else:
        k.emit(f"{out} = {x}", f"if {out} < 0:", f"    {out} = -{out}")


def _emit_cast(k, out, node):
    source = node._args[0]
    x = k.value(source)
    if node._kind == "bool":
        zero = "0.0" if source._kind == "f32" else "0"
        k.emit(f"{out} = {x} != {zero}")
    elif source._kind == node._kind or (source._kind == "bool" and node._kind == "i32"):
        k.emit(f"{out} = {x}")
    else:
        k.emit(f"{out} = {SCALAR[node._kind]}({x})")


def _emit_where(k, out, node):
    cond, yes, no = (k.operand(a) for a in node._args)
    k.emit(f"{out} = {no}", f"if {cond}:", f"    {out} = {yes}")


def _emit_pick(k, out, node):
    """minimum / maximum with NumPy's NaN rule: a NaN in either argument is the result."""
    better, left, right = node._args
    a, b = k.operand(left), k.operand(right)
    k.emit(f"{out} = {a}", f"if {b} {better} {a}:", f"    {out} = {b}")
    if node._kind == "f32":
        k.emit(f"if {b} != {b}:", f"    {out} = {b}", f"if {a} != {a}:", f"    {out} = {a}")


def _emit_gather(k, out, node):
    source, index = node._args
    array = k.array(source._kind, source._held.handle)
    j = k.fresh("j")
    if index._kind == "i32":
        k.emit(f"{j} = {k.value(index)}", f"if {j} < 0:", f"    {j} = {j} + len({array})")
    else:
        k.emit(f"{j} = i32({k.value(index)})")
    k.emit(f"{out} = {array}[{j}]")


_EMIT = {"leaf": _emit_leaf, "iota": _emit_iota, "full": _emit_full, "bin": _emit_binary,
         "neg": _emit_neg, "invert": _emit_invert, "abs": _emit_abs, "cast": _emit_cast,
         "where": _emit_where, "pick": _emit_pick, "gather": _emit_gather}


def _launch(ctx, kernel, returns, body, result, threads):
    """Run `body` (indented lines) as one kernel returning `result`; the held output."""
    header = ", ".join(["t: index", *kernel.params])
    source = "\n".join([f"def k({header}) -> {returns}:", *body, f"    return {result}\n"])
    return ctx._run(source, threads, kernel.args)


def _materialize_leaves(node):
    """Ensure every sharded leaf under `node` has a handle on its primary context."""
    seen, stack = set(), [node]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if cur._op == "sharded":
            cur._eval()
        for arg in cur._args:
            if isinstance(arg, Array):
                stack.append(arg)


def _splittable(node):
    """True when `node` only performs per-element work, so slicing inputs slices its result."""
    seen, stack = set(), [node]
    while stack:
        cur = stack.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if cur._op == "gather":
            return False
        if cur._op == "leaf" and not cur._contiguous():
            return False
        for arg in cur._args:
            if isinstance(arg, Array):
                stack.append(arg)
    return True


def _build_shard_graphs(ctx, nodes, spans, host_cache):
    """Build per-card sub-graphs for each span in `spans`. Returns one list of Arrays per span."""
    num_cards = len(ctx._cards)
    spans_key = tuple(spans)
    per_span = [[] for _ in spans]
    memos = [{} for _ in spans]

    def host_of(leaf):
        key = id(leaf)
        if key not in host_cache:
            host_cache[key] = leaf.to_numpy()
        return host_cache[key]

    def clone(node, span_idx, card_ctx, lo, hi, memo):
        key = id(node)
        if key in memo:
            return memo[key]
        if node._op == "sharded" and node._shards[0] == spans_key:
            out = node._shards[1][span_idx]
        elif node._op in ("leaf", "sharded"):
            out = card_ctx.asarray(host_of(node)[lo:hi], node._kind)
        elif node._op == "iota":
            start, step = node._args
            out = Array._new(card_ctx, "iota", (start + lo * step, step), node._kind, hi - lo)
        elif node._op == "full":
            out = Array._new(card_ctx, "full", node._args, node._kind, hi - lo)
        else:
            args = tuple(clone(a, span_idx, card_ctx, lo, hi, memo) if isinstance(a, Array) else a
                         for a in node._args)
            out = Array._new(card_ctx, node._op, args, node._kind, hi - lo)
        memo[key] = out
        return out

    for span_idx, (lo, hi) in enumerate(spans):
        card_ctx = ctx._cards[span_idx % num_cards]
        memo = memos[span_idx]
        for node in nodes:
            per_span[span_idx].append(clone(node, span_idx, card_ctx, lo, hi, memo))
    return per_span


def _eval_sharded(ctx, nodes, spans):
    """Evaluate `nodes` across `ctx._cards` in parallel, keeping shards resident on the cards."""
    host_cache = {}
    groups = _build_shard_graphs(ctx, nodes, spans, host_cache)
    ran = ctx._map_cards(groups, lambda card, exprs: list(card.eval(*exprs)) if len(exprs) > 1 else [exprs[0].eval()])
    for idx, node in enumerate(nodes):
        node._become_sharded(spans, [row[idx] for row in ran])


def _scan_sharded(ctx, source, fn, kind, spans):
    """Running add / min / max across cards with exact prefix offsets between shards."""
    host_cache = {}
    groups = _build_shard_graphs(ctx, [source], spans, host_cache)

    def scan_part(card, exprs):
        part = exprs[0]._scan(fn, inclusive=True)
        return part, part[-1]

    scanned = ctx._map_cards(groups, scan_part)
    parts = [p for p, _ in scanned]
    lasts = [v for _, v in scanned]

    offsets = [None]
    acc = lasts[0]
    for v in lasts[1:-1]:
        offsets.append(acc)
        if fn == "add":
            acc = NUMPY[kind](np.uint32(acc) + np.uint32(v)) if kind == "u32" else NUMPY[kind](np.int32(acc) + np.int32(v))
        elif kind == "f32" and (np.isnan(acc) or np.isnan(v)):
            acc = np.float32("nan")
        else:
            acc = v if ((v < acc) if fn == "min" else (v > acc)) else acc
    if len(lasts) > 1:
        offsets.append(acc)

    def apply_offset(card, item):
        part, offset = item
        if offset is None:
            return part.eval()
        if fn == "add":
            val = int(offset)
            return (part + val).eval()
        if kind == "f32" and np.isnan(offset):
            return card.full(part._n, np.nan, "f32").eval()
        val = float(offset) if kind == "f32" else int(offset)
        return (minimum(part, val) if fn == "min" else maximum(part, val)).eval()

    adjusted = ctx._map_cards(list(zip(parts, offsets)), apply_offset)
    return Array._sharded(ctx, kind, source._n, spans, adjusted)


def _eval_many(ctx, arrays):
    """Evaluate several arrays in `ctx`, fusing independent expressions into one kernel."""
    if ctx._cards is not None:
        todo = [a for a in arrays if not a._is_ready()]
        for a in list(todo):
            if a._n == 0:
                a._eval()
        todo = [a for a in todo if not a._is_ready()]
        if not todo:
            return
        sharded, primary_todo = [], []
        num_cards = len(ctx._cards)
        for a in todo:
            spans = _shard_spans(a._n, num_cards, ctx._min_part)
            if spans and _splittable(a):
                sharded.append((a, spans))
            else:
                primary_todo.append(a)
        if sharded:
            by_spans = {}
            for a, spans in sharded:
                by_spans.setdefault(tuple(spans), []).append(a)
            for spans_key, group in by_spans.items():
                _eval_sharded(ctx, group, list(spans_key))
        if primary_todo:
            for a in primary_todo:
                _materialize_leaves(a)
            _eval_batch(ctx._cards[0], primary_todo, wrap_ctx=ctx)
        return

    for a in arrays:
        if a._n == 0 and not (a._op == "leaf" and a._contiguous()):
            a._eval()
    pending = [a for a in arrays if not (a._op == "leaf" and a._contiguous())]
    if pending:
        _eval_batch(ctx, pending)


def _eval_batch(ctx, pending, wrap_ctx=None):
    """Compile and run `pending` together in one kernel, splitting if too large for one kernel."""
    target_ctx = wrap_ctx or ctx
    pending = [a for a in pending if not (a._op == "leaf" and a._contiguous())]
    if not pending:
        return
    if len(pending) == 1:
        pending[0]._eval()
        return

    ordered = sorted(pending, key=lambda a: a._cost)
    if builtins.sum(a._cost for a in ordered) > MAX_FUSED_OPS * 2:
        mid = len(ordered) // 2
        _eval_batch(ctx, ordered[:mid], wrap_ctx)
        _eval_batch(ctx, ordered[mid:], wrap_ctx)
        return

    max_n = builtins.max(a._n for a in ordered)
    by_len = {}
    for idx, arr in enumerate(ordered):
        by_len.setdefault(arr._n, []).append((idx, arr))

    kernel = _Kernel()
    out_names = [kernel.fresh("o") for _ in ordered]
    body = []
    sizes_desc = sorted(by_len, reverse=True)
    for size in sizes_desc:
        group = by_len[size]
        if len(sizes_desc) == 1 or size == max_n:
            for idx, arr in group:
                val = kernel.value(arr)
                kernel.emit(f"{out_names[idx]}[t] = {val}")
            body.extend("    " + line for line in kernel.lines)
            kernel.lines.clear()
        else:
            kernel.names = {}
            limit = kernel.scalar("i32", size)
            body.append(f"    if t < {limit}:")
            for idx, arr in group:
                val = kernel.value(arr)
                kernel.emit(f"{out_names[idx]}[t] = {val}")
            body.extend("        " + line for line in kernel.lines)
            kernel.lines.clear()

    n_inputs = builtins.sum(1 for k in kernel.shared if k[0] == "array")
    n_scalars = builtins.sum(1 for k in kernel.shared if k[0] != "array")
    if n_inputs + len(ordered) > 8 or n_scalars > 16:
        mid = len(ordered) // 2
        _eval_batch(ctx, ordered[:mid], wrap_ctx)
        _eval_batch(ctx, ordered[mid:], wrap_ctx)
        return

    blanks = [ctx._blank(arr._n, arr._kind) for arr in ordered]
    for name, arr, blank in zip(out_names, ordered, blanks):
        kernel.params.append(f"{name}: {PARAM[arr._kind]}")
        kernel.args.append(blank._held.handle)

    header = ", ".join(["t: index", *kernel.params])
    source = "\n".join([f"def k({header}) -> None:", *body]) + "\n"
    n_arg_inputs = len(kernel.args) - len(ordered)
    try:
        held_list = ctx._run_many(source, max_n, kernel.args,
                                  pick_many=lambda reply: reply["arrays"][n_arg_inputs:])
    except SynbitError as error:
        if error.stage != "compile":
            raise
        mid = len(ordered) // 2
        _eval_batch(ctx, ordered[:mid], wrap_ctx)
        _eval_batch(ctx, ordered[mid:], wrap_ctx)
        return
    for arr, held in zip(ordered, held_list):
        arr._become(Array._leaf(target_ctx, arr._kind, held, arr._n))


def _compute(node, run_ctx=None):
    """Compile the graph under `node` into one kernel, run it, return the held result."""
    kernel = _Kernel()
    root = kernel.value(node)
    body = ["    " + line for line in kernel.lines]
    return _launch(run_ctx or node._ctx, kernel, SCALAR[STORED[node._kind]], body, root, node._n)


@functools.lru_cache(maxsize=256)
def _fold_body(fn, levels, template, index_name, result_name, length):
    """The kernel lines of the fold for one graph shape. Scalars are kernel arguments, so the
    same expression on arrays of any content gives the same text; building the 2**levels copies
    of the template cost about a third of the Python side of a small reduction."""
    def leaf(offset):
        own = f"_{offset}"
        lines = [f"{index_name} = j + {offset}", *template]
        return [line.replace("§", own) for line in lines], result_name.replace("§", own)

    lines, result = pairwise_fold(fn, leaf, lambda offset: f"j + {offset} < {length}", levels=levels)
    return (f"    j = t * {1 << levels}", *lines), result


def _fold_graph(node, fn, run_ctx=None):
    """A reduction's first tree levels computed straight from the graph, so the full-length
    array is never stored: thread t computes up to 32 elements and folds them."""
    levels = builtins.max(1, (node._n - 1).bit_length()) if node._n <= 32 else 5
    kernel = _Kernel()
    length = kernel.scalar("i32", node._n)

    # The graph is walked once; every element of the fold is a copy with its own variable names.
    # Walking it per element cost more than the launch itself on small arrays.
    kernel.mark = "§"
    kernel.index = kernel.fresh("i")
    result_name = kernel.value(node)
    body, result = _fold_body(fn, levels, tuple(kernel.lines), kernel.index, result_name, length)
    body = list(body)
    threads = -(-node._n >> levels)
    held = _launch(run_ctx or node._ctx, kernel, SCALAR[node._kind], body, result, threads)
    return Array._leaf(node._ctx, node._kind, held, threads)


# ---- functions ---------------------------------------------------------------------------
def _ctx_of(*items):
    arrays = [i for i in items if isinstance(i, Array)]
    if not arrays:
        return None
    for other in arrays[1:]:
        other._same_context(arrays[0]._ctx)
    return arrays[0]._ctx


def _pair_kind(a, b):
    """Kind two operands share; a Python number follows the array, two numbers follow Python."""
    kinds = {x._kind for x in (a, b) if isinstance(x, Array)}
    if len(kinds) > 1:
        raise TypeError(f"{' and '.join(sorted(kinds))} arrays do not mix: convert one with astype")
    if kinds:
        return kinds.pop()
    own = {_scalar_kind(a), _scalar_kind(b)}
    return "f32" if "f32" in own else "i32" if own & {"i32", "u32"} else "bool"


def _as_operand(value, kind, ctx):
    if isinstance(value, Array):
        return value
    if isinstance(value, (list, tuple, np.ndarray)):
        return ctx.asarray(value)
    return _scalar(value, kind)


def where(condition, x, y):
    """x where `condition` holds, else y. Numbers adopt the type of the other branch."""
    ctx = _ctx_of(condition, x, y) or context()
    if not isinstance(condition, Array):
        condition = ctx.asarray(condition)
    if condition._kind != "bool":
        condition = condition != 0
    kind = _pair_kind(x, y)
    x, y = (_as_operand(v, kind, ctx) for v in (x, y))
    for v in (x, y):
        if isinstance(v, Array) and v._n != condition._n:
            raise ValueError(f"shapes ({condition._n},) and ({v._n},) differ")
    return Array._new(ctx, "where", (condition, x, y), kind, condition._n)


def _extremum(better, a, b):
    ctx = _ctx_of(a, b) or context()
    kind = _pair_kind(a, b)
    left, right = (_as_operand(v, kind, ctx) for v in (a, b))
    sizes = {v._n for v in (left, right) if isinstance(v, Array)}
    if not sizes:
        raise TypeError("minimum/maximum need at least one array")
    if len(sizes) > 1:
        raise ValueError(f"shapes {sorted(sizes)} differ")
    if kind == "bool":
        raise TypeError("minimum/maximum of bool arrays: use & and |")
    return Array._new(ctx, "pick", (better, left, right), kind, sizes.pop())


def minimum(a, b):
    return _extremum("<", a, b)


def maximum(a, b):
    return _extremum(">", a, b)


def clip(a, low=None, high=None):
    return asarray(a).clip(low, high)


def absolute(a):
    return abs(asarray(a))


def logical_not(a):
    a = asarray(a)
    return a == 0 if a._kind != "bool" else ~a


def _count(mask):
    return int(_reduce(mask.astype("i32"), "add"))


def _reduce(array, fn):
    ctx = array._ctx
    kind = "i32" if array._kind == "bool" else array._kind
    source = array.astype(kind)          # kept alive: its handle is freed with the last array
    if ctx._cards is not None:
        spans = _shard_spans(source._n, len(ctx._cards), ctx._min_part)
        if spans and _splittable(source):
            host_cache = {}
            groups = _build_shard_graphs(ctx, [source], spans, host_cache)
            partials = ctx._map_cards(groups, lambda card, exprs: _reduce(exprs[0], fn))
            if fn != "add" and kind == "f32" and builtins.any(np.isnan(v) for v in partials):
                return np.float32("nan")
            return _reduce(ctx._cards[0].asarray(partials, kind), fn)
    primary = ctx._cards[0] if ctx._cards is not None else ctx
    if source._n > 1 and not source._contiguous():
        if ctx._cards is not None:
            _materialize_leaves(source)
        try:
            source = _fold_graph(source, fn, primary)
        except SynbitError as error:     # too much for one kernel: _eval below runs it in parts
            if error.stage != "compile":
                raise
    if source._n == 1 and source._op == "leaf" and source._contiguous():
        val = primary._call(primary.session.read, source._held.handle)[0]
        return NUMPY[kind](val)
    got = primary._call(primary.session.reduce, source._eval(), fn, STORED[kind], primary.backend)
    primary.launches += 1
    return NUMPY[kind](float(got["value"]) if kind == "f32" else got["value"])


def count_nonzero(a):
    return _count(asarray(a) != 0)


def dot(a, b):
    ctx = _ctx_of(a, b) or context()        # a list joins the context of the other side
    a, b = ctx.asarray(a), ctx.asarray(b)
    return (a * b).sum()


def sort(a, descending=False):
    return asarray(a).sort(descending)


def argsort(a, descending=False):
    return asarray(a).argsort(descending)


def _tabled(array, function, kind, descending=False):
    """sort / argsort through synbit.tables. A large array of one card stays there; otherwise the
    values go over as NumPy and the result comes back."""
    ctx = array._ctx
    primary = ctx._cards[0] if ctx._cards is not None else ctx
    if array._n == 0:
        if kind == array._kind:
            return array
        leaf = primary._put(np.empty(0, NUMPY[kind]), kind)
        return Array._on_primary(ctx, leaf) if ctx._cards is not None else leaf
    stored = array.astype(STORED[array._kind])
    backend = ctx.backend if ctx.backend in ("gpu", "vulkan") else "cpu"
    if backend != "cpu" and ctx._cards is None and array._n > tables.HOST_ROWS.get(backend, 0):
        with ctx._lock:
            held = ctx._produce(lambda reply: reply["h"], card_order.order, ctx.session,
                                stored._flat()._eval(), backend, descending, function is tables.argsort)[0]
        return Array._leaf(ctx, kind, held, array._n)
    result = np.asarray(function(stored.to_numpy(), backend=backend, descending=descending))   # tables picks the host for small inputs
    leaf = primary._put(result.astype(NUMPY[kind]), kind)
    return Array._on_primary(ctx, leaf) if ctx._cards is not None else leaf


_HEADS = ("def k(t: index, s: {p}) -> i32:\n    r = 1\n    if t > 0:\n        x = s[t]\n        y = s[t - 1]\n"
          "        r = 0\n        if x != y:\n            r = 1\n{nan}    return r\n")
_NAN_EQUAL = "        if x != x and y != y:\n            r = 0\n"


def unique(a):
    """The distinct values in increasing order (NaNs count as one value)."""
    ordered = asarray(a).sort()
    if ordered._n == 0:
        return ordered
    ordered._flat()
    ctx = ordered._ctx
    primary = ordered._primary_ctx()
    source = _HEADS.format(p=PARAM[ordered._kind], nan=_NAN_EQUAL if ordered._kind == "f32" else "")
    held = primary._run(source, ordered._n, [ordered._held.handle])
    heads = Array._leaf(ctx, "bool", held, ordered._n)
    return _compress(ordered, heads)


_PICK = ("def k(t: index, m: i32s, pos: i32s, src: {p}, out: {p}) -> None:\n"
         "    if m[t] != 0:\n        out[pos[t]] = src[t]\n")


def _compress(array, mask):
    """array[mask]: positions come from an exclusive running count of the mask."""
    ctx = array._ctx
    primary = ctx._cards[0] if ctx._cards is not None else ctx
    mask._same_context(ctx)
    if array._n == 0:
        return array
    flags = mask.astype("i32")
    positions = flags._scan("add", inclusive=False)
    last = primary._call(primary.session.get, positions._eval(), array._n - 1, 1)["values"][0]
    kept = int(last) + int(flags[array._n - 1])
    if kept == 0:
        return Array._leaf(ctx, array._kind, primary._put(np.empty(0, NUMPY[STORED[array._kind]]), array._kind)._held, 0)
    out = primary._put(np.zeros(kept, NUMPY[STORED[array._kind]]), array._kind)
    held = primary._run(_PICK.format(p=PARAM[array._kind]), array._n,
                        [flags._eval(), positions._eval(), array._flat()._eval(), out._eval()],
                        pick=lambda reply: reply["arrays"][3])
    return Array._leaf(ctx, array._kind, held, kept)


_COUNT = "def k(t: index, a: i32s, out: i32s) -> None:\n    atomic_add(out, a[t], 1)\n"


def bincount(a, minlength=0):
    """How many times each value 0..max occurs (an i32 array; negative values are an error)."""
    a = asarray(a)
    if a._kind not in INTEGER:
        raise TypeError("bincount needs an i32 or u32 array")
    ctx = a._ctx
    primary = ctx._cards[0] if ctx._cards is not None else ctx
    if minlength < 0:
        raise ValueError("minlength must not be negative")
    if a._n == 0:
        return ctx.zeros(int(minlength), "i32").eval()
    if a._kind == "i32" and a.min() < 0:
        raise ValueError("bincount takes non-negative values")
    size = builtins.max(int(a.max()) + 1, int(minlength))
    values, out = a.astype("i32"), primary._put(np.zeros(size, np.int32), "i32")
    held = primary._run(_COUNT, a._n, [values._eval(), out._eval()], pick=lambda reply: reply["arrays"][1])
    return Array._leaf(ctx, "i32", held, size)


_JOIN = "def k(t: index, a: {p}, b: {p}) -> {r}:\n    if t < len(a):\n        return a[t]\n    return b[t - len(a)]\n"


def concatenate(arrays):
    arrays = list(arrays)
    ctx = _ctx_of(*arrays) or context()
    primary = ctx._cards[0] if ctx._cards is not None else ctx
    arrays = [ctx.asarray(a) for a in arrays]
    if not arrays:
        raise ValueError("need at least one array to concatenate")
    kind = {a._kind for a in arrays}
    if len(kind) > 1:
        raise TypeError(f"{' and '.join(sorted(kind))} arrays do not mix: convert them with astype")
    kind = kind.pop()
    result = arrays[0]
    for part in arrays[1:]:
        if not part._n:
            continue
        if not result._n:
            result = part
            continue
        held = primary._run(_JOIN.format(p=PARAM[kind], r=SCALAR[STORED[kind]]), result._n + part._n,
                            [result._flat()._eval(), part._flat()._eval()])
        result = Array._leaf(ctx, kind, held, result._n + part._n)
    return result


def eval(*arrays):  # noqa: A001
    """Evaluate one or more Arrays together, fusing pending operations into one kernel when possible."""
    if not arrays:
        return ()
    ctx = _ctx_of(*arrays)
    if ctx is None:
        raise TypeError(f"eval expected Array, got {type(arrays[0]).__name__}")
    return ctx.eval(*arrays)


def diff(a):
    a = asarray(a)
    return a[1:] - a[:-1] if a._n > 1 else a[:0]


# ---- module-level constructors (default context) ----------------------------------------
def asarray(data, dtype=None):
    return context().asarray(data, dtype) if not isinstance(data, Array) \
        else (data if dtype is None else data.astype(dtype))


array = asarray


def arange(start, stop=None, step=1, dtype="i32"):
    return context().arange(start, stop, step, dtype)


def full(n, value, dtype=None):
    return context().full(n, value, dtype)


def zeros(n, dtype="f32"):
    return context().zeros(n, dtype)


def ones(n, dtype="f32"):
    return context().ones(n, dtype)


def zeros_like(a):
    return a._ctx.zeros(a._n, a._kind)


def ones_like(a):
    return a._ctx.ones(a._n, a._kind)


_BINARY_FUNCTIONS = {"add": operator.add, "subtract": operator.sub, "multiply": operator.mul,
                     "divide": operator.truediv, "floor_divide": operator.floordiv, "mod": operator.mod,
                     "equal": operator.eq, "not_equal": operator.ne, "less": operator.lt,
                     "less_equal": operator.le, "greater": operator.gt, "greater_equal": operator.ge,
                     "bitwise_and": operator.and_, "bitwise_or": operator.or_, "bitwise_xor": operator.xor,
                     "left_shift": operator.lshift, "right_shift": operator.rshift}


def _module_function(apply):
    """np.add(a, b) style: unlike the bare operator, two lists are arrays too."""
    def function(a, b):
        if not isinstance(a, Array) and not isinstance(b, Array):
            if isinstance(a, (list, tuple, np.ndarray)):
                a = asarray(a)
            else:
                b = asarray(b)
        return apply(a, b)
    return function


def _truth(value):
    if isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)):
        return bool(value)
    value = asarray(value)
    return value if value._kind == "bool" else value != 0


def logical_and(a, b):
    return _module_function(operator.and_)(_truth(a), _truth(b))


def logical_or(a, b):
    return _module_function(operator.or_)(_truth(a), _truth(b))


globals().update({name: _module_function(apply) for name, apply in _BINARY_FUNCTIONS.items()})


# NumPy names that are also Python built-ins come last: nothing above may use the built-ins by name.
def sum(a):  # noqa: A001
    return asarray(a).sum()


def min(a):  # noqa: A001
    return asarray(a).min()


def max(a):  # noqa: A001
    return asarray(a).max()


def any(a):  # noqa: A001
    return asarray(a).any()


def all(a):  # noqa: A001
    return asarray(a).all()


def mean(a):
    return asarray(a).mean()


def argmax(a):
    return asarray(a).argmax()


def argmin(a):
    return asarray(a).argmin()


def cumsum(a):
    return asarray(a).cumsum()

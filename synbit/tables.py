"""Sort, group and join over one-dimensional i32, u32 or f32 arrays.

    order = argsort(keys, backend="gpu")            # stable; take(column, order) reorders rows
    groups = group_by(keys, values, ("add", "max"), backend="gpu")
    left_rows, right_rows = join(orders_customer, customer_id, "left", backend="gpu")

These are SynBit kernels (bitmap v2) on "ref", "cpu", "gpu" and "vulkan". Hash tables use
integer atomics; floating-point folds use a fixed order to produce the same bits everywhere.
Inputs are NumPy arrays or arrays already on a card (put(), scan(), collect()); on a card every
intermediate and every result stays there until it is read.

A call whose inputs are all small (HOST_ROWS) is computed here with NumPy, because the fixed
cost of each launch outweighs the card there. The bits and the faults are the same; the result is
still a DeviceArray and reaches the card only if a kernel needs it.

Order of keys: numeric. For f32, -0.0 equals 0.0, and NaNs come last (also when descending) and
form one group; as in a comparison, a NaN never matches in a join.
"""
import os
from collections import namedtuple

import numpy as np

from .blocks import (BACKENDS, CARDS, DTYPES, OPS, BlockError, DeviceArray, DeviceRun, Flow,
                     _Stored, _bits, _combine, _device, _LAST_SOURCE, _program, _programs, _upload,
                     execute, identity, scan_plan)
from .calibrate import saved_limits

# radix sort: bits of the key per pass (a divisor of 32) and, per thread, between 128 and 4096
# elements: about 4096 threads at large sizes (measured, see docs/BLOCKS.md)
_DIGIT_BITS = 8
_BLOCK_RANGE = (128, 4096)
_SUM_CHUNK = 256        # running integer sums: any order gives the same result
_CHUNK = 8              # segmented fold: fixes the order of float sums
_MAX_ROWS = 1 << 30     # kernels index with i32; refused before a join result could overflow it
_NAN_KEY = 0xFFFFFFFF   # sortable form of every f32 NaN; no other f32 value maps to it
_HASH_FLAG_WORDS = 256  # spread atomic writes instead of making all threads update one word


# Where the card and NumPy took the same time on the machine of docs/BLOCKS.md and
# results/calibrate.md. The "top_k:" keys are the limits of selection.top_k.
_BUILT_IN_LIMITS = {"gpu": 1 << 15, "vulkan": 1 << 16, "top_k:gpu": 1 << 22, "top_k:vulkan": 1 << 24}


def _host_limits():
    """Largest input, in rows, that each card backend leaves to NumPy. In order of precedence:
    SYNBIT_HOST_ROWS (one value for every limit, 0 sends everything to the card), what
    `python -m synbit.calibrate` saved for this machine, and the built-in values."""
    given = os.environ.get("SYNBIT_HOST_ROWS")
    if given is not None:
        return dict.fromkeys(_BUILT_IN_LIMITS, int(given))
    return _BUILT_IN_LIMITS | saved_limits()


HOST_ROWS = _host_limits()


# ---- kernels ------------------------------------------------------------------------------
# A key kernel maps a value to a u32 whose unsigned order is the numeric order (`flip` of all
# ones reverses it) and notes the position of the element.
_KEY_BODY = """def key(t: index, a: u32s, pos: u32s, flip: u32) -> u32:
    pos[t] = u32(t)
    x = a[t]
"""
_KEY_SOURCE = {
    "u32": _KEY_BODY + "    return x ^ flip\n",
    "i32": _KEY_BODY + "    return x ^ u32(2147483648) ^ flip\n",
    "f32": _KEY_BODY + """    if (x & u32(2147483647)) > u32(2139095040):
        return u32(4294967295)
    if x == u32(2147483648):
        x = u32(0)
    if (x >> u32(31)) != u32(0):
        return x ^ u32(4294967295) ^ flip
    return x ^ u32(2147483648) ^ flip
""",
}

# hist[d * blocks + t] counts digit d in block t; only thread t touches its own cells
_COUNT_SOURCE = """def count_digits(t: index, k: u32s, hist: u32s, shift: u32, block: i32, blocks: i32, radix: i32) -> None:
    d = 0
    while d < radix:
        hist[d * blocks + t] = u32(0)
        d = d + 1
    j = t * block
    end = min(j + block, len(k))
    while j < end:
        c = i32((k[j] >> shift) & u32(radix - 1)) * blocks + t
        hist[c] = hist[c] + u32(1)
        j = j + 1
"""

# `off` is the exclusive scan of hist: each block writes its keys in input order, so it is stable
_SCATTER_SOURCE = """def scatter(t: index, k: u32s, p: u32s, off: u32s, out_k: u32s, out_p: u32s, shift: u32, block: i32, blocks: i32, radix: i32) -> None:
    j = t * block
    end = min(j + block, len(k))
    while j < end:
        key = k[j]
        c = i32((key >> shift) & u32(radix - 1)) * blocks + t
        to = i32(off[c])
        out_k[to] = key
        out_p[to] = p[j]
        off[c] = off[c] + u32(1)
        j = j + 1
"""

_GATHER_SOURCE = "def gather(t: index, a: u32s, at: u32s) -> u32:\n    return a[i32(at[t])]\n"

_GATHER_FILL_SOURCE = """def gather_fill(t: index, a: u32s, at: i32s, fill: u32) -> u32:
    j = at[t]
    if j < 0:
        return fill
    return a[j]
"""

_HEAD_SOURCE = """def head(t: index, k: u32s) -> u32:
    if t == 0:
        return u32(1)
    return u32(k[t] != k[t - 1])
"""

_START_SOURCE = """def start(t: index, heads: u32s, ids: u32s, starts: u32s) -> None:
    if heads[t] != u32(0):
        starts[i32(ids[t]) - 1] = u32(t)
"""

_SIZE_SOURCE = """def group_size(t: index, starts: u32s, ends: u32s, n: i32) -> u32:
    stop = n
    if t + 1 < len(starts):
        stop = i32(starts[t + 1])
    ends[t] = u32(stop - 1)
    return u32(stop) - starts[t]
"""

# where the run of equal right keys begins, and how long it is (0 for a NaN key)
_MATCH_SOURCE = """def match(t: index, l: u32s, r: u32s, first: u32s, nan: u32, has_nan: i32) -> u32:
    key = l[t]
    low = 0
    high = len(r)
    while low < high:
        mid = (low + high) // 2
        if r[mid] < key:
            low = mid + 1
        else:
            high = mid
    begin = low
    high = len(r)
    while low < high:
        mid = (low + high) // 2
        if key < r[mid]:
            high = mid
        else:
            low = mid + 1
    first[t] = u32(begin)
    if has_nan != 0 and key == nan:
        return u32(0)
    return u32(low - begin)
"""

_AT_LEAST_ONE_SOURCE = """def at_least_one(t: index, counts: u32s) -> u32:
    c = counts[t]
    if c == u32(0):
        return u32(1)
    return c
"""

# ---- hash-table kernels (open addressing via atomic_min, no CAS needed) -------------------
_FILL_U32_SOURCE = "def fill_u32(t: index, dst: u32s, val: u32) -> None:\n    dst[t] = val\n"
_IOTA_SOURCE = "def iota(t: index) -> i32:\n    return t\n"

_NORM_F32_SOURCE = """def norm_f32(t: index, a: u32s) -> u32:
    x = a[t]
    if (x & u32(2147483647)) > u32(2139095040):
        return u32(2143289344)
    if x == u32(2147483648):
        return u32(0)
    return x
"""

_HT_INIT_ROWS_SOURCE = """def ht_init_rows(t: index, slot_of: u32s, probes: u32s, is_head: u32s) -> None:
    slot_of[t] = u32(4294967295)
    probes[t] = u32(0)
    is_head[t] = u32(0)
"""

_HT_PROPOSE_SOURCE = """def ht_propose(t: index, keys: u32s, ht_idx: u32s, slot_of: u32s, cand: u32s, probes: u32s, mask: u32) -> None:
    if slot_of[t] != u32(4294967295):
        return
    k = keys[t]
    h = k ^ (k >> u32(16))
    h = h * u32(2246822507)
    h = h ^ (h >> u32(13))
    h = h * u32(3266489909)
    h = h ^ (h >> u32(16))
    h2 = (h >> u32(16)) | u32(1)
    p = probes[t]
    while p <= mask:
        slot = (h + p * h2) & mask
        owner = ht_idx[i32(slot)]
        if owner == u32(4294967295):
            cand[t] = slot
            probes[t] = p + u32(1)
            return
        if keys[i32(owner)] == k:
            cand[t] = slot | u32(2147483648)
            probes[t] = p + u32(1)
            return
        p = p + u32(1)
"""

_HT_CLAIM_SOURCE = """def ht_claim(t: index, ht_idx: u32s, slot_of: u32s, cand: u32s) -> None:
    if slot_of[t] == u32(4294967295):
        slot = cand[t]
        if slot < u32(2147483648):
            atomic_min(ht_idx, i32(slot), u32(t))
"""

_HT_VERIFY_SOURCE = """def ht_verify(t: index, keys: u32s, ht_idx: u32s, slot_of: u32s, cand: u32s, is_head: u32s, flags: u32s, flag_words: i32, stop_on_dup: i32) -> None:
    if slot_of[t] != u32(4294967295):
        return
    slot = cand[t] & u32(2147483647)
    owner = ht_idx[i32(slot)]
    if owner == u32(t):
        slot_of[t] = slot
        is_head[t] = u32(1)
        return
    if keys[i32(owner)] == keys[t]:
        slot_of[t] = slot
        if stop_on_dup != 0:
            atomic_max(flags, t % flag_words, u32(2))
        return
    atomic_max(flags, t % flag_words, u32(1))
"""

_HT_PROBE_JOIN_SOURCE = """def ht_probe_join(t: index, left_keys: u32s, right_keys: u32s, ht_idx: u32s, mask: u32, is_f32: i32) -> i32:
    k = left_keys[t]
    if is_f32 != 0 and k == u32(2143289344):
        return -1
    h = k ^ (k >> u32(16))
    h = h * u32(2246822507)
    h = h ^ (h >> u32(13))
    h = h * u32(3266489909)
    h = h ^ (h >> u32(16))
    h2 = (h >> u32(16)) | u32(1)
    p = u32(0)
    while p <= mask:
        slot = (h + p * h2) & mask
        idx = ht_idx[i32(slot)]
        if idx == u32(4294967295):
            return -1
        if right_keys[i32(idx)] == k:
            return i32(idx)
        p = p + u32(1)
    return -1
"""

_NONNEG_SOURCE = """def nonneg(t: index, a: i32s) -> u32:
    return u32(a[t] >= 0)
"""

_COMPACT_JOIN_SOURCE = """def compact_join(t: index, matched: i32s, ends: u32s, left_out: i32s, right_out: i32s) -> None:
    m = matched[t]
    if m >= 0:
        pos = i32(ends[t]) - 1
        left_out[pos] = t
        right_out[pos] = m
"""

_HT_AGG_COUNT_SOURCE = """def ht_agg_count(t: index, slot_of: u32s, ht_count: u32s) -> None:
    atomic_add(ht_count, i32(slot_of[t]), u32(1))
"""

_COMPACT_HEADS_SOURCE = """def compact_heads(t: index, is_head: u32s, ids: u32s, keys: u32s, slot_of: u32s, out_keys: u32s, out_slots: u32s) -> None:
    if is_head[t] != u32(0):
        pos = i32(ids[t]) - 1
        out_keys[pos] = keys[t]
        out_slots[pos] = slot_of[t]
"""

_GATHER_SLOTS_SOURCE = """def gather_slots(t: index, src: u32s, slots: u32s, order: u32s) -> u32:
    return src[i32(slots[i32(order[t])])]
"""


def _ht_agg_op_source(op, kind):
    return (f"def ht_agg_op(t: index, slot_of: u32s, values: {kind}s, ht_out: {kind}s) -> None:\n"
            f"    atomic_{op}(ht_out, i32(slot_of[t]), values[t])\n")


# output row t belongs to the first left row whose running total exceeds t
_EXPAND_SOURCE = """def expand(t: index, ends: u32s, first: u32s, counts: u32s, pos: u32s, right: i32s) -> u32:
    low = 0
    high = len(ends)
    while low < high:
        mid = (low + high) // 2
        if ends[mid] <= u32(t):
            low = mid + 1
        else:
            high = mid
    begin = 0
    if low > 0:
        begin = i32(ends[low - 1])
    if counts[low] == u32(0):
        right[t] = -1
    else:
        right[t] = i32(pos[i32(first[low]) + t - begin])
    return u32(low)
"""


def _lines(lines):
    return "".join(f"        {line}\n" for line in lines)


def _segment_total_source(op, kind):
    """Fold of a chunk since its last segment head, and whether it has one."""
    return (f"def segment_total(t: index, v: {kind}s, heads: u32s, seen: u32s, ident: {kind}, chunk: i32) -> {kind}:\n"
            "    acc = ident\n"
            "    any_head = u32(0)\n"
            "    j = t * chunk\n"
            "    end = min(j + chunk, len(v))\n"
            "    while j < end:\n"
            "        if heads[j] != u32(0):\n"
            "            acc = ident\n"
            "            any_head = u32(1)\n"
            "        y = v[j]\n"
            + _lines(_combine(op, "acc", "y")) +
            "        j = j + 1\n"
            "    seen[t] = any_head\n"
            "    return acc\n")


def _segment_scan_source(op, kind, inclusive):
    """Like a chunk scan, restarting at every segment head."""
    step = ["if heads[j] != u32(0):", "    acc = ident", "y = v[j]", *_combine(op, "acc", "y")]
    step = step + ["dst[j] = acc"] if inclusive else ["dst[j] = acc", *step]
    return (f"def segment_scan(t: index, v: {kind}s, heads: u32s, off: {kind}s, dst: {kind}s, ident: {kind}, chunk: i32) -> None:\n"
            "    acc = off[t]\n"
            "    j = t * chunk\n"
            "    end = min(j + chunk, len(v))\n"
            "    while j < end:\n"
            + _lines(step) +
            "        j = j + 1\n")


# ---- running them --------------------------------------------------------------------------
# a card buffer somebody else frees, with the shape launch() takes
_Borrowed = namedtuple("_Borrowed", "buffer size")


class _Work:
    """The launches of one call. An array is uint32 words: NumPy on the host, _Stored on a card.

    Use as a context manager: on a card it holds the device and reports faults at the end.
    """

    def __init__(self, backend, device=None):
        if backend not in BACKENDS:
            raise BlockError(f"backend must be one of {BACKENDS}")
        self.backend = backend
        self.device = (device or _device(backend)) if backend in CARDS else None
        self.runs = []                   # repeated plans, whose buffers go when the call ends

    def __enter__(self):
        if self.device:
            self.device.lock.acquire()
            self.device.begin()
        return self

    def __exit__(self, error, *_):
        if self.device:
            try:
                if error is None:
                    self.device.check()
            finally:
                for run in self.runs:
                    run.free()
                self.device.lock.release()

    def column(self, data):
        """(element type, words) of an input, sent to the card now if it is a host array."""
        if isinstance(data, DeviceArray):
            _same_backend(data, self.backend)
            return data.dtype, data._materialize()
        kind, array = _typed(data)
        bits = np.ascontiguousarray(array).view(np.uint32)
        return kind, _upload(self.device, bits) if self.device else bits

    def words(self, size, init=None):
        if not self.device:
            return np.zeros(size, np.uint32) if init is None else np.array(init, np.uint32)
        buffer = self.device.alloc(size, init) if size else None
        return _Stored(self.device, buffer, size)

    def compile(self, source):
        return _program(source, self.backend == "ref")

    def launch(self, source, threads, scalars, arrays, out=None):
        """Run a kernel; its per-thread results go to `out` (made here when not given)."""
        program = self.compile(source)
        if not self.device:
            if self.backend == "ref":
                from .cpu_ref import run
                result = run(program, threads, scalars, arrays)
            else:
                from .rust_core import run
                result = run(program, threads, scalars, arrays, backend="cpu")
            if out is None:
                return result
            out[:threads] = result
            return out
        if out is None:
            out = _Stored(self.device, self.device.output(threads), threads)
        self.device.launch(source, program, threads, scalars,
                           [(a.buffer, a.size) for a in arrays], out.buffer)
        return out

    def scanner(self, words, inclusive):
        """A function that returns the running sum of u32 `words` as they are at that moment.
        On a card its buffers are made once and reused, so one result replaces the previous."""
        plan = scan_plan(Flow("u32"), words.size, "add", inclusive, _SUM_CHUNK)
        if not self.device:
            return lambda: execute(plan, words, self.backend)
        run = DeviceRun(self.device, plan, _programs(plan, self.backend), words.buffer)
        self.runs.append(run)

        def again():
            run.run(inside=True)         # no wait between the passes of a sort
            return _Borrowed(run.buffer(plan.result), words.size)
        return again

    def last(self, words):
        """The last word, on the host."""
        word = self.launch(_LAST_SOURCE, 1, [], [words])
        if not self.device:
            return int(word[0])
        self.device.check()
        return int(self.device.download(word.buffer, 1)[0])

    def result(self, words, kind):
        if not self.device:
            return words.view(DTYPES[kind])
        return DeviceArray(self.device, kind, words)

    def empty(self, kind):
        return self.result(self.words(0), kind)


def _backend_of(backend, *inputs):
    """The requested backend, else the one of an input already on a card, else "cpu"."""
    if backend:
        return backend
    return next((x.backend for x in inputs if isinstance(x, DeviceArray)), "cpu")


def _same_backend(data, backend):
    if data.backend != backend:
        raise BlockError(f"the array is on {data.backend}, not {backend}")


def _typed(data):
    array = np.asarray(data)
    kind = next((name for name, t in DTYPES.items() if array.dtype == t), None)
    if kind is None or array.ndim != 1:
        raise BlockError(f"expected a one-dimensional i32, u32 or f32 array, not {array.dtype}")
    return kind, array


# ---- small inputs, computed here ------------------------------------------------------------
def _on_host(backend, *inputs):
    """[(element type, array)] of the inputs when the call is small enough to compute with
    NumPy, else None. Only for the card backends: "ref" and "cpu" run the kernels."""
    limit = HOST_ROWS.get(backend, 0)
    if not limit:
        return None
    columns = []
    for data in inputs:
        if isinstance(data, DeviceArray):
            _same_backend(data, backend)
        else:
            data = _typed(data)[1]
        if len(data) > limit:
            return None
        columns.append(data)
    return [(c.dtype, c.get()) if isinstance(c, DeviceArray) else _typed(c) for c in columns]


def _made_here(backend, array, kind):
    """A result computed on the host, typed and owned like one from the card."""
    return DeviceArray(_device(backend), kind, host=np.array(array, DTYPES[kind]))


def _sortable(values, kind, descending=False):
    """What _KEY_SOURCE computes."""
    u = values.view(np.uint32)
    flip = np.uint32(_NAN_KEY if descending else 0)
    if kind == "u32":
        return u ^ flip
    sign = np.uint32(0x80000000)
    if kind == "i32":
        return u ^ sign ^ flip
    z = np.where(u == sign, np.uint32(0), u)
    key = np.where(z >= sign, ~z, z ^ sign) ^ flip
    key[(u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)] = _NAN_KEY
    return key


def _host_order(values, kind, descending=False):
    return np.argsort(_sortable(values, kind, descending), kind="stable")


def _host_take(backend, values, rows, fill, kind):
    """values[rows] with the faults of the gather kernels."""
    wanted = rows >= 0 if fill is not None else np.ones(rows.size, bool)
    if np.any(wanted & ((rows < 0) | (rows >= values.size))):
        if backend == "vulkan":
            raise BlockError("vulkan: index out of bounds")
        from .cpu_ref import Fault
        raise Fault("index out of bounds")
    out = np.empty(rows.size, DTYPES[kind])
    if fill is not None:
        out.view(np.uint32)[:] = _bits(fill, kind)[0]
    out[wanted] = values[rows[wanted]]
    return out


def _host_group(backend, keys, kind, values, value_kind, ops):
    order = _host_order(keys, kind)
    ordered = _sortable(keys, kind)[order]
    heads = np.ones(keys.size, bool)
    heads[1:] = ordered[1:] != ordered[:-1]
    starts = np.flatnonzero(heads)
    table = {"key": _made_here(backend, keys[order[starts]], kind),
             "count": _made_here(backend, np.diff(np.append(starts, keys.size)), "u32")}
    if ops:
        column = values[order]
        folds = {"add": np.add, "min": np.minimum, "max": np.maximum}
        for op in ops:       # integers only: the same result in any order
            total = folds[op].reduceat(column, starts, dtype=DTYPES[value_kind]) if starts.size \
                else column
            table[op] = _made_here(backend, total, value_kind)
    return table


def _host_join(left, right, how, kind, limit):
    """(left rows, right rows), or None when the result is too long for this path."""
    order = _host_order(right, kind)
    ordered = _sortable(right, kind)[order]
    keys = _sortable(left, kind)
    first = np.searchsorted(ordered, keys, "left")
    counts = np.searchsorted(ordered, keys, "right") - first
    if kind == "f32":
        counts[keys == _NAN_KEY] = 0
    per_row = counts if how == "inner" else np.maximum(counts, 1)
    total = int(per_row.sum())
    if total > limit:
        return None
    left_rows = np.repeat(np.arange(left.size), per_row)
    within = np.arange(total) - np.repeat(np.cumsum(per_row) - per_row, per_row)
    right_rows = np.full(total, -1)
    found = counts[left_rows] > 0
    right_rows[found] = order[(first[left_rows] + within)[found]]
    return left_rows, right_rows


def _sort(work, keys, kind, descending=False, into=None):
    """(sortable keys in order, input position of each) of a non-empty column. The positions are
    written to `into` when given (the even number of passes leaves them in the first buffer)."""
    n = keys.size
    position = work.words(n) if into is None else into
    key = work.launch(_KEY_SOURCE[kind], n, [_NAN_KEY if descending else 0], [keys, position])
    next_key, next_position = work.words(n), work.words(n)
    radix = 1 << _DIGIT_BITS
    low, high = _BLOCK_RANGE
    block = min(max(n >> 12, low), high)
    blocks = -(-n // block)
    hist, unused = work.words(radix * blocks), work.words(blocks)
    offsets_of = work.scanner(hist, inclusive=False)
    for shift in range(0, 32, _DIGIT_BITS):
        scalars = [shift, block, blocks, radix]
        work.launch(_COUNT_SOURCE, blocks, scalars, [key, hist], unused)
        offsets = offsets_of()
        work.launch(_SCATTER_SOURCE, blocks, scalars,
                    [key, position, offsets, next_key, next_position], unused)
        key, next_key = next_key, key
        position, next_position = next_position, position
    return key, position


def _segmented(work, values, heads, kind, op, inclusive):
    """Running fold of `values` that restarts where `heads` is set."""
    n = values.size
    chunks = -(-n // _CHUNK)
    start = identity(op, kind)
    if chunks == 1:
        offsets = work.words(1, _bits(start, kind))
    else:
        seen = work.words(chunks)
        totals = work.launch(_segment_total_source(op, kind), chunks, [start, _CHUNK],
                             [values, heads, seen])
        offsets = _segmented(work, totals, seen, kind, op, False)
    running = work.words(n)
    work.launch(_segment_scan_source(op, kind, inclusive), chunks, [start, _CHUNK],
                [values, heads, offsets, running])
    return running


def _next_pow2(n):
    p = 16
    while p < n:
        p <<= 1
    return p


def _norm_keys(work, keys, kind):
    if kind != "f32":
        return keys
    return work.launch(_NORM_F32_SOURCE, keys.size, [], [keys])


def _build_hash_table(work, norm_keys, n, cap, stop_on_dup=False):
    """Build an open-addressing hash table over `norm_keys` using atomic_min.
    Returns (ht_idx, slot_of, is_head, has_dup)."""
    mask = cap - 1
    unused = work.words(n)
    ht_idx = work.words(cap)
    work.launch(_FILL_U32_SOURCE, cap, [0xFFFFFFFF], [ht_idx])
    slot_of = work.words(n)
    probes = work.words(n)
    is_head = work.words(n)
    work.launch(_HT_INIT_ROWS_SOURCE, n, [], [slot_of, probes, is_head], unused)
    cand = work.words(n)
    flag_words = min(n, _HASH_FLAG_WORDS)
    flags = work.words(flag_words)
    unused_flags = work.words(flag_words)
    while True:
        work.launch(_FILL_U32_SOURCE, flag_words, [0], [flags], unused_flags)
        # Mọi hàng đọc cùng trạng thái của bảng. Nếu vừa dò vừa tranh ô, hai
        # hàng cùng khóa có thể thấy hai chủ ô khác nhau và chiếm hai ô.
        # Bit cao đánh dấu ô đã được chốt từ vòng trước, không cần tranh lại.
        work.launch(_HT_PROPOSE_SOURCE, n, [mask], [norm_keys, ht_idx, slot_of, cand, probes], unused)
        work.launch(_HT_CLAIM_SOURCE, n, [], [ht_idx, slot_of, cand], unused)
        work.launch(_HT_VERIFY_SOURCE, n, [flag_words, int(stop_on_dup)],
                    [norm_keys, ht_idx, slot_of, cand, is_head, flags], unused)
        if work.device:
            work.device.check()
            state = int(work.device.download(flags.buffer, flag_words).max())
        else:
            state = int(flags.max())
        if state != 1:    # 0: complete. 2: duplicate, use the join that preserves every match.
            return ht_idx, slot_of, is_head, state == 2


def _hash_group(work, keys, kind, values, value_kind, ops):
    n = keys.size
    cap = _next_pow2(n * 2)
    norm = _norm_keys(work, keys, kind)
    _, slot_of, is_head, _ = _build_hash_table(work, norm, n, cap, stop_on_dup=False)
    ids = work.scanner(is_head, inclusive=True)()
    groups = work.last(ids)
    uniq_keys = work.words(groups)
    uniq_slots = work.words(groups)
    unused = work.words(n)
    work.launch(_COMPACT_HEADS_SOURCE, n, [], [is_head, ids, keys, slot_of, uniq_keys, uniq_slots], unused)
    _, order = _sort(work, uniq_keys, kind)
    key = work.launch(_GATHER_SOURCE, groups, [], [uniq_keys, order])
    ht_count = work.words(cap)
    work.launch(_FILL_U32_SOURCE, cap, [0], [ht_count])
    work.launch(_HT_AGG_COUNT_SOURCE, n, [], [slot_of, ht_count], unused)
    count = work.launch(_GATHER_SLOTS_SOURCE, groups, [], [ht_count, uniq_slots, order])
    table = {"key": work.result(key, kind), "count": work.result(count, "u32")}
    for op in ops:
        ht_op = work.words(cap)
        init_word = int(_bits(identity(op, value_kind), value_kind)[0])
        work.launch(_FILL_U32_SOURCE, cap, [init_word], [ht_op])
        work.launch(_ht_agg_op_source(op, value_kind), n, [], [slot_of, values, ht_op], unused)
        total = work.launch(_GATHER_SLOTS_SOURCE, groups, [], [ht_op, uniq_slots, order])
        table[op] = work.result(total, value_kind)
    return table


def _hash_join(work, left, right, kind, how):
    """Hash join when `right` has unique keys; returns None if `right` has duplicates."""
    m = right.size
    cap = _next_pow2(int(m * 2.5))
    norm_right = _norm_keys(work, right, kind)
    ht_idx, _, _, has_dup = _build_hash_table(work, norm_right, m, cap, stop_on_dup=True)
    if has_dup:
        return None
    norm_left = _norm_keys(work, left, kind)
    matched = work.launch(_HT_PROBE_JOIN_SOURCE, left.size, [cap - 1, int(kind == "f32")],
                          [norm_left, norm_right, ht_idx])
    if how == "left":
        left_rows = work.launch(_IOTA_SOURCE, left.size, [], [])
        return work.result(left_rows, "i32"), work.result(matched, "i32")
    hit = work.launch(_NONNEG_SOURCE, left.size, [], [matched])
    ends = work.scanner(hit, inclusive=True)()
    total = work.last(ends)
    if not total:
        return work.empty("i32"), work.empty("i32")
    if total == left.size:
        left_rows = work.launch(_IOTA_SOURCE, left.size, [], [])
        return work.result(left_rows, "i32"), work.result(matched, "i32")
    left_rows = work.words(total)
    right_rows = work.words(total)
    work.launch(_COMPACT_JOIN_SOURCE, left.size, [], [matched, ends, left_rows, right_rows])
    return work.result(left_rows, "i32"), work.result(right_rows, "i32")


# ---- public blocks -------------------------------------------------------------------------
def argsort(keys, backend=None, descending=False):
    """i32 positions that put `keys` in order; equal keys keep their input order."""
    backend = _backend_of(backend, keys)
    host = _on_host(backend, keys)
    if host:
        (kind, keys), = host
        return _made_here(backend, _host_order(keys, kind, descending), "i32")
    with _Work(backend) as work:
        kind, keys = work.column(keys)
        if not keys.size:
            return work.empty("i32")
        return work.result(_sort(work, keys, kind, descending)[1], "i32")


def sort(values, backend=None, descending=False):
    """The values in order (stable)."""
    backend = _backend_of(backend, values)
    host = _on_host(backend, values)
    if host:
        (kind, values), = host
        return _made_here(backend, values[_host_order(values, kind, descending)], kind)
    with _Work(backend) as work:
        kind, values = work.column(values)
        if not values.size:
            return work.empty(kind)
        position = _sort(work, values, kind, descending)[1]
        return work.result(work.launch(_GATHER_SOURCE, values.size, [], [values, position]), kind)


def _order_into(data, out, descending, positions):
    """sort (or, with `positions`, argsort) of a non-empty DeviceArray, on its own card, written
    into `out`, a _Borrowed buffer of the same length that the caller owns (synbit/card_order.py)."""
    with _Work(data.backend, data.device) as work:
        kind, values = work.column(data)
        position = _sort(work, values, kind, descending, out if positions else None)[1]
        if not positions:
            work.launch(_GATHER_SOURCE, values.size, [], [values, position], out)


def take(values, rows, backend=None, fill=None):
    """values[rows] for i32 `rows`. With `fill`, a negative row (a left join without a match)
    gives that value instead of an index fault."""
    backend = _backend_of(backend, values, rows)
    host = _on_host(backend, values, rows)
    if host:
        (kind, values), (rows_kind, rows) = host
        if rows_kind != "i32":
            raise BlockError(f"row numbers must be i32, not {rows_kind}")
        if rows.size and not values.size and (fill is None or rows.max() >= 0):
            raise BlockError("row number outside an empty array")
        return _made_here(backend, _host_take(backend, values, rows, fill, kind), kind)
    with _Work(backend) as work:
        kind, values = work.column(values)
        rows_kind, rows = work.column(rows)
        if rows_kind != "i32":
            raise BlockError(f"row numbers must be i32, not {rows_kind}")
        if not rows.size:
            return work.empty(kind)
        if not values.size:
            host = rows.view(np.int32) if not work.device else \
                work.device.download(rows.buffer, rows.size).view(np.int32)
            if fill is None or host.max() >= 0:
                raise BlockError("row number outside an empty array")
            return work.result(work.words(rows.size, np.repeat(_bits(fill, kind), rows.size)), kind)
        if fill is None:
            taken = work.launch(_GATHER_SOURCE, rows.size, [], [values, rows])
        else:
            taken = work.launch(_GATHER_FILL_SOURCE, rows.size, [int(_bits(fill, kind)[0])],
                                [values, rows])
        return work.result(taken, kind)


def group_by(keys, values=None, ops=(), backend=None):
    """One row per distinct key, in key order: {"key", "count"} plus one column per op
    ("add", "min", "max") over `values`. Float sums are folded in a fixed order."""
    ops = tuple(ops)
    if any(op not in OPS for op in ops):
        raise BlockError(f"ops must be taken from {OPS}")
    if bool(ops) != (values is not None):
        raise BlockError("give both values and ops, or neither")
    backend = _backend_of(backend, keys, values)
    host = _on_host(backend, keys, *([values] if ops else []))
    # f32 columns stay on the card: their fold order is fixed by the kernels
    if host and not (ops and host[1][0] == "f32"):
        kind, keys = host[0]
        value_kind, values = host[1] if ops else (None, None)
        if ops and values.size != keys.size:
            raise BlockError("keys and values differ in length")
        return _host_group(backend, keys, kind, values, value_kind, ops)
    with _Work(backend) as work:
        kind, keys = work.column(keys)
        value_kind = None
        if ops:
            value_kind, values = work.column(values)
            if values.size != keys.size:
                raise BlockError("keys and values differ in length")
        n = keys.size
        if not n:
            empty = {"key": work.empty(kind), "count": work.empty("u32")}
            return empty | {op: work.empty(value_kind) for op in ops}
        if (not ops or value_kind != "f32") and n < (1 << 29):
            return _hash_group(work, keys, kind, values, value_kind, ops)
        sorted_key, position = _sort(work, keys, kind)
        heads = work.launch(_HEAD_SOURCE, n, [], [sorted_key])
        ids = work.scanner(heads, inclusive=True)()
        groups = work.last(ids)
        starts, ends = work.words(groups), work.words(groups)
        work.launch(_START_SOURCE, n, [], [heads, ids, starts])
        count = work.launch(_SIZE_SOURCE, groups, [n], [starts, ends])
        first = work.launch(_GATHER_SOURCE, groups, [], [position, starts])
        key = work.launch(_GATHER_SOURCE, groups, [], [keys, first])
        table = {"key": work.result(key, kind), "count": work.result(count, "u32")}
        if ops:
            ordered = work.launch(_GATHER_SOURCE, n, [], [values, position])
            for op in ops:
                running = _segmented(work, ordered, heads, value_kind, op, True)
                total = work.launch(_GATHER_SOURCE, groups, [], [running, ends])
                table[op] = work.result(total, value_kind)
        return table


def join(left, right, how="inner", backend=None):
    """(left rows, right rows), i32, of the pairs with equal keys: in left order, matches of one
    left row in right order. how="left" also keeps unmatched left rows, with right row -1."""
    if how not in ("inner", "left"):
        raise BlockError('how must be "inner" or "left"')
    backend = _backend_of(backend, left, right)
    host = _on_host(backend, left, right)
    if host:
        (kind, left_host), (right_kind, right_host) = host
        if kind != right_kind:
            raise BlockError(f"join keys differ in type: {kind} and {right_kind}")
        rows = _host_join(left_host, right_host, how, kind, HOST_ROWS[backend])
        if rows:
            return tuple(_made_here(backend, r, "i32") for r in rows)
    with _Work(backend) as work:
        kind, left = work.column(left)
        right_kind, right = work.column(right)
        if kind != right_kind:
            raise BlockError(f"join keys differ in type: {kind} and {right_kind}")
        nothing = work.empty("i32"), work.empty("i32")
        if not left.size or (not right.size and how == "inner"):
            return nothing
        if not right.size:
            rows = np.arange(left.size, dtype=np.uint32)
            unmatched = np.full(left.size, _NAN_KEY, np.uint32)
            return (work.result(work.words(left.size, rows), "i32"),
                    work.result(work.words(left.size, unmatched), "i32"))
        if right.size < (1 << 28):
            hashed = _hash_join(work, left, right, kind, how)
            if hashed is not None:
                return hashed
        right_key, right_position = _sort(work, right, kind)
        left_key = work.launch(_KEY_SOURCE[kind], left.size, [0], [left, work.words(left.size)])
        first = work.words(left.size)
        counts = work.launch(_MATCH_SOURCE, left.size, [_NAN_KEY, int(kind == "f32")],
                             [left_key, right_key, first])
        per_row = counts if how == "inner" else \
            work.launch(_AT_LEAST_ONE_SOURCE, left.size, [], [counts])
        if work.device:
            work.device.check()
        # an f32 estimate is enough to refuse a result whose u32 offsets could wrap around
        estimate = Flow("u32").map("f32(x)", "f32").reduce(
            work.result(per_row, "u32"), "add", work.backend)
        if estimate >= _MAX_ROWS:
            raise BlockError(f"the join would give about {estimate:.0f} rows; the limit is {_MAX_ROWS}")
        ends = work.scanner(per_row, inclusive=True)()
        total = work.last(ends)
        if not total:
            return nothing
        right_rows = work.words(total)
        left_rows = work.launch(_EXPAND_SOURCE, total, [],
                                [ends, first, counts, right_position, right_rows])
        return work.result(left_rows, "i32"), work.result(right_rows, "i32")

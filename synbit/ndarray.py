"""Multi-dimensional arrays over synbit.array: shapes, broadcasting, axis reductions, matmul.

    import synbit.ndarray as nd
    a = nd.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])      # shape (2, 3)
    b = (a.T @ a + a.sum(axis=0)) * 2                      # lazy; runs when a value is read
    print(b.shape, np.asarray(b))

An NDArray is a row-major one-dimensional `synbit.array.Array` plus a shape. Reshape is free;
transpose, slicing and broadcasting are lazy gathers that fuse into the next element-wise
kernel. Axis reductions and matmul are one kernel with one thread per output element that
adds in a fixed order (index 0, 1, 2 ...), so every backend gives the same bits. Types follow
synbit.array (i32 / u32 / f32 / bool, no mixing); details are in docs/NDARRAY.md.
"""
import builtins
import math
import operator

import numpy as np

from . import array as sa

INDEX_LIMIT = np.iinfo(np.int32).max
_BINARY = ("add", "sub", "mul", "truediv", "floordiv", "mod", "and", "or", "xor",
           "lshift", "rshift", "eq", "ne", "lt", "le", "gt", "ge")


# ---- shapes ------------------------------------------------------------------------------
def _check_size(shape):
    size = math.prod(shape)
    if size > INDEX_LIMIT:
        raise OverflowError(f"shape {shape} has {size} elements; element positions are 32-bit")
    return size


def _shape_of(shape):
    shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
    if not shape:
        raise ValueError("zero-dimensional arrays are not supported: use a shape with at least one axis")
    if builtins.any(not isinstance(d, (int, np.integer)) or d < 0 for d in shape):
        raise ValueError(f"shape {shape} must hold non-negative integers")
    return tuple(int(d) for d in shape)


def _axis_of(axis, ndim):
    if not isinstance(axis, (int, np.integer)) or isinstance(axis, bool):
        raise TypeError(f"axis must be an integer, got {axis!r}")
    if not -ndim <= axis < ndim:
        raise ValueError(f"axis {axis} is out of bounds for an array of {ndim} dimensions")
    return int(axis) % ndim


def _strides(shape):
    strides, step = [], 1
    for d in reversed(shape):
        strides.append(step)
        step *= d
    return tuple(reversed(strides))


def broadcast_shapes(*shapes):
    """The shape NumPy's broadcasting rule gives, or ValueError naming the shapes that clash."""
    ndim = builtins.max(len(s) for s in shapes)
    result = []
    for position in range(1, ndim + 1):
        sizes = {s[-position] for s in shapes if len(s) >= position} - {1}
        if len(sizes) > 1:
            raise ValueError(f"shapes {', '.join(str(tuple(s)) for s in shapes)} cannot be broadcast together")
        result.append(sizes.pop() if sizes else 1)
    return tuple(reversed(result))


def _gather(flat, shape, strides, offset):
    """The one-dimensional Array whose element t (row-major in `shape`) is
    flat[offset + sum(coordinate_d * strides[d])]. A lazy gather: it fuses into what reads it."""
    size = _check_size(shape)
    if size == 0:
        return flat[:0]
    if offset == 0 and tuple(strides) == _strides(shape) and size == flat.size:
        return flat
    ctx = flat._ctx
    position = None
    out_strides = _strides(shape)
    for d, (extent, out, stride) in enumerate(zip(shape, out_strides, strides)):
        if extent == 1 or stride == 0:
            continue
        coordinate = ctx.arange(size)
        if out != 1:
            coordinate = coordinate // out
        if d != 0:
            coordinate = coordinate % extent
        term = coordinate if stride == 1 else coordinate * stride
        position = term if position is None else position + term
    if position is None:
        position = ctx.full(size, offset, "i32")
    elif offset:
        position = position + offset
    return flat[position]


# ---- the array ---------------------------------------------------------------------------
class NDArray:
    """A row-major array of one to many dimensions. Operators build a graph; reading runs it."""

    __array_priority__ = 1000
    __array_ufunc__ = None          # NumPy operators defer to ours instead of converting
    __hash__ = None

    def __init__(self, *_):
        raise TypeError("make arrays with synbit.ndarray.array(), zeros(), arange() ...")

    @classmethod
    def _wrap(cls, flat, shape):
        shape = _shape_of(shape)
        if _check_size(shape) != flat.size:
            raise ValueError(f"cannot give {flat.size} elements the shape {shape}")
        self = object.__new__(cls)
        self._flat, self._shape = flat, shape
        return self

    # ---- properties ------------------------------------------------------------------
    shape = property(lambda self: self._shape)
    ndim = property(lambda self: len(self._shape))
    size = property(lambda self: self._flat.size)
    dtype = property(lambda self: self._flat.dtype)
    kind = property(lambda self: self._flat.kind)

    def __len__(self):
        return self._shape[0]

    # ---- reading ---------------------------------------------------------------------
    def eval(self):
        self._flat.eval()
        return self

    def to_numpy(self):
        return self._flat.to_numpy().reshape(self._shape)

    def __array__(self, dtype=None, copy=None):
        values = self.to_numpy()
        return values if dtype is None else values.astype(dtype)

    def tolist(self):
        return self.to_numpy().tolist()

    def item(self):
        return self._flat.item()

    def __iter__(self):
        return (self[i] for i in range(self._shape[0]))

    def __bool__(self):
        return bool(self._flat)

    def __repr__(self):
        return f"synbit.ndarray({np.array2string(self.to_numpy(), separator=', ')}, dtype={self.kind})"

    __str__ = __repr__

    def copy(self):
        return self

    def astype(self, dtype):
        return NDArray._wrap(self._flat.astype(dtype), self._shape)

    # ---- shape changes ---------------------------------------------------------------
    def reshape(self, *shape):
        shape = shape[0] if len(shape) == 1 and not isinstance(shape[0], (int, np.integer)) else shape
        shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
        if shape.count(-1) > 1:
            raise ValueError("only one dimension can be -1")
        if -1 in shape:
            known = math.prod(d for d in shape if d != -1)
            if known == 0 or self.size % known:
                raise ValueError(f"cannot reshape {self.size} elements into {shape}")
            shape = tuple(self.size // known if d == -1 else d for d in shape)
        return NDArray._wrap(self._flat, shape)

    def ravel(self):
        return NDArray._wrap(self._flat, (self.size,))

    flatten = ravel

    def transpose(self, *axes):
        axes = axes[0] if len(axes) == 1 and not isinstance(axes[0], (int, np.integer)) else axes
        axes = tuple(reversed(range(self.ndim))) if not axes else tuple(_axis_of(a, self.ndim) for a in axes)
        if sorted(axes) != list(range(self.ndim)):
            raise ValueError(f"axes {axes} are not a permutation of {self.ndim} dimensions")
        return self._view(tuple(self._shape[a] for a in axes), tuple(_strides(self._shape)[a] for a in axes), 0)

    T = property(lambda self: self.transpose())

    def swapaxes(self, a, b):
        order = list(range(self.ndim))
        a, b = _axis_of(a, self.ndim), _axis_of(b, self.ndim)
        order[a], order[b] = order[b], order[a]
        return self.transpose(order)

    def expand_dims(self, axis):
        axis = _axis_of(axis, self.ndim + 1)
        return NDArray._wrap(self._flat, self._shape[:axis] + (1,) + self._shape[axis:])

    def squeeze(self, axis=None):
        if axis is None:
            shape = tuple(d for d in self._shape if d != 1) or (1,)
        else:
            axis = _axis_of(axis, self.ndim)
            if self._shape[axis] != 1:
                raise ValueError(f"cannot squeeze axis {axis} of size {self._shape[axis]}")
            shape = self._shape[:axis] + self._shape[axis + 1:] or (1,)
        return NDArray._wrap(self._flat, shape)

    def broadcast_to(self, shape):
        shape = _shape_of(shape)
        if len(shape) < self.ndim:
            raise ValueError(f"cannot broadcast {self._shape} to {shape}")
        own = (1,) * (len(shape) - self.ndim) + self._shape
        strides = (0,) * (len(shape) - self.ndim) + _strides(self._shape)
        for want, have in zip(shape, own):
            if have not in (1, want):
                raise ValueError(f"cannot broadcast {self._shape} to {shape}")
        strides = tuple(0 if have == 1 else s for have, s in zip(own, strides))
        return self._view(shape, strides, 0)

    def _view(self, shape, strides, offset):
        return NDArray._wrap(_gather(self._flat, shape, strides, offset), shape)

    # ---- indexing --------------------------------------------------------------------
    def __getitem__(self, key):
        key = key if isinstance(key, tuple) else (key,)
        # identity tests: an array used as an index must not be compared with == here
        ellipses = [at for at, part in enumerate(key) if part is Ellipsis]
        new_axes = builtins.sum(part is None for part in key)
        if len(ellipses) > 1:
            raise IndexError("an index can have a single ellipsis")
        if ellipses:
            at = ellipses[0]
            filler = (slice(None),) * (self.ndim - (len(key) - 1 - new_axes))
            key = key[:at] + filler + key[at + 1:]
        if len(key) - new_axes > self.ndim:
            raise IndexError(f"too many indices for an array of {self.ndim} dimensions")
        shape, strides, offset, axis = [], [], 0, 0
        source = _strides(self._shape)
        for part in key:
            if part is None:
                shape.append(1)
                strides.append(0)
            elif isinstance(part, slice):
                start, stop, step = part.indices(self._shape[axis])
                shape.append(len(range(start, stop, step)))
                strides.append(source[axis] * step)
                offset += start * source[axis]
                axis += 1
            elif isinstance(part, (int, np.integer)) and not isinstance(part, bool):
                extent = self._shape[axis]
                if not -extent <= part < extent:
                    raise IndexError(f"index {part} is out of bounds for axis {axis} with size {extent}")
                offset += (int(part) % extent) * source[axis]
                axis += 1
            else:
                raise IndexError("only integers, slices, None and ... index an NDArray")
        for rest in range(axis, self.ndim):
            shape.append(self._shape[rest])
            strides.append(source[rest])
        if not shape:
            return self._flat[offset]
        return self._view(tuple(shape), tuple(strides), offset)

    def __setitem__(self, key, value):
        raise TypeError("arrays are immutable: build a new one, e.g. where(mask, value, a)")

    # ---- element-wise ----------------------------------------------------------------
    def _binary(self, name, other, reflected=False):
        if isinstance(other, (list, tuple, np.ndarray, sa.Array)):
            other = asarray(other, context=self._flat._ctx)
        if isinstance(other, NDArray):
            shape = broadcast_shapes(self._shape, other._shape)
            left, right = self.broadcast_to(shape)._flat, other.broadcast_to(shape)._flat
        elif isinstance(other, (bool, int, float, np.bool_, np.integer, np.floating)):
            shape, left, right = self._shape, self._flat, other
        else:
            return NotImplemented
        function = getattr(operator, f"{name}_" if name in ("and", "or") else name)
        result = function(right, left) if reflected else function(left, right)
        if result is NotImplemented:
            return NotImplemented
        return NDArray._wrap(result, shape)

    def __neg__(self):
        return NDArray._wrap(-self._flat, self._shape)

    def __pos__(self):
        return self

    def __abs__(self):
        return NDArray._wrap(abs(self._flat), self._shape)

    def __invert__(self):
        return NDArray._wrap(~self._flat, self._shape)

    def __pow__(self, power):
        return NDArray._wrap(self._flat ** power, self._shape)

    def clip(self, low=None, high=None):
        return NDArray._wrap(self._flat.clip(low, high), self._shape)

    # ---- reductions ------------------------------------------------------------------
    def sum(self, axis=None, keepdims=False):
        """Sum; integers wrap at 32 bits. Along an axis the terms add in index order."""
        return self._reduce("add", axis, keepdims)

    def min(self, axis=None, keepdims=False):
        return self._reduce("min", axis, keepdims)

    def max(self, axis=None, keepdims=False):
        return self._reduce("max", axis, keepdims)

    def mean(self, axis=None, keepdims=False):
        if self.kind != "f32":
            raise TypeError("mean needs an f32 array: use astype('f32')")
        if axis is None:
            total = self._flat.mean()
            return total if not keepdims else _scalar_array(total, self.ndim, self._flat._ctx, 'f32')
        width = self._shape[_axis_of(axis, self.ndim)]
        total = self.sum(axis, keepdims)
        return total / np.float32(width) if width else total * np.float32("nan")

    def any(self, axis=None, keepdims=False):
        if axis is None and not keepdims:
            return self._flat.any()
        if not self.size:
            return _empty_reduction(self, axis, keepdims, "bool", False)
        return self._truth().max(axis, keepdims) != 0

    def all(self, axis=None, keepdims=False):
        if axis is None and not keepdims:
            return self._flat.all()
        if not self.size:
            return _empty_reduction(self, axis, keepdims, "bool", True)
        return self._truth().min(axis, keepdims) != 0

    def _truth(self):
        """As i32, 1 where an element is non-zero (NaN included) and 0 elsewhere."""
        return (self if self.kind == "bool" else self != 0).astype("i32")

    def _reduce(self, fn, axis, keepdims):
        if axis is None or (self.ndim == 1 and not keepdims):
            if axis is not None:
                _axis_of(axis, 1)
            value = getattr(self._flat, "sum" if fn == "add" else fn)()
            return value if not keepdims else _scalar_array(value, self.ndim, self._flat._ctx, 'i32' if self.kind == 'bool' else self.kind)
        axis = _axis_of(axis, self.ndim)
        width = self._shape[axis]
        kept = self._shape[:axis] + self._shape[axis + 1:]
        kind = "i32" if self.kind == "bool" else self.kind
        if width == 0:
            if fn != "add":
                raise ValueError(f"zero-size array to reduction operation {fn}imum which has no identity")
            return _empty_reduction(self, axis, keepdims, kind, 0)
        if math.prod(kept) == 0:
            result = self._flat._ctx.zeros(0, kind)
        else:
            ctx = self._flat._ctx
            if ctx._cards is not None and axis != 0 and self.ndim >= 2 \
                    and self._shape[0] >= len(ctx._cards) and self.size >= ctx._min_part * len(ctx._cards):
                rows = self._shape[0]
                parts_n = len(ctx._cards)
                spans = [(rows * k // parts_n, rows * (k + 1) // parts_n) for k in range(parts_n)]
                host = self.to_numpy()
                sub_parts = ctx._map_cards(
                    spans,
                    lambda card, sp: asarray(host[sp[0]:sp[1]], context=card)._reduce(fn, axis, keepdims).to_numpy(),
                )
                merged = np.concatenate(sub_parts, axis=0)
                return asarray(merged, context=ctx)
            flat = self._flat.astype(kind)
            result = _axis_kernel(flat, fn, width, math.prod(self._shape[axis + 1:]), math.prod(kept))
        shape = kept if not keepdims else self._shape[:axis] + (1,) + self._shape[axis + 1:]
        return NDArray._wrap(result, shape)

    def argmax(self):
        return self._flat.argmax()

    def argmin(self):
        return self._flat.argmin()

    def __matmul__(self, other):
        return matmul(self, other)

    def __rmatmul__(self, other):
        return matmul(other, self)

    def dot(self, other):
        return dot(self, other)

    def diagonal(self):
        if self.ndim != 2:
            raise ValueError("diagonal needs a two-dimensional array")
        return self._view((builtins.min(self._shape),), (self._shape[1] + 1,), 0)

    def trace(self):
        return self.diagonal().sum()


def _install_operators():
    for name in _BINARY:
        setattr(NDArray, f"__{name}__", lambda self, other, _n=name: self._binary(_n, other))
        if name not in ("eq", "ne", "lt", "le", "gt", "ge"):
            setattr(NDArray, f"__r{name}__", lambda self, other, _n=name: self._binary(_n, other, True))


_install_operators()


def _scalar_array(value, ndim, ctx, kind):
    return NDArray._wrap(ctx.asarray(np.array([value]), kind), (1,) * ndim)


def _empty_reduction(array, axis, keepdims, kind, fill):
    """The reduction of an array with a zero-length axis (or an empty result): all `fill`."""
    ctx = array._flat._ctx
    axis = None if axis is None else _axis_of(axis, array.ndim)
    if axis is None:
        shape = (1,) * array.ndim if keepdims else ()
    else:
        shape = array._shape[:axis] + ((1,) if keepdims else ()) + array._shape[axis + 1:]
    if not shape:
        return np.dtype(sa.NUMPY[kind]).type(fill)
    return NDArray._wrap(ctx.full(math.prod(shape), fill, kind), shape)


# ---- kernels -----------------------------------------------------------------------------
_STEPS = {"add": "        acc = acc + x\n",
          "min": "        if x < acc:\n            acc = x\n",
          "max": "        if x > acc:\n            acc = x\n"}
_NAN = "        if x != x:\n            acc = x\n"
_AXIS = ("def k(t: index, a: {p}, width: i32, stride: i32) -> {r}:\n"
         "    base = (t // stride) * (width * stride) + t % stride\n    acc = a[base]\n"
         "    for i in range(1, width):\n        x = a[base + i * stride]\n{step}    return acc\n")
_MATMUL = ("def k(t: index, a: {p}, b: {p}, rows: i32, inner: i32, cols: i32) -> {r}:\n"
           "    col = t % cols\n    row = (t // cols) % rows\n    batch = t // (cols * rows)\n"
           "    left = (batch * rows + row) * inner\n    right = batch * inner * cols + col\n"
           "    acc = a[left] * b[right]\n    for i in range(1, inner):\n"
           "        acc = acc + a[left + i] * b[right + i * cols]\n    return acc\n")


def _run(flat_inputs, source, size, scalars, kind):
    ctx = flat_inputs[0]._ctx
    primary = ctx._cards[0] if ctx._cards is not None else ctx
    handles = [f._flat()._eval() for f in flat_inputs]
    return sa.Array._leaf(ctx, kind, primary._run(source, size, [*handles, *scalars]), size)


# ---- matmul in tiles ---------------------------------------------------------------------
TILE = 7                    # one thread computes TILE x TILE cells (97 registers, program format v6);
                            # 4 x 4 fitted the old 64-register limit but was 10-35% slower (RTX 4070)
TILED_CELLS = 1 << 20       # smaller products finish no later with one thread per cell (RTX 4070)


def _tiled_source(kind):
    """The matmul kernel whose thread computes a TILE x TILE block, so each loaded element is
    used TILE times. Every cell still adds its products in index order, so the bits match the
    one-cell kernel. Past the last row or column an index repeats the last one: the thread then
    computes and stores that cell again instead of reading outside the matrix."""
    steps = range(TILE)
    lines = [f"def k(t: index, a: {sa.PARAM[kind]}, b: {sa.PARAM[kind]}, out: {sa.PARAM[kind]}, "
             "rows: i32, inner: i32, cols: i32) -> None:",
             f"    wide = (cols + {TILE - 1}) // {TILE}",
             f"    tiles = (rows + {TILE - 1}) // {TILE} * wide",
             "    batch = t // tiles",
             "    tile = t % tiles",
             "    left = batch * rows * inner",
             "    right = batch * inner * cols",
             "    base = batch * rows * cols"]
    for name, limit, first in (("r", "rows", f"tile // wide * {TILE}"), ("c", "cols", f"tile % wide * {TILE}")):
        lines.append(f"    {name}0 = {first}")
        for i in steps[1:]:
            lines += [f"    {name}{i} = {name}0 + {i}", f"    if {name}{i} >= {limit}:", f"        {name}{i} = {limit} - 1"]
    lines += [f"    p{i} = left + r{i} * inner" for i in steps]
    lines += [f"    q{j} = right + c{j}" for j in steps]

    def products(pad, k, step):
        return ([f"{pad}x{i} = a[p{i} + {k}]" for i in steps]
                + [f"{pad}y{j} = b[q{j} + {k} * cols]" for j in steps]
                + [f"{pad}s{i}_{j} = {step.format(sum=f's{i}_{j}')}x{i} * y{j}" for i in steps for j in steps])

    lines += products("    ", "0", "")
    lines += ["    for k in range(1, inner):", *products("        ", "k", "{sum} + ")]
    lines += [f"    out[base + r{i} * cols + c{j}] = s{i}_{j}" for i in steps for j in steps]
    return "\n".join(lines) + "\n"


def _tiled_matmul(left, right, size, shape, kind):
    """The tiled kernel writes into an output array, which only pays off when nothing has to be
    replayed: a CPU check of a writing kernel replays every thread."""
    ctx = left._ctx
    primary = ctx._cards[0] if ctx._cards is not None else ctx
    rows, inner, cols = shape
    threads = size // (rows * cols) * (-(-rows // TILE)) * (-(-cols // TILE))
    handles = [f._flat()._eval() for f in (left, right)]
    out = primary._blank(size, kind)
    held = primary._run(_tiled_source(kind), threads, [*handles, out._eval(), *shape],
                        pick=lambda reply: reply["arrays"][2])
    return sa.Array._leaf(ctx, kind, held, size)


def _axis_kernel(flat, fn, width, stride, count):
    """Reduce `count` runs of `width` elements spaced `stride` apart (one axis of a row-major
    array); one thread per run, adding in index order."""
    step = _STEPS[fn] + (_NAN if fn != "add" and flat.kind == "f32" else "")
    source = _AXIS.format(p=sa.PARAM[flat.kind], r=sa.SCALAR[sa.STORED[flat.kind]], step=step)
    return _run([flat], source, count, [width, stride], flat.kind)


# ---- matmul ------------------------------------------------------------------------------
def matmul(a, b):
    """NumPy's matmul: (m,k)@(k,n), vectors, and stacks of matrices with broadcast batch axes.
    Every output element sums its k products in index order, so the f32 bits are the same on
    every backend (not NumPy's blocked order). i32 / u32 wrap at 32 bits."""
    a, b = _asarrays((a, b))
    ctx = a._flat._ctx
    if a.kind != b.kind:
        raise TypeError(f"matmul of {a.kind} and {b.kind} arrays: convert one with astype")
    if a.kind not in sa.NUMERIC:
        raise TypeError(f"matmul is not defined for {a.kind} arrays")
    left_vector, right_vector = a.ndim == 1, b.ndim == 1
    if left_vector:
        a = a.reshape(1, -1)
    if right_vector:
        b = b.reshape(-1, 1)
    rows, inner = a.shape[-2:]
    inner_b, cols = b.shape[-2:]
    if inner != inner_b:
        raise ValueError(f"matmul: shapes {a.shape} and {b.shape} do not align ({inner} != {inner_b})")
    batch = broadcast_shapes(a.shape[:-2], b.shape[:-2])
    size = _check_size(batch + (rows, cols))
    if size == 0 or inner == 0:
        result = ctx.zeros(size, a.kind)
    elif ctx._cards is not None and not left_vector and not right_vector \
            and size >= ctx._min_part * len(ctx._cards) \
            and (a.ndim == 2 and b.ndim == 2 and rows >= len(ctx._cards)):
        parts_n = len(ctx._cards)
        spans = [(rows * k // parts_n, rows * (k + 1) // parts_n) for k in range(parts_n)]
        host_a, host_b = a.to_numpy(), b.to_numpy()
        pieces = ctx._map_cards(
            spans,
            lambda card, sp: (asarray(host_a[sp[0]:sp[1]], context=card) @ asarray(host_b, context=card)).to_numpy(),
        )
        return asarray(np.concatenate(pieces, axis=0), context=ctx)
    else:
        left = a.broadcast_to(batch + (rows, inner))._flat
        right = b.broadcast_to(batch + (inner, cols))._flat
        if size >= TILED_CELLS and not ctx.verify and ctx.backend != "cpu":
            result = _tiled_matmul(left, right, size, (rows, inner, cols), a.kind)
        else:
            source = _MATMUL.format(p=sa.PARAM[a.kind], r=sa.SCALAR[sa.STORED[a.kind]])
            result = _run([left, right], source, size, [rows, inner, cols], a.kind)
    shape = batch + (() if left_vector else (rows,)) + (() if right_vector else (cols,))
    return NDArray._wrap(result, shape) if shape else result.item()


def dot(a, b):
    """Inner product (vectors, giving a number), matrix product (two dimensions), or the sum
    over the last axis of `a` and the next-to-last of `b` (more dimensions, like NumPy)."""
    a, b = _asarrays((a, b))
    if a.ndim <= 2 and b.ndim <= 2:
        return matmul(a, b)
    if b.ndim == 1:
        return matmul(a, b)
    contracted = [b.ndim - 2, *[d for d in range(b.ndim) if d != b.ndim - 2]]
    # both sizes are spelled out: -1 cannot be inferred next to a zero-length axis
    flat_b = b.transpose(contracted).reshape(b.shape[-2], math.prod(b.shape[:-2]) * b.shape[-1])
    product = matmul(a.reshape(math.prod(a.shape[:-1]), a.shape[-1]), flat_b)
    return product.reshape(a.shape[:-1] + b.shape[:-2] + b.shape[-1:])


def outer(a, b):
    a, b = _asarrays((a, b))
    return a.ravel().reshape(-1, 1) * b.ravel().reshape(1, -1)


# ---- creation and functions --------------------------------------------------------------
def _context_of(*items):
    for item in items:
        if isinstance(item, NDArray):
            return item._flat._ctx
        if isinstance(item, sa.Array):
            return item._ctx
    return sa.context()


def asarray(data, dtype=None, context=None):
    """An NDArray from nested lists, a NumPy array, an Array (one-dimensional) or an NDArray.
    An Array or NDArray keeps its context; asking for another one is an error."""
    ctx = context or _context_of(data)
    if isinstance(data, (NDArray, sa.Array)):
        (data._flat if isinstance(data, NDArray) else data)._same_context(ctx)
    if isinstance(data, NDArray):
        return data if dtype is None else data.astype(dtype)
    if isinstance(data, sa.Array):
        return NDArray._wrap(data if dtype is None else data.astype(dtype), (data.size,))
    values = np.asarray(data)
    if values.ndim == 0:
        raise ValueError("zero-dimensional arrays are not supported: use a list with one element")
    return NDArray._wrap(ctx.asarray(values.reshape(-1), dtype), values.shape)


array = asarray


def _asarrays(items):
    """Every item as an NDArray, in the context of whichever item already has one."""
    items = list(items)
    ctx = _context_of(*items)
    return [asarray(item, context=ctx) for item in items]


def zeros(shape, dtype="f32", context=None):
    shape = _shape_of(shape)
    return NDArray._wrap((context or sa.context()).zeros(_check_size(shape), dtype), shape)


def ones(shape, dtype="f32", context=None):
    shape = _shape_of(shape)
    return NDArray._wrap((context or sa.context()).ones(_check_size(shape), dtype), shape)


def full(shape, value, dtype=None):
    shape = _shape_of(shape)
    return NDArray._wrap(sa.context().full(_check_size(shape), value, dtype), shape)


def arange(start, stop=None, step=1, dtype="i32"):
    flat = sa.context().arange(start, stop, step, dtype)
    return NDArray._wrap(flat, (flat.size,))


def eye(n, m=None, dtype="f32"):
    """n x m with ones on the diagonal."""
    m = n if m is None else m
    shape = _shape_of((n, m))
    ctx = sa.context()
    i = ctx.arange(_check_size(shape))
    flat = (i % m) == (i // m)
    return NDArray._wrap(flat.astype(dtype), shape)


def zeros_like(a):
    a = asarray(a)
    return zeros(a.shape, a.kind, a._flat._ctx)


def ones_like(a):
    a = asarray(a)
    return ones(a.shape, a.kind, a._flat._ctx)


def reshape(a, *shape):
    return asarray(a).reshape(*shape)


def transpose(a, *axes):
    return asarray(a).transpose(*axes)


def moveaxis(a, source, destination):
    a = asarray(a)
    source, destination = _axis_of(source, a.ndim), _axis_of(destination, a.ndim)
    order = [d for d in range(a.ndim) if d != source]
    order.insert(destination, source)
    return a.transpose(order)


def broadcast_to(a, shape):
    return asarray(a).broadcast_to(shape)


def _broadcast_all(*items):
    kinds = (NDArray, np.ndarray, list, tuple, sa.Array)
    ctx = _context_of(*items)
    arrays = [asarray(i, context=ctx) if isinstance(i, kinds) else None for i in items]
    shapes = [a.shape for a in arrays if a is not None]
    if not shapes:
        raise TypeError("at least one argument must be an array")
    shape = broadcast_shapes(*shapes)
    return shape, [i if a is None else a.broadcast_to(shape)._flat for i, a in zip(items, arrays)]


def where(condition, x, y):
    shape, (c, x, y) = _broadcast_all(condition, x, y)
    if not isinstance(c, sa.Array):     # one truth value for every element
        c = _context_of(x, y).full(math.prod(shape), bool(c), "bool")
    return NDArray._wrap(sa.where(c, x, y), shape)


def minimum(a, b):
    shape, (a, b) = _broadcast_all(a, b)
    return NDArray._wrap(sa.minimum(a, b), shape)


def maximum(a, b):
    shape, (a, b) = _broadcast_all(a, b)
    return NDArray._wrap(sa.maximum(a, b), shape)


def concatenate(arrays, axis=0):
    arrays = _asarrays(arrays)
    if not arrays:
        raise ValueError("need at least one array to concatenate")
    ndim = arrays[0].ndim
    axis = _axis_of(axis, ndim)
    for part in arrays:
        if part.ndim != ndim or part.shape[:axis] + part.shape[axis + 1:] != arrays[0].shape[:axis] + arrays[0].shape[axis + 1:]:
            raise ValueError(f"shapes {[p.shape for p in arrays]} differ outside axis {axis}")
    fronts = [moveaxis(p, axis, 0) for p in arrays]
    joined = sa.concatenate([f.ravel()._flat for f in fronts])
    length = builtins.sum(p.shape[axis] for p in arrays)
    rest = fronts[0].shape[1:]
    return moveaxis(NDArray._wrap(joined, (length,) + rest), 0, axis)


def stack(arrays, axis=0):
    arrays = _asarrays(arrays)
    if not arrays:
        raise ValueError("need at least one array to stack")
    axis = _axis_of(axis, arrays[0].ndim + 1)
    return concatenate([a.expand_dims(axis) for a in arrays], axis)


def sum(a, axis=None, keepdims=False):  # noqa: A001
    return asarray(a).sum(axis, keepdims)


def min(a, axis=None, keepdims=False):  # noqa: A001
    return asarray(a).min(axis, keepdims)


def max(a, axis=None, keepdims=False):  # noqa: A001
    return asarray(a).max(axis, keepdims)


def mean(a, axis=None, keepdims=False):
    return asarray(a).mean(axis, keepdims)


def any(a, axis=None, keepdims=False):  # noqa: A001
    return asarray(a).any(axis, keepdims)


def all(a, axis=None, keepdims=False):  # noqa: A001
    return asarray(a).all(axis, keepdims)


def eval(*arrays):  # noqa: A001
    """Evaluate one or more NDArrays together, fusing pending element-wise operations when possible."""
    if not arrays:
        return ()
    for item in arrays:
        if not isinstance(item, NDArray):
            raise TypeError(f"eval expected NDArray, got {type(item).__name__}")
    sa.eval(*(item._flat for item in arrays))
    return arrays[0] if len(arrays) == 1 else arrays

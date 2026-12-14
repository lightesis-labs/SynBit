"""Blocks over data bigger than the card or the RAM: read a file in chunks while the card works.

With ahead > 0 a multi-chunk .npy path on CUDA uses FileReader's two alternating buffers.
direct=True requests uncached disk reads on that path. Other backends and memmap views
prefetch into RAM. ahead=0 reads synchronously. Contiguous RAM needs no prefetch.

Results of the chunks are combined in chunk order, so they do not depend on timing:
- integer `add`, `min`, `max` and `count` equal the unchunked result bit for bit;
- float `add` sums each chunk the way `Flow.reduce` does and then adds the chunk sums in order:
  the same on every backend, with NaN bit patterns depending on the backend.
  The order can give different bits from one pass over the whole array;
- `collect` concatenates the kept values: equal to the unchunked result.
A flow that uses the position `i` is refused: `i` would restart at every chunk.
"""
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import NamedTuple

import numpy as np

from .blocks import BACKENDS, DTYPES, OPS, BlockError, DeviceArray, Flow, _device, _uses_position

DEFAULT_ROWS = 1 << 22      # elements per chunk: ~16 MB, many times the card's fixed cost per call
PREFETCH = 2                # chunks read ahead of the one the card is working on


def _open(data):
    """A one-dimensional array of the data: a path is memory-mapped, so nothing is read yet."""
    if isinstance(data, (str, os.PathLike)):
        data = np.load(data, mmap_mode="r")
        if isinstance(data, np.lib.npyio.NpzFile):
            data.close()
            raise BlockError("streaming needs a .npy file, not an archive")
    if not isinstance(data, np.ndarray) or data.ndim != 1:
        raise BlockError("streaming takes a one-dimensional array or the path of a .npy file")
    return data


def _check(flow, data, rows, ahead, backend, out):
    if not isinstance(flow, Flow):
        raise BlockError("the first argument must be a Flow")
    if backend is not None and backend not in BACKENDS:
        raise BlockError(f"backend must be one of {BACKENDS}")
    if not isinstance(rows, (int, np.integer)) or rows < 1:
        raise BlockError("rows must be a positive integer")
    if not isinstance(ahead, (int, np.integer)) or ahead < 0:
        raise BlockError("ahead must be a nonnegative integer")
    for stage in flow.stages:
        if _uses_position(stage[1]):
            raise BlockError("a streamed flow cannot use the position i: it would restart in each chunk")
    if data.dtype != DTYPES[flow.dtype]:
        raise BlockError(f"the data is {data.dtype}, the flow expects {flow.dtype}")
    if out is not None:
        if (not isinstance(out, np.ndarray) or out.ndim != 1 or not out.flags.writeable
                or out.dtype != DTYPES[flow.out_type]):
            raise BlockError(f"out must be a writable one-dimensional {flow.out_type} array")
        if out.size > 1 and abs(out.strides[0]) < out.itemsize:
            raise BlockError("out elements must not overlap")
        if np.shares_memory(data, out) or _same_file(data, out):
            raise BlockError("out must not overwrite the input")


def _mapped_file(array):
    while isinstance(array, np.ndarray):
        if isinstance(array, np.memmap) and array.filename is not None:
            return array.filename
        array = array.base
    return None


def _same_file(data, out):
    source, target = _mapped_file(data), _mapped_file(out)
    return source is not None and target is not None and os.path.samefile(source, target)


def _chunks(data, rows, ahead):
    """Only the consumer queues work. On early exit no producer waits for queue space."""
    starts = range(0, data.size, rows)
    if not ahead or len(starts) <= 1 or (data.flags.c_contiguous and _mapped_file(data) is None):
        for start in starts:
            yield np.ascontiguousarray(data[start:start + rows])
        return

    def read(start):
        # ascontiguousarray on a contiguous memmap would leave the page faults to the consumer.
        return np.array(data[start:start + rows], copy=True, order="C")

    with ThreadPoolExecutor(1) as reader:
        pending = deque()
        for start in starts:
            pending.append(reader.submit(read, start))
            if len(pending) > ahead:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


class _Borrowed(NamedTuple):
    """Like blocks._Stored, but the reader owns and reuses the buffer."""
    device: object
    buffer: object
    size: int


def _cuda_file(data, kind, rows, direct):
    from .fileio import ALIGN, DEFAULT_BLOCK, DEFAULT_DEPTH, FileReader

    device = _device("gpu")
    device.shared.bind()
    chunk_bytes = min(rows, data.size) * data.itemsize
    block = min(DEFAULT_BLOCK, max(ALIGN, chunk_bytes // ALIGN * ALIGN))
    depth = min(DEFAULT_DEPTH, -(-chunk_bytes // block))
    with FileReader(device.shared.gpu, block, depth, direct) as reader:
        with closing(reader.chunks(data.filename, chunk_bytes, data.offset, data.nbytes)) as chunks:
            for buffer, size in chunks:
                with DeviceArray(device, kind, _Borrowed(device, buffer, size // data.itemsize)) as chunk:
                    yield chunk


def _inputs(flow, source, rows, backend, ahead, direct, out=None):
    data = _open(source)
    _check(flow, data, rows, ahead, backend, out)
    rows, ahead = int(rows), int(ahead)
    # A memmap slice can be reversed, strided or modified privately. Only reopen explicit paths.
    cuda_file = backend == "gpu" and isinstance(source, (str, os.PathLike)) and ahead
    if direct and not cuda_file:
        raise BlockError("direct=True requires a .npy path, backend='gpu' and ahead > 0")
    if not data.size:
        return
    if cuda_file and (direct or data.size > rows):
        yield from _cuda_file(data, flow.dtype, rows, direct)
    elif backend == "gpu" and data.size > rows:
        device = _device(backend)
        buffer = device.alloc(rows)
        try:
            with closing(_chunks(data, rows, ahead)) as chunks:
                for values in chunks:
                    buffer.upload(values)
                    with DeviceArray(device, flow.dtype, _Borrowed(device, buffer, values.size)) as chunk:
                        yield chunk
        finally:
            device.free(buffer)
    else:
        yield from _chunks(data, rows, ahead)


def _combine(op, kind, total, part):
    """Fold the value of the next chunk into the running one (None: nothing kept yet)."""
    if part is None:
        return total
    if total is None:
        return part
    dtype = DTYPES[kind]
    a, b = dtype(total), dtype(part)
    if op == "add":
        with np.errstate(all="ignore"):
            return (a + b).item()               # integers wrap like the card's, floats add in f32
    return (b if (b < a if op == "min" else b > a) else a).item()   # the card's rule: NaN never wins


def reduce(flow, data, op="add", rows=DEFAULT_ROWS, backend=None, ahead=PREFETCH, *, direct=False):
    """`flow.reduce` over a large input in chunks; None for min/max when nothing is kept."""
    if op not in OPS:
        raise BlockError(f"op must be one of {OPS}")
    total = None
    with closing(_inputs(flow, data, rows, backend, ahead, direct)) as chunks:
        for chunk in chunks:
            total = _combine(op, flow.out_type, total, flow.reduce(chunk, op, backend))
    return DTYPES[flow.out_type](0).item() if total is None and op == "add" else total


def count(flow, data, rows=DEFAULT_ROWS, backend=None, ahead=PREFETCH, *, direct=False):
    """How many elements pass every filter, exactly (not wrapped at 2**32)."""
    with closing(_inputs(flow, data, rows, backend, ahead, direct)) as chunks:
        return sum(flow.count(chunk, backend) for chunk in chunks)


def collect(flow, data, rows=DEFAULT_ROWS, backend=None, out=None, ahead=PREFETCH, *, direct=False):
    """`flow.collect` over a large input in chunks.

    Without `out` the kept values are returned as one array. With `out` (for example an
    `np.lib.format.open_memmap` of the right dtype and a length that holds them all) they are
    written there chunk by chunk and the number of values is returned: the result need not fit
    in RAM either.
    """
    kept, parts = 0, []
    with closing(_inputs(flow, data, rows, backend, ahead, direct, out)) as chunks:
        for chunk in chunks:
            values = np.asarray(flow.collect(chunk, backend))
            if out is None:
                parts.append(values)
            else:
                if kept + values.size > out.size:
                    raise BlockError("out is too small for the kept values")
                out[kept:kept + values.size] = values
            kept += values.size
    if out is not None:
        return kept
    return np.concatenate(parts) if parts else np.empty(0, DTYPES[flow.out_type])

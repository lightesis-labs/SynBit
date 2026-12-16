"""A table of 32-bit columns in one file that describes itself and can be read straight onto a card.

Layout (all little-endian), format version 2 (version 1 files, which have no chunk bounds, are still read):

    prefix   magic "SBCL", version, header_len (bytes, includes the CRC), columns, rows (u64),
             zone_rows (u32, version 2: rows per chunk of the chunk bounds, 0 = none recorded)
    columns  per column: name length (u16), name (UTF-8), type (u8), has_valid (u8),
             data offset (u64), valid offset (u64), data CRC32, valid CRC32,
             bounds offset (u64), bounds CRC32 (version 2)
    header   ends with the CRC32 of everything before it, then zero padding to ALIGN
    bounds   version 2, at the next multiple of 8 after the header: for every column, per chunk of
             zone_rows rows the smallest and the largest present value (two words of the column's type),
             one block for all columns
    data     each column's values (rows * 4 bytes) and optional validity bits start at a
             multiple of ALIGN, so a column or a row range maps to one read and one copy

Validity is one bit per row (bit i of 32-bit word i // 32, least significant first); 1 = present.
Values of absent rows are stored as zero. Types are the 32-bit ones a kernel can read: i32, u32, f32.

Chunk bounds let a reader skip chunks a filter cannot match (`Table.chunk_bounds`). Absent rows do not
count; a chunk with no present row is stored as (largest value, smallest value), so low > high; a float
chunk holding a NaN is stored as (-inf, +inf) so that it is never skipped, and -0.0 is stored as +0.0
so that equal tables give equal bytes. Bounds are right for comparisons (<, <=, >, >=, ==) only.

The header CRC and the file size are always checked when a file is opened, so a damaged or truncated
file is refused. Column CRCs are checked by `Table.verify()`: they cost a pass over the data.
Writing goes to a temporary file that replaces the target in one step, so a reader sees the old
or the new file, never half of one. Numbers and comparison with JSON, CSV and Arrow: results/columns.md.

    write(path, {"price": prices, "age": (ages, ages_present)})
    table = Table.open(path)
    table.column("price")                    # numpy view onto the file, nothing copied
    table.take("price", indices)             # random rows, in the order asked
    with FileReader(gpu) as reader:
        buffers = table.to_gpu(reader, ["price"], start=1000, stop=2000)
    low, high = table.chunk_bounds("price", 1 << 22)     # per chunk of 4M rows; None if not recorded
"""
import mmap
import os
import struct
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import NamedTuple

import numpy as np

MAGIC = 0x4C434253  # "SBCL"
VERSION = 2
VERSIONS = (1, 2)  # versions this reads; version 1 has no chunk bounds
ALIGN = 4096  # the alignment unbuffered file reads need (synbit/fileio.py)
ZONE_ROWS = 1 << 16  # rows per chunk of the bounds `write` records unless told otherwise
PREFIX = struct.Struct("<IIIIQ")  # magic, version, header_len, columns, rows
ZONE_HEAD = struct.Struct("<I")  # version 2, after the prefix: zone_rows
COLUMN_TAIL = struct.Struct("<BBQQII")  # type, has_valid, data offset, valid offset, data crc, valid crc
ZONE_TAIL = struct.Struct("<QI")  # version 2, after the column tail: bounds offset, bounds crc
TYPES = {"i32": np.dtype("<i4"), "u32": np.dtype("<u4"), "f32": np.dtype("<f4")}
TYPE_CODES = list(TYPES)
MAX_NAME_BYTES = 255


VERIFY_BLOCK = 4 << 20   # bytes per piece when `Table.verify` runs on several threads


def _gf2_times(matrix, vector):
    total, row = 0, 0
    while vector:
        if vector & 1:
            total ^= matrix[row]
        vector >>= 1
        row += 1
    return total


def _gf2_square(matrix):
    return [_gf2_times(matrix, matrix[n]) for n in range(32)]


@lru_cache(maxsize=64)
def _zeros_operator(length):
    """The 32x32 bit matrix that advances a CRC32 over `length` zero bytes (zlib's crc32_combine, built once
    per length instead of on every call: blocks of one size share it)."""
    square = [0xEDB88320] + [1 << n for n in range(31)]  # one zero bit
    square = _gf2_square(_gf2_square(square))            # four bits, then each round doubles: 1 byte = 8 bits
    result = [1 << n for n in range(32)]
    while length:
        square = _gf2_square(square)                      # 8 bits, 16, 32, ...
        if length & 1:
            result = [_gf2_times(square, column) for column in result]
        length >>= 1
    return tuple(result)


def crc32_combine(crc1, crc2, length2):
    """CRC32 of the concatenation A+B from crc32(A), crc32(B) and len(B) (what zlib's C function of this
    name does; Python's zlib module does not expose it)."""
    if length2 <= 0:
        return crc1
    return _gf2_times(_zeros_operator(length2), crc1) ^ crc2


class ColumnsError(ValueError):
    """The file is damaged, truncated, of an unknown version, or the request does not fit it."""


def _up(n, to=ALIGN):
    return -(-n // to) * to


def _type_name(array):
    for name, dtype in TYPES.items():
        if array.dtype == dtype:
            return name
    raise ColumnsError(f"column type {array.dtype} is not one of {', '.join(TYPES)}")


def _pack_valid(valid):
    bits = np.zeros(_up(valid.size, 32), np.uint8)
    bits[:valid.size] = valid
    return np.packbits(bits, bitorder="little").view("<u4")


def _zones(values, present, kind, zone_rows):
    """Bytes of the chunk bounds of one column: per chunk of `zone_rows` rows (low, high) of the present
    values. `values` holds zero in absent rows."""
    dtype = TYPES[kind]
    if kind == "f32":
        top, bottom = np.inf, -np.inf
    else:
        top, bottom = np.iinfo(dtype).max, np.iinfo(dtype).min
    starts = np.arange(0, values.size, zone_rows)
    if present is None:
        low_from = high_from = values
    else:
        low_from, high_from = np.where(present, values, dtype.type(top)), np.where(present, values, dtype.type(bottom))
    low, high = np.minimum.reduceat(low_from, starts), np.maximum.reduceat(high_from, starts)
    if kind == "f32":
        nan = np.logical_or.reduceat(np.isnan(values), starts)
        zero = np.float32(0)  # -0.0 + 0.0 is +0.0
        low, high = np.where(nan, np.float32(-np.inf), low) + zero, np.where(nan, np.float32(np.inf), high) + zero
    return np.stack([low, high], axis=1).astype(dtype).tobytes()


def _parse(buffer, size):
    """(rows, columns, zone_rows, bounds) of a header held in `buffer`; the file is `size` bytes long."""
    if len(buffer) < PREFIX.size:
        raise ColumnsError("file is too short to be a column file")
    magic, version, header_len, count, rows = PREFIX.unpack_from(buffer)
    if magic != MAGIC:
        raise ColumnsError("not a column file (bad magic)")
    if version not in VERSIONS:
        raise ColumnsError(f"column file version {version} is not supported (this reads {VERSIONS})")
    head = PREFIX.size + (ZONE_HEAD.size if version >= 2 else 0)
    if header_len < head + 4 or header_len > size or len(buffer) < header_len:
        raise ColumnsError("header length is outside the file")
    crc, = struct.unpack_from("<I", buffer, header_len - 4)
    if zlib.crc32(bytes(buffer[:header_len - 4])) != crc:
        raise ColumnsError("header checksum does not match: the file is damaged")
    zone_rows = ZONE_HEAD.unpack_from(buffer, PREFIX.size)[0] if version >= 2 else 0
    chunks = -(-rows // zone_rows) if zone_rows else 0
    columns, bounds, at = {}, {}, head
    for _ in range(count):
        try:
            length, = struct.unpack_from("<H", buffer, at)
            name = bytes(buffer[at + 2:at + 2 + length]).decode("utf-8")
            kind, has_valid, data, valid, data_crc, valid_crc = COLUMN_TAIL.unpack_from(buffer, at + 2 + length)
            zone, zone_crc = ZONE_TAIL.unpack_from(buffer, at + 2 + length + COLUMN_TAIL.size) if version >= 2 else (0, 0)
        except (struct.error, UnicodeDecodeError) as error:
            raise ColumnsError(f"column record is damaged: {error}") from error
        at += 2 + length + COLUMN_TAIL.size + (ZONE_TAIL.size if version >= 2 else 0)
        if at > header_len - 4 or kind >= len(TYPE_CODES) or name in columns or has_valid > 1:
            raise ColumnsError("column record is damaged")
        words = -(-rows // 32) * 4
        end = max(data + 4 * rows, valid + words if has_valid else 0)
        if data % ALIGN or valid % ALIGN or end > size:
            raise ColumnsError(f"column {name!r} lies outside the file (truncated?)")
        if chunks:
            if zone % 8 or zone < header_len or zone + 8 * chunks > size:
                raise ColumnsError(f"chunk bounds of column {name!r} lie outside the file (truncated?)")
        elif zone or zone_crc:
            raise ColumnsError("column record is damaged")
        columns[name] = (TYPE_CODES[kind], bool(has_valid), data, valid, data_crc, valid_crc)
        bounds[name] = (zone, zone_crc)
    if at != header_len - 4:
        raise ColumnsError("column records do not fill the header")
    return rows, columns, zone_rows, bounds


class ColumnRef(NamedTuple):
    """One column of a column file, named instead of opened: pass it where a `.npy` path is accepted
    (`synbit.streaming`) and it is read in chunks, straight from the file onto the card."""
    path: str
    name: str

    def open(self):
        with Table.open(self.path) as table:
            return table.dense_map(self.name)


def write(path, columns, zone_rows=ZONE_ROWS):
    """Write {name: values} or {name: (values, present)} as one column file; returns its size.
    `values` is a one-dimensional i32, u32 or f32 array; `present` a boolean array of the same length.
    The smallest and largest value of every chunk of `zone_rows` rows are recorded for `Table.chunk_bounds`
    (0: none; the file is then a little smaller and costs no pass over the values)."""
    if not columns:
        raise ColumnsError("a column file needs at least one column")
    if not isinstance(zone_rows, (int, np.integer)) or not 0 <= zone_rows < 1 << 32:
        raise ColumnsError("zone_rows must be an integer from 0 to 2**32 - 1")
    prepared, rows = [], None
    for name, entry in columns.items():
        values, present = entry if isinstance(entry, tuple) else (entry, None)
        raw = name.encode("utf-8")
        if not name or len(raw) > MAX_NAME_BYTES:
            raise ColumnsError(f"column name must be 1 to {MAX_NAME_BYTES} bytes of UTF-8")
        values = np.asarray(values)
        if values.ndim != 1:
            raise ColumnsError(f"column {name!r} must be one-dimensional")
        if rows is not None and values.size != rows:
            raise ColumnsError(f"column {name!r} has {values.size} rows, the others {rows}")
        rows = values.size
        kind = _type_name(values)
        words = None
        if present is not None:
            present = np.asarray(present, dtype=bool)
            if present.shape != values.shape:
                raise ColumnsError(f"validity of column {name!r} does not match its length")
            values = np.where(present, values, np.zeros((), values.dtype))
            words = _pack_valid(present)
        values = np.ascontiguousarray(values, TYPES[kind])
        zones = _zones(values, present, kind, zone_rows) if zone_rows and values.size else b""
        prepared.append((name, raw, kind, values, words, zones))
    header_len = PREFIX.size + ZONE_HEAD.size + 4 + sum(
        2 + len(raw) + COLUMN_TAIL.size + ZONE_TAIL.size for _, raw, _, _, _, _ in prepared)
    zone_at = _up(header_len, 8)  # the bounds of all columns in one block after the header
    at = _up(zone_at + sum(len(zones) for *_, zones in prepared))
    records, bodies = [], []
    if zone_at < at:
        bodies.append((zone_at, b"".join(zones for *_, zones in prepared)))
    for name, raw, kind, values, words, zones in prepared:
        data, valid = at, 0
        at = _up(at + values.nbytes)
        body = values.tobytes()
        bodies.append((data, body))
        data_crc, valid_crc = zlib.crc32(body), 0
        if words is not None:
            valid, body = at, words.tobytes()
            at = _up(at + len(body))
            bodies.append((valid, body))
            valid_crc = zlib.crc32(body)
        records.append(struct.pack("<H", len(raw)) + raw + COLUMN_TAIL.pack(
            TYPE_CODES.index(kind), words is not None, data, valid, data_crc, valid_crc)
            + ZONE_TAIL.pack(zone_at if zones else 0, zlib.crc32(zones) if zones else 0))
        zone_at += len(zones)
    header = PREFIX.pack(MAGIC, VERSION, header_len, len(prepared), rows) + ZONE_HEAD.pack(zone_rows) \
        + b"".join(records)
    header += struct.pack("<I", zlib.crc32(header))
    folder = os.path.dirname(os.path.abspath(path))
    fd, temp = tempfile.mkstemp(dir=folder, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(header)
            for offset, body in bodies:
                f.seek(offset)
                f.write(body)
            f.truncate(at)
        os.replace(temp, path)
    except BaseException:
        os.remove(temp)
        raise
    return at


class Table:
    """An opened column file. The file is mapped, not read: `column` and `take` touch only what they need."""

    def __init__(self, path, rows, columns, size, zone_rows=0, bounds=None):
        self.path, self.rows, self._columns, self.size = path, rows, columns, size
        self.zone_rows, self._bounds, self._zone_cache = zone_rows, bounds or {}, {}
        self._file = open(path, "rb")
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ) if size else None

    @classmethod
    def open(cls, path):
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            head = f.read(PREFIX.size)
            if len(head) < PREFIX.size:
                raise ColumnsError("file is too short to be a column file")
            header_len = PREFIX.unpack(head)[2]
            f.seek(0)
            rows, columns, zone_rows, bounds = _parse(f.read(min(header_len, size)) if header_len <= size else head, size)
        return cls(path, rows, columns, size, zone_rows, bounds)

    def close(self):
        if self._map is not None:
            self._map.close()
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def names(self):
        return list(self._columns)

    def type(self, name):
        return self._entry(name)[0]

    def _entry(self, name):
        try:
            return self._columns[name]
        except KeyError:
            raise ColumnsError(f"no column named {name!r}") from None

    def _range(self, start, stop):
        stop = self.rows if stop is None else stop
        if not 0 <= start <= stop <= self.rows:
            raise ColumnsError(f"rows {start}:{stop} are outside the table ({self.rows} rows)")
        return start, stop

    def column(self, name, start=0, stop=None):
        """Read-only numpy view of the values of rows start:stop. Valid until the table is closed."""
        kind, _, data, _, _, _ = self._entry(name)
        start, stop = self._range(start, stop)
        return np.frombuffer(self._map, TYPES[kind], stop - start, data + 4 * start) if stop > start \
            else np.empty(0, TYPES[kind])

    def dense_map(self, name):
        """The values of a column that has no absent rows as a read-only `np.memmap` of the file, which
        keeps its own mapping (open or closed table alike): what `synbit.streaming` reads in chunks."""
        kind, has_valid, data, _, _, _ = self._entry(name)
        if has_valid and not self.present(name).all():
            raise ColumnsError(f"column {name!r} has absent rows: its placeholders would be read as values")
        if not self.rows:
            return np.empty(0, TYPES[kind])
        return np.memmap(self.path, TYPES[kind], "r", data, (self.rows,))

    def _zones(self, name):
        """The (chunks, 2) array of (low, high) per chunk of `zone_rows` rows; its checksum is checked on first use."""
        if name not in self._zone_cache:
            kind = self._entry(name)[0]
            offset, crc = self._bounds[name]
            raw = bytes(self._map[offset:offset + 8 * -(-self.rows // self.zone_rows)])
            if zlib.crc32(raw) != crc:
                raise ColumnsError(f"chunk bounds of column {name!r} do not match their checksum")
            self._zone_cache[name] = np.frombuffer(raw, TYPES[kind]).reshape(-1, 2)
        return self._zone_cache[name]

    def chunk_bounds(self, name, chunk_rows):
        """(low, high): the smallest and the largest present value of each chunk of `chunk_rows` rows (the
        last one may be shorter), as arrays of the column's type; None when the file records none.
        A chunk with no present row has low > high. A float chunk with a NaN is (-inf, +inf). Exact when
        `chunk_rows` is a multiple of `zone_rows`; otherwise each chunk gets the bounds of every recorded
        chunk it touches (wider, never narrower: skipping by them stays right). Use them for comparisons
        (<, <=, >, >=, ==); `!=` and NaN tests cannot rely on them."""
        kind = self._entry(name)[0]
        if not isinstance(chunk_rows, (int, np.integer)) or chunk_rows < 1:
            raise ColumnsError("chunk_rows must be a positive integer")
        if not self.zone_rows:
            return None
        if not self.rows:
            return np.empty(0, TYPES[kind]), np.empty(0, TYPES[kind])
        zones = self._zones(name)
        low, high = zones[:, 0], zones[:, 1]
        if chunk_rows % self.zone_rows == 0:
            starts = np.arange(0, len(zones), chunk_rows // self.zone_rows)
            return np.minimum.reduceat(low, starts), np.maximum.reduceat(high, starts)
        spans = [(a // self.zone_rows, (min(a + chunk_rows, self.rows) - 1) // self.zone_rows + 1)
                 for a in range(0, self.rows, chunk_rows)]
        return (np.array([low[a:b].min() for a, b in spans], TYPES[kind]),
                np.array([high[a:b].max() for a, b in spans], TYPES[kind]))

    def present(self, name):
        """Boolean array of the rows that hold a value, or None when the column has no gaps recorded."""
        _, has_valid, _, valid, _, _ = self._entry(name)
        if not has_valid:
            return None
        if not self.rows:
            return np.empty(0, bool)
        words = np.frombuffer(self._map, "<u4", -(-self.rows // 32), valid)
        return np.unpackbits(words.view(np.uint8), bitorder="little", count=self.rows).astype(bool)

    def take(self, name, indices):
        """Values and presence (or None) of the given rows, in the order given, copied out of the file."""
        indices = np.asarray(indices)
        if indices.size == 0:
            indices = indices.astype(np.int64)
        elif indices.dtype.kind not in "iu":
            raise ColumnsError("row indices must be integers")
        if indices.size and (indices.min() < 0 or indices.max() >= self.rows):
            raise ColumnsError(f"row index outside the table ({self.rows} rows)")
        values = self.column(name)[indices]
        present = self.present(name)
        return values, None if present is None else present[indices]

    def verify(self, workers=1):
        """Check every column's checksum (one pass over the file); raises ColumnsError on damage.
        `workers` > 1 splits the work into blocks on that many threads (zlib releases the GIL) and joins the
        block checksums with `crc32_combine`; the answer is the same, and the first damaged column in file
        order is the one reported."""
        view = memoryview(self._map)
        jobs = []
        for name, (_, has_valid, data, valid, data_crc, valid_crc) in self._columns.items():
            jobs.append((f"column {name!r} does not match its checksum", data, 4 * self.rows, data_crc))
            if has_valid:
                jobs.append((f"validity of column {name!r} does not match its checksum",
                             valid, -(-self.rows // 32) * 4, valid_crc))
            if self.zone_rows and self.rows:
                zone, zone_crc = self._bounds[name]
                jobs.append((f"chunk bounds of column {name!r} do not match their checksum",
                             zone, 8 * -(-self.rows // self.zone_rows), zone_crc))
        if workers > 1:
            blocks = [(start, min(VERIFY_BLOCK, at + size - start)) for _, at, size, _ in jobs
                      for start in range(at, at + size, VERIFY_BLOCK)]
            with ThreadPoolExecutor(workers) as pool:
                parts = iter(pool.map(lambda block: zlib.crc32(view[block[0]:block[0] + block[1]]), blocks))
            found = []
            for message, at, size, expected in jobs:
                crc = 0
                for start in range(at, at + size, VERIFY_BLOCK):
                    crc = crc32_combine(crc, next(parts), min(VERIFY_BLOCK, at + size - start))
                found.append(None if crc == expected else message)
        else:
            found = (None if zlib.crc32(view[at:at + size]) == expected else message
                     for message, at, size, expected in jobs)
        for message in found:
            if message:
                raise ColumnsError(message)

    def to_gpu(self, reader, names=None, start=0, stop=None):
        """{name: Buffer} holding rows start:stop of each column, read straight from the file with
        `reader` (a synbit.fileio.FileReader). One read and one copy per column."""
        start, stop = self._range(start, stop)
        out = {}
        try:
            for name in self.names if names is None else names:
                _, _, data, _, _, _ = self._entry(name)
                out[name], _ = reader.load(self.path, data + 4 * start, 4 * (stop - start))
        except BaseException:
            for buffer in out.values():
                buffer.free()
            raise
        return out

    def present_to_gpu(self, reader, name, start=0, stop=None):
        """Buffer of the validity words for rows start:stop; start must be a multiple of 32.
        Bit i of word w tells whether row start + 32 * w + i holds a value."""
        _, has_valid, _, valid, _, _ = self._entry(name)
        start, stop = self._range(start, stop)
        if not has_valid:
            raise ColumnsError(f"column {name!r} has no validity bits")
        if start % 32:
            raise ColumnsError("start must be a multiple of 32 for validity bits")
        buffer, _ = reader.load(self.path, valid + start // 8, -(-(stop - start) // 32) * 4)
        return buffer

    def to_arrow(self):
        """The table as a pyarrow.Table (needs pyarrow); Arrow copies a column only when it must."""
        import pyarrow as pa
        arrays = []
        for name in self.names:
            present = self.present(name)
            arrays.append(pa.array(self.column(name), mask=None if present is None else ~present))
        return pa.table(dict(zip(self.names, arrays)))


def from_arrow(path, table):
    """Write a pyarrow.Table of i32, u32 or f32 columns as a column file."""
    columns = {}
    for name in table.column_names:
        chunked = table[name]
        present = None if chunked.null_count == 0 else ~chunked.is_null().to_numpy(zero_copy_only=False)
        values = chunked.fill_null(0).to_numpy() if present is not None else chunked.to_numpy()
        columns[name] = values if present is None else (values, present)
    return write(path, columns)

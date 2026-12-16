"""Columns kept on the card between calls, within a byte budget.

A column asked for again is answered from the card (about 1 ms for 67 M rows) instead of being read
from the file each time (about 70 ms). The first ask uploads the column, which costs about as much as
one streamed pass, so a column asked for once is not worse off by much.

    cache = ColumnCache(max_bytes=2 << 30)
    streaming.reduce(flow, ColumnRef(path, "x"), backend="gpu", cache=cache)

- Least recently used columns leave first. A column in use by a running call is never evicted.
- A column larger than the budget, or one that cannot be made room for, is not cached: the call
  streams it as without a cache, with the same result.
- The key holds the file's modification time and size: a rewritten file is read again.
- Uploads and evictions happen under one lock, so a second caller of the same column waits for the
  first upload instead of repeating it, and calls for other columns wait too while one uploads.
- The whole column passes through host memory once while it is uploaded.
"""
import os
import threading
from collections import OrderedDict
from contextlib import contextmanager

import numpy as np

from .blocks import BlockError, put
from .columns import ColumnRef

CARDS = ("gpu", "vulkan")
MAX_ROWS = 1 << 32      # a count over more rows than this would wrap on the card


class _Entry:
    __slots__ = ("array", "nbytes", "leases")

    def __init__(self, array, nbytes):
        self.array, self.nbytes, self.leases = array, nbytes, 0


def _key(source):
    """Which bytes a source names: the file, the column and the file's version."""
    path, name = (source.path, source.name) if isinstance(source, ColumnRef) else (source, None)
    path = os.path.realpath(path)
    info = os.stat(path)
    return path, name, info.st_mtime_ns, info.st_size


class ColumnCache:
    def __init__(self, max_bytes, backend="gpu"):
        if not isinstance(max_bytes, (int, np.integer)) or max_bytes < 0:
            raise BlockError("max_bytes must be a nonnegative integer")
        if backend not in CARDS:
            raise BlockError("a column cache lives on a card: backend must be 'gpu' or 'vulkan'")
        self.max_bytes, self.backend = int(max_bytes), backend
        self._entries = OrderedDict()      # key -> _Entry, least recently used first
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @property
    def used_bytes(self):
        with self._lock:
            return sum(entry.nbytes for entry in self._entries.values())

    def __len__(self):
        with self._lock:
            return len(self._entries)

    def clear(self):
        """Drop every column that no call is using."""
        with self._lock:
            for key in [key for key, entry in self._entries.items() if not entry.leases]:
                self._entries.pop(key).array.free()

    @contextmanager
    def hold(self, source, data):
        """The column on the card for the length of the block, or None when it is not cached.

        `source` is a ColumnRef or a .npy path; `data` its opened one-dimensional array (nothing of it
        has been read yet when it is memory-mapped)."""
        entry = self._lease(source, data)
        try:
            yield None if entry is None else entry.array
        finally:
            if entry is not None:
                with self._lock:
                    entry.leases -= 1

    def _lease(self, source, data):
        nbytes = data.size * data.itemsize
        if nbytes > self.max_bytes or data.size >= MAX_ROWS:
            return None
        key = _key(source)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
                self.hits += 1
            else:
                if not self._make_room(key, nbytes):
                    return None
                self.misses += 1
                array = put(np.ascontiguousarray(data), self.backend)
                entry = self._entries[key] = _Entry(array, nbytes)
            entry.leases += 1
            return entry

    def _make_room(self, key, nbytes):
        """Evict unused columns, older versions of this one first, until nbytes fit."""
        for old in [old for old, entry in self._entries.items() if old[:2] == key[:2] and not entry.leases]:
            self._entries.pop(old).array.free()
        used = sum(entry.nbytes for entry in self._entries.values())
        for old in list(self._entries):
            if used + nbytes <= self.max_bytes:
                break
            if not self._entries[old].leases:
                used -= self._entries[old].nbytes
                self._entries.pop(old).array.free()
        return used + nbytes <= self.max_bytes

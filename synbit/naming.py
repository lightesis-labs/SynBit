"""Name of an array by its content, computed while copying it, block by block on several threads.

Equal (dtype, content) give equal names whatever the thread count. BLOCK_WORDS is part of the
name: changing it renames every array (names live only as long as a session).
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os

import numpy as np

BLOCK_WORDS = 1 << 18  # 1 MiB
_pool = ThreadPoolExecutor(min(16, os.cpu_count() or 1), thread_name_prefix="synbit-naming")


def name_array(dtype, words, copy=True):
    """(array, hex digest) for a one-dimensional uint32 array; copy=True returns a private copy."""
    out = np.empty_like(words) if copy else words

    def block(start):
        part = out[start:start + BLOCK_WORDS]
        if copy:
            part[:] = words[start:start + BLOCK_WORDS]
        return hashlib.sha256(part).digest()

    starts = range(0, words.size, BLOCK_WORDS)
    digests = map(block, starts) if len(starts) <= 1 else _pool.map(block, starts)
    return out, hashlib.sha256(dtype.encode() + b"".join(digests)).hexdigest()

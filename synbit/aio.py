"""Call a block without waiting for it: `await aio.run(flow.reduce, data, "add", backend="gpu")`.

The work runs on a shared pool of threads, so the caller (an `asyncio` loop, a server) keeps
working while the card is busy; the driver calls release the GIL. Runs of different threads
overlap on a CUDA card (see docs/BLOCKS.md). Any callable works: blocks, `Session` calls, tables.

A call that is still queued can be cancelled; one that has started runs to its end and its
result is dropped (a kernel cannot be stopped half way).
"""
import asyncio
import threading
from concurrent.futures import Future, ThreadPoolExecutor

_pool = None
_guard = threading.Lock()


def pool(workers=None):
    """The shared pool; `workers` (None: the standard library default) only takes effect when the
    pool is created, so set it before the first call."""
    global _pool
    with _guard:
        if _pool is None:
            _pool = ThreadPoolExecutor(workers, thread_name_prefix="synbit-aio")
        return _pool


def submit(fn, /, *args, **kwargs) -> Future:
    """Start `fn(*args, **kwargs)` on the pool; the Future holds its value or its exception."""
    return pool().submit(fn, *args, **kwargs)


async def run(fn, /, *args, **kwargs):
    """Await `fn(*args, **kwargs)` run on the pool; its exception is raised here."""
    return await asyncio.wrap_future(submit(fn, *args, **kwargs))


async def gather(*calls):
    """Await several `(fn, *args)` calls at once; results come back in the order given. If one
    raises, the exception is raised here and the rest still finish in the background."""
    return await asyncio.gather(*(run(*call) for call in calls))


def shutdown(wait=True):
    """Stop the shared pool (a later call makes a new one)."""
    global _pool
    with _guard:
        current, _pool = _pool, None
    if current is not None:
        current.shutdown(wait=wait, cancel_futures=True)

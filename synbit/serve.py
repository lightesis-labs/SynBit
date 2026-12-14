"""Batching server core: many small requests, one GPU launch per batch.

Design (docs/PAPER_NOTES.md, "Serving mode"):
  * one worker thread owns the CUDA context, the compiled kernel and the
    resident table (data shared by all requests, uploaded once);
  * clients call submit(); requests queue up while the GPU is busy, so batches
    grow with load by themselves (adaptive batching), up to max_batch; when idle
    a request waits at most max_wait seconds for company;
  * per batch: one upload of the request values, one launch (one GPU thread per
    request), one download of the answers; the buffers are allocated once.

The kernel has the shape  k(t, table: <type>s, requests: <type>s) -> <type>:
request t reads requests[t] and returns its answer; table is resident.
"""
import asyncio
import logging
import queue
import threading
import time
from concurrent.futures import Future

import numpy as np

from . import diagnostics
from .backends import Runner
from .compiler import compile_kernel
from .cuda import Gpu

log = logging.getLogger("synbit")


class BatchServer:
    def __init__(self, kernel, table, max_batch=1 << 16, max_wait=0.001):
        self.program = compile_kernel(kernel)
        if len(self.program.arrays) != 2 or self.program.scalars:
            raise ValueError("kernel must take exactly (table array, requests array)")
        self.table = np.ascontiguousarray(table).view(np.uint32)
        self.max_batch, self.max_wait = max_batch, max_wait
        self._queue = queue.SimpleQueue()
        self._stop = object()
        self._lock = threading.Lock()   # orders submissions against close()
        self._closed = False
        self._held = None               # taken from the queue, starts the next batch
        self.stats = {"batches": 0, "requests": 0, "largest": 0, "gpu_s": 0.0, "failed_batches": 0}
        self._ready = threading.Event()
        self._failure = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._failure:
            raise self._failure

    def submit(self, value):
        """Queue one request value (a 32-bit pattern); returns a Future of the answer.

        cancel() on the Future drops a request that has not started yet. From asyncio,
        await it with `asyncio.wrap_future`."""
        future = Future()
        self._put([(int(value) & 0xFFFFFFFF, future)])
        return future

    def submit_many(self, values):
        futures = [Future() for _ in values]
        self._put([(int(value) & 0xFFFFFFFF, future) for value, future in zip(values, futures)])
        return futures

    def submit_array(self, values):
        """Hand over an already formed batch (what a native front end does): one Future
        whose result is the array of answers. It runs as one launch of its own."""
        future = Future()
        values = np.ascontiguousarray(values).view(np.uint32)
        if not 0 < values.size <= self.max_batch:
            raise ValueError(f"batch size must be 1..{self.max_batch}")
        self._put([(values, future)])
        return future

    def close(self):
        """Answer everything already queued, then stop. Later submissions raise."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._queue.put(self._stop)
        self._thread.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    async def asubmit(self, value):
        """Await one request value from asyncio."""
        return await asyncio.wrap_future(self.submit(value))

    async def asubmit_many(self, values):
        """Await a sequence of individual requests from asyncio."""
        return await asyncio.gather(*(asyncio.wrap_future(f) for f in self.submit_many(values)))

    async def asubmit_array(self, values):
        """Await a pre-formed numpy batch from asyncio."""
        return await asyncio.wrap_future(self.submit_array(values))

    async def aclose(self):
        """Close the server without blocking the asyncio event loop."""
        await asyncio.to_thread(self.close)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.aclose()

    def _put(self, items):
        with self._lock:
            if self._closed:
                raise RuntimeError("the batch server is closed")
            for item in items:
                self._queue.put(item)

    # ---- worker --------------------------------------------------------
    def _worker(self):
        try:
            gpu = Gpu()
            runner = Runner(gpu, self.program)
            table = gpu.alloc(self.table.nbytes).upload(self.table)
            requests = gpu.alloc(4 * self.max_batch)
            out = gpu.alloc(4 * self.max_batch)
        except Exception as e:   # reported to the constructor, not swallowed
            self._failure = e
            self._ready.set()
            return
        self._ready.set()
        while True:
            batch = self._collect()
            if batch is None:
                return
            self._run(gpu, runner, table, requests, out, batch)

    def _collect(self):
        first = self._queue.get() if self._held is None else self._held
        self._held = None
        if first is self._stop:
            return None
        if isinstance(first[0], np.ndarray):
            return [first]
        batch = [first]
        deadline = time.perf_counter() + self.max_wait
        while len(batch) < self.max_batch:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                # Spin, do not sleep: on Windows a timed wait rounds up to ~15 ms,
                # far more than max_wait (measured, results/serve.md).
                if time.perf_counter() >= deadline:
                    break
                continue
            if item is self._stop or isinstance(item[0], np.ndarray):
                self._held = item       # next batch, still ahead of later requests
                break
            batch.append(item)
        return batch

    def _run(self, gpu, runner, table, requests, out, batch):
        # Drops cancelled requests; the rest can no longer be cancelled under set_result().
        batch = [(value, future) for value, future in batch if future.set_running_or_notify_cancel()]
        if not batch:
            return
        whole = isinstance(batch[0][0], np.ndarray)
        n = batch[0][0].size if whole else len(batch)
        try:
            values = batch[0][0] if whole else np.fromiter((v for v, _ in batch), np.uint32, n)
            requests.upload(values)
            started = time.perf_counter()
            runner.reset_status()
            runner.launch(n, out, (), [(table, self.table.size), (requests, n)])
            runner.check()
            answers = out.download(n)
            self.stats["gpu_s"] += time.perf_counter() - started
        except Exception as e:   # every waiting client learns about the failure
            self.stats["failed_batches"] += 1
            if diagnostics.is_fault(e):   # the thread number is the request's place in the batch
                diagnostics.describe_fault(e, self.program, n, (), [self.table, values],
                                           f"serve/{gpu.label}", gpu.name, getattr(e, "launches", None))
            else:
                log.exception("batch of %d requests failed", n)
            for _, future in batch:
                future.set_exception(e)
            return
        if whole:
            batch[0][1].set_result(answers)
        else:
            for (_, future), answer in zip(batch, answers.tolist()):
                future.set_result(answer)
        stats = self.stats
        stats["batches"] += 1
        stats["requests"] += n
        stats["largest"] = max(stats["largest"], n)

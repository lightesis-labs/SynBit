"""The blocks of synbit.blocks over several cards at once.

    cards = Cards()                                   # every CUDA card; Cards("vulkan")
    cards.reduce(Flow("f32").map("x * x"), data, "add")

Every method takes a host array and answers in host memory, with the bits the same Flow gives on
one card of the same model. Small inputs, one-card setups and flows that read the position `i`
run whole on the first card. How each block is cut: docs/MULTI_GPU.md.
"""
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .blocks import (CARDS, DTYPES, BlockError, DeviceArray, Flow, _check_chunk, _check_reduce,
                     _device, _programs, _reduced, _upload, collect_plan, execute, fold_plan,
                     offset_scan_plan, partials_plan, reduce_plan, scan_plan, totals_plan)

MIN_PART = 1 << 20      # elements: below two such parts, splitting is not attempted


def listed_devices(backend):
    """What the backend's driver lists, as {"name", "kind"} in the order of the card indexes."""
    if backend == "gpu":
        from .cuda import device_names
        return [{"name": name, "kind": "discrete"} for name in device_names()]
    from .rust_core import vulkan_resident
    return vulkan_resident("devices")


def _default_devices(found):
    """The graphics cards; without one, whatever else can compute."""
    for wanted in (("discrete",), ("integrated", "virtual", "other"), ("cpu",)):
        picked = [i for i, device in enumerate(found) if device["kind"] in wanted]
        if picked:
            return picked
    return []


def _columns(bits, workers, lo, hi):
    """The elements of reduce workers lo..hi-1 out of `workers`, row after row: a reduce over
    them with hi-lo workers folds each worker's elements in the same order."""
    rows = bits.size // workers
    start = rows * workers
    return np.concatenate((bits[:start].reshape(rows, workers)[:, lo:hi].ravel(),
                           bits[start + lo:start + hi]))


def _on_card(card, plan, data):
    """Run `plan` on one card over `data`: host bits, or what _upload left on that card."""
    with card.session():
        source = _upload(card, data) if isinstance(data, np.ndarray) else data
        return execute(plan, source, card.backend)


class Cards:
    """devices: card indexes (None: all graphics cards). min_part: fewest elements worth a part.
    parts: parts per card; a card that finishes early takes the next one.

    `parts_run` counts the parts each card has run, in the order of `devices`."""

    def __init__(self, backend="gpu", devices=None, min_part=MIN_PART, parts=2):
        if backend not in CARDS:
            raise BlockError(f"backend must be one of {CARDS}")
        if min_part < 1 or parts < 1:
            raise BlockError("min_part and parts must be >= 1")
        found = listed_devices(backend)
        devices = _default_devices(found) if devices is None else list(devices)
        if not devices:
            raise BlockError(f"no {backend} card to use")
        for index in devices:
            if not isinstance(index, (int, np.integer)) or not 0 <= index < len(found):
                raise BlockError(f"no {backend} card {index!r}: {len(found)} listed")
        self.backend, self.devices = backend, [int(i) for i in devices]
        # Opening a CUDA card changes the thread's current context: not the caller's thread.
        with ThreadPoolExecutor(1) as setup:
            self._cards = setup.submit(lambda: [_device(backend, i) for i in self.devices]).result()
        self.names = [found[i]["name"] for i in self.devices]
        self.min_part, self.parts = min_part, parts
        self.parts_run = [0] * len(self.devices)
        self._count_lock = threading.Lock()

    # ---- blocks --------------------------------------------------------------
    def reduce(self, flow, data, op="add", threads=65536, fan=32):
        """Flow.reduce: one value; None for min/max when no element is left."""
        _check_reduce(op, threads, fan)
        bits = self._bits(flow, data)
        n = bits.size
        if not n:
            return _reduced(flow, op, None, None)
        whole = reduce_plan(flow, n, op, threads, fan)
        _programs(whole, self.backend)   # a bad expression is reported before any card starts
        workers = min(n, threads)
        spans = [] if flow.positional else self._spans(n, workers)
        if not spans:
            value = self._whole(whole, bits)
        else:
            partials = np.empty(workers, np.uint32)

            def part(span):
                lo, hi = span

                def run(card):
                    piece = _columns(bits, workers, lo, hi)
                    partials[lo:hi] = _on_card(card, partials_plan(flow, piece.size, op, hi - lo), piece)
                return run

            self._spread([part(span) for span in spans])
            value = self._whole(fold_plan(flow.out_type, workers, op, fan), partials)
        return _reduced(flow, op, value, lambda: self.count(flow, data, threads, fan))

    def count(self, flow, data, threads=65536, fan=32):
        """Flow.count: how many elements pass every filter."""
        return self.reduce(flow._counter(), data, "add", threads, fan)

    def collect(self, flow, data, chunk=8):
        """Flow.collect: the mapped values of the kept elements, in input order."""
        _check_chunk(chunk)
        bits = self._bits(flow, data)
        n, kind = bits.size, DTYPES[flow.out_type]
        if not n:
            return np.empty(0, kind)
        whole = collect_plan(flow, n, chunk)
        _programs(whole, self.backend)
        spans = [] if flow.positional else self._spans(n, n)
        if not spans:
            return self._whole(whole, bits).view(kind)

        def part(span):
            lo, hi = span
            return lambda card: _on_card(card, collect_plan(flow, hi - lo, chunk), bits[lo:hi])

        kept, _ = self._spread([part(span) for span in spans])
        return np.concatenate(kept).view(kind)

    def scan(self, flow, data, op="add", inclusive=True, chunk=8):
        """Flow.scan: running add/min/max of the mapped values."""
        flow._check_scan(op, chunk)
        bits = self._bits(flow, data)
        n, kind = bits.size, DTYPES[flow.out_type]
        if not n:
            return np.empty(0, kind)
        whole = scan_plan(flow, n, op, inclusive, chunk)
        _programs(whole, self.backend)
        chunks = -(-n // chunk)
        spans = [] if flow.positional else self._spans(n, chunks)
        if not spans:
            return self._whole(whole, bits).view(kind)
        # Parts are cut between chunks, so their chunk totals are those of the whole array.
        held = [None] * len(spans)

        def total(number, lo, hi):
            def run(card):
                piece = bits[lo * chunk:hi * chunk]
                with card.session():
                    held[number] = _upload(card, piece)
                    return _on_card(card, totals_plan(flow, piece.size, op, chunk), held[number])
            return run

        totals, owners = self._spread([total(k, *span) for k, span in enumerate(spans)])
        offsets = self._whole(scan_plan(Flow(flow.out_type), chunks, op, False, chunk),
                              np.concatenate(totals))

        def fill(number, lo, hi):
            def run(card):
                stored, held[number] = held[number], None     # released on this thread
                plan = offset_scan_plan(flow, stored.size, op, inclusive, chunk, offsets[lo:hi])
                return _on_card(card, plan, stored)
            return run

        filled, _ = self._spread([fill(k, *span) for k, span in enumerate(spans)], owners)
        return np.concatenate(filled).view(kind)

    # ---- sharing the work ----------------------------------------------------
    def _bits(self, flow, data):
        if not isinstance(flow, Flow):
            raise BlockError("the first argument must be a Flow")
        if isinstance(data, DeviceArray):
            raise BlockError("Cards takes host arrays: this one lives on one card, call .get() first")
        return flow._host_bits(data)

    def _spans(self, rows, units):
        """[lo, hi) ranges of `units` pieces of work over `rows` elements; empty: do not split."""
        cards = len(self._cards)
        count = min(cards * self.parts, rows // self.min_part, units)
        if cards < 2 or count < 2:
            return []
        return [(units * k // count, units * (k + 1) // count) for k in range(count)]

    def _whole(self, plan, bits):
        return self._spread([lambda card: _on_card(card, plan, bits)])[0][0]

    def _spread(self, tasks, owners=None):
        """Run every task(card), one thread per card: (results, the card slot of each task).

        Without `owners` each card starts with its own task and then takes the next one left.
        The first fault is raised after every card has stopped."""
        slots = len(self._cards)
        results, ran = [None] * len(tasks), [None] * len(tasks)
        rest, guard, failed = iter(range(slots, len(tasks))), threading.Lock(), threading.Event()

        def take():
            with guard:
                return next(rest, None)

        def mine(slot):
            if owners is not None:
                yield from (k for k, owner in enumerate(owners) if owner == slot)
                return
            number = slot if slot < len(tasks) else None
            while number is not None:
                yield number
                number = take()

        def serve(slot):
            for number in mine(slot):
                if failed.is_set():
                    return
                try:
                    results[number] = tasks[number](self._cards[slot])
                except BaseException:
                    failed.set()
                    raise
                ran[number] = slot
                with self._count_lock:
                    self.parts_run[slot] += 1

        busy = range(min(slots, len(tasks))) if owners is None else sorted(set(owners))
        with ThreadPoolExecutor(slots) as pool:
            futures = [pool.submit(serve, slot) for slot in busy]
        for future in futures:
            future.result()
        return results, ran

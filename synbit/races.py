"""Opt-in diagnostics for shared array accesses in the sequential Python run.

Shared memory (SLOAD/SSTORE) is checked too: a cell of a group's shared array is
identified together with the group and the number of barriers the group has passed,
so threads only conflict when no barrier lies between their accesses."""
from dataclasses import dataclass

from . import cpu_ref
from .isa import ATOMICS


@dataclass(frozen=True)
class Access:
    thread: int
    pc: int
    op: str
    value: int


@dataclass(frozen=True)
class Conflict:
    slot: int
    index: int
    first: Access
    second: Access


READS = ("LOAD", "SLOAD")
STORES = ("STORE", "SSTORE")


def _conflict(a, b):
    if a.thread == b.thread or (a.op in ATOMICS and b.op in ATOMICS):
        return False
    if a.op in STORES and b.op in STORES:
        return a.value != b.value
    return a.op not in READS or b.op not in READS


def check(p, n, scalars=(), arrays=()):
    """Report one conflicting pair per cell without modifying caller arrays.

    Threads run in order. Only the first read, first atomic and up to two
    distinct stored values are needed to witness a later conflict.
    """
    seen, reports = {}, {}

    def observe(thread, pc, op, slot, index, value):
        cell = slot, index
        if cell in reports:
            return
        access = Access(thread, pc, op, value)
        history = seen.setdefault(cell, {})
        for prior in history.values():
            if _conflict(prior, access):
                reports[cell] = Conflict(slot, index, prior, access)
                del seen[cell]
                return
        if op in STORES:
            if "store" not in history:
                history["store"] = access
            elif value != history["store"].value:
                history.setdefault("other", access)
        else:
            history.setdefault("read" if op in READS else "atomic", access)

    cpu_ref.run(p, n, scalars, [a.copy() for a in arrays], on_access=observe)
    return list(reports.values())

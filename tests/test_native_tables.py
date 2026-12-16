"""The table operations of the Rust core (rust/src/tables.rs), on arrays kept on a card, against
synbit.tables on the Python reference ("ref") or the Rust CPU backend for long columns."""
import itertools
import threading
import unittest

import numpy as np

from machine import CARDS, needs_a_card
from synbit import native_tables, rust_core, tables

_DTYPES = {"i32": np.int32, "u32": np.uint32, "f32": np.float32}


def column(kind, n, distinct, seed):
    """n values drawn from `distinct` of them, with the awkward ones of the type."""
    rng = np.random.default_rng(seed)
    if kind == "f32":
        special = [0.0, -0.0, np.inf, -np.inf, np.nan, 1e-45, -1e-45, 1e30, 1.0, 1.0000001]
        pool = np.concatenate([np.array(special, np.float32),
                               rng.standard_normal(max(distinct - len(special), 0)).astype(np.float32)])
        pool = pool[:max(distinct, 1)]
        values = rng.choice(pool, n).astype(np.float32)
        if n > 2:      # two different NaNs are one group
            values.view(np.uint32)[1] = 0xFFC00001
        return values
    info = np.iinfo(_DTYPES[kind])
    pool = np.concatenate([[info.min, info.max, 0], rng.integers(info.min, info.max, distinct)])
    return rng.choice(pool[:max(distinct, 1)], n).astype(_DTYPES[kind])


class Session:
    """A kept context of the Rust core, as a host language uses it."""

    def __init__(self, backend):
        self.call = rust_core.cuda_resident if backend == "gpu" else rust_core.vulkan_resident
        self.ctx = self.call("open")["ctx"]
        self.ids = itertools.count(1)
        self.sizes = {}

    def close(self):
        self.call("close", ctx=self.ctx)

    def put(self, values):
        id = next(self.ids)
        words = np.ascontiguousarray(values).view(np.uint32)
        self.call("upload", words, ctx=self.ctx, id=id)
        self.sizes[id] = words.size
        return id

    def get(self, id, kind):
        words = np.empty(self.sizes[id], np.uint32)
        self.call("download", words, ctx=self.ctx, id=id)
        return words.view(_DTYPES[kind])

    def op(self, name, outputs=1, **request):
        ids = [next(self.ids) for _ in range(outputs)]
        out = request.pop("out", None) or (ids[0] if outputs == 1 else ids)
        rows = self.call(name, ctx=self.ctx, out=out, **request)["rows"]
        for id in (out.values() if isinstance(out, dict) else out if isinstance(out, list) else [out]):
            self.sizes[id] = rows
        return out

    def sort(self, values, kind, descending=False, name="sort"):
        key = "values" if name == "sort" else "keys"
        out = self.op(name, **{key: self.put(values)}, kind=kind, descending=descending)
        return self.get(out, kind if name == "sort" else "i32")

    def group_by(self, keys, kind, values=None, value_kind=None, ops=()):
        names = ["key", "count", *ops]
        out = {name: next(self.ids) for name in names}
        request = {"keys": self.put(keys), "kind": kind, "ops": list(ops)}
        if ops:
            request |= {"values": self.put(values), "values_kind": value_kind}
        self.op("group_by", out=out, **request)
        kinds = {"key": kind, "count": "u32"}
        return {name: self.get(out[name], kinds.get(name, value_kind)) for name in names}

    def join(self, left, right, kind, how):
        out = self.op("join", outputs=2, left=self.put(left), right=self.put(right), kind=kind, how=how)
        return self.get(out[0], "i32"), self.get(out[1], "i32")

    def take(self, values, kind, rows, fill=None):
        word = None if fill is None else int(np.array([fill], _DTYPES[kind]).view(np.uint32)[0])
        out = self.op("take", values=self.put(values), rows=self.put(np.asarray(rows, np.int32)), fill=word)
        return self.get(out, kind)


def reference(n):
    """The Python interpreter is the independent reference; long columns use the Rust CPU."""
    return "ref" if n <= 300 else "cpu"


class Kernels(unittest.TestCase):
    def test_embedded_programs_match_the_sources(self):
        self.assertEqual(native_tables.PATH.read_text(encoding="utf-8"), native_tables.generate(),
                         "run: python -m synbit.native_tables")


@needs_a_card
class NativeTables(unittest.TestCase):
    # around the chunk of the folds (8), of the running sums (256) and over several radix blocks
    SIZES = (0, 1, 2, 9, 255, 257, 2049, 70_001)

    @classmethod
    def setUpClass(cls):
        cls.sessions = {backend: Session(backend) for backend in CARDS}

    @classmethod
    def tearDownClass(cls):
        for session in cls.sessions.values():
            session.close()

    def same(self, got, wanted, what):
        wanted = np.asarray(wanted)
        self.assertEqual(got.dtype, wanted.dtype, what)
        np.testing.assert_array_equal(got.view(np.uint32), wanted.view(np.uint32), what)

    def test_sort_and_argsort(self):
        for backend, session in self.sessions.items():
            for n, kind, descending in itertools.product(self.SIZES, _DTYPES, (False, True)):
                what = f"{backend} n={n} {kind} descending={descending}"
                values = column(kind, n, n // 3 + 4, seed=n)
                ref = reference(n)
                self.same(session.sort(values, kind, descending),
                          tables.sort(values, backend=ref, descending=descending), what)
                self.same(session.sort(values, kind, descending, name="argsort"),
                          tables.argsort(values, backend=ref, descending=descending), what)

    def test_group_by(self):
        ops = ("add", "min", "max")
        for backend, session in self.sessions.items():
            for n, kind, value_kind in itertools.product(self.SIZES, _DTYPES, _DTYPES):
                for distinct in (1, 7, n + 4):
                    if n > 2049 and (distinct == 1 or kind != value_kind):
                        continue
                    what = f"{backend} n={n} keys={kind} values={value_kind} distinct={distinct}"
                    keys = column(kind, n, distinct, seed=n + distinct)
                    values = column(value_kind, n, n + 4, seed=n + 1)
                    got = session.group_by(keys, kind, values, value_kind, ops)
                    wanted = tables.group_by(keys, values, ops, backend=reference(n))
                    for name in got:
                        self.same(got[name], wanted[name], f"{what} {name}")
            keys = column("u32", 1000, 50, seed=3)
            got = session.group_by(keys, "u32")
            wanted = tables.group_by(keys, backend="cpu")
            self.assertEqual(list(got), ["key", "count"])
            for name in got:
                self.same(got[name], wanted[name], name)

    def test_join(self):
        for backend, session in self.sessions.items():
            for (n, m), kind, how in itertools.product(
                    [(0, 0), (0, 5), (5, 0), (1, 1), (9, 3), (300, 40), (40, 300), (70_001, 900)],
                    _DTYPES, ("inner", "left")):
                what = f"{backend} {n}x{m} {kind} {how}"
                distinct = max(n, m) // 4 + 6
                left = column(kind, n, distinct, seed=n + m)
                right = column(kind, m, distinct, seed=n + m + 1)
                got = session.join(left, right, kind, how)
                wanted = tables.join(left, right, how, backend=reference(max(n, m)))
                self.same(got[0], wanted[0], f"{what} left rows")
                self.same(got[1], wanted[1], f"{what} right rows")
            nothing = session.join(np.arange(10, dtype=np.int32), np.arange(20, 25, dtype=np.int32), "i32", "inner")
            self.assertEqual([part.size for part in nothing], [0, 0])

    def test_join_too_long_is_refused(self):
        # 40000 x 40000 equal keys: 1.6e9 rows, more than u32 offsets may be trusted with
        same = np.zeros(40_000, np.uint32)
        for backend, session in self.sessions.items():
            with self.assertRaisesRegex(rust_core.RustError, "limit", msg=backend):
                session.join(same, same, "u32", "inner")
            self.assertEqual(session.sort(np.array([2, 1], np.uint32), "u32").tolist(), [1, 2])

    def test_take(self):
        for backend, session in self.sessions.items():
            values = column("f32", 1000, 1004, seed=1)
            rows = np.random.default_rng(2).integers(0, 1000, 500, dtype=np.int32)
            self.same(session.take(values, "f32", rows), tables.take(values, rows, backend="cpu"), backend)
            rows[::7] = -1
            self.same(session.take(values, "f32", rows, fill=-3.5),
                      tables.take(values, rows, backend="cpu", fill=-3.5), backend)
            empty = np.empty(0, np.int32)
            self.assertEqual(session.take(empty, "i32", [-1, -1], fill=7).tolist(), [7, 7])
            self.assertEqual(session.take(values, "f32", empty).size, 0)
            for case in [dict(values=values, rows=[0, 1000]), dict(values=values, rows=[-1]),
                         dict(values=values, rows=[5000], fill=0.0)]:
                with self.assertRaisesRegex(rust_core.RustError, "out of bounds", msg=backend):
                    session.take(case["values"], "f32", case["rows"], case.get("fill"))
            for fill in (None, 7):
                with self.assertRaisesRegex(rust_core.RustError, "empty array", msg=backend):
                    session.take(empty, "i32", [0], fill=fill)

    def test_failure_leaves_no_output_and_the_session_usable(self):
        for backend, session in self.sessions.items():
            values = session.put(np.arange(10, dtype=np.uint32))
            rows = session.put(np.array([3, 99], np.int32))
            out = session.put(np.arange(2, dtype=np.uint32))       # an earlier content
            with self.assertRaisesRegex(rust_core.RustError, "out of bounds"):
                session.call("take", ctx=session.ctx, values=values, rows=rows, out=out)
            with self.assertRaisesRegex(rust_core.RustError, "unknown device array", msg=backend):
                session.get(out, "u32")
            np.testing.assert_array_equal(session.get(values, "u32"), np.arange(10))
            self.assertEqual(session.sort(np.array([2, 1], np.uint32), "u32").tolist(), [1, 2])

    def test_bad_requests_change_nothing(self):
        for backend, session in self.sessions.items():
            a = session.put(np.arange(5, dtype=np.int32))
            b = session.put(np.arange(4, dtype=np.int32))
            keep = session.put(np.arange(3, dtype=np.int32))
            cases = [
                ("sort", dict(values=a, kind="i64", out=keep), "element type"),
                ("sort", dict(values=a, kind="i32", out=a), "of its own"),
                ("sort", dict(values=999_999, kind="i32", out=keep), "unknown device array"),
                ("sort", dict(values=a, kind="i32"), "missing out"),
                ("sort", dict(values=a, kind="i32", out=1 << 63), "missing out"),
                ("join", dict(left=a, right=b, kind="i32", out=[keep, keep]), "of its own"),
                ("join", dict(left=a, right=b, kind="i32", how="outer", out=[keep, keep + 1]), "how"),
                ("group_by", dict(keys=a, kind="i32", values=b, values_kind="i32", ops=["add"],
                                  out={"key": keep, "count": 901, "add": 902}), "differ in length"),
                ("group_by", dict(keys=a, kind="i32", ops=["mean"], out={"key": keep, "count": 901}), "ops"),
                ("group_by", dict(keys=a, kind="i32", values=a, out={"key": keep, "count": 901}), "both"),
                ("take", dict(values=a, rows=b, fill=1 << 32, out=keep), "32-bit"),
            ]
            for op, request, message in cases:
                with self.assertRaisesRegex(rust_core.RustError, message, msg=f"{backend} {op} {request}"):
                    session.call(op, ctx=session.ctx, **request)
            np.testing.assert_array_equal(session.get(keep, "i32"), np.arange(3), backend)

    def test_reused_output_and_growing_sizes(self):
        for backend, session in self.sessions.items():
            out = session.put(np.arange(100, dtype=np.uint32))
            for n in (5000, 3, 0, 700, 5000):
                values = column("u32", n, n + 4, seed=n)
                session.op("sort", values=session.put(values), kind="u32", out=out)
                np.testing.assert_array_equal(session.get(out, "u32"), np.sort(values), f"{backend} {n}")

    def test_kept_scratch_memory_never_shows_in_a_result(self):
        # a session keeps the working arrays of one call for the next: same sizes, other data
        ops = ("add", "min", "max")
        for backend, session in self.sessions.items():
            for n, seed in itertools.product((70_001, 2049, 70_001), range(3)):
                what = f"{backend} n={n} seed={seed}"
                keys = column("i32", n, 40 + seed, seed=seed)
                values = column("u32", n, n, seed=seed + 1)
                self.same(session.sort(keys, "i32"), np.sort(keys, kind="stable"), what)
                got = session.group_by(keys, "i32", values, "u32", ops)
                wanted = tables.group_by(keys, values, ops, backend="cpu")
                for name in got:
                    self.same(got[name], wanted[name], f"{what} {name}")
                right = column("i32", 300 + seed, 60, seed=seed + 2)
                got = session.join(keys[:500], right, "i32", "left")
                wanted = tables.join(keys[:500], right, "left", backend="cpu")
                self.same(got[0], wanted[0], f"{what} left rows")
                self.same(got[1], wanted[1], f"{what} right rows")

    def test_threads_share_one_session(self):
        for backend, session in self.sessions.items():
            inputs = [column("i32", 3000, 3000, seed=i) for i in range(8)]
            ids = [session.put(values) for values in inputs]
            outs = [session.put(np.zeros(1, np.int32)) for _ in inputs]
            errors = []

            def work(i):
                try:
                    for _ in range(3):
                        session.call("sort", ctx=session.ctx, values=ids[i], kind="i32", out=outs[i])
                except Exception as error:
                    errors.append(error)

            threads = [threading.Thread(target=work, args=(i,)) for i in range(len(inputs))]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
            self.assertEqual(errors, [], backend)
            for values, out in zip(inputs, outs):
                session.sizes[out] = values.size
                np.testing.assert_array_equal(session.get(out, "i32"), np.sort(values), backend)


if __name__ == "__main__":
    unittest.main()

"""Gom nhóm, tra cứu và lọc trùng trên card so với cách truyền thống: dict/set của Python,
NumPy và DuckDB. Mỗi lời gọi tính từ đầu (dựng bảng + dùng bảng) và chờ xử lý xong.

Bốn việc, mọi nơi chạy ra cùng một đáp án (kiểm ở lượt làm nóng của từng cỡ):
  group_sum   tổng theo khóa, n/100 khóa khác nhau        (dict cộng dồn / NumPy sắp xếp / DuckDB GROUP BY)
  lookup      tra n khóa trong bảng n/16 khóa, lấy giá trị (dict / NumPy searchsorted / DuckDB JOIN)
  dedup_few   các giá trị khác nhau, n/100 giá trị         (set / np.unique / DuckDB DISTINCT)
  dedup_many  các giá trị khác nhau, gần như không trùng   (như trên)

Ba cách tính trên card:
  *_resident  dữ liệu đã nằm trên card (put() ngoài vòng đo), kết quả đọc về máy
  *_host      dữ liệu ở máy: tính cả chép lên và chép về
  *_keep      cả đầu vào và kết quả ở card, vẫn chờ phép tính xong

    PYTHONPATH=. python bench/hashmap_bench.py [REPEATS]
    PYTHONPATH=. python bench/hashmap_bench.py 7 --lookup-io

Kết quả: results/hashmap_bench.json (kể cả phiên bản và số luồng). Python thuần chỉ chạy tới
PY_LIMIT dòng vì dict 16 triệu dòng mất hàng chục giây.
"""
import argparse
import json
import platform
import statistics
import time
from contextlib import ExitStack
from pathlib import Path

import duckdb
import numpy as np

from synbit import tables
from synbit.blocks import put
from synbit.calibrate import SEED, inputs

CARDS = ("gpu", "vulkan")
SIZES = (1 << 14, 1 << 16, 1 << 18, 1 << 20, 1 << 22, 1 << 24)
PY_LIMIT = 1 << 22
OUT = Path(__file__).resolve().parent.parent / "results" / "hashmap_bench.json"


def interleaved_ms(calls, slow, repeats, slow_repeats=3):
    """Mỗi bên chạy một lần mỗi vòng. Đảo thứ tự sau mỗi vòng để bớt lệch do vị trí."""
    items = list(calls.items())
    times = {name: [] for name in calls}
    for round_number in range(repeats):
        for name, call in items:
            if round_number >= slow_repeats and name in slow:
                continue
            start = time.perf_counter()
            call()
            times[name].append((time.perf_counter() - start) * 1e3)
        items.reverse()
    return {name: (round(min(t), 2), round(statistics.median(t), 2)) for name, t in times.items()}


def payload_of(table_keys):
    return ((table_keys.astype(np.int64) * 31 + 7) % 1_000_003).astype(np.int32)


# ---- group_sum: các khóa khác nhau, tổng theo khóa, xếp theo khóa -------------------------
def py_group(keys, values):
    totals = {}
    for key, value in zip(keys.tolist(), values.tolist()):
        totals[key] = totals.get(key, 0) + value
    ordered = sorted(totals)
    return np.array(ordered, np.int32), np.array([totals[k] for k in ordered], np.int64)


def numpy_group(keys, values):
    order = np.argsort(keys, kind="stable")
    ordered = keys[order]
    starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
    return ordered[starts], np.add.reduceat(values[order].astype(np.int64), starts)


def numpy_bincount_group(keys, values):
    """Đường tắt khi khóa là số nguyên nhỏ liền nhau: không cần sắp xếp, nhưng cần biết trước khoảng khóa."""
    sums = np.bincount(keys, weights=values)
    present = np.flatnonzero(np.bincount(keys) > 0)
    return present.astype(np.int32), sums[present].astype(np.int64)


def duckdb_group(keys, values):
    t = {"k": keys, "v": values}
    r = duckdb.sql("select k, sum(v) as s from t group by k order by k").fetchnumpy()
    return r["k"], r["s"].astype(np.int64)


def card_group(backend):
    def call(keys, values):
        r = tables.group_by(keys, values, ("add",), backend)
        return r["key"], r["add"]
    return call


# ---- lookup: giá trị của từng khóa tra, theo thứ tự tra ------------------------------------
def py_lookup(queries, table_keys, payload):
    table = dict(zip(table_keys.tolist(), payload.tolist()))
    return np.array([table[k] for k in queries.tolist()], np.int32)


def numpy_lookup(queries, table_keys, payload):
    order = np.argsort(table_keys, kind="stable")
    return payload[order[np.searchsorted(table_keys[order], queries)]]


def duckdb_lookup(queries, table_keys, payload):
    """Thứ tự hàng ra không được đảm bảo; kiểm bằng so sánh sau khi sắp lại, và chỉ đo phần tra."""
    q, r = {"k": queries}, {"k": table_keys, "p": payload}
    return duckdb.sql("select r.p from q join r using (k)").fetchnumpy()["p"]


def duckdb_lookup_ordered(queries, table_keys, payload):
    q = {"k": queries, "position": np.arange(queries.size, dtype=np.int32)}
    r = {"k": table_keys, "p": payload}
    return duckdb.sql("select r.p from q join r using (k) order by q.position").fetchnumpy()["p"]


def card_lookup(backend):
    def call(queries, table_keys, payload):
        _, rows = tables.join(queries, table_keys, backend=backend)
        return tables.take(payload, rows, backend)
    return call


# ---- dedup: các giá trị khác nhau, tăng dần ------------------------------------------------
def py_dedup(keys):
    return np.array(sorted(set(keys.tolist())), np.int32)


def py_dedup_unordered(keys):
    return np.fromiter(set(keys.tolist()), np.int32)


def duckdb_dedup(keys):
    t = {"k": keys}
    return duckdb.sql("select distinct k from t order by k").fetchnumpy()["k"]


def card_dedup(backend):
    return lambda keys: tables.group_by(keys, backend=backend)["key"]


def read_card(result):
    return tuple(column.get() for column in result) if isinstance(result, tuple) else result.get()


# ---- chạy ---------------------------------------------------------------------------------
def same(name, got, want, sorted_first=False):
    parts = got if isinstance(got, tuple) else (got,)
    wants = want if isinstance(want, tuple) else (want,)
    assert len(parts) == len(wants), f"{name}: sai số cột"
    for a, b in zip(parts, wants):
        a, b = np.asarray(a), np.asarray(b)
        if sorted_first:
            a, b = np.sort(a), np.sort(b)
        assert a.shape == b.shape and (a == b).all(), f"{name}: kết quả lệch"


def build_cases(n):
    keys, groups, values, left, right = inputs(n)
    payload = payload_of(right)
    host = {
        "group_sum": (groups, values),
        "lookup": (left, right, payload),
        "dedup_few": (groups,),
        "dedup_many": (keys,),
    }
    return host


def contenders(case):
    """{tên: hàm nhận dữ liệu máy (hoặc đã đặt trên card) và trả mảng NumPy}"""
    if case == "group_sum":
        return {"python_dict": py_group, "numpy_sort": numpy_group, "numpy_bincount": numpy_bincount_group,
                "duckdb": duckdb_group} | {b: card_group(b) for b in CARDS}
    if case == "lookup":
        return {"python_dict": py_lookup, "numpy_sort": numpy_lookup,
                "duckdb": duckdb_lookup, "duckdb_ordered": duckdb_lookup_ordered} | {b: card_lookup(b) for b in CARDS}
    return {"python_set": py_dedup, "python_set_unordered": py_dedup_unordered, "numpy_unique": np.unique,
            "duckdb": duckdb_dedup} | {b: card_dedup(b) for b in CARDS}


def warm_up(case, calls):
    """So đáp án với NumPy ngoài vòng đo. Với đầu ra không có thứ tự, so sau khi sắp lại."""
    baseline = "numpy_unique" if case.startswith("dedup") else "numpy_sort"
    reference = calls[baseline]()
    for name, call in calls.items():
        if name == baseline:
            continue
        unordered = name == "python_set_unordered" or (name == "duckdb" and case == "lookup")
        got = call()
        if name.endswith("_keep"):
            got = read_card(got)
        same(f"{case}/{name}", got, reference, sorted_first=unordered)


def measure(repeats):
    tables.HOST_ROWS = {}                      # mọi lời gọi đi qua card
    rows = []
    for n in SIZES:
        for case, args in build_cases(n).items():
            calls, held = {}, []
            try:
                for name, call in contenders(case).items():
                    if name.startswith("python") and n > PY_LIMIT:
                        continue
                    if name in CARDS:
                        resident = [put(a, name) for a in args]
                        held += resident
                        calls[f"{name}_host"] = lambda call=call: read_card(call(*args))
                        calls[f"{name}_resident"] = lambda call=call, resident=resident: read_card(call(*resident))
                        calls[f"{name}_keep"] = lambda call=call, resident=resident: call(*resident)
                    else:
                        calls[name] = lambda call=call: call(*args)
                slow = {name for name in calls if name.startswith("python") and n >= 1 << 22}
                warm_up(case, calls)
                measured = interleaved_ms(calls, slow, repeats)
            finally:
                for array in held:
                    array.free()
            row = {"n": n, "case": case, "min": {k: v[0] for k, v in measured.items()},
                   "median": {k: v[1] for k, v in measured.items()}}
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def measure_lookup_io(repeats):
    """Đo riêng chép dữ liệu và cách tra thẳng khi khóa chính là chỉ số hàng."""
    n = SIZES[-1]
    args = build_cases(n)["lookup"]
    queries, _, payload = args

    def upload():
        with ExitStack() as stack:
            for column in args:
                stack.enter_context(put(column, "gpu"))

    def numpy_dense():
        return payload[queries]

    with ExitStack() as stack:
        resident = [stack.enter_context(put(column, "gpu")) for column in args]
        result = stack.enter_context(card_lookup("gpu")(*resident))
        same("lookup/numpy_dense", result.get(), numpy_dense())
        upload()
        measured = interleaved_ms({"upload": upload, "download": result.get,
                                   "numpy_dense": numpy_dense}, set(), repeats)
    print(json.dumps({"n": n, "repeats": repeats, "unit": "ms", "upload_bytes": sum(a.nbytes for a in args),
                      "download_bytes": queries.nbytes,
                      "min": {k: v[0] for k, v in measured.items()},
                      "median": {k: v[1] for k, v in measured.items()}}))


def write(rows, repeats, output):
    output.write_text(json.dumps({
        "repeats": repeats, "seed": SEED, "unit": "ms", "python_limit_rows": PY_LIMIT,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "duckdb": duckdb.__version__},
        "duckdb_threads": duckdb.sql("select current_setting('threads')").fetchall()[0][0],
        "cpu": platform.processor(), "rows": rows}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repeats", type=int, nargs="?", default=5)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--lookup-io", action="store_true", help="chỉ đo chép dữ liệu và tra theo chỉ số hàng")
    options = parser.parse_args()
    if options.repeats < 1:
        parser.error("số vòng đo phải từ 1 trở lên")
    if options.lookup_io:
        measure_lookup_io(options.repeats)
    else:
        write(measure(options.repeats), options.repeats, options.output)

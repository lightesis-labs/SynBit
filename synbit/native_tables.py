"""Compiled kernels for the table operations of the Rust core (rust/src/tables.rs).

The sources are those of synbit.tables; the Rust core has no Python parser, so they are
compiled here by the Python reference compiler and embedded in the library.

    python -m synbit.native_tables      # rewrite rust/src/tables_kernels.json

tests/test_native_tables.py fails when the file no longer matches the sources.
"""
import json
from dataclasses import asdict
from pathlib import Path

from . import tables
from .compiler import compile_source

PATH = Path(__file__).resolve().parent.parent / "rust" / "src" / "tables_kernels.json"

# Running sums that stop at `limit` instead of wrapping around, so that a join whose result
# would be too long is refused from the offsets themselves. 0 <= x and acc <= limit < 2^31.
_SUM_TOTAL_SOURCE = """def sum_total(t: index, v: u32s, limit: u32, chunk: i32) -> u32:
    acc = u32(0)
    j = t * chunk
    end = min(j + chunk, len(v))
    while j < end:
        x = v[j]
        if x >= limit - acc:
            acc = limit
        else:
            acc = acc + x
        j = j + 1
    return acc
"""

def _sum_scan_source(name, inclusive):
    step = ["x = v[j]", "if x >= limit - acc:", "    acc = limit", "else:", "    acc = acc + x"]
    step = step + ["dst[j] = acc"] if inclusive else ["dst[j] = acc", *step]
    return (f"def {name}(t: index, v: u32s, off: u32s, dst: u32s, limit: u32, chunk: i32) -> None:\n"
            "    acc = off[t]\n"
            "    j = t * chunk\n"
            "    end = min(j + chunk, len(v))\n"
            "    while j < end:\n"
            + "".join(f"        {line}\n" for line in step) +
            "        j = j + 1\n")


def sources():
    """{name used by tables.rs: kernel source}."""
    found = {f"key_{kind}": source for kind, source in tables._KEY_SOURCE.items()}
    found |= {
        "count_digits": tables._COUNT_SOURCE,
        "scatter": tables._SCATTER_SOURCE,
        "gather": tables._GATHER_SOURCE,
        "gather_fill": tables._GATHER_FILL_SOURCE,
        "head": tables._HEAD_SOURCE,
        "start": tables._START_SOURCE,
        "group_size": tables._SIZE_SOURCE,
        "match": tables._MATCH_SOURCE,
        "at_least_one": tables._AT_LEAST_ONE_SOURCE,
        "expand": tables._EXPAND_SOURCE,
        "iota": tables._IOTA_SOURCE,
        "fill": tables._FILL_U32_SOURCE,
        "last": tables._LAST_SOURCE,
        "sum_total": _SUM_TOTAL_SOURCE,
        "sum_scan": _sum_scan_source("sum_scan", True),
        "sum_scan_exclusive": _sum_scan_source("sum_scan_exclusive", False),
    }
    for op in tables.OPS:
        for kind in tables.DTYPES:
            found[f"segment_total_{op}_{kind}"] = tables._segment_total_source(op, kind)
            for name, inclusive in (("inclusive", True), ("exclusive", False)):
                found[f"segment_{name}_{op}_{kind}"] = tables._segment_scan_source(op, kind, inclusive)
    return found


def generate():
    """The text of tables_kernels.json: one kernel per line, so that changes stay readable."""
    lines = [f"{json.dumps(name)}: {json.dumps(asdict(compile_source(source)), separators=(',', ':'))}"
             for name, source in sorted(sources().items())]
    return "{\n" + ",\n".join(lines) + "\n}\n"


if __name__ == "__main__":
    PATH.write_text(generate(), encoding="utf-8", newline="\n")
    print(PATH)

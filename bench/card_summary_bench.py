"""Session.run on CUDA with its default check and summary: download-and-summarise on the host
against leaving the result on the card and summarising there.

    PYTHONPATH=. python bench/card_summary_bench.py [--repeats 7]

The two ways alternate, every call gets a new scalar (no cached reply) and frees its result.
Replies must be equal; the run stops otherwise.
"""
import argparse
import json
from pathlib import Path
import statistics
import time

import numpy as np

from synbit import card_summary
from synbit.agent import Session

SIZES = [1 << bits for bits in range(12, 25, 2)] + [1 << 17, 1 << 19]
HOST, CARD = 1 << 62, card_summary.LANES        # values of MIN_VALUES that force each way


def measure(session, dtype, n, repeats):
    src = f"def k(t: index, a: {dtype}s, c: {dtype}) -> {dtype}:\n    return a[t] + c\n"
    values = np.random.default_rng(2026).random(n) * 1000
    handle = session.put(values.astype(np.float32 if dtype == "f32" else np.int32), dtype)["h"]

    def call(way, scalar):
        card_summary.MIN_VALUES = way
        start = time.perf_counter()
        reply = session.run(src, n, [handle, scalar], backend="gpu")
        spent = (time.perf_counter() - start) * 1000
        if not reply["ok"]:
            raise RuntimeError(reply)
        session.free([reply["out"]])
        return spent, (reply["stats"], reply["head"])

    call(HOST, -1), call(CARD, -2)               # compile, load, upload (adding 0 would name the input)
    times = {HOST: [], CARD: []}
    for i in range(repeats):
        replies = []
        for way in ((HOST, CARD) if i % 2 else (CARD, HOST)):
            spent, reply = call(way, i + 1)
            times[way].append(spent)
            replies.append(json.dumps(reply))
        if replies[0] != replies[1]:
            raise RuntimeError(f"replies differ at {dtype} n={n}: {replies}")
    session.free([handle])
    return {"dtype": dtype, "n": n, "host_ms": statistics.median(times[HOST]),
            "card_ms": statistics.median(times[CARD])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--json", default=str(Path(__file__).resolve().parent.parent / "results" / "card_summary.json"))
    args = ap.parse_args()
    rows = []
    with Session() as session:
        for dtype in ("i32", "f32"):
            for n in sorted(SIZES):
                rows.append(measure(session, dtype, n, args.repeats))
                print(json.dumps(rows[-1]), flush=True)
    Path(args.json).write_text(json.dumps({"repeats": args.repeats, "rows": rows}, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()

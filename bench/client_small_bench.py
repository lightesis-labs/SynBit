"""Fixed cost per small call of synbit.client.ServerClient versus a hand-written socket client.

    cd server && cargo build --release
    python bench/client_small_bench.py

Same server, same keep-alive connection, one request at a time, answers checked.
Rounds alternate between the two clients so machine drift hits both. Results: results/client_small.md."""
import argparse
import os
import statistics
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import net_bench
from split_time_bench import RawHttp
from synbit.client import ServerClient

SIZES = [1, 8, 64, 1024, 16384]


def timed(call, seconds):
    for _ in range(20):
        call()
    times, stop = [], time.perf_counter() + seconds
    while len(times) < 50 or time.perf_counter() < stop:
        started = time.perf_counter()
        call()
        times.append(time.perf_counter() - started)
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="gpu")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--seconds", type=float, default=0.3)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        paths = net_bench.write_inputs(folder, "lookup", count=max(SIZES))
        queries = np.fromfile(paths["queries.bin"], np.int32)
        expected = np.fromfile(paths["expected.bin"], np.int32)
        command = net_bench.rust_command(paths, args.backend, "--max-wait-us", "0", "--pipeline-depth", "1")
        with net_bench.server(command) as address, ServerClient(f"http://{address}") as library:
            raw = RawHttp(address)
            runs = {rows: {"raw": [], "library": []} for rows in SIZES}
            for _ in range(args.rounds):
                for rows in SIZES:
                    payload, answer = queries[:rows].tobytes(), expected[:rows].tobytes()
                    message = (b"POST /batch HTTP/1.1\r\nHost: x\r\nContent-Type: application/octet-stream\r\n"
                               b"Content-Length: %d\r\n\r\n" % len(payload)) + payload

                    def via_raw():
                        if raw.post(message) != answer:
                            raise AssertionError("wrong raw answer")

                    def via_library():
                        if not np.array_equal(library.batch(queries[:rows]), expected[:rows]):
                            raise AssertionError("wrong library answer")

                    runs[rows]["raw"].append(timed(via_raw, args.seconds))
                    runs[rows]["library"].append(timed(via_library, args.seconds))
    print("rows   raw_us  library_us  extra_us")
    for rows, r in runs.items():
        raw_us, lib_us = (statistics.median(r[k]) * 1e6 for k in ("raw", "library"))
        print(f"{rows:>6} {raw_us:>7.1f} {lib_us:>11.1f} {lib_us - raw_us:>9.1f}")


if __name__ == "__main__":
    main()

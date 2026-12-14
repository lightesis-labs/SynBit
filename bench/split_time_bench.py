"""Where does the time of one synbit-server request go: computing or moving data?

    cd server && cargo build --release
    python bench/split_time_bench.py

One keep-alive connection, one request at a time, so nothing queues:
  total    round trip of POST /batch (hand-written HTTP client on a raw socket)
  engine   what the server spent in the kernel call, upload and download included
           (/stats batch_ns_total with --pipeline-depth 1)
  tcp      the same number of bytes both ways over plain loopback TCP to an echo
           process: what any protocol on a socket still has to pay
  rest     total - engine - tcp: HTTP, queueing, copies - what a new socket
           protocol could at best remove
`library` is the same request through synbit.client.ServerClient.
A second part loads the server with one value per request and reports how much of
the wall time the engine was busy. Results: results/transport_split.md."""
import argparse
import hashlib
import json
import os
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np

import net_bench
from bandwidth import cpu_busy
from synbit.client import ServerClient

FRAME = struct.Struct("<II")  # echo request: bytes that follow, bytes wanted back
# workload -> rows per request; the heavy scan stops earlier, a batch of it takes long enough
SIZES = {"lookup": [1, 64, 1024, 16384, 65536, 262144], "nearest_split": [1, 64, 1024, 16384]}


def read_into(sock, view):
    while view:
        n = sock.recv_into(view)
        if not n:
            raise ConnectionError("connection closed")
        view = view[n:]


def echo_server():
    with socket.create_server(("127.0.0.1", 0)) as listener:
        print(listener.getsockname()[1], flush=True)
        conn, _ = listener.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            header = bytearray(FRAME.size)
            while True:
                try:
                    read_into(conn, memoryview(header))
                except ConnectionError:
                    return
                incoming, outgoing = FRAME.unpack(header)
                read_into(conn, memoryview(bytearray(incoming)))
                conn.sendall(bytes(outgoing))


def connect(host, port):
    sock = socket.create_connection((host, port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


class RawHttp:
    """The cheapest HTTP client that is still correct for this server."""

    def __init__(self, address):
        host, port = address.rsplit(":", 1)
        self.sock = connect(host, int(port))
        self.buffer = bytearray(1 << 16)

    def post(self, message):
        self.sock.sendall(message)
        got, head = 0, -1
        while head < 0:
            n = self.sock.recv_into(memoryview(self.buffer)[got:])
            if not n:
                raise ConnectionError("server closed the connection")
            got += n
            head = self.buffer.find(b"\r\n\r\n", 0, got)
        lines = bytes(self.buffer[:head]).lower().split(b"\r\n")
        length = next(int(line.split(b":", 1)[1]) for line in lines if line.startswith(b"content-length:"))
        end = head + 4 + length
        if len(self.buffer) < end:
            self.buffer.extend(bytes(end - len(self.buffer)))
        read_into(self.sock, memoryview(self.buffer)[got:end])
        if b" 200 " not in lines[0] + b" ":
            raise RuntimeError(bytes(self.buffer[:end]).decode(errors="replace"))
        return bytes(self.buffer[head + 4:end])


def repeats(call, seconds):
    """Seconds of each call, for about `seconds` of calls (at least 20) after a warm-up."""
    for _ in range(3):
        call()
    times, stop = [], time.perf_counter() + seconds
    while len(times) < 20 or time.perf_counter() < stop:
        started = time.perf_counter()
        call()
        times.append(time.perf_counter() - started)
    return times


def one_round(raw, library, echo, rows, queries, expected, seconds):
    payload = queries[:rows].tobytes()
    answer = expected[:rows].tobytes()
    message = (b"POST /batch HTTP/1.1\r\nHost: x\r\nContent-Type: application/octet-stream\r\n"
               b"Content-Length: %d\r\n\r\n" % len(payload)) + payload

    def http():
        if raw.post(message) != answer:
            raise AssertionError(f"wrong answer for {rows} rows")

    reply = bytearray(len(answer))
    frame = FRAME.pack(len(payload), len(answer)) + payload

    def tcp():
        echo.sendall(frame)
        read_into(echo, memoryview(reply))

    def through_library():
        # array_equal is cheap; a richer assert would be timed as part of the library
        if not np.array_equal(library.batch(queries[:rows]), expected[:rows]):
            raise AssertionError(f"wrong library answer for {rows} rows")

    before = library.stats()
    times = repeats(http, seconds)
    after = library.stats()
    if after["failed_batches"]:
        raise RuntimeError("server reported failed batches")
    sent = after["requests"] - before["requests"]
    engine = (after["batch_ns_total"] - before["batch_ns_total"]) / 1e9 / (sent / rows)
    # engine is a mean over all calls (warm-up included), so compare it with means
    row = {"total": statistics.fmean(times), "engine": engine,
           "tcp": statistics.fmean(repeats(tcp, seconds)),
           "library": statistics.fmean(repeats(through_library, seconds)),
           "batches_per_request": (after["batches"] - before["batches"]) / (sent / rows)}
    return row


def single_requests(folder, backend, rounds, seconds):
    out = []
    echo_process = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--echo"],
                                    stdout=subprocess.PIPE, text=True)
    with echo_process, connect("127.0.0.1", int(echo_process.stdout.readline())) as echo:
        for name, sizes in SIZES.items():
            paths = net_bench.write_inputs(folder, name, count=max(sizes))
            queries = np.fromfile(paths["queries.bin"], np.int32)
            expected = np.fromfile(paths["expected.bin"], np.int32)
            command = net_bench.rust_command(paths, backend, "--max-wait-us", "0", "--pipeline-depth", "1")
            with net_bench.server(command) as address, ServerClient(f"http://{address}") as library:
                raw = RawHttp(address)
                with raw.sock:
                    measured = {rows: [] for rows in sizes}
                    for _ in range(rounds):  # rounds are interleaved so drift hits every size
                        for rows in sizes:
                            measured[rows].append(
                                one_round(raw, library, echo, rows, queries, expected, seconds))
            for rows, runs in measured.items():
                row = {"workload": name, "rows": rows,
                       **{key: statistics.median(r[key] for r in runs) for key in runs[0]}}
                row["rest"] = row["total"] - row["engine"] - row["tcp"]
                # the least disturbed round, its parts measured side by side
                best = min(runs, key=lambda r: r["total"])
                row["best"] = {**best, "rest": best["total"] - best["engine"] - best["tcp"]}
                out.append(row)
                print(json.dumps(row), flush=True)
    return out


def under_load(folder, backend, rounds, connections, seconds, warmup=1):
    """One value per request from many connections: how busy is the engine?"""
    out = []
    for name in SIZES:
        paths = net_bench.write_inputs(folder, name)
        command = net_bench.rust_command(paths, backend, "--pipeline-depth", "1")
        with net_bench.server(command) as address, ServerClient(f"http://{address}") as library:
            for count in connections:
                runs = []
                for _ in range(rounds):
                    before = library.stats()
                    result = net_bench.load(address, paths, count, warmup=warmup, seconds=seconds)
                    after = library.stats()
                    batches = after["batches"] - before["batches"]
                    ns = after["batch_ns_total"] - before["batch_ns_total"]
                    runs.append({"requests_per_s": result["requests_per_s"], "p50_ms": result["p50_ms"],
                                 "rows_per_batch": (after["requests"] - before["requests"]) / batches,
                                 "engine_ms_per_batch": ns / batches / 1e6,
                                 # the engine also works during the load generator's warm-up
                                 "engine_busy_pct": 100 * ns / 1e9 / (warmup + seconds)})
                row = {"workload": name, "connections": count,
                       **{key: statistics.median(r[key] for r in runs) for key in runs[0]}}
                out.append(row)
                print(json.dumps(row), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", default="gpu")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--seconds", type=float, default=0.5, help="time per size, mode and round")
    ap.add_argument("--load-seconds", type=int, default=3)
    ap.add_argument("--connections", type=int, nargs="+", default=[64, 1024])
    ap.add_argument("--out", default=os.path.join(net_bench.ROOT, "results", "transport_split.json"))
    ap.add_argument("--echo", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.echo:
        return echo_server()
    with open(net_bench.SERVER, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    report = {"backend": args.backend, "rounds": args.rounds, "server_sha256": digest,
              "cpu_busy_before_pct": cpu_busy()}
    with tempfile.TemporaryDirectory() as folder:
        report["single"] = single_requests(folder, args.backend, args.rounds, args.seconds)
        report["load"] = under_load(folder, args.backend, args.rounds, args.connections, args.load_seconds)
    report["cpu_busy_after_pct"] = cpu_busy()
    with open(args.out, "w", encoding="utf8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("single", "load")}))


if __name__ == "__main__":
    main()

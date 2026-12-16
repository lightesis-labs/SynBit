"""Before/after of one POST /batch: several synbit-server binaries, taking turns.

    cd server && cargo build --release            # then copy the exe aside as "before"
    python bench/transport_ab.py before=old.exe after=server/target/release/synbit-server.exe
    python bench/transport_ab.py ... --old-client old_client.py   # git show <commit>:synbit/client.py

All servers run at once and are measured in alternating order, so load on the
machine hits each alike. Per size and binary: the median over rounds of each
round's median, for a raw-socket client and for synbit.client (and, with
--old-client, that older library). Every answer is checked. On Windows, power
throttling is switched off for this process and the servers: a background
process otherwise slows down several times after a few seconds."""
import argparse
import contextlib
import importlib.util
import os
import statistics
import subprocess
import tempfile
import time

import numpy as np

import net_bench
from split_time_bench import RawHttp
from synbit.client import ServerClient


def full_speed(handle=None):
    """Turn off Windows power throttling for a process (default: this one)."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = (wintypes.DWORD * 3)(1, 1, 0)  # version, execution speed controlled, off
    if not kernel.SetProcessInformation(handle or kernel.GetCurrentProcess(), 4, state, 12):
        raise OSError(ctypes.get_last_error())


class FullSpeedPopen(subprocess.Popen):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if os.name == "nt":
            full_speed(int(self._handle))


def load_client(path):
    spec = importlib.util.spec_from_file_location("synbit.client_old", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ServerClient


def measure(call, check, seconds):
    for _ in range(3):
        call()
    times, stop = [], time.perf_counter() + seconds
    while len(times) < 20 or time.perf_counter() < stop:
        started = time.perf_counter()
        got = call()
        times.append(time.perf_counter() - started)
        if not check(got):
            raise AssertionError("wrong answer")
    return statistics.median(times)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("servers", nargs="+", metavar="name=exe")
    ap.add_argument("--old-client")
    ap.add_argument("--backend", default="gpu")
    ap.add_argument("--depth", default="2")
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1, 1024, 65536, 262144, 1048576])
    args = ap.parse_args()
    full_speed()
    subprocess.Popen = FullSpeedPopen  # net_bench.server starts the servers through this
    old_class = load_client(args.old_client) if args.old_client else None
    with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
        paths = net_bench.write_inputs(folder, "lookup", count=max(args.sizes))
        queries = np.fromfile(paths["queries.bin"], np.int32)
        expected = np.fromfile(paths["expected.bin"], np.int32)
        servers = {}
        for item in args.servers:
            name, exe = item.split("=", 1)
            net_bench.SERVER = os.path.abspath(exe)
            command = net_bench.rust_command(paths, args.backend, "--max-wait-us", "0",
                                             "--pipeline-depth", args.depth)
            address = stack.enter_context(net_bench.server(command))
            raw = RawHttp(address)
            stack.enter_context(raw.sock)
            clients = {"lib": stack.enter_context(ServerClient(f"http://{address}"))}
            if old_class:
                clients["oldlib"] = stack.enter_context(old_class(f"http://{address}"))
            servers[name] = (raw, clients)
        results = {}
        for turn in range(args.rounds):
            for rows in args.sizes:
                sent, want = queries[:rows], expected[:rows]
                payload, answer = sent.tobytes(), want.tobytes()
                message = (b"POST /batch HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n"
                           % len(payload)) + payload
                for name in list(servers)[::1 if turn % 2 == 0 else -1]:
                    raw, clients = servers[name]
                    results.setdefault((rows, name, "raw"), []).append(
                        measure(lambda: raw.post(message), lambda got: got == answer, 0.25))
                    for kind, client in clients.items():
                        results.setdefault((rows, name, kind), []).append(
                            measure(lambda: client.batch(sent), lambda got: np.array_equal(got, want), 0.25))
        for (rows, name, kind), times in results.items():
            print(f"{rows:>8} {name:>10} {kind:>6}: {statistics.median(times) * 1e3:8.3f} ms"
                  f"   fastest round {min(times) * 1e3:8.3f}")


if __name__ == "__main__":
    main()

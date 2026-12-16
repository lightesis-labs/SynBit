"""Sàn độ trễ của các cách nói chuyện giữa hai tiến trình trên cùng máy, và
tốc độ chép từ vùng nhớ chung lên card (có ghim / không ghim).

Không phải giao thức thật: mỗi lượt chỉ gửi một gói và nhận lại đúng gói đó,
để biết phần nào của độ trễ là do đường truyền. Phía gọi viết bằng Python nên
số của cách "vùng nhớ chung, quay chờ" gồm cả chi phí vòng lặp Python.

    python bench/ipc_floor_bench.py --json results/ipc_floor.json
"""
import argparse
import ctypes as C
import json
import multiprocessing as mp
import os
import socket
import statistics
import sys
import time
import uuid
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TIMEOUT_S = 20.0
INFINITE_GUARD_MS = int(TIMEOUT_S * 1000)
REQUEST_AT, REPLY_AT = 0, 64          # separate cache lines
PAYLOAD_AT = 128


def percentiles(samples_ns):
    ordered = sorted(samples_ns)
    at = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))] / 1000
    return {"p50_us": at(0.50), "p99_us": at(0.99)}


def timed(round_trip, count, warmup):
    for i in range(warmup):
        round_trip(i + 1)
    samples = []
    for i in range(count):
        start = time.perf_counter_ns()
        round_trip(warmup + i + 1)
        samples.append(time.perf_counter_ns() - start)
    return percentiles(samples)


def recv_exact(sock, view):
    got = 0
    while got < len(view):
        n = sock.recv_into(view[got:])
        if not n:
            return False
        got += n
    return True


# TCP loopback

def tcp_echo(port_pipe, size):
    server = socket.create_server(("127.0.0.1", 0))
    server.settimeout(TIMEOUT_S)
    port_pipe.send(server.getsockname()[1])
    conn, _ = server.accept()
    conn.settimeout(TIMEOUT_S)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    view = memoryview(bytearray(size))
    while recv_exact(conn, view):
        conn.sendall(view)


def bench_tcp(size, count, warmup):
    ours, theirs = mp.Pipe()
    child = mp.Process(target=tcp_echo, args=(theirs, size))
    child.start()
    with socket.create_connection(("127.0.0.1", ours.recv()), timeout=TIMEOUT_S) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        out, back = bytes(size), memoryview(bytearray(size))

        def round_trip(_):
            sock.sendall(out)
            if not recv_exact(sock, back):
                raise RuntimeError("echo process closed the connection")

        result = timed(round_trip, count, warmup)
    child.join(TIMEOUT_S)
    return result


# Named pipe (multiprocessing.Pipe is a named pipe on Windows)

def pipe_echo(conn):
    while True:
        data = conn.recv_bytes()
        if not data:
            return
        conn.send_bytes(data)


def bench_pipe(size, count, warmup):
    ours, theirs = mp.Pipe()
    child = mp.Process(target=pipe_echo, args=(theirs,))
    child.start()
    out = bytes(size)

    def round_trip(_):
        ours.send_bytes(out)
        ours.recv_bytes()

    result = timed(round_trip, count, warmup)
    ours.send_bytes(b"")
    child.join(TIMEOUT_S)
    return result


# Shared memory

def spin_until(word, at, value):
    deadline = None
    spins = 0
    while word[at] != value:
        spins += 1
        if not spins & 0xFFFFF:
            now = time.monotonic()
            deadline = deadline or now + TIMEOUT_S
            if now > deadline:
                raise TimeoutError("peer stopped answering")


def shm_spin_echo(name, size, total):
    shm = shared_memory.SharedMemory(name)
    words = shm.buf.cast("Q")
    body = shm.buf[PAYLOAD_AT:PAYLOAD_AT + size]
    scratch = bytearray(size)
    for seq in range(1, total + 1):
        spin_until(words, REQUEST_AT // 8, seq)
        scratch[:] = body
        body[:] = scratch
        words[REPLY_AT // 8] = seq
    del words, body
    shm.close()


def bench_shm_spin(size, count, warmup):
    shm = shared_memory.SharedMemory(create=True, size=PAYLOAD_AT + size)
    child = mp.Process(target=shm_spin_echo, args=(shm.name, size, count + warmup))
    child.start()
    words = shm.buf.cast("Q")
    body = shm.buf[PAYLOAD_AT:PAYLOAD_AT + size]
    out, back = bytes(size), bytearray(size)

    def round_trip(seq):
        body[:] = out
        words[REQUEST_AT // 8] = seq
        spin_until(words, REPLY_AT // 8, seq)
        back[:] = body

    try:
        return timed(round_trip, count, warmup)
    finally:
        child.join(TIMEOUT_S)
        del words, body
        shm.close()
        shm.unlink()


def win_event(name):
    kernel32 = C.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateEventW.restype = C.c_void_p
    kernel32.CreateEventW.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_wchar_p]
    kernel32.SetEvent.argtypes = [C.c_void_p]
    kernel32.WaitForSingleObject.argtypes = [C.c_void_p, C.c_uint32]
    handle = kernel32.CreateEventW(None, False, False, name)   # auto-reset
    if not handle:
        raise C.WinError(C.get_last_error())

    def wait():
        if kernel32.WaitForSingleObject(handle, INFINITE_GUARD_MS):
            raise TimeoutError("peer did not signal")

    return lambda: kernel32.SetEvent(handle), wait


def shm_event_echo(name, size, total):
    shm = shared_memory.SharedMemory(name)
    _, wait_request = win_event(name + "-req")
    signal_reply, _ = win_event(name + "-rep")
    body = shm.buf[PAYLOAD_AT:PAYLOAD_AT + size]
    scratch = bytearray(size)
    for _ in range(total):
        wait_request()
        scratch[:] = body
        body[:] = scratch
        signal_reply()
    del body
    shm.close()


def bench_shm_event(size, count, warmup):
    name = "synbit-ipc-" + uuid.uuid4().hex
    shm = shared_memory.SharedMemory(name, create=True, size=PAYLOAD_AT + size)
    signal_request, _ = win_event(name + "-req")
    _, wait_reply = win_event(name + "-rep")
    child = mp.Process(target=shm_event_echo, args=(name, size, count + warmup))
    child.start()
    body = shm.buf[PAYLOAD_AT:PAYLOAD_AT + size]
    out, back = bytes(size), bytearray(size)

    def round_trip(_):
        body[:] = out
        signal_request()
        wait_reply()
        back[:] = body

    try:
        return timed(round_trip, count, warmup)
    finally:
        child.join(TIMEOUT_S)
        del body
        shm.close()
        shm.unlink()


# Shared memory -> card

def fill_shared(name, nbytes, seed):
    shm = shared_memory.SharedMemory(name)
    words = np.ndarray(nbytes // 4, np.uint32, buffer=shm.buf)
    words[:] = np.random.default_rng(seed).integers(0, 2**32, words.size, np.uint32)
    del words
    shm.close()


def copy_rate(gpu, device_ptr, address, nbytes, rounds):
    size = C.c_size_t(nbytes)
    seconds = []
    for _ in range(rounds):
        start = time.perf_counter()
        gpu._ck(gpu.cu.cuMemcpyHtoD_v2(device_ptr, C.c_void_p(address), size))
        gpu._ck(gpu.cu.cuCtxSynchronize())
        seconds.append(time.perf_counter() - start)
    elapsed = statistics.median(seconds)
    return {"GB_per_s": nbytes / elapsed / 1e9, "us": elapsed * 1e6}


def bench_gpu_copy(sizes, rounds, seed):
    from synbit.cuda import Buffer, Gpu

    gpu = Gpu()
    results = []
    for nbytes in sizes:
        shm = shared_memory.SharedMemory(create=True, size=nbytes)
        # Another process writes the data, as a real client would.
        child = mp.Process(target=fill_shared, args=(shm.name, nbytes, seed))
        child.start()
        child.join(TIMEOUT_S)
        if child.exitcode:
            raise RuntimeError(f"writer process failed: {child.exitcode}")
        words = np.ndarray(nbytes // 4, np.uint32, buffer=shm.buf)
        address = words.ctypes.data
        target = Buffer(gpu, nbytes)
        row = {"bytes": nbytes, "plain": copy_rate(gpu, target.ptr, address, nbytes, rounds)}
        start = time.perf_counter()
        gpu._ck(gpu.cu.cuMemHostRegister_v2(C.c_void_p(address), C.c_size_t(nbytes), 0))
        row["register_ms"] = (time.perf_counter() - start) * 1000   # paid once per region
        try:
            row["registered"] = copy_rate(gpu, target.ptr, address, nbytes, rounds)
            if not np.array_equal(target.download(words.size), words):
                raise AssertionError("card contents differ from the shared region")
        finally:
            gpu._ck(gpu.cu.cuMemHostUnregister(C.c_void_p(address)))
        results.append(row)
        del words
        shm.close()
        shm.unlink()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20000)
    parser.add_argument("--warmup", type=int, default=2000)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 4096, 65536])
    parser.add_argument("--copy-sizes", type=int, nargs="+", default=[4096, 1 << 20, 64 << 20])
    parser.add_argument("--copy-rounds", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--json")
    args = parser.parse_args()

    ways = {"tcp_loopback": bench_tcp, "named_pipe": bench_pipe, "shm_spin": bench_shm_spin}
    if os.name == "nt":
        ways["shm_event"] = bench_shm_event
    report = {"cpu_count": os.cpu_count(), "count": args.count, "round_trip": {}}
    for label, run in ways.items():
        report["round_trip"][label] = {
            str(size): run(size, args.count, args.warmup) for size in args.sizes}
        print(label, report["round_trip"][label])
    report["gpu_copy"] = bench_gpu_copy(args.copy_sizes, args.copy_rounds, args.seed)
    for row in report["gpu_copy"]:
        print(row)
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

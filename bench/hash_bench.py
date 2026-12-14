"""SHA-256, ChaCha20 and AES-CTR on the card (synbit/hashing.py) against the processor.

    python bench/hash_bench.py [repeats]       # writes results/hash.json

Every card result is checked byte for byte against hashlib / `cryptography` before it is timed.
Two numbers per card:
  call_ms      bytes in, bytes out: pack on the host, copy to the card, run, copy the result back
  resident_ms  the data is already on the card and the result stays there (blocks.put first,
               the *_device functions), waiting until the card has finished
Processor baselines, all native OpenSSL code:
  hashlib_loop     one hashlib call per message (what a Python loop does)
  hashlib_threads  the same messages split over every logical processor
  openssl_1        one `cryptography` call over the whole buffer, one thread (AES uses AES-NI)
  openssl_threads  the buffer cut in one piece per logical processor
  numpy            Speck32 and the chain written over whole arrays with NumPy
Also: compile_ms (kernel -> program, once per process) and memory_ceiling (copy kernels that show
how fast the card moves data with neighbouring vs scattered accesses, to read the ciphers against).
"""
import hashlib
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes  # noqa: E402

from synbit import blocks, hashing, tables  # noqa: E402

SEED = 2026
CARDS = ("gpu", "vulkan")
PROCESSORS = os.cpu_count()


def timed(call, repeats):
    call()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        times.append((time.perf_counter() - start) * 1e3)
    return round(statistics.median(times), 3)


def on_cards(check, call, resident, resident_reused, repeats):
    """{card: {correct, call_ms, resident_ms, resident_reused_ms}}; a card that is missing reports its error."""
    report = {}
    for backend in CARDS:
        try:
            run_resident = resident(backend)
            run_reused = resident_reused(backend)
            report[backend] = {"correct": check(backend),
                               "call_ms": timed(lambda: call(backend), repeats),
                               "resident_ms": timed(run_resident, repeats),
                               "resident_reused_ms": timed(run_reused, repeats)}
        except Exception as error:  # say why instead of leaving a hole
            report[backend] = {"error": f"{type(error).__name__}: {error}"}
    return report


def sha_case(count, length, repeats):
    rng = np.random.default_rng(SEED)
    data = rng.integers(0, 256, (count, length), dtype=np.uint8)
    items = [row.tobytes() for row in data]
    sample = min(count, 2000)
    want = np.array([list(hashlib.sha256(m).digest()) for m in items[:sample]], np.uint8)
    report = {"messages": count, "bytes_each": length}
    report["hashlib_loop_ms"] = timed(lambda: [hashlib.sha256(m).digest() for m in items], repeats)
    parts = [items[i::PROCESSORS] for i in range(PROCESSORS)]
    with ThreadPoolExecutor(PROCESSORS) as pool:
        report["hashlib_threads_ms"] = timed(
            lambda: list(pool.map(lambda part: [hashlib.sha256(m).digest() for m in part], parts)), repeats)
    stride = (length + 3) // 4
    packed = np.zeros((count, stride * 4), np.uint8)
    packed[:, :length] = data

    def resident(backend):
        words = blocks.put(hashing.to_words(packed.ravel()), backend)
        return lambda: hashing.sha256_device(words, length, count)

    def resident_reused(backend):
        words = blocks.put(hashing.to_words(packed.ravel()), backend)
        out = blocks.put(np.zeros(8 * count, np.uint32), backend)
        return lambda: hashing.sha256_device(words, length, count, out=out)

    report.update(on_cards(lambda b: bool((hashing.sha256_many(data[:sample], b) == want).all()),
                           lambda b: hashing.sha256_many(data, b), resident, resident_reused, repeats))
    return report


def cipher_case(name, size, repeats):
    rng = np.random.default_rng(SEED)
    data = rng.integers(0, 256, size, dtype=np.uint8).tobytes()
    if name == "chacha20":
        key, nonce = rng.bytes(32), rng.bytes(12)
        openssl = lambda chunk: Cipher(algorithms.ChaCha20(key, bytes(4) + nonce), mode=None)\
            .encryptor().update(chunk)                                          # noqa: E731
        card = lambda words: hashing.chacha20_device(words, key, nonce)        # noqa: E731
        whole = lambda b: hashing.chacha20_xor(data, key, nonce, 0, b)         # noqa: E731
    else:
        key, iv = rng.bytes(32), rng.bytes(16)
        openssl = lambda chunk: Cipher(algorithms.AES(key), modes.CTR(iv)).encryptor().update(chunk)  # noqa: E731
        card = lambda words: hashing.aes_ctr_device(words, key, iv)            # noqa: E731
        whole = lambda b: hashing.aes_ctr_xor(data, key, iv, b)                # noqa: E731
    want = openssl(data)
    report = {"cipher": name if name == "chacha20" else "aes-256-ctr", "bytes": size}
    report["openssl_1_ms"] = timed(lambda: openssl(data), repeats)
    piece = -(-size // PROCESSORS)
    chunks = [data[i:i + piece] for i in range(0, size, piece)]
    with ThreadPoolExecutor(PROCESSORS) as pool:
        report["openssl_threads_ms"] = timed(lambda: list(pool.map(openssl, chunks)), repeats)

    def resident(backend):
        words = blocks.put(hashing.to_words(data), backend)
        return lambda: card(words)

    def resident_reused(backend):
        words = blocks.put(hashing.to_words(data), backend)
        out = blocks.put(np.zeros(len(words), np.uint32), backend)
        if name == "chacha20":
            return lambda: hashing.chacha20_device(words, key, nonce, out=out)
        return lambda: hashing.aes_ctr_device(words, key, iv, out=out)

    report.update(on_cards(lambda b: whole(b) == want, whole, resident, resident_reused, repeats))
    return report


def speck_numpy(words, key):
    """Speck32/64 over a whole uint32 array with NumPy: the processor baseline."""
    keys = hashing._speck_round_keys(key)
    x, y = words >> np.uint32(16), words & np.uint32(0xFFFF)
    mask = np.uint32(0xFFFF)
    for k in keys:
        x = ((((x >> np.uint32(7)) | (x << np.uint32(9))) & mask) + y) & mask ^ k
        y = (((y << np.uint32(2)) | (y >> np.uint32(14))) & mask) ^ x
    return (x << np.uint32(16)) | y


def speck_case(count, repeats):
    """Keyed one-to-one change of `count` u32 keys: NumPy (whole array) against the cards."""
    rng = np.random.default_rng(SEED)
    words = rng.integers(0, 2**32, count, dtype=np.uint32)
    key = rng.bytes(8)
    want = speck_numpy(words, key)
    report = {"words": count, "numpy_ms": timed(lambda: speck_numpy(words, key), repeats)}
    for backend in CARDS:
        try:
            on_card = blocks.put(words, backend)
            out = blocks.put(np.zeros(count, np.uint32), backend)
            report[backend] = {
                "correct": bool((hashing.speck32_device(on_card, key).get() == want).all()),
                "resident_ms": timed(lambda: hashing.speck32_device(on_card, key), repeats),
                "resident_reused_ms": timed(lambda: hashing.speck32_device(on_card, key, out=out), repeats)}
        except Exception as error:
            report[backend] = {"error": f"{type(error).__name__}: {error}"}
    return report


def chain_case(count, repeats):
    """Hide u32 keys (Speck32) -> group_by(add) -> ChaCha20 the totals: all on the card, against
    the same steps on the processor with whole-array NumPy and OpenSSL."""
    rng = np.random.default_rng(SEED)
    ids = rng.integers(0, 1024, count, dtype=np.uint32)
    vals = rng.integers(1, 100, count, dtype=np.int32)
    key, nonce, hide = rng.bytes(32), rng.bytes(12), rng.bytes(8)

    def cpu_chain():
        hidden, where = np.unique(speck_numpy(ids, hide), return_inverse=True)
        totals = np.bincount(where, weights=vals).astype(np.int32)
        return Cipher(algorithms.ChaCha20(key, bytes(4) + nonce), mode=None).encryptor().update(totals.tobytes())

    want = cpu_chain()
    report = {"rows": count, "cpu_chain_ms": timed(cpu_chain, repeats)}
    for backend in CARDS:
        try:
            dev_ids = blocks.put(ids, backend)
            dev_vals = blocks.put(vals, backend)

            def run_card():
                grouped = tables.group_by(hashing.speck32_device(dev_ids, hide), dev_vals, ("add",), backend=backend)
                return hashing.chacha20_device(grouped["add"], key, nonce)

            got = run_card()
            report[backend] = {"correct": hashing.to_bytes(got, len(want)) == want,
                               "resident_ms": timed(run_card, repeats)}
        except Exception as error:
            report[backend] = {"error": f"{type(error).__name__}: {error}"}
    return report


COPY_SOURCE = "def copy(t: index, data: u32s, out: u32s, n: i32) -> None:\n    out[t] = data[t] ^ u32(1)\n"
STRIDED_SOURCE = ("def copy16(t: index, data: u32s, out: u32s, n: i32) -> None:\n    base = t * 16\n"
                  + "".join(f"    if base + {i} < n:\n        out[base + {i}] = data[base + {i}] ^ u32(1)\n"
                            for i in range(16)))


def memory_ceiling(words, repeats):
    """How fast a card can read and write `words` u32: a copy where neighbouring threads touch
    neighbouring words, and the same copy with one thread per 64 bytes (the old ChaCha20 pattern).
    GB/s counts the bytes read plus the bytes written, without the cost of an empty launch."""
    report = {"words": words}
    data_host = np.arange(words, dtype=np.uint32)
    for backend in CARDS:
        try:
            data = blocks.put(data_host, backend)
            out = blocks.put(np.zeros(words, np.uint32), backend)
            target = hashing._Borrowed(out._materialize().buffer, words)

            def run(source, threads, n):
                def go():
                    with hashing._Run(backend) as work:
                        hashing._launch(work, source, threads, [n], [work.column(data)[1], target])
                return go

            empty = timed(run(COPY_SOURCE, 1, 1), repeats)
            rate = lambda ms: round(2 * words * 4 / max(ms - empty, 1e-9) / 1e6, 1)   # noqa: E731
            copy, strided = timed(run(COPY_SOURCE, words, words), repeats), \
                timed(run(STRIDED_SOURCE, words // 16, words), repeats)
            report[backend] = {"empty_launch_ms": empty, "copy_ms": copy, "copy_gb_s": rate(copy),
                               "copy_one_thread_per_64_bytes_ms": strided, "strided_gb_s": rate(strided)}
        except Exception as error:
            report[backend] = {"error": f"{type(error).__name__}: {error}"}
    return report


def compile_times():
    """Milliseconds to turn each kernel into a program (once per process; the card's own
    translation of that program comes on top, on the first launch)."""
    sources = {"sha256": hashing.SHA256_FIXED_SOURCE, "chacha20": hashing.CHACHA20_SOURCE,
               "aes_ctr": hashing.AES_CTR_SOURCE, "speck32": hashing.SPECK32_SOURCE}
    report = {}
    for name, source in sources.items():
        start = time.perf_counter()
        blocks._program(source, False)
        report[name] = round((time.perf_counter() - start) * 1e3, 1)
    return report


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    result = {"seed": SEED, "repeats": repeats, "logical_processors": PROCESSORS,
              "compile_ms": compile_times(),
              "memory_ceiling_64_mib": memory_ceiling(16 << 20, repeats),
              "sha256_1m_x_32_bytes": sha_case(1 << 20, 32, repeats),
              "sha256_64k_x_1_kib": sha_case(1 << 16, 1024, repeats),
              "sha256_1k_x_32_bytes": sha_case(1 << 10, 32, repeats)}
    for name in ("chacha20", "aes"):
        for size in (64 << 20, 1 << 20):
            result[f"{name}_{size >> 20}_mib"] = cipher_case(name, size, repeats)
    result["speck32_4m_words"] = speck_case(4 << 20, repeats)
    result["chain_1m_speck_groupby_chacha"] = chain_case(1 << 20, repeats)
    text = json.dumps(result, indent=1)
    print(text)
    Path(__file__).resolve().parent.parent.joinpath("results", "hash.json").write_text(text, encoding="utf8")


if __name__ == "__main__":
    main()

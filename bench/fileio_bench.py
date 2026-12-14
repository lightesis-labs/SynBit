"""Disk -> GPU memory: the plain Python way against synbit.fileio.FileReader.

    python bench/fileio_bench.py --dirs <folder on disk 1> <folder on disk 2> ...

Each folder gets a temporary file that is removed afterwards. Every load is
checked against the file bytes."""
import argparse
import json
import os
import statistics
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
from bandwidth import cpu_busy  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402
from synbit.fileio import FileReader  # noqa: E402

MB = 1 << 20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dirs", nargs="+", default=[tempfile.gettempdir()])
    ap.add_argument("--size-mb", type=int, default=1024)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "fileio.json"))
    args = ap.parse_args()
    size = args.size_mb * MB

    gpu = Gpu()
    data = np.random.default_rng(2024).integers(0, 2 ** 32, size // 4, dtype=np.uint32)
    report = {"gpu": gpu.name, "file_bytes": size, "cpu_busy_before_pct": cpu_busy(), "disks": []}

    def timed(fn, repeat=3):
        """Median GB/s; fn returns a Buffer whose content must equal the file."""
        rates = []
        for _ in range(repeat):
            start = time.perf_counter()
            buffer = fn()
            gpu.sync()
            rates.append(size / (time.perf_counter() - start) / 1e9)
            if not np.array_equal(buffer.download(size // 4), data):
                raise AssertionError("GPU content differs from the file")
            buffer.free()
        return round(statistics.median(rates), 3)

    for folder in args.dirs:
        fd, path = tempfile.mkstemp(prefix="fileio_", suffix=".bin", dir=folder)
        try:
            with os.fdopen(fd, "wb") as f:
                data.tofile(f)
                f.flush()
                os.fsync(f.fileno())

            def plain():
                with open(path, "rb") as f:
                    return gpu.alloc(size).upload(np.frombuffer(f.read(), np.uint32))

            row = {"dir": folder, "python_read_then_upload_cached_GBs": timed(plain)}
            variants = {"reader_direct": dict(), "reader_direct_1_thread": dict(depth=1),
                        "reader_direct_8_threads": dict(depth=8), "reader_direct_1MB_blocks": dict(block=MB),
                        "reader_cached": dict(direct=False)}
            for name, options in variants.items():
                with FileReader(gpu, **options) as reader:
                    row[name + "_GBs"] = timed(lambda: reader.load(path)[0])

            with FileReader(gpu) as reader:
                rates = []
                for _ in range(3):
                    start, total = time.perf_counter(), 0
                    for _, n in reader.chunks(path, 256 * MB):
                        total += n
                    rates.append(total / (time.perf_counter() - start) / 1e9)
                row["reader_chunks_256MB_GBs"] = round(statistics.median(rates), 3)
            report["disks"].append(row)
            print(json.dumps(row, indent=1), flush=True)
        finally:
            os.remove(path)
    report["cpu_busy_after_pct"] = cpu_busy()
    with open(args.out, "w", encoding="utf8") as f:
        json.dump(report, f, indent=1)
    print("cpu busy %", report["cpu_busy_before_pct"], report["cpu_busy_after_pct"])


if __name__ == "__main__":
    main()

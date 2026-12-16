"""Hai luồng chép hai lát CHỒNG NHAU của cùng một mảng: việc ghim tại chỗ có làm lệnh chép của luồng kia hỏng?

Chạy: .venv\\Scripts\\python experiments\\ram_to_card\\overlap_race.py
In số lần lỗi của đường Python (synbit.cuda) và đường Rust (rust_core.run), mỗi đường 2 luồng x 150 lần.
"""
import ctypes as C
import os
import sys
import threading

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from synbit import rust_core  # noqa: E402
from synbit.cuda import Gpu  # noqa: E402

MB = 1 << 18  # số uint32 trong 1 MiB
ROUNDS = 150
block = np.arange(48 * MB, dtype=np.uint32)
slices = (block[:32 * MB], block[16 * MB:])
program = rust_core.compile_source("def last(t: index, x: u32s, n: i32) -> u32:\n    return x[n - 1 - t]\n")


def race(job):
    errors = []

    def work(which):
        for _ in range(ROUNDS):
            try:
                job(which)
            except Exception as error:
                errors.append(str(error)[:120])

    threads = [threading.Thread(target=work, args=(w,)) for w in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return errors


gpus = [Gpu(), Gpu()]
buffers = [gpu.alloc(piece.nbytes) for gpu, piece in zip(gpus, slices)]
context = C.c_void_p()
gpus[0].cu.cuCtxGetCurrent(C.byref(context))


def python_path(which):
    gpus[which].cu.cuCtxSetCurrent(context)
    buffers[which].upload(slices[which])


def rust_path(which):
    x = slices[which]
    out = rust_core.run(program, 4, scalars=(x.size,), arrays=[x])
    assert out[0] == x[-1]


def mixed(which):
    (python_path if which == 0 else rust_path)(which)


for name, job in (("Python + Python", python_path), ("Rust + Rust", rust_path), ("Python + Rust", mixed)):
    errors = race(job)
    print(f"{name:16s} lỗi {len(errors)}/{2 * ROUNDS}", errors[:1])

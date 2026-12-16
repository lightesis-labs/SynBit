"""Kernel trên hàng đợi riêng có thể chạy trước khi dữ liệu nạp lên card xong không?

Mỗi vòng dùng dữ liệu khác hẳn vòng trước (nếu giữ nguyên, vùng card cấp lại còn đúng dữ liệu cũ
nên lỗi không lộ ra). Tùy chọn thêm một luồng chép liên tục để đường truyền bận.

    .venv\\Scripts\\python experiments\\ram_to_card\\upload_race.py [số vòng] [busy]
"""
import os
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

from synbit.blocks import Flow, put

turns = int(sys.argv[1]) if len(sys.argv) > 1 else 500
flow = Flow("i32")
stop = threading.Event()


def background():
    big = np.ones(8 << 20, np.int32)
    while not stop.is_set():
        put(big, "gpu").free()


if "busy" in sys.argv:
    thread = threading.Thread(target=background)
    thread.start()
flow.reduce(np.ones(100, np.int32), "add", "gpu")   # build the kernels first
try:
    for n in (1_000, 10_007, 200_000, 4_000_000):
        wrong = []
        count = turns if n < 1_000_000 else turns // 5
        for turn in range(count):
            data = np.full(n, turn % 7 + 1, np.int32)
            got = flow.reduce(data, "add", "gpu")
            if got != n * (turn % 7 + 1):
                wrong.append((turn, got, n * (turn % 7 + 1)))
        print(f"n={n}: sai {len(wrong)}/{count}", wrong[:3], flush=True)
finally:
    stop.set()

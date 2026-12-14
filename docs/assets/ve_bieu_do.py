"""Vẽ các biểu đồ trong docs/BENCHMARKS.md từ số đã ghi ở results/.

Chạy: python docs/assets/ve_bieu_do.py   (cần matplotlib)
Số liệu chép tay từ results/rust/report.md, results/ndarray.md, results/array.md;
nếu số gốc đổi thì sửa ở đây rồi vẽ lại.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = ["Arial", "DejaVu Sans"]
OUT = Path(__file__).resolve().parent
XANH, DO, XAM = "#10b981", "#6366f1", "#9ca3af"


def nhan_cot(ax, cot, fmt="{:g}"):
    for c in cot:
        ax.annotate(fmt.format(c.get_height()), (c.get_x() + c.get_width() / 2, c.get_height()),
                    ha="center", va="bottom", fontsize=8)


def so_voi_cpp():
    bai = ["Mandelbrot\n2048²", "Tìm 1 số\ntrong 67 triệu", "4 triệu lượt tìm\ntrong 16 triệu số",
           "Sắp xếp\n16 triệu số", "15 quân hậu"]
    cpp = [53.22, 14.61, 511.90, 98.76, 177.76]
    ptx = [1.13, 0.91, 4.24, 49.10, 54.01]
    vk = [1.58, 0.72, 4.70, 39.45, 49.87]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    w = 0.26
    xs = range(len(bai))
    for k, (ten, v, m) in enumerate([("C++ tốt nhất (CPU 20 luồng)", cpp, XAM),
                                      ("SynBit - CUDA (NVIDIA)", ptx, XANH),
                                      ("SynBit - Vulkan", vk, DO)]):
        nhan_cot(ax, ax.bar([x + (k - 1) * w for x in xs], v, w, label=ten, color=m))
    ax.set_yscale("log")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(bai, fontsize=9)
    ax.set_ylabel("Thời gian (ms) - thang log, thấp hơn là nhanh hơn")
    ax.set_title("SynBit so với C++ (RTX 4070, dữ liệu đã nằm sẵn trên card)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "bd-so-voi-cpp.png", dpi=140)
    plt.close(fig)


def ma_tran():
    canh = ["256", "1024", "2048"]
    numpy = [0.19, 31.6, 139.8]
    cuda = [1.41, 15.1, 74.7]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    w = 0.35
    nhan_cot(ax, ax.bar([i - w / 2 for i in range(3)], numpy, w, label="NumPy (CPU)", color=XAM))
    nhan_cot(ax, ax.bar([i + w / 2 for i in range(3)], cuda, w, label="SynBit CUDA", color=XANH))
    ax.set_yscale("log")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Ma trận 256×256", "1024×1024", "2048×2048"])
    ax.set_ylabel("Thời gian (ms) - thang log")
    ax.set_title("Nhân ma trận: card chỉ thắng khi ma trận đủ lớn")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "bd-nhan-ma-tran.png", dpi=140)
    plt.close(fig)


def chon_k_va_nhom():
    nhan = ["Phép gộp 20 bước\n(16 triệu số)", "Tạo cả mảng\n(16 triệu số)", "Tích vô hướng\n(16 triệu số)"]
    numpy = [(1874 + 2004) / 2, (343 + 441) / 2, (35 + 48) / 2]
    cuda = [(68 + 86) / 2, (16 + 29) / 2, (95 + 108) / 2]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    w = 0.35
    nhan_cot(ax, ax.bar([i - w / 2 for i in range(3)], numpy, w, label="NumPy (CPU)", color=XAM), "{:.0f}")
    nhan_cot(ax, ax.bar([i + w / 2 for i in range(3)], cuda, w, label="SynBit CUDA", color=XANH), "{:.0f}")
    ax.set_yscale("log")
    ax.set_xticks(range(3))
    ax.set_xticklabels(nhan, fontsize=9)
    ax.set_ylabel("Thời gian (ms), giữa khoảng đo - thang log")
    ax.set_title("Lớp mảng kiểu NumPy: card thắng chuỗi phép dài, thua phép đơn giản")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "bd-lop-mang.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    so_voi_cpp()
    ma_tran()
    chon_k_va_nhom()

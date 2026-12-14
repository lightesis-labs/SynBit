# SynBit head-to-head

GPU (name, driver, load, memory in use at start): NVIDIA GeForce RTX 4070, 610.88, 8 %, 3966 MiB. CPU threads: 20.
Python 3.12.12; numpy 2.5.5, taichi 1.7.4, warp-lang 1.20.1, numba 0.68.1. Seed 2026. Each time is the median of 3 runs of each contender. Reproduce: see `bench/duel_bench.py`.

ms, lower is better. `first`: build the kernel and get the first answer. `hot`: data already on
the device. `call`: NumPy in, NumPy out. `wrong`: values that differ from the NumPy reference.
A missing contender has no built-in way to do that job (Warp sums floating point only).

## Mandelbrot 2048x2048, 1000 rounds (pure computing)

| Contender | first | hot | call | wrong |
|---|---:|---:|---:|---:|
| CUDA written by hand | 8.61 | 0.757 | - | 0 |
| SynBit, bare kernel | 27.4 | 1.13 | - | 0 |
| SynBit CUDA | 21.7 | 1.1 | 7.81 | 0 |
| Taichi CUDA | 170 | 1.1 | 12.8 | 9818 |
| Warp CUDA | 393 | 0.931 | 8.41 | 8388 |
| SynBit Vulkan | 13.6 | 2.08 | 10.1 | 0 |
| Taichi Vulkan | 71 | 1.8 | 12.5 | 9390 |
| Numba CPU | 722 | - | 315 | 0 |

## 4 million binary searches in 16 million values (random memory reads)

| Contender | first | hot | call | wrong |
|---|---:|---:|---:|---:|
| CUDA written by hand | 24.2 | 4.37 | - | 0 |
| SynBit, bare kernel | 37.6 | 4.06 | - | 0 |
| SynBit CUDA | 36.3 | 4.45 | 27.5 | 0 |
| Taichi CUDA | 166 | 5.05 | 66.7 | 0 |
| Warp CUDA | 187 | 4.58 | 27.8 | 0 |
| SynBit Vulkan | 41.8 | 4.61 | 39.1 | 0 |
| Taichi Vulkan | 71.9 | 6.02 | 51.3 | 0 |
| Numba CPU | 1.66e+03 | - | 773 | 0 |
| NumPy CPU (1 thread) | 924 | - | 1.93e+03 | 0 |

## a*x+y over 16 million numbers (memory bound)

| Contender | first | hot | call | wrong |
|---|---:|---:|---:|---:|
| CUDA written by hand | 51.6 | 0.498 | - | 0 |
| SynBit, bare kernel | 58 | 0.482 | - | 0 |
| SynBit CUDA | 67.9 | 0.741 | 57.9 | 0 |
| Taichi CUDA | 186 | 8.62 | 301 | 2620750 |
| Warp CUDA | 179 | 0.553 | 58.1 | 2620750 |
| SynBit Vulkan | 99.5 | 0.787 | 69.3 | 0 |
| Taichi Vulkan | 126 | 0.714 | 139 | 2620750 |
| Numba CPU | 1.09e+03 | - | 31.4 | 0 |
| NumPy CPU (1 thread) | 166 | - | 237 | 0 |

## Sum of 16 million integers

| Contender | first | hot | call | wrong |
|---|---:|---:|---:|---:|
| SynBit CUDA | 54.7 | 0.51 | 14.9 | 0 |
| Taichi CUDA | 436 | 2.01 | 63 | 0 |
| SynBit Vulkan | 54.9 | 0.481 | 24 | 0 |
| Taichi Vulkan | 113 | 3.89 | 94.5 | 0 |
| Numba CPU | 1.13e+03 | - | 8.13 | 0 |
| NumPy CPU (1 thread) | 30.8 | - | 17.1 | 0 |

## a*x+y over 1024 numbers (cost of one call)

| Contender | first | hot | call | wrong |
|---|---:|---:|---:|---:|
| CUDA written by hand | 0.741 | 0.0103 | - | 0 |
| SynBit, bare kernel | 8.79 | 0.0412 | - | 0 |
| SynBit CUDA | 0.897 | 0.0751 | 0.0922 | 0 |
| Taichi CUDA | 8.58 | 0.755 | 2.51 | 175 |
| Warp CUDA | 11.4 | 0.0504 | 0.3 | 175 |
| SynBit Vulkan | 16 | 0.154 | 0.3 | 0 |
| Taichi Vulkan | 26.1 | 1.94 | 5.34 | 175 |
| Numba CPU | 912 | - | 0.869 | 0 |
| NumPy CPU (1 thread) | 0.0214 | - | 0.0043 | 0 |

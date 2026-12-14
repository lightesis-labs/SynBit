# SynBit - measured results

GPU: NVIDIA GeForce RTX 4070 (610.88, 12282 MiB). CPU: 20 threads. Median of repeated runs.

## Summary (ms, lower is better)

| Task | Best C++ | GPU hand-written | GPU bitmap (Rust direct PTX) | GPU bitmap (Vulkan) |
|---|---:|---:|---:|---:|
| Mandelbrot 2048x2048, 1000 iterations | 53.22 | 18.73 (2.8x) | 1.13 (46.9x) | 1.58 (33.7x) |
| Find one value among 67 million | 14.61 | 1.05 (14.0x) | 0.91 (16.0x) | 0.72 (20.3x) |
| 4 million lookups in 16 million sorted values | 511.90 | 6.03 (84.9x) | 4.24 (120.8x) | 4.70 (108.9x) |
| Sort 16 million numbers | 98.76 | 46.84 (2.1x) | 49.10 (2.0x) | 39.45 (2.5x) |
| Count all ways to place 15 queens (backtracking search) | 177.76 | 37.34 (4.8x) | 54.01 (3.3x) | 49.87 (3.6x) |

In brackets: how many times faster than the best C++.

## Mandelbrot 2048x2048, 1000 iterations

| Way of running | Time (ms) | vs best C++ | vs hand-written GPU | Correct |
|---|---:|---:|---:|---|
| C++ 1 thread | 2030.39 | 0.0x | 0.01x | yes |
| C++ 20 threads | 260.63 | 0.2x | 0.07x | yes |
| C++ 20 threads + AVX2 | 53.22 | 1.0x | 0.35x | yes |
| GPU hand-written | 18.73 | 2.8x | 1.00x | yes |
| GPU bitmap (translated) | 22.78 | 2.3x | 0.82x | yes |
| GPU bitmap (interpreted) | 87.28 | 0.6x | 0.21x | yes |
| GPU bitmap (Rust direct PTX) | 1.13 | 46.9x | 16.51x | yes |
| GPU bitmap (Vulkan) | 1.58 | 33.7x | 11.86x | yes |

Moving the data between PC and graphics card: 4.8 ms (not included above).

## Find one value among 67 million

| Way of running | Time (ms) | vs best C++ | vs hand-written GPU | Correct |
|---|---:|---:|---:|---|
| C++ 1 thread | 23.41 | 0.6x | 0.04x | yes |
| C++ 20 threads | 14.61 | 1.0x | 0.07x | yes |
| GPU hand-written | 1.05 | 14.0x | 1.00x | yes |
| GPU bitmap (translated) | 0.85 | 17.1x | 1.22x | yes |
| GPU bitmap (interpreted) | 3.07 | 4.8x | 0.34x | yes |
| GPU bitmap (Rust direct PTX) | 0.91 | 16.0x | 1.14x | yes |
| GPU bitmap (Vulkan) | 0.72 | 20.3x | 1.45x | yes |

Moving the data between PC and graphics card: 53.5 ms (not included above).

## 4 million lookups in 16 million sorted values

| Way of running | Time (ms) | vs best C++ | vs hand-written GPU | Correct |
|---|---:|---:|---:|---|
| C++ 1 thread | 4067.73 | 0.1x | 0.00x | yes |
| C++ 20 threads | 511.90 | 1.0x | 0.01x | yes |
| GPU hand-written | 6.03 | 84.9x | 1.00x | yes |
| GPU bitmap (translated) | 5.38 | 95.2x | 1.12x | yes |
| GPU bitmap (interpreted) | 21.00 | 24.4x | 0.29x | yes |
| GPU bitmap (Rust direct PTX) | 4.24 | 120.8x | 1.42x | yes |
| GPU bitmap (Vulkan) | 4.70 | 108.9x | 1.28x | yes |

Moving the data between PC and graphics card: 26.3 ms (not included above).

## Sort 16 million numbers

| Way of running | Time (ms) | vs best C++ | vs hand-written GPU | Correct |
|---|---:|---:|---:|---|
| C++ std::sort 1 thread | 488.37 | 0.2x | 0.10x | yes |
| C++ radix 20 threads | 98.76 | 1.0x | 0.47x | yes |
| GPU hand-written | 46.84 | 2.1x | 1.00x | yes |
| GPU bitmap (translated) | 52.74 | 1.9x | 0.89x | yes |
| GPU bitmap (interpreted) | 115.54 | 0.9x | 0.41x | yes |
| GPU bitmap (Rust direct PTX) | 49.10 | 2.0x | 0.95x | yes |
| GPU bitmap (Vulkan) | 39.45 | 2.5x | 1.19x | yes |

Moving the data between PC and graphics card: 37.4 ms (not included above).

## Count all ways to place 15 queens (backtracking search)

| Way of running | Time (ms) | vs best C++ | vs hand-written GPU | Correct |
|---|---:|---:|---:|---|
| C++ 1 thread | 1384.72 | 0.1x | 0.03x | yes |
| C++ 20 threads | 177.76 | 1.0x | 0.21x | yes |
| GPU hand-written | 37.34 | 4.8x | 1.00x | yes |
| GPU bitmap (translated) | 48.00 | 3.7x | 0.78x | yes |
| GPU bitmap (interpreted) | 20602.13 | 0.0x | 0.00x | yes |
| GPU bitmap (Rust direct PTX) | 54.01 | 3.3x | 0.69x | yes |
| GPU bitmap (Vulkan) | 49.87 | 3.6x | 0.75x | yes |

Moving the data between PC and graphics card: 0.1 ms (not included above).

Speed columns: above 1x = faster than the reference.

## Damaged bitmaps (Mandelbrot program)

| Damage | Trials | Repaired | Refused to run | Ran wrong |
|---|---:|---:|---:|---:|
| 1 random bits | 2000 | 2000 | 0 | 0 |
| 3 random bits | 2000 | 1893 | 107 | 0 |
| 10 random bits | 2000 | 955 | 1045 | 0 |
| 30 random bits | 2000 | 0 | 2000 | 0 |
| inverted 4x4 square | 2000 | 2000 | 0 | 0 |
| inverted 8x8 square | 2000 | 2000 | 0 | 0 |
| inverted 12x12 square | 2000 | 0 | 2000 | 0 |

## Compilation

Times include translation and driver loading; driver JIT caches may be warm.

- native: 11.961 ms per program (mean).
- interp: 1.252 ms per program (mean).
- rust: 0.978 ms per program (mean).

Vulkan times are wall time from submitting the prerecorded kernels until the GPU signals
completion; CUDA times are launch plus synchronization. Both use data already on the GPU.

Execution times use resident GPU buffers, include launch and synchronization, and exclude
source parsing, bitmap decoding, compilation and bulk data transfer. Rust PTX generation
runs in Rust; this benchmark reuses the Python CUDA driver to keep the launch path comparable.
The standalone Rust CUDA driver is checked separately by differential tests; JSON transfer
and per-call context creation make that convenience interface unsuitable for throughput timing.

## Programs

| Program | Instructions | Bitmap (pixels) |
|---|---:|---|
| [mandelbrot](mandelbrot.preview.png) | 43 | 64x39 |
| [scan](scan.preview.png) | 14 | 64x39 |
| [lookup](lookup.preview.png) | 22 | 64x39 |
| [nqueens](nqueens.preview.png) | 111 | 64x117 |
| [histogram](histogram.preview.png) | 39 | 64x39 |
| [chunk_sum](chunk_sum.preview.png) | 22 | 64x39 |
| [prefix](prefix.preview.png) | 16 | 64x39 |
| [offsets](offsets.preview.png) | 23 | 64x39 |
| [scatter](scatter.preview.png) | 31 | 64x39 |

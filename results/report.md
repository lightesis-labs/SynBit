# SynBit - measured results

GPU: NVIDIA GeForce RTX 4070 (610.88, 12282 MiB). CPU: 20 threads. Median of repeated runs.

## Mandelbrot 2048x2048, 1000 iterations

| Way of running | Time (ms) | vs best C++ | vs hand-written GPU | Correct |
|---|---:|---:|---:|---|
| C++ 1 thread | 2099.11 | 0.0x | 0.01x | yes |
| C++ 20 threads | 294.50 | 0.2x | 0.05x | yes |
| C++ 20 threads + AVX2 | 58.93 | 1.0x | 0.27x | yes |
| GPU hand-written | 15.78 | 3.7x | 1.00x | yes |
| GPU bitmap (translated) | 16.88 | 3.5x | 0.93x | yes |
| GPU bitmap (interpreted) | 85.72 | 0.7x | 0.18x | yes |

Moving the data between PC and graphics card: 6.9 ms (not included above).

## Find one value among 67 million

| Way of running | Time (ms) | vs best C++ | vs hand-written GPU | Correct |
|---|---:|---:|---:|---|
| C++ 1 thread | 23.92 | 0.6x | 0.04x | yes |
| C++ 20 threads | 13.90 | 1.0x | 0.07x | yes |
| GPU hand-written | 1.02 | 13.6x | 1.00x | yes |
| GPU bitmap (translated) | 0.85 | 16.3x | 1.20x | yes |
| GPU bitmap (interpreted) | 3.03 | 4.6x | 0.34x | yes |

Moving the data between PC and graphics card: 47.6 ms (not included above).

## 4 million lookups in 16 million sorted values

| Way of running | Time (ms) | vs best C++ | vs hand-written GPU | Correct |
|---|---:|---:|---:|---|
| C++ 1 thread | 4027.68 | 0.1x | 0.00x | yes |
| C++ 20 threads | 573.96 | 1.0x | 0.01x | yes |
| GPU hand-written | 5.11 | 112.4x | 1.00x | yes |
| GPU bitmap (translated) | 4.46 | 128.6x | 1.14x | yes |
| GPU bitmap (interpreted) | 20.08 | 28.6x | 0.25x | yes |

Moving the data between PC and graphics card: 20.1 ms (not included above).

## Sort 16 million numbers

| Way of running | Time (ms) | vs best C++ | vs hand-written GPU | Correct |
|---|---:|---:|---:|---|
| C++ std::sort 1 thread | 490.70 | 0.1x | 0.08x | yes |
| C++ radix 20 threads | 65.34 | 1.0x | 0.63x | yes |
| GPU hand-written | 41.05 | 1.6x | 1.00x | yes |
| GPU bitmap (translated) | 47.71 | 1.4x | 0.86x | yes |
| GPU bitmap (interpreted) | 102.99 | 0.6x | 0.40x | yes |

Moving the data between PC and graphics card: 32.9 ms (not included above).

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

## Programs

Average translate-and-compile time: 22 ms per program.

| Program | Instructions | Bitmap (pixels) |
|---|---:|---|
| [mandelbrot](mandelbrot.preview.png) | 43 | 64x39 |
| [scan](scan.preview.png) | 14 | 64x39 |
| [lookup](lookup.preview.png) | 22 | 64x39 |
| [histogram](histogram.preview.png) | 39 | 64x39 |
| [chunk_sum](chunk_sum.preview.png) | 22 | 64x39 |
| [prefix](prefix.preview.png) | 16 | 64x39 |
| [offsets](offsets.preview.png) | 23 | 64x39 |
| [scatter](scatter.preview.png) | 31 | 64x39 |

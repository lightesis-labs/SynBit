# SynBit head-to-head

All 50 runs started on a quiet machine.

Quiet means card at most 15% busy and CPU at most 20% before the run (load that arrives during a run is not detected).
Cells: median over the rounds (lowest–highest round). For like-for-like `hot`, compare
"SynBit, bare kernel" with Taichi, Warp and hand-written CUDA: each reuses one output and waits.
"SynBit CUDA/Vulkan" includes the session's new result and free on every call.

GPU (name, driver, load, memory in use at start): NVIDIA GeForce RTX 4070, 610.88, 0 %, 3437 MiB. CPU threads: 20.
Python 3.12.12; numpy 2.5.5, taichi 1.7.4, warp-lang 1.20.1, numba 0.68.1. Seed 2026. Code 3976074-dirty. Windows-11-10.0.26300-SP0. 5 runs of each contender. Reproduce: see `bench/duel_bench.py`.

ms, lower is better. `first`: build the kernel and get the first answer. `hot`: data already on
the device. `call`: NumPy in, NumPy out. `wrong`: values that differ from the NumPy reference.
A missing contender has no built-in way to do that job (Warp sums floating point only).

## Mandelbrot 2048x2048, 1000 rounds (pure computing)

| Contender | first | hot | call | wrong |
|---|---:|---:|---:|---:|
| CUDA written by hand | 4.83 (4.52–6.29) | 0.732 (0.73–0.851) | - | 0 |
| SynBit, bare kernel | 21.1 (20–24.7) | 1.18 (1.17–1.42) | - | 0 |
| SynBit CUDA | 16.8 (16.1–19.3) | 1.22 (1.21–1.42) | 5.02 (4.6–5.77) | 0 |
| Taichi CUDA | 115 (112–126) | 1.05 (1.01–1.1) | 7.74 (7.47–8.45) | 9818 |
| Taichi CUDA, fast_math off | 115 (112–118) | 1 (0.986–1.04) | 7.66 (7.17–8.95) | 8388 |
| Warp CUDA | 323 (305–645) | 0.821 (0.801–0.911) | 4.88 (4.6–5.16) | 8388 |
| SynBit Vulkan | 15.5 (14.9–16.7) | 1.91 (1.88–2.1) | 6.86 (6.2–7.13) | 0 |
| Taichi Vulkan | 53.2 (51.6–71.4) | 1.66 (1.6–1.96) | 7.31 (7.15–8.69) | 9390 |
| Numba CPU | 664 (657–904) | - | 283 (279–283) | 0 |

## 4 million binary searches in 16 million values (random memory reads)

| Contender | first | hot | call | wrong |
|---|---:|---:|---:|---:|
| CUDA written by hand | 20.8 (20.1–24.3) | 5.21 (4.3–5.31) | - | 0 |
| SynBit, bare kernel | 28.8 (28–32.8) | 4.34 (4.32–5.31) | - | 0 |
| SynBit CUDA | 31.2 (30.4–32.6) | 4.43 (4.41–4.92) | 20.5 (20.1–21.5) | 0 |
| Taichi CUDA | 126 (92.7–140) | 4.75 (4.72–4.82) | 40.7 (39.2–43.2) | 0 |
| Taichi CUDA, fast_math off | 98.3 (96.1–129) | 4.81 (4.74–5.24) | 39.9 (39–41) | 0 |
| Warp CUDA | 144 (134–146) | 4.4 (4.34–4.52) | 20.7 (19.9–22.5) | 0 |
| SynBit Vulkan | 26.5 (25.8–33.4) | 4.63 (4.59–4.97) | 23.8 (22.7–24.3) | 0 |
| Taichi Vulkan | 49 (47.1–53.4) | 5.43 (5.42–5.48) | 36.3 (33.8–38.7) | 0 |
| Numba CPU | 738 (714–836) | - | 531 (486–620) | 0 |
| NumPy CPU (1 thread) | 673 (643–683) | - | 681 (671–741) | 0 |

## a*x+y over 16 million numbers (memory bound)

| Contender | first | hot | call | wrong |
|---|---:|---:|---:|---:|
| CUDA written by hand | 40.4 (37.3–45) | 0.441 (0.441–0.57) | - | 0 |
| SynBit, bare kernel | 44.8 (43.6–45.6) | 0.463 (0.46–0.563) | - | 0 |
| SynBit CUDA | 45.6 (40.8–46.6) | 0.638 (0.616–0.682) | 34.6 (33.7–40.3) | 0 |
| Taichi CUDA | 125 (119–151) | 1.76 (1.69–2.05) | 75.7 (74.2–86.2) | 2620750 |
| Taichi CUDA, fast_math off | 122 (120–149) | 1.73 (1.57–1.92) | 73 (71.4–75.5) | 2620750 |
| Warp CUDA | 139 (136–151) | 0.452 (0.449–0.458) | 36.2 (35.8–37.7) | 2620750 |
| SynBit Vulkan | 46.8 (42–144) | 0.734 (0.698–0.803) | 42.6 (40.4–43) | 0 |
| Taichi Vulkan | 77.9 (76.7–79.7) | 0.693 (0.684–0.724) | 77.3 (75–81.9) | 2620750 |
| Numba CPU | 262 (205–481) | - | 15 (14.1–21.7) | 0 |
| NumPy CPU (1 thread) | 33.6 (31.9–41.4) | - | 36.5 (36.2–40.3) | 0 |

## Sum of 16 million integers

| Contender | first | hot | call | wrong |
|---|---:|---:|---:|---:|
| SynBit CUDA | 44.4 (39.6–47.4) | 0.306 (0.289–0.417) | 12.5 (11.8–13.2) | 0 |
| Taichi CUDA | 86.1 (82.7–120) | 0.323 (0.301–0.463) | 22.9 (21–24.9) | 0 |
| Taichi CUDA, fast_math off | 83.8 (80.5–121) | 0.383 (0.341–0.496) | 22.3 (21.4–23.9) | 0 |
| SynBit Vulkan | 33.1 (32.3–35.6) | 0.487 (0.431–0.513) | 16.1 (15.8–16.6) | 0 |
| Taichi Vulkan | 38.6 (34.1–40.6) | 0.704 (0.644–0.787) | 30.7 (23–31.5) | 0 |
| Numba CPU | 305 (271–440) | - | 2.81 (2.58–11.7) | 0 |
| NumPy CPU (1 thread) | 8.77 (6.51–10.1) | - | 4.29 (3.7–5.91) | 0 |

## a*x+y over 1024 numbers (cost of one call)

| Contender | first | hot | call | wrong |
|---|---:|---:|---:|---:|
| CUDA written by hand | 0.657 (0.586–0.735) | 0.011 (0.00955–0.0116) | - | 0 |
| SynBit, bare kernel | 8.27 (7.85–8.82) | 0.0309 (0.0287–0.033) | - | 0 |
| SynBit CUDA | 0.797 (0.716–1.25) | 0.0694 (0.069–0.0701) | 0.0788 (0.077–0.0808) | 0 |
| Taichi CUDA | 2.23 (2.05–2.92) | 0.139 (0.139–0.202) | 0.27 (0.258–0.729) | 175 |
| Taichi CUDA, fast_math off | 2.14 (2–2.65) | 0.141 (0.137–0.238) | 0.27 (0.263–0.532) | 175 |
| Warp CUDA | 2.62 (2.49–2.72) | 0.0156 (0.0154–0.0225) | 0.0987 (0.0959–0.163) | 175 |
| SynBit Vulkan | 10 (6.45–10.7) | 0.112 (0.11–0.113) | 0.205 (0.199–0.207) | 0 |
| Taichi Vulkan | 3.07 (2.66–3.44) | 0.23 (0.207–0.262) | 0.436 (0.4–0.499) | 175 |
| Numba CPU | 201 (194–218) | - | 0.0177 (0.0156–0.0576) | 0 |
| NumPy CPU (1 thread) | 0.0153 (0.014–0.0159) | - | 0.0014 (0.0014–0.0014) | 0 |

# SynBit — paper notes

Running log for a future paper. Add items as they are learned; each item needs a source (file/result path) so it can be cross-checked. Remove or fix entries that become outdated.

## Đối chiếu đối thủ của Synbit (2026-12-12)

- **Phương pháp.** Đối chiếu tài liệu chính thức của Taichi, NVIDIA Warp, Slang và Futhark với README của Synbit. [Bảng so sánh và nguồn](DOI_THU.md).
- **Kết quả.** Taichi gần nhất về cách viết phép tính bằng Python rồi chạy trên CPU, CUDA hoặc Vulkan. Gói biên dịch sẵn của Taichi được tạo cho từng đích chạy. Trong nhóm khảo sát, chưa thấy công cụ mô tả cách dùng chung một ảnh chương trình cho nhiều đích và sửa một số lỗi lật bit như Synbit. [Đối chiếu chi tiết](DOI_THU.md).
- **Cách kiểm chứng.** Chưa đo đối đầu. Khi đo, dùng cùng thuật toán, kiểu dữ liệu và phần cứng. Tách thời gian chuẩn bị, thời gian chạy khi dữ liệu đã nằm trên GPU và tổng thời gian có chuyển dữ liệu. Đo thêm kích thước gói và khả năng phục hồi sau khi chủ động lật bit. [Đề cương phép đo](DOI_THU.md).

## Bỏ cơ chế ảnh chương trình (2026-12-13)

- **Quyết định** (người dùng yêu cầu): chương trình lưu thành từ 32 bit little-endian kết thúc bằng CRC32 (`synbit/progfile.py`, `rust/src/progfile.rs`); bỏ ảnh SECDED, bộ đọc ảnh chụp và kênh in giấy. Số hiệu phiên bản 2–5 và mã lệnh giữ nguyên. Tệp ảnh cũ không còn đọc được, phải biên dịch lại.
- **Lý do.** Đường chạy không dùng ảnh (card chỉ nhận PTX/SPIR-V) nên ảnh không ảnh hưởng tốc độ; chưa có tình huống thật cần tự sửa lỗi.
- **Số liệu.** 9 chương trình `kernels.ALL`, 321 lệnh: dãy byte 1816 byte; ảnh (đóng 8 điểm/byte, chưa kể vỏ PNG) 3432 byte; dãy byte nén zlib 1299 byte.
- **Mất gì.** Không còn tự sửa lỗi; CRC32 chỉ phát hiện.
- **Lịch sử.** Các mục bên dưới nói về "ảnh"/"bitmap" là kết quả đo trước khi bỏ; mã đo (`bench/image_noise.py`, `bitflip_bench.py`, `photo_*.py`) không còn trong kho, số liệu vẫn ở `results/`. Trong các mục khác, "bitmap vN" nghĩa là định dạng chương trình phiên bản N.

## Principles
- **Phạm vi thiết kế.** Tập con Python là đầu vào đầu tiên. Hướng mở rộng là thêm bộ chuyển đổi từ các ngôn ngữ khác sang cùng dạng lệnh SynBit, đồng thời nghiên cứu cách để AI sinh trực tiếp mã lệnh chạy qua hệ thực thi GPU. Đây là định hướng, chưa phải kết quả triển khai. [Giới thiệu SynBit](GIOI_THIEU.md).
- Bitmap format v2 and opcode numbering stay compatible; changes only via explicit version migration.
- Python is an independent reference implementation; Rust CPU, direct PTX/CUDA and Vulkan/SPIR-V results must match it bit for bit, including faults and damaged program files.
- Rust owns compilation after Python AST parsing, v2 program verification, CPU reference, PTX and CUDA execution (source: README.md).

## Methodology
- Benchmark: `bench/run_bench.py --rust` compares C++, hand-written CUDA, generated PTX and Vulkan (incl. N-queens, search, sort). Output: `results/rust/report.md`, `results/rust/tomtat.md`.
- Hardware seen so far: NVIDIA RTX 4070 (Vulkan and CUDA). Record driver/version with each new measurement.
- Validation: full test suite (51 tests at last run) and randomized differential testing against the Python reference: random structured sources, one-jump-damaged and random-jump bitmaps on Rust CPU / CUDA / Vulkan, each SPIR-V checked with `spirv-val` (Khronos CI build, `--target-env vulkan1.1`). Seeds 0-99 and 1000-2099, plus 400 seeds CUDA-only (Python runners) and 250 tangled-jump seeds on all backends; no mismatch apart from order-dependent (racy) damaged programs, which a comparison must skip.
- Comparing speeds: on this PC the same C++ binary varies 1.5-3x between sessions, so compare old and new builds alternately in one session (`SYNBIT_CORE_LIBRARY` selects the DLL).
- Windows build: `python -m synbit.rust_core build` (MSVC link.exe must sit beside cl.exe).

## Data / results
- Ablation, SPIR-V control flow (RTX 4070, 610.88; old and new DLL alternated 3 times): switch-in-a-loop -> recovered loops/ifs: N-queens 445 -> 50-52 ms, mandelbrot 5.2-7.2 -> 1.75-1.82 ms; scan, lookup, sort unchanged (source: results/rust/tomtat.md, README.md "Vulkan backend").
- N-queens, medians of 3 runs: hand CUDA 40 ms, PTX 54, Vulkan 50; best C++ 73 ms (quiet session) vs 175-192 ms (busy session) (source: results/rust/tomtat.md; results/rust/report.md holds the last, busy-session run).

## Gotchas / negative results
- Vulkan trên RTX 4070 có thể coi số rất nhỏ là 0 khi so sánh. `OpSRem` sai với số âm nên SynBit chia và lấy dư qua giá trị tuyệt đối. Cộng, trừ, nhân vẫn phải qua kiểm tra khi card thiếu DenormPreserve. Từ 13/12/2026, phép chia có sửa phần dư và so sánh trực tiếp được kiểm tra độc lập theo card. Xem [số đo và lập luận làm tròn](../results/rust/vulkan_frame.md).
- Negative result: loading array length/address once per kernel (PTX and SPIR-V) gained only 2-5%, within noise. N-queens PTX variants (branch shape, decrement-first budget, separate predicate) gained nothing; an inline fault exit was slower (58.7 vs 54 ms). The budget check costs about 9% and is required.
- NVIDIA ptxas (610.88) miscompiles an irreducible loop with the budget counter under divergence: false "loop budget exhausted" for n >= 2, on both direct PTX and NVRTC output. Optimisation levels 1+ fail, `CU_JIT_OPTIMIZATION_LEVEL=0` is correct; used only for non-nesting jump graphs. 400 random seeds did not hit it, a hand-made bitmap does (source: tests/test_rust_core.py test_jumps_that_do_not_nest).
- Float literals cross the Rust binding as exact f64 bit strings; a finite literal overflowing f32 is the error "literal exceeds f32 range" in both Rust and Python.
- Kết quả âm (12/12/2026, RTX 4070 610.88): 100.000 luồng cùng chạy `a[0] += 1` cho 100000 trên CPU nhưng chỉ 5 trên cả CUDA và Vulkan, không báo lỗi. Ngôn ngữ chưa có phép cộng an toàn (atomic), và đây là chỗ kết quả giữa CPU và card không còn giống nhau. Tư vấn tính năng tiếp theo: docs/TU_VAN_TINH_NANG.md.

## AI-facing layer: implemented 2026-12-12 (synbit/agent.py, tests/test_agent.py, docs/AGENT_SPEC.md)
- `python -m synbit.agent` is a JSON-lines session (ops put / run / batch / reduce / get). `run` = compile + run + CPU-reference verify in one call; failures return `{stage: parse|compile|run|verify|request, err, line?}` (line only for Python syntax errors; Rust compile errors carry no location yet).
- Handles = content-addressed immutable uint32 arrays; a snapshot is a list of handles, so forking is free. `batch` runs candidates over one snapshot in a thread pool (4 workers; each GPU call opens its own device context); identical (program hash, args, n, backend) is memoized.
- `reduce` is a fixed-order pairwise tree built from generated kernels; float add is bit-identical on cpu/gpu/vulkan (test_agent.py).
- Đã đo Claude có và không có tài liệu `docs/AGENT_SPEC.md`. Xem mục “Đo mô hình viết kernel” và `results/llm_write.md`.
- Not done: widening the Python subset (compiler is Rust, owned by another session), scan primitive, multi-step pipelines through `agent` (the Rust `vulkan_steps` exists).
- Reproduce: `.venv/Scripts/python.exe -m unittest tests.test_agent -v` (10 tests, RTX 4070, CUDA + Vulkan).

## Python vs SynBit (2026-12-12; bench/python_vs_synbit.py -> results/python_vs_synbit.md/.json)
- Method: same kernel source run as (a) plain CPython, once per thread; (b) hand-vectorised NumPy; (c) SynBit through `rust_core.run` on cpu / CUDA / Vulkan (whole call, includes JSON array copy and a private GPU context); (d) data resident on GPU (CUDA Runner launch+sync; Vulkan device-side kernel time). Median of 3 after warm-up; CPython above 20,000 threads is timed on a strided sample and scaled (marked est). All SynBit backends must be bit-identical or the benchmark stops; NumPy and CPython are compared to the reference. Python 3.14.5, NumPy 2.5.5, RTX 4070 driver 610.88, Windows 11. GPU was shared with another session, so single timings of ~0.1-0.3 ms are noisy.
- Result 1 (device-side): once data is on the GPU, SynBit is 400x-30,000x faster than CPython on compute-bound kernels (mandelbrot 1M px: 6.7 s CPython, 6.9 s NumPy, 0.2 ms CUDA) and ~100-2000x on lookup/axpy.
- Result 2 (negative, important): called from Python with a fresh array every time, the gain mostly vanishes. Whole-call cost is dominated by JSON transfer and per-call context creation: 1M lookups = 1.1 s via CUDA/Vulkan vs 3.7 s CPython but only 54 ms with NumPy `searchsorted`; axpy 1M = 1.0 s vs 3 ms NumPy. Memory-bound elementwise work should stay in NumPy; SynBit pays off for compute-bound kernels (mandelbrot 1M: 280 ms whole-call vs 6.7 s) or with resident buffers / the `agent` handle path.
- Result 3: the Rust CPU interpreter is only 1-3x faster than CPython on these kernels (mandelbrot 1M 2.8 s vs 6.7 s); it is a reference, not a performance backend. Rust CPU on lookup is slower than CPython-with-lists because 1M-element data is re-serialised each call.
- One-time costs: compile 0.4-1.2 ms, CUDA init 79 ms, PTX load 0.7-17 ms (source: results/python_vs_synbit.md).
- Semantics caveat: Collatz sizes stay <= 2^16 because larger starts exceed 32 bits mid-trajectory (SynBit wraps, Python does not). Mandelbrot f32 vs Python f64 agreed on 99.9% of sampled pixels.
- Implication for the design: a persistent session with resident buffers (no per-call JSON of arrays, one shared context) was the missing piece; implemented next as the resident CUDA path below.
- Resident CUDA path (synbit/agent.py, backend "gpu"; test_resident_inputs_survive_writes_faults_and_eviction): one shared context, one cached Runner per program hash, read-only input arrays stay on the device keyed by content handle (bounded, least-recently-used eviction, default 1 GiB); arrays a kernel stores to are re-uploaded per call so cached inputs are never mutated; the context is rebound on every thread because batch uses a pool. Measured on 1M binary-search lookups over a 1M-entry table (median of 5, RTX 4070): `rust_core.run` 721 ms vs `Session.run(backend="gpu", verify=False)` 25 ms (28x). With `verify=True` the CPU-reference replay costs ~2.2 s, so verification was the dominant cost. Now `verify=True` replays only the first 512 threads on the CPU (thread t's result does not depend on n), once per (program, inputs, scalars); kernels that store to arrays are replayed in full because a prefix would miss other threads' writes; `verify="full"` replays everything. Same lookup: first verified call ~565 ms (dominated by JSON-copying the 1M-entry table to the CPU reference), repeats with the same inputs ~0 extra; full replay ~1.1 s. Limitation: a sampled check cannot see a divergence that only occurs in later threads (test_sampled_verification_is_cheap_cached_and_honest shows this explicitly); the bit-exact differential suite remains the real guarantee. Remaining per-call cost is source parse/compile plus hashing the output. Vulkan is not resident yet (needs `vulkan_steps`).

## Scan, pipeline and model-evaluation suite (2026-12-12)
- `scan` (synbit/agent.py): prefix scan with add / min / max built from ceil(log2 n) launches of one generated kernel (Hillis-Steele, fixed order). Integer results equal numpy accumulate; float add is bit-identical on cpu, CUDA and Vulkan. Exclusive scan only for add (needs an identity). Cost: n log n work, chosen for simplicity and reproducibility, not speed.
- `pipe`: several launches in one request with named buffers, so a model sends one message instead of many (fewer round trips and tokens). It runs the steps one after another through `run`; it does not fuse them into one GPU submission.
- `bench/agent_tasks.py` chấm 16 bài viết kernel bằng đáp án NumPy. Kiểm tra lời giải mẫu bằng `python bench/agent_tasks.py selfcheck`. Dùng `prompts` để lấy đề và `grade` để chấm câu trả lời đã lưu. Số chữ và từ chỉ là ước lượng, xem số token thực trong `results/llm_write.md`.
- Wider Python subset (synbit/desugar.py, tests/test_desugar.py): `for v in range(stop | start,stop | start,stop,step)` (step a nonzero integer literal), `min(a,b)`, `max(a,b)`. Done as one source-level rewrite applied by BOTH the Rust path (rust_core.compile_source) and the Python reference compiler, so the two keep emitting identical programs and the Rust compiler and opcodes did not change. A `for` becomes a `while` whose counter advances before the body (so `continue` is safe, reassigning the loop variable does not change the iteration, `stop` is evaluated once, as in Python). min/max become a temporary plus an `if`; calls in a `while` test are re-evaluated each round (`while 1:` with a leaving `if`); inside the right side of `and`/`or` a min/max whose arguments index an array is refused, because hoisting would evaluate the access unconditionally and could fault. Verified: identical programs from both compilers, and results equal to executing the same source in CPython on cpu / CUDA / Vulkan. Cost/caveat: the counter is an ordinary i32 variable, so `range(n)` with a u32 `n` is a type error (annotate/cast); `abs` was left out because `-0.0` cannot be handled correctly without knowing the type at rewrite time. One existing test that asserted `for x in range(3)` is rejected was changed to a non-range loop, because that is now intentionally supported.
- Vulkan giữ dữ liệu sẵn (xong): rust/src/vulkan.rs `Resident` + hàm C `synbit_vulkan_resident`; `agent` với backend="vulkan" giữ thiết bị, pipeline và mảng chỉ đọc giữa các lần gọi. 1 triệu lượt tra bảng trên RTX 4070: `rust_core.run` 950 ms -> 47 ms (CUDA giữ sẵn 22 ms, lần đầu 94 ms). Kiểm thử: tests/test_agent.py `test_vulkan_resident_matches_cpu_survives_writes_faults_and_eviction`. (Số do phiên "Thiết kế ngôn ngữ Synbit cho AI" đo.)

## Độ trễ khi có nhiều chương trình cùng lúc (2026-12-12)
Mã đo: `bench/launch_latency.py` -> `results/launch_latency_{1,2,3}.json` (64 chương trình, bảng dưới lấy trung vị 3 lần), `results/launch_latency_256.json` (256, một lần). Chạy lại: `PYTHONPATH=. python bench/launch_latency.py --programs 64 --json out.json`.

**Phương pháp.** RTX 4070 12 GB, driver 610.88, Windows 11, CPU 20 luồng, Python 3.14.5. Mỗi chương trình 29 lệnh (vòng 16, đọc mảng 4096 phần tử), hằng số khác nhau theo thời điểm chạy; `CUDA_CACHE_DISABLE=1` nên mọi lần dịch đều nguội. GPU dùng chung (khoảng 10% tải trước khi đo).

**Số liệu (ms).** Một chương trình: mã nguồn->Program 0,35; ảnh->Program 0,125; Program->PTX 0,033; **driver JIT 8,5**; O0 7,0 (64) / 9,6 (256). Cả loạt 64 / 256: JIT lần lượt 498 / 3186; 4 luồng 486 / 3055; 16 luồng 475 / 3163; một module nhiều kernel 274 / 1605; **8 tiến trình `cuLinkCreate` -> cubin 101 / 410-476**, nạp cubin 0,06/chương trình; thông dịch từng cái (gồm chạy 4096 luồng) 15 / 63; **một lần launch thông dịch nhiều chương trình 0,5 / 1,5**. Launch kernel đã dịch 64 cái: đợi từng cái 1,1; đợi một lần 0,6-1,5 (nhiễu). Dựng interpreter một lần ~225-260; bản nhiều chương trình ~115; tạo context ~55-60.

**Tốc độ chạy (cùng chương trình).** 4096 luồng: PTX 0,085, O0 0,091, thông dịch 0,109. 1M luồng: PTX 0,136, O0 0,452, thông dịch 1,0-1,5. Việc nặng (N-queens 15) thông dịch 20602 so với 54 (results/rust/report.md).

**Kết luận.** (1) Nút thắt là driver JIT, không phải giải mã ảnh hay sinh PTX. (2) Với việc nhỏ, thông dịch thắng tổng thời gian; JIT chỉ đáng khi phần chạy chậm thêm vượt ~8,5 ms (chương trình thử này: cỡ vài triệu luồng cộng dồn). (3) Đề xuất phân tầng: thông dịch ngay, tiến trình phụ JIT việc nặng/lặp lại.

**Kết quả âm.** Đa luồng trong một tiến trình không tăng tốc JIT (driver nối tiếp). Tắt tối ưu (O0) không giảm JIT đáng kể mà chạy chậm 3,3 lần ở 1M luồng. `cuMemGetInfo` trên Windows không thấy bộ nhớ của tiến trình khác (đo ra 0); đo bằng `nvidia-smi` quanh pool: 8 tiến trình phụ chiếm thêm 1,05-1,1 GB (3 lần).

**Kiểm chứng và giới hạn.** `many-in-one` chỉ là bản thử trong tập đo (chung mảng vào, cùng số luồng); kết quả cả 64/256 chương trình trùng interpreter, 2 chương trình so CPU reference; cubin từ tiến trình khác trùng CPU reference. Chưa thử: fault hoặc vòng lặp chạy mãi trong cùng lô, chương trình lớn hơn, Vulkan, đọc file PNG.

## Độ chịu lỗi của ảnh chương trình (2026-12-12)
Mã đo: `bench/image_noise.py --trials 500` -> `results/image_noise.json` (seed 2024, chương trình `kernels.mandelbrot`, 59 từ, ảnh 64×39; trình biên dịch và giải mã Python tham chiếu; chạy trên CPU). Tư vấn: docs/TU_VAN_ANH_CHUONG_TRINH.md.
- Giải mã v2 hiện tại: lật bit độc lập 0,1% / 0,3% / 1% -> đúng 94,6 / 70,8 / 1,0%; nhiễu Gauss 0,15 / 0,2 / 0,3 -> 99,6 / 21 / 0%; mờ 3×3 hoặc lệch 1 px -> 0%.
- Nguyên mẫu (không đổi định dạng): Chase 4 bit yếu nhất + CRC: nhiễu 0,2 từ 21% lên 97,2%; vẽ ô 4×4 / 8×8 rồi lấy trung bình: 100% với lật 10%, nhiễu 0,5, mờ, lệch 1 px; nhiễu 0,8: 96,8 / 100%.
- Nhận nhầm chương trình khác: 0 trên mọi phép thử.
- **Kết quả âm:** bỏ qua từ hỏng ngoài vùng dùng gần như không lợi (chương trình này dùng 59/64 từ).
- **Giới hạn:** nhiễu độc lập từng điểm; sai tương quan theo mảng (dự đoán ở model sinh ảnh) thì phóng to lợi ít hơn. Chưa thử model thật, co giãn/xoay, nén JPEG, chương trình nhiều ô.

### Lật bit có kiểm soát, 7 chương trình, có mốc lưu thẳng (2026-12-13)

Mã: `bench/bitflip_bench.py 2000 12345` -> `results/bitflip.json` và `results/bitflip.md` (bảng). Seed 12345, 2000 lần mỗi ô, xoay vòng 7 chương trình (mandelbrot, scan, lookup, histogram, prefix, scatter, nqueens). Python 3.14.5, NumPy 2.5.5, CPU, chạy khoảng 6 giây, dùng bộ giải mã Python tham chiếu. "Đúng nguyên" nghĩa là các từ lệnh giải ra trùng bản gốc. Mốc so sánh: cùng từ lệnh lưu thẳng kèm CRC32 (không sửa lỗi), lật cùng số bit.

- Lật k bit ngẫu nhiên trên ảnh (đúng nguyên): k=1 100%; k=2 98,05%; k=3 95,5%; k=5 85,4%; k=10 51,15%. Phần còn lại đều được báo lỗi, không lần nào bị đổi thầm lặng.
- Lật cả ô vuông: 2×2, 4×4, 8×8 đúng nguyên 100% (nhờ xếp lệch hàng/cột); 9×9 và 12×12 không phục hồi nhưng 100% được báo lỗi.
- Tỉ lệ lỗi độc lập 1e-4 / 1e-3 / 1e-2: Synbit đúng nguyên 99,95 / 94,7 / 1,6%. Mốc lưu thẳng 81,7 / 23,85 / 0%, phần còn lại chỉ biết "hỏng", không phục hồi. Số 94,7% khớp 94,6% của `bench/image_noise.py` (khác seed, khác tập chương trình).
- Sai thầm lặng: 0 trên 26.000 lần thử Synbit (và 0 ở mốc). Chỉ cho cận trên khoảng 1e-4 (tin cậy 95%), không chứng minh bằng 0. Về lý thuyết 3 bit trở lên trong một từ có thể lọt SECDED, khi đó CRC32 bắt (xác suất lọt khoảng 2^-32).
- Cái giá: ảnh 39×64 = 2496 bit cho 59 từ (1888 bit), tức thêm khoảng 32% dung lượng; chương trình nhỏ còn bị đệm lên bội của 64 từ.
- Giới hạn: chỉ là nhiễu bit giả lập, chưa phải lỗi thật của đĩa, mạng hay bộ nhớ. Chưa có tình huống thật chứng minh cần tính năng này (xem docs/DOI_THU.md).

### In rồi chụp, so với mã QR (2026-12-13, mới giả lập)

- Bộ nhớ có sửa lỗi, ổ đĩa và mạng có các cơ chế bảo vệ riêng (xem `docs/DOI_THU.md` và [nghiên cứu RAM của Google](https://research.google/pubs/dram-errors-in-the-wild-a-large-scale-field-study/)). Lỗi âm thầm còn có thể xảy ra ngay trong phép tính, ngoài khả năng sửa ảnh chương trình ([Meta, 2025](https://engineering.fb.com/2025/07/22/data-infrastructure/how-meta-keeps-its-ai-hardware-reliable/)). Vì vậy thử kênh giấy in và máy ảnh.
- Tạo tờ thử bằng `bench/photo_sheet.py`, chạy `bench/photo_read.py --simulate` lần lượt với hạt giống 7, 8, 9 trên CPU i5-13600K, OpenCV 5.1.0. Năm chương trình, ba độ rộng ảnh, 45 lượt mỗi loại. Đối chiếu `results/photo/read.json` với `results/photo_test.md` cho thấy Synbit đọc đúng 40/45, QR đúng 37/45. Ba lượt chỉ Synbit đọc được, không lượt nào chỉ QR đọc được. Không có lần đọc sai. Cả hai khó đọc khi mỗi ô chỉ còn khoảng 2,5–3 điểm ảnh.
- Bộ đọc Synbit biết trước bố cục, còn OpenCV đọc QR tổng quát. Chưa thử ZXing hay zbar. Synbit đệm đủ 64 từ nên với chương trình nhỏ, QR dùng ít diện tích hơn 30–40%. Chưa có ảnh chụp thật.
- Kết quả âm rồi sửa: với méo thùng 6% của mô hình ảnh khó (`simulate_hard`), bộ đọc nắn theo 4 góc khung đọc đúng hàng ô to nhất chỉ 1/9, vì cạnh cong làm lưới ô lệch quá một ô. Thêm `_straighten` trong `bench/photo_read.py` (đo vị trí thật của 4 cạnh trong khung, nội suy độ lệch, chỉ chạy khi CRC sai, không giả định mô hình méo): hàng đó thành 9/9. Nguồn: `results/photo/hard_sweep_truoc_sua.json` và `results/photo/hard_sweep.json`.
- Số sau khi sửa (45 lượt mỗi loại, hạt giống 7, 8, 9, không lần đọc sai; Synbit trước -> sau, QR): khó đủ 25 -> 34, QR 27; méo 2% 33 -> 35, QR 26; không méo 35 -> 35, QR 24; chỉ méo 6% 34 -> 40, QR 33; ảnh giả lập thường 40 -> 42, QR 37. Lệnh: `bench/photo_hard_sweep.py` và `bench/photo_read.py --simulate`. Nguồn: `results/photo_test.md`.

## Cách xếp việc cho GPU: vòng lặp tuần tự và song song (2026-12-12)
Mã đo: `bench/parallel_patterns.py` -> `results/parallel_patterns_{1,2,3}.json` (Runner mode rust, trung vị 7 lần/lượt, RTX 4070 dùng chung nên nhiễu; NumPy và CPU reference làm chuẩn). Tư vấn: docs/TU_VAN_SONG_SONG.md.
- Cộng 4 triệu u32: một luồng `for` 282-285 ms; 16384 luồng + 2 đợt gộp 0,19-0,36 ms.
- 1M luồng, số vòng `((t*37)%64)*16`: 0,58-0,69 ms; cùng tổng số vòng nhưng 32 luồng liền nhau cùng số (`t//32`): 0,32-0,44 ms (lý thuyết ~2x do warp chờ luồng dài nhất).
- **Kết quả âm:** khối liền (`base+i`) so với đan xen (`t+i*workers`) không khác rõ (0,07-0,28 ms, trong mức nhiễu) ở 4M phần tử; không kết luận gì về bố trí bộ nhớ từ phép này (xem results/vec_score.md cho ví dụ có khác biệt).

## Design proposal that led to it (2026-12-12)
Goal: LLMs (e.g. Claude) write SynBit with no training, using as few tokens as possible; humans need not read it.
- Surface syntax stays the Python subset (kernels.py shows it): models already know it, so no new-syntax cost or error rate. Token savings come from elsewhere: a short spec (~1-2k tokens) given as a skill/prompt, high-level primitives (map, reduce, scan) so fewer lines are written, one tool call that does compile+run+verify, and compact structured diagnostics (line, column, one-line fix hint) for self-repair.
- Bitmap is a storage/transport artifact, not what the AI reads; keep a canonical source form (formatter) plus a source map so the bitmap can be shown back as source.
- Large data never enters the context: buffers are referred to by handle/content hash; results return summaries (hash, shape, stats, first k values, fault code).
- Parallelism has two levels. (1) Inside a program: SPMD over `index`, plus multi-step pipelines over resident buffers (`vulkan_steps`); steps are the barriers; reductions must be order-fixed so results stay bit-exact across backends. (2) Across the AI's work: a snapshot = (buffers, bitmap hash) is a pure value, so fork = copy-on-write; a batch call runs K candidate programs/parameters over one snapshot concurrently and returns only per-candidate (result hash, fault). Determinism makes (bitmap hash, input hash) a memoization key shared by all AI threads.
- Caveat: lanes running different programs diverge and wait for each other; run one launch per variant (streams) rather than mixing variants in one launch (not measured).
- Cần đo thêm số token cho từng cách biểu diễn mã và mức tăng tốc khi chạy theo lô so với tuần tự. Ghi lại hạt giống, tên mô hình và đề bài.

## Mảnh ghép map/filter/reduce/scan, giữ dữ liệu trên card và tự gộp (2026-12-12)

- Gộp map/filter vào kernel của bước cuối; thứ tự gộp cố định nên số thực cho cùng từng bit trên ref, CPU, CUDA, Vulkan (riêng NaN do phép cộng: card `0x7fffffff`, CPU `0x7fc00000`). Nguồn: `synbit/blocks.py`, `docs/BLOCKS.md`, `tests/test_blocks.py`.
- Kernel 16M f32 (RTX 4070, driver 610.88, seed 2026): gộp bước nhanh hơn ~13–16 lần; scan theo khúc nhanh hơn Hillis–Steele ~9–17 lần (Vulkan). Nguồn: `results/blocks_bench_{1,2,3}.json`.
- `scan`/`collect` để kết quả trên card; `collect` hoãn chạy và gộp với bước sau chỉ khi không lệch bit (không gộp: sau filter mà cộng f32, scan hoặc dùng vị trí `i`). Hai lời gọi rời, ms, chép về → để trên card: CUDA 16M map 63–109 → 18–20, filter+cộng 50 → 30; Vulkan 16M map 94 → 30. Máy có phiên khác dùng nên nhiễu mạnh (Vulkan có lúc gấp 10 lần). Nguồn: `bench/blocks_e2e.py`, `results/blocks_e2e.json`, `docs/BLOCKS.md`.
- Kết quả âm: Vulkan giữ sẵn chậm vì mỗi lần chạy kernel cấp bộ nhớ mới (16M word: cấp + trả 12,4 ms trên 13,6 ms một lần chạy chép mảng). Trước khi giữ dữ liệu: CUDA chỉ hơn NumPy ~1,4 lần ở 16M vì chép mỗi lần gọi.

- Công trình liên quan: Rul (.rl), ngôn ngữ nhị phân cho AI agent, chạy CPU, chỉ đọc tài liệu, chưa đo đối đầu — xem docs/DOI_THU.md, mục 'So với Rul'.

## Sắp xếp ổn định, gom nhóm, ghép bảng (2026-12-12)

- Nguyên tắc: chỉ dùng kernel thường (không opcode mới, không atomic); thứ tự tính cố định nên tổng nhóm số thực giống từng bit trên ref/cpu/gpu/vulkan. Sắp xếp radix 8 bit; gom nhóm bằng cộng dồn bắt đầu lại ở đầu nhóm; ghép bằng tìm nhị phân + cộng dồn số hàng ra. Nguồn: `synbit/tables.py`, `tests/test_tables.py` (đối chiếu NumPy/Python).
- Số đo (RTX 4070, driver 610.88, seed 2026, trung vị 7, `PYTHONPATH=. python bench/tables_bench.py 7`; 16M `i32`): CUDA sắp xếp 82–105, gom nhóm 100–117, ghép 55–98 ms; NumPy một luồng 4950–8000 ms. Ở 65.536 phần tử NumPy bằng hoặc nhanh hơn. Vulkan 220–720 ms: nút thắt là ~0,6–0,8 ms cố định mỗi lần chạy kernel. Máy có phiên khác dùng. Nguồn: `results/tables_bench.json`, `docs/BLOCKS.md`.
- Ablation (`bench/tables_bench.py --tune`, chỉ sắp xếp): chữ số 4 so 8 bit và 64–16384 phần tử mỗi luồng; ở 16M CUDA tốt nhất là 8 bit, 4096 phần tử (~77–85 ms), 256 phần tử ~190 ms. Nguồn: `docs/BLOCKS.md`.

## Giao tiếp với ứng dụng bọc ngoài (2026-12-13)

- **Nguyên lý.** Gom lô hai tầng: thư viện phía ứng dụng gom các lời gọi đang chờ vào một yêu cầu HTTP, rồi máy chủ gom các yêu cầu lẻ và lô nhỏ cho một lượt chạy. `GET /info` mô tả kiểu và thứ tự cột, giới hạn, cách truy cập và phiên bản bảng. Tách việc đọc thông tin tích hợp khỏi việc kiểm tra sẵn sàng qua `/healthz`. `max_batch` giới hạn hàng mỗi lượt chạy, còn `max_body_bytes` giới hạn byte của toàn yêu cầu. Nguồn: `synbit/client.py`, `node/server_client.ts`, `go/client.go`, `server/src/main.rs`, `docs/WEB.md`.
- **Cách đo gom lô.** `python bench/client_bench.py` gọi phần đo Node và Go nếu có hai công cụ. Tìm nhị phân trên bảng một triệu số, seed 2024, kiểm đáp án với NumPy. Mỗi lượt đo 200.000 giá trị, riêng GET từng số đo 20.000. Lấy trung vị ba lần mỗi chế độ, rồi lấy trung vị của ba lần chạy cả bộ. Máy khách và máy chủ cùng máy đang dùng chung: Windows 11, RTX 4070, driver 610.88, Python 3.14, Node 24.12.0, Go 1.27.5. Nguồn: `results/net.md` và `results/client_bench.jsonl`.
- **Tốc độ theo thứ tự Python / Node / Go.** GET từng số: 23,6 / 27,7 / 34,8 nghìn giá trị/giây. Gom qua `submit`: 102,7 / 774 / 73,3 nghìn. Gửi mảng theo khúc 65.536: 10,836 / 20,280 / 9,557 triệu. Go dao động từ 62 đến 398 nghìn ở chế độ `submit`. Có lần GET chỉ đạt 1,5–3 nghìn khi máy bận, chưa rõ nguyên nhân. Chi phí `asyncio.gather` tăng phi tuyến khi gọi 100–200 nghìn coroutine cùng lúc, nên bài đo `submit` dùng 1024 người gọi đồng thời. Nguồn: `results/net.md`.
- **Lỗi tìm ra khi kiểm.** Phản hồi sớm 413/415/503 trước lúc đọc thân cần đóng kết nối, nếu thiếu từng thấy lỗi Windows 10053 lẻ tẻ. Go chỉ thử lại POST trên kết nối cũ với dấu hiệu idempotent. Hủy Future hoặc gửi sau khi đóng từng làm `BatchServer` treo. Nguồn: `server/src/main.rs`, `go/client.go`, `synbit/serve.py`, `tests/test_client.py`.
- **Kiểm hợp đồng HTTP.** `python -m unittest tests.test_web_batch tests.test_server tests.test_client -v` chạy qua kết nối thật, Python 3.14.5, Node 24.12.0, Windows 11 bản 26300, RTX 4070 driver 610.88. Cả 22 bài đạt. Bài mới dùng hai hàng định trước trên CPU, kiểm kiểu và tên cột, giới hạn khi có cấu hình riêng, yêu cầu thiếu hoặc sai khoá và đáp án JSON. Kiểm thêm `generation` phản ánh bảng mới trên CPU và GPU, còn các véc-tơ nhiều cột đối chiếu bộ chạy Python độc lập. Ví dụ PowerShell trong tài liệu đã chạy với cấu hình mặc định và cho đúng hai đáp án. Nguồn: `tests/test_web_batch.py`, `docs/WEB.md`. Lượt kiểm này không đo tốc độ.

## Đo tách thời gian truyền và tính của máy chủ web (2026-12-13)

- **Câu hỏi và cách đo.** Có cần giao thức mới thay HTTP không. `python bench/split_time_bench.py --rounds 9` đo một yêu cầu mỗi lần, rồi trừ phần tính trong lõi và phần TCP trơn dội lại cùng số byte. Phần còn lại là trần của cái một giao thức socket mới có thể bỏ. Seed 2024, RTX 4070 driver 610.88, i5-13600K, Windows 11, CPU bận 48–57% do việc khác nên lấy lượt ít bị quấy nhất trong 9 lượt. Nguồn: `results/transport_split.md`, số thô `results/transport_split.json`.
- **Kết quả.** Việc nặng (quét 262.144 số): tính chiếm khoảng 70–95%, giao thức mới lợi nhiều nhất khoảng 1,0–1,4 lần. Việc nhẹ (tìm nhị phân): phần còn lại chiếm 25–60%, trần khoảng 1,4–2,4 lần. Nhiều kết nối, mỗi yêu cầu một giá trị: lõi bận 24–27% ở việc nhẹ, 60–67% ở việc nặng.
- **Quyết định.** Chưa làm giao thức mới. Phần còn lại tăng theo số byte nên nghi là do chép dữ liệu (suy luận từ mã, chưa đo từng bước).
- **Giới hạn và kết quả âm.** Mảng 262.144 hàng không ổn định (máy khách viết tay 4,1–11,3 ms giữa các lần chạy). Chờ 7 phút vẫn không có lúc máy vắng. Chưa đo qua mạng thật.

## Open questions
- Structured control flow and leaner GPU code: done, see Data / results and Gotchas above. Still untested: AMD and Intel drivers.

## Đồ thị mờ: lan truyền 3 bước (2026-12-12)
Chi tiết và cách chạy: [results/graph_fuzzy.md](../results/graph_fuzzy.md), mã đo `bench/graph_bench.py`, số thô `results/graph_fuzzy.json`. (Ghi theo yêu cầu của phiên "Tư vấn CSDL đồ thị mờ cho Synbit"; số liệu do phiên đó đo.)
- Đồ thị 1 triệu nút / 20 triệu cạnh: CUDA khoảng 5 ms so với NumPy khoảng 530 ms, kết quả trùng từng bit.
- **Kết quả âm:** cách một luồng một nút sụp ở nút có 631 nghìn cạnh vào (450 ms, ngang NumPy). Cắt mỗi hàng thành mảnh tối đa 32 cạnh và dùng 2 kernel còn 10 ms; không cần phép cộng nguyên tử trên số thực.
- Chưa so với Milvus, cuGraph.

## Serving mode: batching server (2026-12-12)
Code: synbit/serve.py (BatchServer), tests/test_serve.py (4 tests, pass), bench/serve_bench.py + bench/serve_node.js. Result: results/serve.md, results/serve.json. Reproduce: `.venv\Scripts\python bench\serve_bench.py` (`--quick` for a small run).

**Nguyên lý.** GPU không nên là máy chủ từng yêu cầu; nó là động cơ xử lý theo lô. Một luồng riêng giữ ngữ cảnh CUDA, kernel đã dịch và bảng dữ liệu nằm sẵn trên card. Yêu cầu xếp hàng khi card bận nên lô tự lớn theo tải (gom lô thích nghi); khi rảnh một yêu cầu chờ tối đa `max_wait` (1 ms) để có bạn. Mỗi lô: một lần chép lên, một lần chạy (một luồng GPU cho mỗi yêu cầu), một lần chép về; bộ đệm cấp phát một lần.

**Phương pháp đo.** Khối lượng việc: mỗi yêu cầu là một số i32, đáp án là vị trí của nó trong bảng đã sắp xếp 16.777.216 số (tìm nhị phân, hạt giống 2024, 1.048.576 yêu cầu). Trung vị của 3 lần sau 1 lần chạy nóng. Máy: Windows 11, RTX 4070, bộ xử lý 20 luồng, Python 3.14.5, Node v24.12.0. Mọi đáp án được so khớp với NumPy (Node qua tổng kiểm). **Chưa có mạng**: chỉ đo tính toán và gom lô. Chưa có Go (không cài trên máy này), nên chưa so được với Go.

**Số liệu** (yêu cầu/giây, đáp án đúng ở mọi dòng):
| Cách chạy | yêu cầu/giây |
|---|---:|
| Node 1 luồng | 1,5 triệu |
| Node 20 luồng phụ | 5,3 triệu |
| NumPy 1 luồng | 5,8 triệu |
| GPU, lô 1.024 | 7,4 triệu |
| GPU, lô 16.384 | 53 triệu |
| GPU, lô 65.536 | 110 triệu |
| GPU, lô 262.144 | 190 triệu |
| GPU, gửi từng yêu cầu qua Future của Python | 0,10 triệu |

**Kết luận được số liệu ủng hộ.** (1) Với lô đủ lớn (>=16K) GPU nhanh hơn Node 20 luồng khoảng 10-36 lần cho khối lượng tìm kiếm này. (2) Lô nhỏ (1K) thì lợi gần như hết: chi phí cố định mỗi lô (gọi lệnh, chờ, chép) chiếm hết. (3) **Kết quả âm:** gửi từng yêu cầu qua Python chỉ đạt ~0,1 triệu/giây, thua cả Node 1 luồng 14 lần; tức tầng nhận yêu cầu bằng Python là nút cổ chai, không phải card. Muốn thắng Go/Node đầu-cuối cần bộ nhận gói và gom lô viết bằng ngôn ngữ biên dịch (Rust), đưa cả lô xuống card trong một lần (`submit_array` là hình dạng giao diện đó). Điều này chưa được đo.

**Bẫy đã gặp.** Trên Windows `queue.get(timeout=0.001)` làm tròn lên ~15 ms: độ trễ p50 của một yêu cầu lẻ là 15,7 ms; đổi sang vòng lặp quay (spin) còn 1,4 ms (p99 5,7 ms). Vòng quay chỉ chạy khi đã có ít nhất một yêu cầu đang chờ, tối đa `max_wait`.

**Chưa làm / hạn chế.** Mỗi lô vẫn chép và chờ đồng bộ (chưa có dòng lệnh song song, bộ nhớ ghim, bộ đệm xoay vòng); đo chia nhỏ thời gian chép/tính chưa có. Khối lượng việc mới là tìm kiếm trong bảng; việc nặng tính toán hoặc chia nhánh chưa đo. Ngân sách vòng lặp chống yêu cầu chậm kéo cả lô chưa được tách riêng. Đường Vulkan chưa có chế độ này.

**Huỷ, đóng và thứ tự (2026-12-13).** Đã tái hiện ba lỗi trong `synbit/serve.py`: (1) huỷ một `Future` đang chờ (kể cả do `asyncio.wait_for` hết giờ) làm `set_result` ném `InvalidStateError`, luồng nhận chết và mọi yêu cầu sau treo mãi; (2) gửi sau `close()` treo mãi; (3) mục `submit_array` đến giữa lúc gom bị đẩy xuống cuối hàng, có thể nằm sau lệnh dừng và không bao giờ được trả lời. Cách sửa: gọi `set_running_or_notify_cancel` trước khi chạy mẻ, từ chối gửi sau khi đóng, giữ mục bị hoãn cho mẻ kế tiếp. Kiểm tra: `tests/test_serve.py`. Giá phải trả: đường gửi lẻ từ Python chậm khoảng 10–12% (2^18 yêu cầu, 2 lượt xen kẽ: 40–41 nghìn/giây so 36 nghìn/giây, card bận 16%).

**Chưa rõ nguyên nhân.** Cả mã cũ và mới: một hai vòng gửi lẻ đầu mất 1,3–3,5 giây cho 2^18 yêu cầu, các vòng sau 6–8 giây (khoảng 40 nghìn/giây, thấp hơn mốc 0,10 triệu ở bảng trên).

**Nhiều luồng gọi (2026-12-13).** `Flow.reduce` sau lọc và nhân, mỗi mức đo 2 giây, RTX 4070, card bận khoảng 5% trước khi đo, không lỗi ở 1/4/16 luồng. 10 nghìn số: CUDA 407/608/588 lượt/giây, Vulkan 193/493/512, CPU tham chiếu 51/117/122. 4 triệu số: CUDA 93/101/94, Vulkan 72/92/74. (Đo TRƯỚC khi có hàng đợi riêng: mỗi thiết bị một khóa nên các việc lần lượt dùng card.) Thư viện chưa có API `async`; chỉ `BatchServer` trả `Future` và máy chủ Rust dùng tokio.

**Cho card CUDA chạy chồng nhiều việc (2026-12-13).** Mã: `synbit/blocks.py` (`_Lane`, `_Cuda.session`), `synbit/backends.py` (`Runner.fork`), `synbit/cuda.py` (tải/chép/xóa không đồng bộ theo luồng). Kiểm tra: `tests/test_overlap.py` (5 bài: bit y hệt tham chiếu từ 6 luồng, lặp lại, collect/scan, mảng giữ sẵn, lỗi một luồng không lan sang luồng khác).
- **Nguyên lý.** Mỗi lần chạy `Flow` lấy một "làn" (một hàng đợi `stream` của CUDA, cùng khối đối số riêng và vùng nhớ dự trữ) thay vì khóa cả card bằng một khóa. Các làn chạy chồng nhau trên card; mỗi luồng Python giữ làn của mình qua `threading.local`.
- **Bẫy.** `cuMemFree` chờ MỌI hàng đợi của ngữ cảnh, nên nếu mỗi lần chạy cấp phát rồi giải phóng thì các làn lại thành tuần tự. Vì thế mỗi làn giữ lại vùng nhớ đã dùng (tối đa 64 MiB/làn, theo cỡ byte) và xoá bằng `cuMemsetD8Async` khi dùng lại để giống bộ nhớ mới (toàn số 0). Hàng đợi tạo với cờ không chặn nên chỉ `cuStreamSynchronize` ở `check()` mới bảo đảm xong; mọi chỗ đọc về/giữ mảng dùng sau lần kiểm tra đó.
- **Phép đo trần trên (nhân thô, không qua thư viện; việc/giây: một khóa + hàng đợi mặc định → mỗi luồng một hàng đợi).** Việc nhẹ 10 nghìn số: 1 luồng 9816 → 9358; 8 luồng 2329 → 6148 (nhưng thua 1 luồng: bị nghẽn ở Python/GIL, thư viện mỗi lời gọi chậm hơn nhân thô ~7 lần). 1 triệu: 8 luồng 253 → 536. 16 triệu: 13 → 27 (chép chồng với tính). Việc nặng (vòng lặp 1500 lần) 10 nghìn: 8 luồng 1535 → 6738; 1 triệu: 181 → 479; 16 triệu: 11 → 13.
- **Phép đo thật qua thư viện** (`Flow("f32").filter("x > 0.0").map("x * x").reduce`, RTX 4070, driver 610.88, mỗi mức 1,5 s, xen kẽ hai cách, 3 vòng, trung vị; cột: một khóa → làn riêng): 10 nghìn số, 4 luồng 590 → 779, 8 luồng 583 → 741; 1 triệu, 4 luồng 213 → 313, 8 luồng 188 → 248; 4 triệu, 4 luồng 79 → 133, 8 luồng 117 → 99 (lẫn lộn). 1 luồng: không đổi trong sai số (10 nghìn: 511 → 399, dao động 300–2200).
- **Kết quả âm / giới hạn.** Việc nhẹ nhỏ không nhanh thêm đáng kể: chi phí nằm ở Python (sao chép cây biểu thức, ctypes), không ở card. Máy nhiễu rất lớn: cùng cấu hình một luồng dao động 2255/441/511 giữa các vòng, nên lợi 30–70% ở 4 luồng chỉ đáng tin về hướng, không về con số. Vulkan chưa làm: vẫn một khóa/hàng đợi, vì mỗi lần gọi ghi một lô lệnh dùng chung.
- **Mã đo.** Kịch bản tạm đo (đã xóa) xen kẽ `_Cuda.session` bằng bản trả `self.lock` (cách cũ) và bản mới; nhắc lại bằng cách gán `_Cuda.session = lambda self: self.lock` rồi chạy `ThreadPoolExecutor` như trên.

**Thử chạy chồng trên Vulkan: không làm (2026-12-13, RTX 4070, driver 610.88, card bận 1% trước khi đo).** Cách đo: gọi thẳng `rust_core.vulkan_resident`, mỗi luồng tải một mảng `f32` (seed 1) rồi lặp `run` + `flush` kernel `x*x+x` trong 1,5 s; so "một phiên + khóa" với "mỗi luồng một phiên". Việc/giây (một phiên → mỗi luồng một phiên), đo một lượt:

| Số phần tử | 1 luồng | 2 luồng | 4 luồng |
|---:|---:|---:|---:|
| 10 nghìn | 5153 → 5080 | 1153 → 1409 | 1271 → 2451 |
| 1 triệu | 184 → 217 | 1675 → 1985 | 1553 → 1515 |
| 16 triệu | 143 → 227 | 795 → 989 | 808 → 837 |

- Phần lớn chỉ lợi 0–25%. Ngoại lệ 10 nghìn, 4 luồng (gần gấp đôi) vẫn thua một luồng.
- Số dao động mạnh: cột 1 luồng là cùng một cấu hình mà lệch tới 60%, và thấp hơn hẳn 2 luồng ở 1 và 16 triệu (chưa rõ nguyên nhân). Không dùng bảng này để so số luồng.
- Lý do bỏ: lợi không đều, và mảng giữ sẵn (`put`) thuộc riêng một phiên Vulkan nên không dùng chung giữa các phiên.

**Gọi không chờ (`synbit/aio.py`, kiểm tra `tests/test_aio.py`).** 64 lời gọi `Flow("f32").filter("x > 0.0").map("x * x").reduce` trên CUDA, gọi lần lượt so với `aio.gather`, trung vị 5 lượt, cùng máy (ms): 10 nghìn số 26 → 49; 1 triệu 110 → 118; 4 triệu 1179 → 683 (nhanh 1,7 lần; lượt đo trước 1,57 lần).

- Kết quả âm: việc nhỏ đưa qua nhóm luồng chậm hơn gọi thẳng, vì chi phí chuyển luồng và nghẽn ở Python lớn hơn phần việc trên card. Lợi của `aio` chủ yếu là vòng lặp `asyncio` không đứng chờ; chỉ việc lớn mới xong sớm hơn.


## Băng thông thật của máy đo (2026-12-12)
Mã: `bench/bandwidth.py` -> `results/bandwidth.json`; bảng, cách đo, giới hạn: `results/bandwidth.md`. RTX 4070, driver 610.88, i5-13600K, Windows 11, **máy đang bận** (CPU 40-90%).
- **Số liệu (GB/s).** Ổ quay 0,13; SSD NVMe 3,5-6,0; RAM->card bộ nhớ ghim 7,5-11,5 (thường: 1,4-1,7); card đọc bộ nhớ của nó 182-362. Chạy lệnh rỗng và chờ: 21-30 µs. Ổ->card: đọc và chép chồng nhau với bộ nhớ ghim 3,3-4,1 so với 0,9-1,1 khi đọc hết rồi chép (SSD).
- **Kết luận được số liệu ủng hộ.** IO thấp hơn bộ nhớ card 30 lần trở lên, nên dữ liệu dùng lại phải nằm sẵn trên card; đường ống chồng nhau đáng làm; gói nhỏ (4 KB, 0,2-0,5) phải gom lô.
- **Kết quả âm / chưa rõ.** PCIe 4.0 x16 chỉ đạt tối đa ~13 GB/s, chưa rõ nguyên nhân; số RAM và card dao động theo tải nên cần đo lại khi máy rảnh trước khi đưa vào bài báo.

## Đường đọc tệp ổ đĩa -> GPU (2026-12-12)
Mã: `synbit/fileio.py`; test: `tests/test_fileio.py` (4 bài); đo: `bench/fileio_bench.py` -> `results/fileio.json`; bảng, giới hạn: `results/fileio.md`. RTX 4070, driver 610.88, Windows 11, tệp 1 GB (seed 2024), máy đang bận (CPU 20-52%).
- **Thiết kế.** Mỗi luồng đọc một khối 8 MB thẳng vào bộ nhớ ghim (bỏ qua bộ đệm hệ điều hành) rồi chép lên card bằng stream riêng không chặn; `chunks()` luân phiên hai bộ đệm card cho tệp lớn hơn bộ nhớ card và chờ kernel của người gọi trước khi ghi đè.
- **Số liệu.** Đọc thẳng từ SSD lên card 2,6-3,6 GB/s (1 luồng 2,0-2,5). Tệp đã trong bộ đệm: 2,1-4,6 so với 0,38-1,4 khi `open().read()` rồi chép.
- **Kết quả âm.** Trên ổ quay thêm luồng không giúp (0,12-0,16); khi tệp đã nằm sẵn trong bộ đệm, đọc bỏ qua bộ đệm chậm hơn 27 lần trên ổ quay (0,14 so 3,9).
- **Chưa đo.** Đọc lạnh qua bộ đệm, kernel nặng chồng lên lúc đọc, Linux, GPUDirect Storage.

## Xử lý dữ liệu lớn theo từng khúc (2026-12-13)
Mã: `synbit/streaming.py`; test: `tests/test_streaming.py`, `tests/test_flow_stream.py`; đo: `python bench/streaming_bench.py 256` -> `results/streaming.json`; bảng, giới hạn: `results/streaming.md`. RTX 4070, driver 610.88, Windows 11, 256 triệu f32 (seed 2026), khúc 4M, trung vị 5 lần, chạy bộ đo 2 lượt, card đang bận 18–30% do việc khác.
- **Nguyên lý.** Luồng đọc và card chạy chồng nhau, kết quả được gộp theo thứ tự khúc. Số nguyên và `count` giống chạy một lượt. Với số thực, đối chiếu cùng kích thước khúc để giữ thứ tự cộng và coi hai kết quả NaN là tương đương.
- **Số liệu.** CUDA theo khúc 0,70–0,81 s so 0,44–0,48 s khi cả mảng ở RAM; Vulkan 1,9–2,6 s so 0,77–0,78 s.
- **Bài học đo.** Lượt đo trùng lúc một phiên khác đang tải card cho phần lớn số cao hơn (rõ nhất khi cả mảng ở RAM: CUDA 580–630 so 440–475 ms); phải xem `nvidia-smi` trước khi lấy số.
- **Cách đọc bảng.** Hai giá trị dương của `ahead` trên CUDA đều đọc trước một khúc vào vùng thứ hai trên card. Các cột Vulkan dùng độ sâu đọc trước khác nhau. Phép đo ở mục “Chi phí chuyển dữ liệu khi lọc và gộp theo khối” có mốc tuần tự `ahead=0`. Tệp vừa ghi, đã có dữ liệu trong bộ đệm.

## Mô phỏng lượng tử bằng kernel Synbit thường (2026-12-12)
Mã: `synbit/quantum.py`; test: `tests/test_quantum.py`; đo: `bench/quantum_sim_bench.py` -> `results/quantum_sim.json`; bảng số và bài học: `results/quantum_sim.md`; hướng thiết kế: `docs/TU_VAN_LUONG_TU.md`. RTX 4070, driver 610.88, Windows 11. Máy đang bận nên số liệu là cỡ độ lớn, chưa phải số cuối.
- **Nguyên lý.** Mô phỏng trạng thái (state vector) chỉ cần số học f32 và đọc/ghi mảng, nên bộ lệnh hiện tại là đủ: không thêm opcode, giữ nguyên bitmap v2. Mạch lượng tử thật không chạy được chương trình GPU tùy ý (không sao chép trạng thái, phép đo làm sụp trạng thái), nên "tương thích ngược" chỉ đúng một chiều: chương trình lượng tử chạy trên GPU nhờ mô phỏng.
- **Phương pháp.** Bản NumPy độc lập viết lại cùng công thức và cùng thứ tự phép tính f32 (không FMA). Mọi đường chạy (Python, CPU Rust, CUDA, Vulkan) phải trùng từng bit với nó, cả với biên độ, xác suất, kết quả đo và mẫu (cùng seed). Đã thử độ nhạy: làm lệch 1 ULP thì bài so sánh báo sai. Đo tốc độ: lớp H+CNOT (2n-1 cổng), trung vị 7 lần, làm nóng 1 giây.
- **Số liệu (CUDA).** 27 qubit (1 GB): khoảng 7 ms mỗi cổng, đo 1 qubit 21 ms, 1000 mẫu 39 ms. Vulkan chậm hơn 10-40 lần mỗi cổng.
- **Kết quả âm / bài học.** (1) Lấy mẫu bằng cách chép hết xác suất về rồi gọi `rng.choice` mất 8,1 giây ở 27 qubit; lấy mẫu hai bước (tổng nhóm trên card, chỉ chép nhóm trúng) còn 0,04 giây. (2) Cho mỗi luồng cộng 256 phần tử liền nhau làm đọc bộ nhớ không gộp được; đổi sang đọc xen kẽ thì phép đo 27 qubit giảm từ 31 xuống 21 ms. Đây cũng là nguyên nhân gốc đã gặp ở bài chấm điểm vector. (3) Vulkan chậm, khả năng cao vì mỗi lần chạy lại cấp phát bộ đệm đầu ra `n` ô; điều này mới suy ra từ việc đọc mã, chưa đo bằng công cụ. (4) Chưa làm nóng card thì số đo sai khoảng 20 lần.
- **Chưa làm.** Gộp cổng vào một lần chạy, cổng 2 qubit tổng quát, so với cuStateVec, Qiskit Aer, CUDA-Q, đo sai số f32 với mạch sâu.

## Chọn k giá trị lớn nhất trên card (2026-12-13)
Chi tiết, cách đo và kết quả âm: `results/topk.md` (mã `synbit/selection.py`, đo `bench/topk_bench.py`). Tóm tắt (RTX 4070, CUDA, 16,8 triệu uint32, trung vị 7): chọn bằng radix, k=100 mất 12,6 ms so NumPy 21-55 ms và sắp xếp cả mảng 207 ms; k=1 và mảng ≤1 triệu thì NumPy nhanh hơn. Ghi chú "Vulkan lỗi `unknown operation: begin`" trong tệp đó đã cũ: lỗi do một tiến trình còn giữ thư viện bản cũ khi `blocks.py` đã dùng thao tác mới; với thư viện mới (2026-12-13 02:26) Vulkan chạy bình thường, cần đo lại.

## Chọn k giá trị lớn nhất trên CPU

- **Nguyên lý.** `synbit/selection.py` dùng `np.partition` để tách đúng k giá trị lớn nhất rồi chỉ sắp xếp phần đó. Riêng k=1 với số nguyên, quét lấy cực đại giúp tránh cả bản sao đầu vào. `tests/test_selection.py` dùng `sorted` của Python để đối chiếu độc lập.
- **Cách đo.** Windows 11 build 26300, i5-13600K, Python 3.14.5, NumPy 2.5.4. Chạy đoạn dưới từ thư mục dự án với `python` và lấy trung vị 9 lượt, đổi thứ tự hai phép sau mỗi lượt. Cả hai cách tạo đầu ra riêng và được đối chiếu trước khi đo. GPU chưa được dùng trong phép đo này.
- **Kết quả.** Với 16.777.216 số `uint32`, thời gian sắp xếp cả mảng / chọn k lần lượt là 94,34 / 4,00 ms (k=1), 94,75 / 21,29 ms (k=100), và 169,03 / 27,13 ms (k=100.000). Mỗi cặp nên đọc riêng vì thời gian sắp xếp giữa các nhóm có dao động. Khi k bằng độ dài mảng, hàm dùng sắp xếp toàn bộ. Bước phân hoạch vẫn cần bản sao có kích thước bằng đầu vào.

```python
from statistics import median
from time import perf_counter

import numpy as np

from synbit.selection import top_k

rng = np.random.default_rng(2026)
values = rng.integers(0, 2**32, size=2**24, dtype=np.uint32)
for k in (1, 100, 100_000):
    def full_sort():
        return np.sort(values)[-k:][::-1].copy()

    def select():
        return top_k(values, k)

    np.testing.assert_array_equal(full_sort(), select())
    runs = [[], []]
    for trial in range(9):
        for index in (trial % 2, 1 - trial % 2):
            start = perf_counter()
            (full_sort, select)[index]()
            runs[index].append((perf_counter() - start) * 1000)
    print(k, [median(times) for times in runs])
```

## Đồ hoạ và mô phỏng vật lý (2026-12-12)
Mã: `bench/graphics_bench.py` -> `results/graphics.md`, `results/graphics.json`, `results/graphics_sdf.png`; kết luận và so với thị trường: `docs/TU_VAN_DO_HOA_MO_PHONG.md`. RTX 4070, driver 610.88, Windows 11; không dùng số ngẫu nhiên; lệnh chạy `.venv/Scripts/python.exe -m bench.graphics_bench`.
- **Phương pháp.** Cùng một thuật toán (dò tia trên hàm khoảng cách; sóng 2D) viết bằng Synbit và CUDA C++ (không FMA), lấy trung vị 15 lần (Vulkan 5). Cỡ nhỏ đối chiếu từng bit với `cpu_ref`, CPU Rust, CUDA, Vulkan.
- **Số liệu.** Vẽ 720p: Synbit CUDA 1,33 ms; CUDA C++ Newton 0,72 ms (ảnh trùng từng điểm); CUDA C++ `sqrtf` 0,24 ms (lệch 2 điểm ảnh); Synbit Vulkan 14,6 ms (chưa rõ nguyên nhân). Sóng 1024²/bước: Synbit CUDA 0,126 ms; C++ 0,028 ms; Vulkan gửi cả loạt 0,014 ms.
- **Kết quả âm.** Viết riêng 3 khối cầu vượt 64 thanh ghi vì mỗi biến, hằng số và biến ẩn của `for`/`min`/`max` giữ một thanh ghi riêng. Đưa cảnh vào mảng và dùng `while`/`if` còn 59/64.
- **Chi phí mỗi lần gọi.** Đo riêng (500 bước, trung vị 9): `Runner.launch` 0,075 ms/bước, cùng kernel gọi thẳng không gửi lại bảng tham số 0,020 ms/bước. Đoạn đo này chạy một lần, chưa nằm trong tệp bench; số dao động theo tải.

## Gỡ nút chậm khi gọi và giới hạn thanh ghi (2026-12-12)
RTX 4070, driver 610.88, Windows 11; máy đang chạy việc khác nên số dao động. Thay thế số đo đồ hoạ trước đó (`results/graphics.md` là bản mới).
- **Nguyên nhân chậm.** `cuMemcpyHtoD_v2` (chép đồng bộ) 64 byte phải chờ việc đã xếp hàng: 12,5 ms khi phía trước có 20 lần xoá 256 MB; `cuMemcpyHtoDAsync_v2` từ bộ nhớ thường trả về sau 6 µs và đã chép xong nguồn (ghi đè nguồn ngay sau đó, 50 lần thử, không sai lần nào). `cuMemsetD32Async` từng từ tốn 43 µs/6 từ, bị loại. Các đoạn đo này chạy một lần, không lưu thành tệp.
- **Sửa.** `Runner` xếp tham số vào hàng đợi và chỉ gửi khối đã đổi. Sóng 1024², đổi mảng mỗi bước, 500 bước, xen kẽ trước/sau 5 lượt: trung vị 0,089 -> 0,034 ms/bước. Trong `bench/graphics_bench.py`: 0,126 -> 0,064 (C++ 0,027).
- **Dùng lại thanh ghi.** `synbit/registers.py` và `rust/src/registers.rs`: phân tích giá trị còn sống + tô màu đồ thị tham lam, chỉ chạy khi vượt 64 nên mã của chương trình cũ không đổi. Biến đọc trước khi ghi được coi là sống từ đầu để vẫn bằng 0. Kernel vẽ dùng `for`/`min`/`max`: 47/64, 215 lệnh; 1,45 ms (bản `while`/`if` 59/64 đo trước: 1,33 ms, khác thời điểm nên chưa kết luận được). Test: `tests/test_registers.py`; cả bộ 125 test đạt.
- **Kết quả âm.** Hằng số được nạp hết ở đầu chương trình nên 80 hằng số khác nhau dùng trong vòng lặp vẫn vượt 64.

## Khung hình 3D nhiều hiệu ứng chạy song song (2026-12-12)
Mã `bench/graphics_frame.py` -> `results/graphics_frame.{md,json,png}`; test `tests/test_graphics_frame.py` (4 test đạt). RTX 4070, driver 610.88, Windows 11; card bận 11% trước khi đo (dùng chung). Lệnh: `.venv/Scripts/python.exe -m bench.graphics_frame`. Không dùng số ngẫu nhiên.
- **Phương pháp.** 5 kernel Synbit: geometry (dò tia hàm khoảng cách, 43 thanh ghi/211 lệnh), shadow (bóng mềm 48 bước, 57/149), occlusion (che sáng 5 mẫu, 51/144), reflection (45/223), compose (25/44). Ba phần giữa chỉ đọc kết quả geometry, gửi trên 3 CUDA stream không chặn (`Gpu.stream` trong `synbit/cuda.py`). Mỗi lượt trung vị 15 lần, 5 lượt; Vulkan dùng `rust_core.vulkan_steps`, 5 lần. Ảnh CUDA lần lượt, CUDA song song và Vulkan so trùng từng bit.
- **Số liệu (ms/khung, trung vị 5 lượt).** 320x180: lần lượt 0,87, song song 0,82, Vulkan 4,0. 720p: 3,16 / 3,10 / 32,8. 1080p: 6,87 / 6,57 / 79,3. Từng phần ở 1080p: geometry 2,52, shadow 1,12, occlusion 0,50, reflection 2,04, compose 0,24.
- **Kết quả âm.** Chạy song song chỉ lợi 2-6% vì mỗi phần một mình đã lấp đầy card ở cỡ lớn. Khi mỗi điểm ảnh hỏi mọi khối, chi phí tăng gần tuyến tính theo số khối (1080p: 3/12/48 khối = 8,1/32,5/147 ms). Vulkan chậm 5-12 lần CUDA, nguyên nhân chưa rõ. (Số ở mục này là bản trước khi lọc khối, xem mục dưới.)

## Lọc khối cho khung hình nhiều vật thể (2026-12-13)
Mã `bench/graphics_frame.py`, số hiện hành `results/graphics_frame.{md,json}`, test `tests/test_graphics_frame.py` (5 test đạt). RTX 4070, driver 610.88, Windows 11; card dùng chung với phiên khác nên số dao động. Cảnh thêm khối lấy `numpy.random.default_rng(0)`.
- **Phương pháp.** (1) Trong kernel: nếu bình phương khoảng cách ≥ (bán kính + body hiện tại + 0,5)² thì `continue` trước khi lặp Newton (hoà khối đa thức không đổi body khi khối xa hơn một bề rộng hoà). (2) Kernel `bins` mỗi khung: lưới 64x32x64 quanh camera, sàn và khối; khối bị loại khỏi ô nếu điểm gần nhất của ô vẫn xa hơn ≥ 0,5 + 0,02 so với điểm xa nhất tính theo một khối đứng trước nó trong cảnh. Chỉ so với khối đứng trước vì hoà khối phụ thuộc thứ tự. Ô chứa hơn 64 khối thì hỏi mọi khối. Điểm ngoài lưới cũng vậy. Lưới (0,0,0) tắt lọc theo ô.
- **Số liệu 1080p (ms/khung), đo xen kẽ 5 lượt, mỗi lượt trung vị 15, bằng tệp A/B chạy một lần (không lưu trong repo).** Bản cũ / chỉ (1) / (1)+(2), khối 3: 11,1/13,3/10,4; 12: 27,5/16,5/16,7; 48: 115/45/29; 192: 473/139/59. Ảnh trùng từng điểm ở mọi trường hợp. Số khối trung bình mỗi ô: 2,3 / 4,1 / 9,4 / 24.
- **Trần mỗi ô (cùng lượt, 192 khối).** Trần 24: 75 ms, 69242 ô tràn; 48: 54 ms, 1084 ô tràn; 96: 53 ms, 0 ô tràn. Chọn 64; bộ nhớ danh sách 34 MB.
- **Hạn chế Synbit gặp phải.** Kernel tối đa 8 mảng nên vị trí và hướng mặt gộp thành một mảng 6 word/điểm ảnh, số khối và danh sách gộp thành một mảng. Thanh ghi: bins 33, geometry 58, shadow 51, occlusion 50, reflection 60 (giới hạn 64).
- **Kết quả âm.** 3 khối gần như không lợi (10,3 → 10,1 ms trong `results/graphics_frame.md`). Bảng nhiều khối ở đó cho 3 khối ~10 ms trong khi bảng theo cỡ ảnh cho ~6,3 ms với cùng cảnh; chưa tìm nguyên nhân (nghi do tải ngoài hoặc xung nhịp card).
- **Ghi chú môi trường.** Test chậm (đến 500 s) khi máy tải nặng: `import numpy.testing` gọi `platform.machine()` mở `cmd /c ver`, lệnh này treo lâu (xem bằng `faulthandler.dump_traceback_later`); tham chiếu Python 32x18 cũng mất ~40 s ở bản cũ, ~53 s ở bản mới.

## Log và gỡ lỗi không tốn thời gian chạy (2026-12-13)
Mã `synbit/diagnostics.py`, `synbit/cpu_ref.py`, `synbit/agent.py`; đo bằng `python bench/diagnostics_bench.py` -> `results/diagnostics.{md,json}`; thiết kế ở `docs/TU_VAN_LOG_DEBUG.md`.
- **Nguyên tắc.** Không ghi gì trong nhân GPU. Khi lỗi thì phát lại trên bản tham chiếu Python để lấy luồng và lệnh lỗi (`thread`, `pc`). Nhân PTX, SPIR-V và CUDA C không đổi một byte, nên log không thể làm chậm đường chạy tốt.
- **Phương pháp.** Bộ đếm theo lần gọi (không theo luồng), mỗi lần ~0,97 µs. Gói tái hiện `.npz` chỉ ghi khi lỗi và đã đặt `SYNBIT_DEBUG_DIR`. Đo trên Windows 11 (10.0.26300), Python 3.14.5, NumPy 2.5.4, một card NVIDIA đường `gpu`; mỗi dòng là trung vị của 31 lần lặp (3 lần với đường lỗi), đầu vào `arange`, không dùng hạt giống ngẫu nhiên. So lời gọi có bộ đếm thật với cùng lời gọi khi hàm đếm bị thay bằng hàm rỗng.
- **Số liệu (µs).** Đường tốt, có đếm / không đếm / dao động: cpu 1024 = 303 / 382 / 417; cpu 2^20 = 1 564 355 / 1 669 513 / 1 959 818; gpu 1024 = 211 / 168 / 4275; gpu 2^20 = 8219 / 9092 / 12 975. Chênh lệch đều nhỏ hơn dao động giữa các lần lặp, nên kết luận là "chưa đo được chi phí", không phải "bằng 0". Đường lỗi (chỉ trả một lần): định vị lỗi ở luồng cuối, nhân 1 lệnh: 1024 luồng 4,5 ms, 16 384 luồng 60,6 ms, 65 536 luồng 196,7 ms; ghi gói 1 MiB 4,2 ms, 64 MiB 149,9 ms. Thử thật trên CUDA: báo đúng "thread 5, pc 0" và có tệp gói.
- **Hạn chế / chưa đo.** Hai luồng lỗi khác loại thì GPU trả mã lớn nhất còn CPU dừng ở luồng đầu, có thể báo khác loại. Chương trình tranh chấp dữ liệu có thể không tái hiện khi phát lại tuần tự. Chỉ định vị trong `SYNBIT_DEBUG_LOCATE_THREADS` luồng đầu (mặc định 65536). Chưa đo Vulkan, máy AMD/Intel, nhân dài hàng trăm lệnh (thời gian định vị tăng theo số lệnh), và log mức DEBUG (đường tốt không gọi log nào). Máy chủ Rust `server/` chưa nối vào.

## Thu hồi bộ nhớ phiên Python (2026-12-12)

- **Phương pháp.** Windows 11 bản 26300, RTX 4070, trình điều khiển 610.88, Python 3.14.5, NumPy 2.5.4. Dùng dữ liệu cố định. Kiểm tra địa chỉ cấp phát qua trình điều khiển CUDA và cộng số byte của các mảng phiên giữ trong RAM. [Mã và lệnh tái lập](TAI_NGUYEN.md#cách-kiểm-tra-lại)
- **Thu hồi trên CUDA.** Bỏ bốn phiên rồi chạy thu gom đối tượng trong cùng tiến trình. Cả bốn vùng đầu vào 1 MiB vẫn còn được cấp phát. Vùng đối chứng mất hiệu lực ngay sau khi gọi lệnh trả bộ nhớ. [Mã phiên](../synbit/agent.py) · [Mã cấp phát CUDA](../synbit/cuda.py)
- **Dữ liệu giữ lại.** Tổng dồn 262.144 số 1 khớp NumPy trên CUDA và Vulkan. Phiên giữ 19 MiB mảng trong RAM trên mỗi đường chạy. Lặp lại với cùng đầu vào vẫn giữ 19 MiB. Khi đặt `resident_bytes` bằng 256 KiB, cả hai đường chạy vẫn giữ đầu vào 1 MiB sau lệnh. [Bảng số liệu và phạm vi đo](TAI_NGUYEN.md#những-gì-đã-kiểm-chứng)
- **Thử lưu kết quả cuối.** Cùng máy và dữ liệu trên, mỗi phiên chạy riêng một phép tổng dồn. Giữ đầu vào và đầu ra, dọn 17 mảng trung gian sau khi tính giúp giảm lượng mảng còn giữ trong RAM từ 19 xuống 2 MiB (89,5%) trên cả CUDA và Vulkan. Khi lặp, số lần gọi `Session.run` để tra từng bước giảm từ 18 xuống 0, kết quả khớp NumPy. Phép thử chưa đo bộ nhớ đỉnh hay tốc độ. [Mã thử và giới hạn](TAI_NGUYEN.md#giữ-kết-quả-cuối-để-dùng-lại)
- **Đã tích hợp (cùng máy).** Phiên giữ mã người gọi đã thấy tới khi `free`/`close`, bỏ bước giữa của scan/reduce, lưu kết quả cả phép. Tổng dồn 2^18 số 1: RAM 19 -> 2 MiB, gọi lại 0,03 ms (CUDA) / 0,07 ms (Vulkan). Bỏ 4 phiên CUDA: cả 4 vùng 1 MiB đã trả. Dùng lại vùng kết quả và vùng ghi: trung vị 200 lệnh ghi mảng 2^18 phần tử, đầu vào mới mỗi lần: CUDA 3,59 -> 3,10 ms, Vulkan 14,9 -> 10,7 ms (so với cùng mã tắt ngăn chờ, một lần chạy). Trần trên card = min(`resident_bytes`, đang giữ + 0,5 × phần trống trình điều khiển báo; Vulkan dùng VK_EXT_memory_budget). Trần RAM tuỳ chọn chuyển mảng cũ ra tệp tạm. Kiểm: tests/test_agent.py (22 bài). [Thiết kế, số đo, lệnh đo](TAI_NGUYEN.md#số-đo-sau-khi-tích-hợp)
- **Thất bại trong lúc làm.** Trần trên card tính một lần trước khi dọn: dọn vùng chờ làm "đang giữ" giảm nên điều kiện đủ chỗ đúng sớm. Đây là hành vi đúng (vùng mới nằm trong phần vừa trả), bài kiểm tra ban đầu đặt kỳ vọng sai. Phép `reduce` lúc đầu đánh dấu mảng một phần tử cuối là của người gọi dù chỉ trả con số, làm phiên giữ thừa một mảng; đã sửa để chỉ lưu con số. [Mã](../synbit/agent.py)

## Máy chủ HTTP gom lô trên GPU so với Node (2026-12-13)

Mã: [server/](../server/) (Rust, `synbit-server`), công cụ bắn tải `server/src/bin/load.rs`, [bench/net_bench.py](../bench/net_bench.py), [bench/net_node.js](../bench/net_node.js), [tests/test_server.py](../tests/test_server.py). Số liệu: [results/net.md](../results/net.md), [results/net.json](../results/net.json). Chạy lại: build trong `server/` bằng `cargo +stable-x86_64-pc-windows-gnu build --release`, rồi `python bench/net_bench.py`.

- **Nguyên lý.** Giải quyết nút cổ chai "tầng nhận yêu cầu bằng Python" ở mục máy chủ gom lô phía trên: nhận gói và gom lô bằng Rust, cả lô đi xuống card một lần qua `gpu::Resident`. Một luồng CPU riêng giữ card; khi card bận, yêu cầu mới tự dồn thành lô sau.
- **Phương pháp.** Bắn tải chạy cùng máy (tranh CPU với máy chủ). Mỗi kết nối gửi một yêu cầu, chờ trả lời rồi gửi tiếp. Trung vị 3 lần, mỗi lần 3 giây sau 1 giây làm nóng, seed 2024, mọi đáp án so với NumPy. Máy: i5-13600K (20 luồng), RTX 4070, driver 610.88, Node 24.12.0, rustc 1.100.1.
- **Kết quả.** Việc nặng (quét 262.144 số), 1024 kết nối: SynBit GPU 26,9 nghìn lượt/giây (p99 51 ms), Node 20 tiến trình 6,8 nghìn (p99 2,1 giây), tức khoảng 4 lần. Với 64 kết nối Node hơn 2,6 lần (5,8 so với 2,2). Việc nhẹ (tìm nhị phân) và vừa (16.384 số): Node ngang hoặc hơn.
- **Kết quả âm / giới hạn.** Card chỉ thắng khi có rất nhiều yêu cầu chờ cùng lúc, vì mỗi luồng GPU quét cả bảng chậm hơn một nhân CPU nhiều lần; chi phí chờ một lô nhỏ gần bằng một lô lớn. Số dao động hơn 2 lần theo tải máy (lần đo khi máy bận ~52% CPU; lần vắng hơn cho Node 127 nghìn so với GPU 96 nghìn ở việc nhẹ). Ở khoảng 100 nghìn lượt/giây, HTTP và công cụ bắn tải có thể là điểm nghẽn, chưa đo tách riêng. Hai lần đo đứt do Windows báo hết bộ đệm mạng (lỗi 10055), chưa rõ nguyên nhân. Chưa so với Go; chưa có HTTPS.
- **Chia một yêu cầu cho nhiều luồng card (`--reduce`).** Trước đây 64 kết nối chỉ dùng 64 trong khoảng 70 nghìn luồng vì mỗi yêu cầu quét tuần tự cả bảng. Nay tầng đầu chia mỗi yêu cầu cho số luồng mục tiêu chia cỡ lô, tầng sau gộp kết quả. Khi quét 262.144 số, ở 64 kết nối tốc độ tăng từ 2,3 lên 19,9 nghìn lượt/s (Node 20 tiến trình đạt 4,3), ở 1.024 kết nối tăng từ 27,8 lên 47,1 (Node đạt 4,6). Một lần đo, CPU bận khoảng 53%; lần đo trước bằng kernel cũ (CPU ~47%) được 23,9 và 54,1, chưa tách nguyên nhân chênh. Tìm nhị phân không đổi. Nguồn `results/net_split.json`, `results/net.md`, `server/src/batcher.rs`, `rust/src/gpu.rs`.
- **Lỗi do kiểm tra độc lập tìm ra (bài học phương pháp).** Đối chiếu ba bên (CPU, GPU, NumPy) trên dữ liệu ngẫu nhiên ±10^7 vẫn lọt lỗi tràn số: khoảng cách giữa hai số i32 cần đủ 32 bit không dấu (bảng `[-2^31, 0]`, q=2^31-1 trả sai trên cả CPU lẫn GPU vì cùng một chương trình). Cần ca thử ở biên miền số, không chỉ so các bộ chạy với nhau. Cũng sửa: tham số dòng lệnh quá lớn làm sập hoặc bị cắt cụt âm thầm. Nguồn `results/net.md`, `tests/test_server.py`.

## Gộp lệnh gửi card cho sắp xếp/gom nhóm/ghép bảng (2026-12-13)
Mã `rust/src/vulkan.rs`, `synbit/tables.py`, `synbit/blocks.py`; đo `python bench/tables_bench.py 5` -> `results/tables_bench.json`; chi tiết `docs/BLOCKS.md`.
- **Nguyên nhân chậm.** Trên Vulkan, mỗi lệnh mất phần lớn thời gian vào xin/trả vùng nhớ chứ không phải tính toán; trên CUDA mỗi thao tác rẻ. Giữ và dùng lại vùng nhớ làm 65.536 phần tử từ 30–90 ms xuống 4,5–9,6 ms.
- **Dữ liệu nhỏ.** Dưới ngưỡng `HOST_ROWS` tính bằng NumPy trên máy (không gửi card). NumPy nhanh nhất ở <=16.384 phần tử (0,1–0,8 ms).
- **Môi trường / giới hạn.** RTX 4070, Windows 11, Python 3.14. Số đo dao động khi phiên khác dùng card (cỡ 1 triệu). 12 test lỗi trong bộ đầy đủ là do thiếu NVRTC của môi trường Python (không phải thay đổi này); `tests.test_tables`, `tests.test_blocks` đạt 36/36. Chưa đo card AMD/Intel.
- **Kết quả âm: radix 11/16 bit (2026-12-13).** Thử bằng bản đo riêng (cỡ 2^16..2^24, mỗi cấu hình thử 128..4096 phần tử/luồng): 11 bit chỉ lợi ~10% ở 65 nghìn trên Vulkan, thua ở >=1 triệu (bảng đếm lớn); 16 bit thua nặng. Còn lại ~29 lệnh mỗi lần sắp xếp, ~0,15 ms/lệnh Vulkan, ~0,08 ms CUDA: nút cổ chai là gửi-và-chờ từng lệnh. Nguồn: `docs/BLOCKS.md`.
- **Gộp lệnh Vulkan (2026-12-13).** Ghi nhiều kernel vào một command buffer rồi gửi/chờ một lần, thay vì gửi-và-chờ từng kernel: Vulkan sắp xếp 65 nghìn phần tử 4,5 -> 1,7 ms, ghép bảng 1 triệu 95 -> 23 ms (RTX 4070, trung vị 7). Bỏ việc gửi lại chương trình qua JSON mỗi lệnh cũng giảm ~1,5 ms/lần sắp xếp (4,9 -> 3,4 ms) trước khi gộp. Giá phải trả: lỗi kernel ra chậm tới lần kiểm tra/đọc kết quả tiếp theo. Cần: bộ tham số riêng từng lệnh (vòng đệm bind theo offset), trạng thái lỗi dính, rào bộ nhớ giữa các lệnh (cả ghi của shader). Mã `rust/src/vulkan.rs` (`record`, `finish`), `synbit/blocks.py` (`_Vulkan.launch`); đo `bench/tables_bench.py`.

## Xếp hạng embedding gộp một lượt (2026-12-13)
Chi tiết, bảng số và kết luận: `results/fused_rank.md` (số thô `results/fused_rank.json`, mã `bench/fused_rank_bench.py`). Tóm tắt (RTX 4070, seed 11, trung vị 7, 500.000 vector × 768 chiều, điểm = tích vô hướng + 0,5/(1 + tuổi×0,01), khớp từng bit với NumPy): gộp công thức độ mới và quyền vào cùng lượt đọc chỉ thêm ~4 ms; lợi thật là bỏ qua vector bị cấm trước khi đọc, nhất là khi nhóm quyền xếp liền nhau (1% được xem: 0,27 ms so 107 ms NumPy), còn xen kẽ chỉ nhanh ~2,5 lần vì cả 32 luồng của một warp phải cùng bị cấm. Số dao động khi card có phiên khác dùng. Top-k chính xác trên card theo nhóm 64 nằm cùng báo cáo; chưa vào `synbit/selection.py`.

## Đo mô hình viết kernel (2026-12-13)
`bench/agent_tasks.py` và `results/llm_write.md` ghi kết quả 16 bài, mỗi bài một kernel. Có tài liệu, Sonnet 5.5 đúng ngay 16/16, Haiku 5.5 đúng 15/16 và đạt 16/16 sau tối đa hai lần sửa. Không có tài liệu, Sonnet đạt 11/16 rồi 16/16, Haiku đạt 10/16 rồi 15/16. Chấm trên CPU, CUDA và Vulkan cho cùng tỷ lệ (RTX 4070, trình điều khiển 610.88). Mỗi cấu hình một lượt, không cố định hạt giống.

## Đường chạy embedding gộp thành thư viện (2026-12-13)
Mã `synbit/embedding.py`, kiểm tra `tests/test_embedding.py`, đo bằng `.venv\Scripts\python -m bench.embedding_bench`. Số thô ở `results/embedding_pipeline.json`, giải thích trong `results/embedding_pipeline.md` (RTX 4070, trình điều khiển 610.88, hạt giống 11, 500.000 vector × 768 chiều, 1.000 nhóm, k=10).
- Gộp nhiều truy vấn, quyền xem và độ mới trong một lượt đọc. Chỉ chép về các khối 64 điểm có thể chứa kết quả, nếu quá nhiều khối thì chép cả dòng. Mười kết quả đầu trùng NumPy ở mọi cấu hình đã đo.
- Khi được xem toàn bộ dữ liệu, 16 truy vấn mất 15,1–15,8 ms trên CUDA và 399–509 ms trên NumPy, tính cả trả kết quả (trung vị 7 và 3 lượt). Card dùng chung nên số đo dao động mạnh. Chỉ đo dữ liệu nhân tạo nằm sẵn trên CUDA, chưa so với FAISS-GPU hay cuVS.

## Chi phí chuyển dữ liệu khi lọc và gộp theo khối (2026-12-13)

- `synbit/streaming.py` và `synbit/fileio.py` luân phiên hai vùng đầu vào CUDA, đọc tệp vào RAM ghim và chuyển tiếp lên card. Mỗi khối chỉ trả một số khi đếm hoặc gộp. Với mảng ánh xạ tệp, chỉ gọi `ascontiguousarray` có thể vẫn để luồng tính chờ đọc trang. Vì vậy luồng đọc sao chép chủ động và luồng tính giới hạn số yêu cầu chờ. Cách cũ có thể treo khi hàng đợi đầy lúc báo kết thúc. Kiểm tra ở `tests/test_flow_stream.py`, `tests/test_streaming.py`, `tests/test_fileio.py`.
- Đo bằng `.venv\Scripts\python -m bench.flow_stream`, số thô `results/flow_stream.json`, hướng dẫn `docs/BLOCKS.md`. Windows 11, Python 3.14.5, NumPy 2.5.5, RTX 4070, trình điều khiển 610.88. Hạt giống 2026, 67.108.881 số i32 trong [-1000, 1000), khối 4.194.304 số. Lọc số dương rồi cộng bình phương, tràn 32 bit. Mọi lần đều khớp NumPy (523.346.005). Đảo vòng thứ tự đo, một lượt làm nóng rồi lấy trung vị 7 lượt kể cả trả kết quả.
- Đọc tệp tuần tự 315,33 ms, đọc trước vào RAM 242,91 ms, luân phiên hai vùng trên card 250,49 ms với bộ đệm và 168,71 ms khi yêu cầu bỏ qua bộ đệm. Đầu vào trong RAM 166,61 ms, có sẵn trên card 1,51 ms (không tính lần nạp ban đầu, gộp cả mảng một lượt). Đọc qua RAM ghim có dùng bộ đệm chưa thắng đọc trước vào RAM thường. Tệp vừa tạo, máy dùng chung, riêng mốc tuần tự dao động 118–990 ms. Cần đo lại khi máy rảnh trước khi kết luận về ổ đĩa.
- Lượt lặp cùng cấu hình cho 295,44 ms tuần tự, 235,32 ms đọc trước vào RAM, 155,77 ms dùng RAM ghim có bộ đệm và 157,80 ms khi yêu cầu bỏ qua bộ đệm. Dữ liệu ở sẵn trên card mất 2,33 ms. Chênh lệch giữa hai cách dùng RAM ghim đổi chiều giữa các lượt. Số thô ở mục `repeat_run` trong `results/flow_stream.json`.

## Mở đóng nhiều phiên Vulkan (2026-12-13)

- RTX 4070, trình điều khiển 610.88, Windows 11, Rust 1.100.1, Python 3.14.5. Vòng lặp chỉ gọi `vulkan_resident("open")` rồi `close`, không có chương trình GPU hay dữ liệu thử. Bản cũ đóng mất 6,617 giây ở vòng 45. Chỉ dùng chung `VkInstance` vẫn gặp lần đóng 1,177 giây ở vòng 39. Dùng chung cả thiết bị logic và hàng đợi trên mỗi card cho 150 vòng với trung vị đóng 0,443 ms, lâu nhất 1,510 ms.
- `rust/src/vulkan.rs` giữ bộ nhớ và tín hiệu chờ riêng cho từng phiên, có khóa quanh thao tác gửi vào hàng đợi chung. `tests/test_vulkan_lifecycle.py` kiểm tra phiên còn sống sau 100 lần mở đóng phiên khác và đối chiếu chạy từ nhiều luồng với Python. Cách lặp lại và giới hạn ở `results/rust/vulkan_lifecycle.md`.

## Lớp mảng kiểu NumPy trên phiên AI (2026-12-13)

- Thiết kế (`synbit/array.py`, `docs/ARRAY.md`): model AI đã biết NumPy không cần học ngôn ngữ mới. Phép từng phần tử được ghi thành đồ thị và sinh ra một kernel Synbit khi cần giá trị; mảng là giá trị bất biến lưu theo mã nội dung trong `Session`. Kiểm tra so từng bit với NumPy trên CPU, CUDA, Vulkan (`tests/test_array.py`).
- Gộp phép cộng/min/max vào chính kernel tính phần tử: mỗi luồng tính 8 phần tử và gộp 3 tầng của cây cặp đôi (`agent.pairwise_fold`), nên không tạo mảng đầy đủ mà vẫn giữ đúng từng bit so với cây từng tầng. `Session.reduce` cũng gộp 3 tầng mỗi lần chạy (20 xuống 7 lần chạy ở 2^20 phần tử).
- Số đo, máy và cách lặp lại: `results/array.md` (RTX 4070, driver 610.88, Windows 11, Python 3.14.5, NumPy 2.5.5, seed 2026, `bench/array_bench.py 7`; máy dùng chung, dao động mạnh).
- Kết quả âm: phép đơn giản trên mảng 1–16 triệu vẫn chậm hơn NumPy. Nguyên nhân đo bằng cProfile: phiên chép mảng, tính SHA-256, thống kê và biên dịch lại nguồn ở mỗi bước; mảng trung gian đầy đủ bị tải về máy. Bản đầu (chưa gộp vào kernel) mất 1366 ms cho `where+sum` 16 triệu trên CUDA, sau khi gộp 120 ms (đo tách, máy ít việc). Chuỗi 20 phép ở 16 triệu: CUDA 569 ms so NumPy 1640 ms (một lần chạy).
- Kết quả âm: backend `cpu` là trình thông dịch kernel, 1 triệu phần tử mất 4,0 s cho `where+sum` và 44 s cho `sort`; chỉ dùng để kiểm tra.

## Mảng nhiều chiều trên lớp mảng một chiều (2026-12-13)

- Thiết kế (`synbit/ndarray.py`, `docs/NDARRAY.md`): hình dạng + dãy xếp theo hàng; chuyển vị/cắt lát/tự giãn là phép đọc theo chỉ số được gộp vào kernel sau. Gộp theo trục và nhân ma trận dùng một luồng mỗi ô, cộng theo chỉ số tăng dần nên CPU, CUDA, Vulkan giống nhau từng bit (khác thứ tự của NumPy). Kiểm tra: `tests/test_ndarray.py`.
- Ablation: cộng theo cột đọc theo bước nhảy thay vì chuyển vị trước, CUDA 122 → 20 ms (1024²), 289 → 57 ms (2048²); hai lượt đo trên máy dùng chung (`results/ndarray.md`).
- Kết quả âm ban đầu: NumPy nhanh hơn card ở mọi phép đo (nhân ma trận 2048²: NumPy 135 ms, CUDA 302, Vulkan 229). Nguyên nhân chính không phải kernel (~23 ms) mà là Session.run: băm lại mảng đầu vào chỉ đọc, thống kê toàn bộ kết quả, chép thừa.
- Ablation: bỏ ba việc đó (mảng chỉ đọc giữ handle, stats=False, không chép lại kết quả kernel). cProfile 1 lần, CUDA 2048²: matmul 120→47 ms, cộng cột 21→2, chuyển vị rồi cộng 95→22. Trung vị 15 lần: matmul 2048² NumPy 140 / CUDA 75 / Vulkan 104 ms; 1024² 32/15/18. Card vẫn thua ở ma trận nhỏ và cộng theo cột (phí mỗi lời gọi 0,6-1 ms). RTX 4070, 610.88, Python 3.14.5, NumPy 2.5.4, seed 2026, bench/ndarray_bench.py 15, máy dùng chung (results/ndarray.md).
- Kiểm chứng độc lập (một model khác, so ngẫu nhiên với NumPy, seed 13012026, 1058 phép mỗi backend): 29 bài kiểm thử ban đầu không bắt được 5 lỗi (`dot` qua trục dài 0, `where` với điều kiện một giá trị, `outer`/`concatenate`/`stack`/`zeros_like` rơi nhầm phiên, `asarray` bỏ qua `context`). Sau khi sửa: 3174/3174 đạt trên CPU, CUDA, Vulkan. Bài học: kiểm thử tự viết thường thiếu chiều dài 0 và nhiều phiên cùng lúc (`tests/test_ndarray.py`, lớp `Edges`).

## Kiểm tra độc lập lớp mảng: lỗi tìm được và cách sửa (2026-12-13)

- 60 bài kiểm tra đều đạt nhưng vẫn còn lỗi; một người kiểm tra độc lập (cố làm hỏng) mới lộ ra. Nguồn: `synbit/array.py`, `tests/test_array.py` (lớp `LifetimeAndNumpyRules`).
- Treo cứng: `__del__` gọi `Session.free`, bộ dọn rác chạy đúng lúc `Session` đang giữ khóa. Sửa: `__del__` chỉ ghi tên vào hàng chờ, lần gọi sau mới xóa.
- Nhiều luồng báo "unknown handle": mã theo nội dung nên luồng này xóa dữ liệu trùng của luồng kia (7/8 luồng lỗi trong kịch bản thử). Sửa: tạo mã và đếm người dùng trong cùng một lần khóa.
- Sai kết quả âm thầm: bộ nhớ đệm của `Session.run` so số theo giá trị nên `-0.0` trúng kết quả của `0.0`. Sửa: so theo 32 bit mà kernel thật sự nhận (`synbit/agent.py`, `_scalar_words`). Bài học: khóa đệm phải theo bit, không theo phép `==`.

## Tự đo ngưỡng chạy trên máy hay trên card (2026-12-13)

- Nguyên tắc: ngưỡng "đủ nhỏ để tính ở máy" phụ thuộc phần cứng, nên thư viện tự đo thay vì ghi cứng. Mỗi phép chạy qua chính thư viện ở hai chế độ (luôn card / luôn máy), trung vị 5 lần, seed 2026; điểm giao = cỡ ngay dưới cỡ đầu tiên mà từ đó trở lên card thắng ở mọi cỡ lớn hơn (bằng nhau thì ở máy, một lần thắng nhờ nhiễu không tính). Nguồn: `synbit/calibrate.py`, lệnh `python -m synbit.calibrate`, thứ tự ưu tiên `SYNBIT_HOST_ROWS` > tệp lưu theo tên máy > số có sẵn.
- Máy đo: Windows 11, i5-13600K, RTX 4070 (driver 610.88), Python 3.14; cỡ 2^12..2^20 (sắp xếp, gom nhóm, ghép bảng), 2^12..2^24 (chọn k, k = 100). Số thô từng cỡ: `results/calibrate.json`; bảng và giải thích: `results/calibrate.md`.
- Kết quả: ngưỡng chung đo được (CUDA 32.768, Vulkan 65.536) trùng hai hằng số cũ.
- Phát hiện (kết quả bất ngờ): chọn k lớn nhất cần ngưỡng riêng, lớn hơn nhiều: CUDA 4.194.304, Vulkan ≥ 16.777.216. Ở 65.536 dòng máy 0,058 ms, card 6,7 ms (~115 lần); card chỉ thắng ở ≥ 8 triệu dòng (CUDA). Ngưỡng chung cũ gửi sai mảng 65 nghìn tới 4 triệu dòng sang card. Sửa: khoá `top_k:<card>` trong `tables.HOST_ROWS`, `synbit/selection.py`.
- Giới hạn/âm tính: đo với đầu vào ở máy (card chịu thêm gửi lên/đọc về), nên hơi thiên về máy cho mảng đã nằm sẵn trên card (so `results/topk.md`: card thắng ở 16,8 triệu với dữ liệu sẵn trên card); Vulkan nhiễu khi card bị dùng chung; tệp lưu gắn với tên máy, không gắn card/driver; một ngưỡng chung dù điểm giao ba phép lệch tới 2 lần; chưa đo AMD/Intel. Kiểm: `tests/test_calibrate.py` (13 bài).
- Bài học phương pháp: lần đầu bài kiểm tra "đạt" nhưng rỗng vì cỡ thử nhỏ hơn cỡ nhỏ nhất của lưới nên không phép đo nào chạy; phải kiểm rõ các cỡ đã thực sự đo.

- Đo lại với mảng đã nằm sẵn trên card (`python -m synbit.calibrate --resident --no-save --out results/calibrate_resident.json`, cùng máy, seed 2026, 5 lượt): chỉ chọn k lớn nhất đổi rõ (CUDA 4,19 triệu -> 2,10 triệu; Vulkan ≥ 16,8 triệu -> 2,10 triệu dòng); sắp xếp/gom/ghép đổi tối đa một nấc, trong nhiễu. Kết luận: chi phí chính của ba phép bảng là mỗi lần chạy kernel, không phải chuyển dữ liệu; của chọn k là chuyển dữ liệu. Phần mềm chưa tách ngưỡng theo vị trí mảng. Nhiễu: số "ở máy" Vulkan 16,8 triệu dòng chọn k chênh 156 vs 417 ms giữa hai lần đo. Nguồn: `results/calibrate_resident.json`, `results/calibrate.md`.

## Nhân ma trận theo khối, giữ kết quả trên card, nhớ kernel đã dịch (2026-12-13)

- Ba thay đổi, chỉ tác động phần trên kernel, không đổi định dạng bitmap: (1) mỗi luồng tính khối 4×4 ô khi kết quả ≥ 2^20 ô, `verify=False`, chạy trên card (`synbit/ndarray.py`, `_tiled_matmul`); thứ tự cộng từng ô giữ nguyên nên khớp từng bit; (2) `verify=False` và `stats=False` thì kết quả kernel ở lại card, chỉ tải về khi đọc hoặc khi bị đẩy khỏi bộ đệm (`synbit/agent.py`, `_Remote`); tên (handle) đặt theo lời gọi vì chưa có dữ liệu để băm; (3) nhớ kernel đã dịch theo mã nguồn (`synbit/agent.py`, `_compiled`).
- Cách đo đối chứng: máy RTX 4070, driver 610.88, Windows 11, Python 3.14.5; ma trận f32 vuông, seed 2026; bản cũ (bản sao trước khi sửa) và bản mới chạy xen kẽ 5 lượt, mỗi lượt là một tiến trình riêng, trung vị 15 lần; lấy trung vị của 5 lượt (ms). Máy dùng chung (GPU bận ~25%, CPU ~45%). Kịch bản đo là tệp tạm, đã xóa; số đo lại được bằng `bench/ndarray_bench.py` (chỉ bản mới).

| Phép | cũ | mới |
|---|---|---|
| CUDA 1024 nhân | 9,1 | 5,1 |
| CUDA 1024 chuỗi `(a@b + a) * b` | 20,2 | 7,6 |
| CUDA 2048 nhân | 45,8 | 22,8 |
| CUDA 2048 chuỗi | 153,1 | 25,0 |
| Vulkan 1024 nhân | 9,5 | 7,6 |
| Vulkan 1024 chuỗi | 23,5 | 8,3 |
| Vulkan 2048 nhân | 85,6 | 29,2 |
| Vulkan 2048 chuỗi | 200,9 | 31,3 |

- Phát hiện ngoài dự tính: trước đây mọi lời gọi đều dịch lại mã nguồn kernel: khoảng 2 ms với kernel thường và hơn 6 ms với kernel khối (đo bằng cProfile và thời gian gọi ở cỡ 512). Vì chi phí này, kernel khối ban đầu trông chậm hơn kernel một ô ở cỡ 512–1024, dù thử nghiệm riêng cho thấy nhanh hơn.
- Ngưỡng 2^20 ô: ở cạnh 512, Vulkan khối chậm hơn (4,0 vs 2–3 ms), CUDA ngang; cạnh 1024 CUDA khối nhanh hơn, Vulkan ngang. Số ở cạnh 1448–2048 trong phép so hai kernel dao động mạnh, chưa kết luận được từ đó.
- Âm tính: khối 8×4 không dịch được ("kernel needs too many registers"), nên dùng 4×4. Khối 2×2 chậm hơn 4×4 ở cạnh 2048 (CUDA 25,5 vs 16,7 ms; Vulkan 24,8 vs 18,1; một ô 31,5 / 30,3).
- Giới hạn: cả (1) và (2) chỉ có tác dụng khi `verify=False`; mặc định `verify=True` chỉ được lợi từ (3). Kiểm: `tests/test_ndarray.py` (`test_tiled_kernel_is_bit_exact_and_unread_results_survive_eviction`).

## Thời gian đi đâu ở đường mặc định: kiểm lại kết quả và chép dữ liệu (2026-12-13)

- Máy: RTX 4070, driver 610.88, PCIe 4.0 x16, Windows 11, Python 3.14.5; card rảnh (1%) lúc đo chép, khoảng 18% lúc đo cả chuỗi; dữ liệu i32 ngẫu nhiên, seed 2026. Đo bằng tệp tạm (`time.perf_counter`, trung vị 5–7 lần cho chép và băm; 1 lần cho các phép mảng và kiểm lại, nên chỉ dùng làm cỡ lớn).
- Phát hiện chính: kiểm lại mặc định (`verify=True`) chỉ chạy lại 512 luồng trên CPU nhưng gửi toàn bộ mảng đầu vào sang lõi Rust dưới dạng chữ JSON (`synbit/rust_core.py`, `run_timed`: `a.tolist()`, `json.dumps`, `json.loads`). Chỉ riêng bước này: 305 ms (1M số), 1.202 ms (4M), 17.475 ms (16M).
- Hệ quả: lớp mảng, `a * 3` trên 4M số trên CUDA: 1.152 ms khi kiểm lại, 16 ms khi tắt (NumPy 7,3 ms). Gửi, chạy, đọc 16M số qua `Session`: 21.074 ms mặc định, 256 ms khi tắt kiểm lại và thống kê.
- Chép 64 MB: gửi lên bộ nhớ thường 13–16 ms, bộ nhớ ghim 5–6 ms; tải về bộ nhớ thường (vùng mới cấp) 34–36 ms, bộ nhớ ghim 5–7 ms; chép trong RAM 9 ms; SHA-256 (đặt tên mảng theo nội dung) 28 ms. Lúc đó đường `Session` dùng bộ nhớ thường; từ 2026-12-15 gửi mảng ≥ 16 MB tự ghim tại chỗ (xem mục "Đường RAM → card" bên dưới).
- Đo lại cùng ngày (`results/naming.md`): lõi Rust đã nhận mảng bằng con trỏ, gửi–chạy–đọc 16M khi kiểm lại còn 451–465 ms (trước 21.074 ms); tải 64 MiB bằng vùng ghim 6 ms (trước 34–36 ms). Kết quả âm: chép sang vùng ghim rồi gửi 14,7 ms, không hơn gửi thẳng 12,9 ms. Đặt tên mảng theo khúc nhiều luồng (`synbit/naming.py`): 64 MiB 53 → 18 ms (đã nối vào `Session._store`; `Session.put` 64 MiB còn 12,5 ms, 115 bài kiểm tra liên quan đạt).
- **Đường RAM → card (2026-12-15; `results/bandwidth.md`, `experiments/ram_to_card/{zero_copy,register_oneshot,upload_default}.py`).** Nguyên tắc: trần PCIe 4.0 x16 chỉ đạt khi nguồn là bộ nhớ ghim và để bộ máy chép (DMA) của card làm. Phương pháp: RTX 4070 (dùng chung với ứng dụng khác, 0–100%), i5-13600K, driver CUDA qua ctypes; trung vị nhiều lượt, đồng bộ sau mỗi lượt; riêng `upload_default.py` chạy tiến trình con xen kẽ `SYNBIT_PIN_UPLOAD_MB=16` và `0`, 3 lượt, lấy trung vị. Số liệu: chép thường 3,6–7 GB/s, ghim 16–22 GB/s; ghim tại chỗ phí ≈ 45% thời gian chép nên lời từ ~16 MB; gửi một lần nhanh hơn 1,09× (16 MB), 1,41× (64 MB), 1,62× (256 MB), 1,67× (1 GB); dưới 4 MB chậm hơn (0,88×) nên ngưỡng mặc định 16 MB. Sửa nhận định cũ: "trần ~10–11 GB/s chưa rõ nguyên nhân" chủ yếu là do card đang bận (lần đo đầu lúc card bị dùng 5–97%). **Kết quả âm:** để card đọc thẳng RAM ghim (zero-copy, nạp 16 byte/lần) chỉ ~10–11 GB/s, bằng nửa cách chép DMA rồi đọc (20–21 GB/s); 256 MB: 25,2 ms so với 12,4 ms, thêm phí ghim mỗi lần thì 39,1 ms. Không dùng. Cài đặt: `Buffer.upload` (`synbit/cuda.py`) và `Driver::upload` (`rust/src/gpu.rs`), khóa thử-lấy để hai lần gửi đồng thời không ghim chồng, mọi lỗi ghim đều rơi về chép thường nên kết quả y hệt; kiểm thử `tests/test_upload_pin.py`. Chưa làm: đường gửi bất đồng bộ (`upload_in_order`) vì chưa biết lúc nào bỏ ghim an toàn.
- **Nút thắt của một lần gọi a·x+y 16M (2026-12-16; `experiments/ram_to_card/call_breakdown.py`, `results/bandwidth.md`).** Cả lần gọi 31–36 ms (một lần bị tải lên 54 ms), phần tính ~0,5 ms; còn lại là gửi (~13–17 ms) và chép kết quả về mảng mới (17–23 ms, đo riêng). Đính chính: khoản "cấp/trả vùng card ~5–6 ms" đo riêng không nằm trong đường gọi một lần, vì lõi Rust đã giữ và dùng lại vùng card giữa các lần (`Shared::buffer`, `rust/src/gpu.rs`). Phương pháp: cùng máy như mục trên, `.venv-duel`, trung vị 9 lượt, 3 lần chạy; card và CPU dùng chung (GPU 3–63%, CPU ~30%) nên khoảng dao động rộng. **Kết quả âm:** ghim mảng mới cấp không làm chiều về nhanh hơn (phí chủ yếu do hệ điều hành cấp trang mới); chỉ mảng dùng lại mới hưởng ghim (64 MB: 6–10 ms). Đã làm sau đó: xem ba mục dưới.
- **Dùng lại vùng kết quả cho lần gọi đơn lẻ (2026-12-16; `experiments/ram_to_card/{oneshot_after,written_array}.py`).** Lớp Python giữ lại vùng kết quả đã bỏ (`_ResultMemory` trong `synbit/rust_core.py`, tối đa `SYNBIT_RESULT_MB` = 128) và báo cho lõi Rust biết vùng đó đã ghi rồi (`out_in_use`); chỉ khi ấy lõi mới ghim để chép về (ngưỡng chung `SYNBIT_PIN_UPLOAD_MB` = 16). a·x+y 16M, RTX 4070 dùng chung, 3 lượt, ms "bỏ kết quả | giữ kết quả": cũ 26,5–28,1 | 24,7–25,4; chỉ dùng lại 21,6–22,2 | 24,2–25,3; chỉ ghim 26,8–29,4 | 24,7–25,4; cả hai 19,1–19,7 | 25,1–25,8; không lần nào sai. Mảng bị chương trình ghi vào (16M, 2 lượt): 35,4–35,6 → 32,3–32,4 (mảng mới), 29,0–29,8 → 26,3–27,1 (mảng dùng lại). **Kết quả âm:** ghim vô điều kiện khi chép về làm trường hợp giữ kết quả chậm đi (29–32 so với 26–27 ms).
- **Lỗi khi ghim một phần mảng (2026-12-16; `experiments/ram_to_card/{partial_pin,overlap_race}.py`).** Trong lúc một dải RAM đang được ghim, lệnh chép bắt đầu trong dải và kết thúc ngoài dải bị trình điều khiển từ chối (`CUDA_ERROR_INVALID_VALUE`), kể cả từ ngữ cảnh khác. Cách ghim tại chỗ ở trên (chưa commit lúc phát hiện) vì thế gây lỗi khi nhiều luồng cùng dùng một mảng: Python+Python 73/300, Python+Rust 8/300. Sửa: gặp đúng mã lỗi này thì chép từ một bản sao riêng; sau sửa 0/900. Kiểm thử `tests/test_upload_pin.py`.
- **Lỗi im lặng đã sửa: phép tính chạy trước khi dữ liệu nạp xong (2026-12-16; `experiments/ram_to_card/upload_race.py`, `tests/test_upload_order.py`).** Nguyên tắc: `cuMemcpyHtoD` từ RAM thường có thể trả về khi dữ liệu mới tới vùng đệm của trình điều khiển, DMA lên card còn đang chạy trên hàng đợi mặc định; hàng đợi "không chặn" (mỗi lượt chạy khối có một hàng riêng) không tự đợi hàng mặc định, nên đọc phải nội dung cũ. Không có báo lỗi nào, chỉ sai số. Lỗi có sẵn ở bản đã commit `3976074` (chạy lại bằng `git archive HEAD`). Đo: 200.000 số, đổi giá trị mỗi vòng, 1000 vòng một lượt: trước sửa 0–368 lần sai mỗi lượt (đa số lượt có sai); sau sửa 0 ở cả 7 lượt. 1.000, 10.007 và 4 triệu số không sai trong bộ đo này. **Kết quả âm:** thêm một luồng chép liên tục để làm bận đường truyền lại che mất lỗi (0 sai cả trước khi sửa); và nếu giữ nguyên dữ liệu giữa các vòng thì không thể thấy lỗi vì vùng card cấp lại còn đúng dữ liệu cũ. Phát hiện nhờ một lần chạy bộ kiểm thử đầy đủ: `test_streaming` cộng 10.007 số ra 2329047 thay vì 5662737, đúng bằng tổng của 4128 phần tử đầu; riêng cỡ này không tái hiện được (600 vòng, `stream_flake.py`), nên mối liên hệ với lỗi trên là suy luận. Sửa: `Buffer.upload` (và lệnh xóa phần đuôi trong `synbit/fileio.py`) đợi hàng mặc định xong. Phí (card bận 42%, trung vị 400 lần, `upload_sync_cost.py`): 4 byte 8 → 26 µs; 16 KB 10 → 29 µs; 800 KB 64 → 151 µs; 16 MB 3,76 → 3,82 ms. Lõi Rust khi gọi một lần chỉ dùng một hàng đợi nên không dính.
- **Kiểm tra độc lập cho ba thay đổi trên (2026-12-16; một phiên AI của nhà cung cấp khác, chỉ đọc; không lưu tệp kết quả, số dưới đây là theo báo cáo của phiên đó).** Máy: RTX 4070, driver 610.88, Windows 11, Python 3.14.5, NumPy 2.5.5. Bộ đầy đủ `python -m unittest discover -s tests`: 723 bài đạt, 5 bỏ qua; `cargo test --lib` (GNU): 10 đạt. Thử thêm: `upload_race.py` 500 vòng khi đường truyền bận; 160 chương trình nhảy ngẫu nhiên; 48 lượt gửi mảng chồng lấn trên 4 luồng; 56 lượt `FileReader.load` đổi dữ liệu với độ dài 0 đến 1.048.579 byte (phần đệm đều bằng 0). Không thấy lỗi sản phẩm. Một lỗi của bài kiểm thử: luồng phụ ném lỗi mà `test_result_pool.py` vẫn báo đạt; đã sửa (cùng kiểu ở `test_overlap.py`). **Bài học:** kiểm thử đa luồng phải gom lỗi của luồng phụ về luồng chính.
- **Vòng lặp trong PTX (2026-12-16; `rust/src/ptx.rs`, `tests/test_ptx_jumps.py`).** `ptxas` không tự gộp chuỗi nhảy "bằng 0 thì nhảy" liên tiếp trên cùng một thanh ghi; bộ sinh mã nay nhảy thẳng tới đích cuối, và cạnh nhảy lùi trừ ngân sách rồi nhảy ngược bằng một lệnh rẽ có điều kiện. Kết quả không đổi, ngân sách vòng lặp vẫn kiểm. Mandelbrot (tệp đo tạm, ms): viết tay 0,65–0,76; SynBit trước 1,07–1,14; sau 0,93–0,99. `bench/duel_bench.py`: viết tay 0,76; SynBit kernel trần 1,18 → 1,04; CUDA 1,22 → 1,12.

## Băm và mã hoá trên card: SHA-256, ChaCha20, AES-CTR (2026-12-13)

Nguồn: `synbit/hashing.py`, `tests/test_hashing.py`, `bench/hash_bench.py` (`python bench/hash_bench.py 5`), số thô `results/hash.json`, bản đầy đủ `results/hash.md`.

- Nguyên tắc: viết cả 3 thuật toán bằng chính ngôn ngữ kernel nên 4 nơi chạy (Python tham chiếu, Rust, CUDA, Vulkan) ra đúng từng byte; đối chiếu `hashlib` và OpenSSL (`cryptography`), vector RFC 8439 và FIPS 197, độ dài sát biên đệm, bộ đếm CTR nhớ qua từ và quay vòng (19 bài, đạt). Thêm `sha256_u32_device` nối thẳng vào `group_by`/`join`/`argsort` trên card và tái sử dụng bộ nhớ nháp `scratch`, bảng hằng `_K`/`_AES_TABLES`, bỏ cấp phát `output` thừa cho `-> None` kernel, hỗ trợ `out=`.
- Cách đo: seed 2026, trung vị 5 lần, RTX 4070 (driver 610.88), i5-13600K (20 luồng), Python 3.14.5, cryptography 50.0.2. Máy dùng chung với nhiều phiên khác, chỉ tin bậc độ lớn. "Cả lời gọi" = byte vào, byte ra; "nằm trên card" = dữ liệu đã đặt sẵn, kết quả ở lại card, có chờ xong.
- Kết quả chính (ms; CPU 1 luồng / CPU 20 luồng / cả lời gọi CUDA / nằm trên card CUDA / dùng lại `out` CUDA): ChaCha20 64 MiB 189 / 67,4 / 202 / **4,66** / **1,14**; AES-256-CTR 64 MiB 77,5 / 46,9 / 178 / **22,31** / **14,38**; SHA-256 1.048.576 × 32 byte 459 / 14* / 134 / **6,85** / **5,05**; SHA-256 65.536 × 1 KiB 197 / 11* / 182 / **16,10** / **5,65** (*mức trần CPU ở bản đo trước). Chuỗi 1M (`sha256_u32_device` → `group_by` → `chacha20_device`): CPU 5.236 ms, CUDA **122,7 ms**, Vulkan **88,1 ms**. Dữ liệu nhỏ (1 MiB, 1.024 thông điệp) CPU một luồng thắng hoặc ngang khi tính cả truyền dữ liệu.
- Kết luận: sau khi giữ lại vùng nhớ nháp và bảng hằng trên card, ChaCha20 64 MiB nhanh hơn OpenSSL 20 luồng ~14–59 lần, AES ~2–3 lần (OpenSSL có AES-NI), SHA-256 1M × 32 byte vượt mức trần 20 luồng CPU (~2–2,8×); chuỗi băm-gom nhóm-mã hóa trên card nhanh hơn CPU ~43–59×. Khi phải chép qua PCIe cả hai chiều thì vẫn ngang hoặc thua CPU.
- Kết quả âm / sai lầm: bản đầu đi qua `agent.Session` (băm tên mảng, chép mảng đệm 0, dịch lại kernel ~90 ms mỗi lần) làm 1 triệu SHA-256 mất 1–1,5 s; chuyển sang `tables._Work` và dịch mỗi kernel một lần mỗi tiến trình còn 245–300 ms; tái sử dụng vùng nhớ nháp + bỏ buffer `output` thừa đưa xuống 5–16 ms. Bẫy đo: `Session.run` trả kết quả đệm khi lời gọi giống hệt nên bản đầu đo nhầm bộ nhớ đệm; runner CUDA ghi đè giá trị trả về vào `out` của `launch` nên kernel `-> None` phải truyền buffer phụ riêng thay vì truyền thẳng buffer kết quả. Cột "CPU 20 luồng" gọi hashlib từng thông điệp bị GIL nên chậm hơn 1 luồng (1.925 ms), không dùng làm mốc.
- Giới hạn: không xác thực (thiếu GCM/Poly1305), AES tra bảng không an toàn trước tấn công kênh phụ, chưa có SHA-3/BLAKE/HMAC.
- Kiểm lại sau khi `tables._Work` được thêm `compile`: `tests.test_tables`, `tests.test_selection`, `tests.test_calibrate` (36 bài) đạt.

## Lớp mảng: đo lại sau khi kết quả nằm trên card (2026-12-13)

Nguồn: `results/array.md`, `results/array_bench.json`, `bench/array_bench.py 7`. (Mục này do phiên "Tối ưu hiệu năng thư viện Synbit" nhờ nối; số lấy lại từ `results/array.md`.)

- 16,8 triệu f32, 2 lần chạy, NumPy / CUDA (ms): `where+sum` 449–466 / 26–45; 20 phép rồi `sum` 2443–2973 / 32–35; tạo cả mảng tải về 446–504 / 330–334; `dot` 58–65 / 24–72 (chưa phân thắng bại). 1 triệu: card vẫn hơn ở phép ra một số; 65.536: NumPy thắng mọi phép.
- Lỗi bài đo đã sửa: dòng "tạo cả mảng" gọi `eval()`, nhưng từ khi kết quả nằm lại trên card `eval()` không tải về, nên không còn so được với NumPy; nay dùng `to_numpy()`.
- Độ tin cậy: máy nhiễu (NumPy cùng một phép lệch tới 4 lần trong một phút); cần đo lại khi máy rảnh. Chưa so với Numba, CuPy, PyTorch.

## Cài đặt một bước, lệnh chạy một tệp và cổng MCP (2026-12-13)

Nguồn: `synbit/toolkit.py`, `synbit/cli.py`, `synbit/mcp_server.py`, `setup.py`, `pyproject.toml`, `MANIFEST.in`, `docs/SU_DUNG.md`, `tests/test_cli.py`, `tests/test_mcp.py`, `tests/test_install.py`.

- **Thiết kế dùng chung.** `synbit/cli.py` và `synbit/mcp_server.py` dùng chung `synbit/toolkit.py` và gọi lại trực tiếp `agent.Session`, không tạo đường biên dịch hay thực thi thứ hai, giữ nguyên định dạng bitmap v2 và mã lệnh. Chế độ `auto` tự thử lần lượt `gpu` (CUDA), `vulkan`, `cpu` bằng một kernel tối giản và luôn báo rõ nơi đã chạy.
- **Cổng MCP (`synbit mcp`).** Phục vụ 10 công cụ qua stdio (`run`, `batch`, `pipe`, `put`, `load`, `save`, `get`, `reduce`, `scan`, `free`) trên thư viện `mcp>=2.3,<3`. Mô tả của `run` nhúng phần luật ngôn ngữ từ `docs/AGENT_SPEC.md` (1.639 ký tự, giữ dưới ngưỡng 2.048 ký tự). Dữ liệu mảng nằm sau các mã tham chiếu (handle), trả về thống kê và vài giá trị đầu cùng giai đoạn/vị trí lỗi để mô hình tự sửa.
- **Đóng gói một bước.** `setup.py` dựng lõi Rust và đóng gói thư viện động (`synbit_core.dll`, `libsynbit_core.so`, hoặc `libsynbit_core.dylib`) cùng `AGENT_SPEC.md` vào trong wheel gắn thẻ `py3-none-<platform>` (Python >= 3.10), nên người dùng cài wheel không cần cài Rust.
- **Kiểm chứng và giới hạn.** `tests.test_cli` và `tests.test_mcp` đạt 18/18 (gồm cả gọi MCP qua stdio, 16 lời gọi đồng thời, tệp UTF-8 BOM, kiểm tra ràng buộc kiểu và `--save` trước khi chạy). `tests/test_install.py` kiểm tra đóng gói sdist -> wheel -> giải nén chạy `synbit run` và `synbit guide` không cần cây mã nguồn (đã ghi nhận đạt trên Windows 11, RTX 4070; xem `docs/SU_DUNG.md`). Giới hạn: chưa đưa lên PyPI; quy trình đóng gói wheel mới thử trên Windows, chưa kiểm chứng Linux/macOS; chưa đo tỷ lệ thành công hay chi phí token khi trợ lý AI dùng qua MCP thực tế.

## Chia việc ra nhiều card đồ hoạ (2026-12-13)

Nguồn: `synbit/multi.py`, `synbit/blocks.py`, `tests/test_multi.py`, `bench/multi_bench.py`, `docs/MULTI_GPU.md`. (Mục này nối từ phần việc của phiên "Hỗ trợ nhiều GPU trong synbit" theo handoff của "Tài liệu dự án GPU song song".)

- **Cách chia giữ đúng từng bit với `Flow` một card.** `reduce`/`count` không cắt đoạn liền vì cộng số thực đổi thứ tự sẽ đổi kết quả, nên chia theo nhóm "người làm" (`lo..hi-1` và đúng các phần tử của những người đó), ghép kết quả tạm theo thứ tự rồi gộp tiếp trên card đầu. `scan` cắt đoạn liền tại bội của `chunk`: mỗi card tính tổng từng khúc, card đầu cộng dồn các tổng đó, rồi mỗi card điền phần của mình. `collect` (`map`/`filter`) cắt đoạn liền và ghép theo thứ tự. Mảng nhỏ hơn `2 * min_part`, biểu thức dùng vị trí `i`, hoặc chỉ có một card thì chạy nguyên trên card đầu; không đổi định dạng ảnh chương trình hay mã lệnh.
- **Lỗi `chunk=1` đã sửa.** Trong `synbit/blocks.py`, `_scan_into` tính `chunks = -(-n // chunk)` và đệ quy đến khi `chunks == 1`; khi `chunk = 1` (với `n > 1`), `chunks` luôn bằng `n` nên lặp vô tận (ảnh hưởng cả `collect` có `filter` vì cũng gọi `_scan_into`). Đã thêm `_check_chunk(chunk)` báo `BlockError("chunk must be >= 2")` khi `chunk < 2`, gọi ở `Flow.collect`, `Flow.scan`, `Cards.collect`, `Cards.scan` (`synbit/blocks.py`, `synbit/multi.py`); kiểm trong `tests/test_multi.py` (`test_errors`).
- **Đo chi phí chia việc trên một card.** `python bench/multi_bench.py`, RTX 4070 (driver 610.88), seed 2026, dữ liệu `f32` chuẩn tắc ở bộ nhớ máy, `Flow("f32").filter("x > 0.0").map("x * x")` cho `reduce`/`collect` và `Flow("f32")` cho `scan`, trung vị 7 lần sau 1 lần làm nóng (1 card / chia, ms): 4M `reduce` 7,7 / 6,6, `collect` 13,9 / 14,6, `scan` 21,5 / 19,4; 16M `reduce` 20,9 / 23,0, `collect` 47,4 / 59,3, `scan` 67,7 / 158,4 (chậm ~2,3× vì thêm bước cộng dồn); 64M `reduce` 200 / 248, `collect` 488 / 488, `scan` 675 / 772.
- **Giới hạn.** Máy đo chỉ có một card nên chưa kiểm chứng tăng tốc thật khi chạy từ 2 card trở lên. Kết quả `Cards` luôn chép về máy; sắp xếp, gom nhóm, ghép bảng, ma trận, kernel tự viết, `Session` và máy chủ gom lô vẫn dùng một card.

## Chỗ nghẽn thật khi chạy kernel (2026-12-13)

Nguồn: `bench/bottleneck_bench.py`, `results/bottleneck.md`. (Mục này nối theo yêu cầu của phiên "Ngôn ngữ AI và tối ưu GPU"; số đầy đủ ở `results/bottleneck.md`.)

- **Phương pháp.** `PYTHONPATH=. python bench/bottleneck_bench.py`, một lần chạy trên card CUDA của máy dev (chưa lặp nhiều seed; `kernel_ms` là thời gian card đồng bộ). Ba kernel: `light` (`a * 3`), `math` (`exp`/`sin`/`sqrt`), `heavy` (nhiều phép trên mỗi phần tử).
- **Số đo từng bước (ms, chép lên / phóng / tính / chép về / `run` mặc định / `run` tắt kiểm / `run` giữ trên card).** 10K `light`: 0,014 / 0,04 / 0,03 / 0,022 / 1,9 / 0,14 / 0,10. 1M `light`: 0,55 / 0,06 / 0,05 / 1,47 / 255 / 8,5 / 0,64; `heavy`: 1,94 / 0,18 / 0,82 / 6,89 / 857 / 18,4 / 4,7. 16M `light`: 23,4 / 0,13 / 0,38 / 41,0 / 19 185 / 444 / 4,6; `math`: 32,6 / 0,40 / 0,64 / 120,7 / 19 658 / 585 / 5,0; `heavy`: 34,2 / 0,24 / 2,80 / 85,8 / 20 103 / 254 / 13,1. Dịch một lần mỗi kernel: 0,5–8 ms; nạp vào card: 8–19 ms.
- **Kết luận.** Nghẽn chính là bước `verify` mặc định (chuyển mảng sang JSON cho CPU chạy lại): ở 16M `run` mặc định mất ~19–20 s, tắt `verify` còn 0,25–0,6 s (nhanh 35–80×). Kế tiếp là chép qua PCIe và chi phí đi qua Python (16M `light`: chép 64,4 ms so với tính 0,38 ms; tắt kiểm 444 ms); giữ trên card còn 4,6–13,1 ms. Phóng kernel (0,04–0,4 ms) và dịch/nạp một lần (≤ ~27 ms) không đáng kể. Ghép 5 bước thành 1 kernel nhanh hơn 3,9× ở 10K (0,54 → 0,14 ms), 1,3× ở 1M và 3,0× ở 16M (648 → 216 ms).

## Nâng cấp cơ chế nền của lõi Rust: con trỏ, giữ ngữ cảnh, nạp hằng khi cần, SQRT (2026-12-13)

Nguồn: `results/core_upgrade.md`, `results/core_upgrade.json`, `results/core_upgrade_linux.json`, `bench/core_upgrade_bench.py`, `tests/test_core_upgrade.py`.

- **Nguyên lý.** Chi phí lớn nhất của một lời gọi không nằm ở kernel mà ở (1) đổi mảng sang chữ JSON và ngược lại, (2) tạo ngữ cảnh CUDA + dịch PTX mỗi lần. Bỏ cả hai bằng: mảng truyền bằng con trỏ (Rust mượn bộ nhớ NumPy), một ngữ cảnh CUDA riêng cho mỗi card giữ suốt tiến trình (đẩy vào luồng đang gọi dưới khoá), kernel đã dịch và vùng nhớ được dùng lại; Vulkan dùng phiên giữ sẵn tương tự.
- **Phương pháp.** `python bench/core_upgrade_bench.py <dll trước nâng cấp> 5`: kernel `a[i]=a[i]*k+1; return a[i]^i`, trung vị cả lời gọi từ Python, bỏ lượt đầu, kết quả hai đường so khớp từng số và so với NumPy. Windows 11, RTX 4070, driver 610.88, Python 3.14.
- **Số đo (cũ → mới, ms).** CUDA 1K: 284 → 0,22 (×1 300); 64K: 316 → 2,1; 4M: 7 896 → 36 (×218). CPU 4M: 12 145 → 101 (×120). Vulkan 1K: 32 → 5,2; 4M: 6 690 → 68 (×99). Số cũ dao động 1,5–2× giữa các lần chạy.
- **Nạp hằng khi cần.** Khi gộp thanh ghi vẫn vượt 64, trình biên dịch đặt `CONST` ngay trước lệnh dùng hằng rồi gộp lại; kernel 84 bước với 168 hằng khác nhau: trước báo lỗi "too many registers", sau còn 3 thanh ghi. Kernel đã vừa 64 thanh ghi không đổi (ảnh bitmap cũ giữ nguyên). Hai trình biên dịch Rust/Python cho chương trình y hệt.
- **SQRT.** Opcode 45, ảnh phiên bản 4; làm tròn đúng IEEE trên CPU, CUDA (`sqrt.rn.f32`), Vulkan (tính bằng số nguyên trong SPIR-V). Tham chiếu Python: căn f64 rồi làm tròn về f32, đúng vì 53 ≥ 2·24+2 bit. Kiểm trên giá trị đặc biệt + 4 000 mẫu bit ngẫu nhiên (seed 7), khớp từng bit cả trên Mesa llvmpipe.
- **Linux (WSL2 Ubuntu 24.04).** Lõi dựng và chạy được; CUDA qua `libcuda` của WSL (610.57.01), Vulkan chỉ có llvmpipe (CPU). 11/11 kiểm thử nâng cấp đạt; lỗi còn lại chỉ do thiếu NVRTC cho đường Python cũ. CUDA 4M số: 12,8 ms trên Linux so với 36 ms trên Windows (chưa rõ nguyên nhân, nghi do chép bộ nhớ thường ở WDDM).
- **Kết quả âm / giới hạn.** Vulkan giữ phiên vẫn ~5 ms mỗi lời gọi nhỏ vì chép lên, chạy, chép về là ba lần gửi và chờ riêng. `run_timed` (đo giờ trên card) vẫn dùng phiên một lần. Chưa thử Linux thật, driver Vulkan NVIDIA trên Linux, card AMD/Intel.

## Gom nhóm, tra cứu, lọc trùng trên card so với dict/set, NumPy, DuckDB (2026-12-13)

Nguồn: `synbit/tables.py`, `tests/test_tables.py`, `bench/hashmap_bench.py`, `results/hashmap_bench.json`, `results/hashmap.md`.

- **Nguyên lý.** Bảng băm dò ô theo hai bước băm. Mỗi vòng dò trên cùng một trạng thái của bảng, sau đó các hàng tranh ô trống bằng `atomic_min` để chọn số dòng nhỏ nhất, rồi mới chốt nhóm. Nếu vừa dò vừa tranh ô, các hàng cùng khóa có thể thấy chủ ô khác nhau giữa vòng và bị tách thành nhiều nhóm. Ca tái hiện lấy 262 144 hàng với 131 072 khóa, xếp các cặp khác khóa vào cùng ô ban đầu rồi xáo thứ tự với seed 2026. Mã cũ tạo dư 238 nhóm trên CUDA và 247 trên Vulkan ở lần thử đầu; mã sửa khớp danh sách khóa và số đếm. Cờ tiến độ rải ra nhiều ô dùng `atomic_max`. Khi bảng tra có khóa trùng, dùng đường sắp xếp để giữ mọi kết quả khớp. Cộng số thực giữ thứ tự tính cố định.
- **Đối chứng lịch sử.** Bản sắp xếp cả mảng ở 16,8 triệu dòng mất lần lượt 98, 319, 172 và 479 ms trên CUDA với đầu vào đã ở card (gom nhóm, tra cứu, lọc trùng ít, lọc trùng nhiều). Đây là số nhỏ nhất từ lượt cũ trên máy dùng chung. Số đo của bản băm trước khi sửa lỗi đụng ô đã được thay bằng lượt đo dưới đây.
- **Cách đo.** Trong PowerShell chạy `$env:PYTHONPATH = '.'` rồi `python bench/hashmap_bench.py 5`. RTX 4070, driver 610.88, i5-13600K (20 luồng), Windows 11 bản 26300, Python 3.14.5, NumPy 2.5.4, DuckDB 2.0.1 (20 luồng), `i32`, seed 2026 (`synbit.calibrate.inputs`), từ 16 384 đến 16 777 216 dòng. Đối chiếu với NumPy ở lượt làm nóng của mọi cỡ, rồi đo xen kẽ năm vòng, đảo thứ tự sau mỗi vòng (Python thuần ở 4 triệu chỉ đo ba vòng và bỏ ở 16 triệu). Các bên dựng bảng từ đầu, DuckDB có thêm phép tra cứu trả đúng thứ tự hỏi. Mỗi cách chạy trên card đều chờ phép tính xong. Tách ba trường hợp chép cả hai chiều, chỉ đọc về, và giữ cả đầu vào lẫn đầu ra trên card. Ghi cả nhỏ nhất và trung vị. Ba chế độ là các lời gọi độc lập nên hiệu hai cột có thể bị nhiễu và chỉ phản ánh chênh thời gian tổng.
- **Kết quả và giới hạn.** Ở 16,8 triệu dòng, trung vị CUDA cả hai chiều / DuckDB, theo cùng thứ tự bốn việc, là 201/482, 101/408, 123/439 và 240/1 224 ms. DuckDB tra cứu giữ đúng thứ tự hỏi mất 993 ms. Ở 4,2 triệu dòng, gom nhóm gần ngang (132/134 ms) và CUDA thua khi lọc trùng ít giá trị (81/68 ms). CUDA thua NumPy ở 16–65 nghìn dòng trong cả bốn phép khi tính hai chiều. Một GPU, một seed và máy dùng chung. Chênh lệch nhỏ cần đối chứng lại. Bốn bộ kiểm tra bảng, mảnh ghép, phép nguyên tử và băm đạt 68/68.
- **Đo riêng việc chép và mốc NumPy trực tiếp.** `python bench/hashmap_bench.py 7 --lookup-io` dùng cùng bảng tra 16,8 triệu lượt hỏi. Hai đợt riêng, mỗi đợt bảy vòng xen kẽ sau làm nóng. Trung vị cấp vùng nhớ, chép ba mảng đầu vào (72 MiB) lên CUDA và trả vùng nhớ là 16,6–18,9 ms, đọc mảng kết quả có sẵn về (64 MiB) là 4,4–5,6 ms. Với khóa là chỉ số liên tiếp, NumPy đọc thẳng bằng `payload[queries]` mất 65,6–68,5 ms. Đã đối chiếu toàn bộ đầu ra với kết quả CUDA. Số đo riêng và số liệu các lời gọi đầy đủ đều ghi trong `results/hashmap.md`.

## Nén 8 bit và 1 bit trên 1 triệu vector thật (2026-12-13)

Nguồn: `experiments/quant_1m/` (`README.md` có bảng đầy đủ; số thô `recall_cohere.json`, `recall_glove.json`, `speed_*.json`, `cpu_*.json`; mã `convert.py`, `recall.py`, `speed.py`, `cpu.py`).

- **Phương pháp.** Hai bộ thật, 1.000.000 vector chuẩn hoá độ dài 1: Cohere-Wikipedia 768 chiều (đáp án tự tính khớp 100% đáp án công bố) và GloVe-100. 1000 truy vấn, đáp án = top-10 quét hết float32 bằng NumPy. Tham số nén học từ mẫu 100 nghìn vector. RTX 4070, driver 610.88, FAISS 1.16.1 (20 luồng), một lần chạy, máy dùng chung nên thời gian nhiễu tới 2×.
- **Độ đúng (768 chiều).** 8 bit thang chung 0,80; thang theo chiều 0,989; chấm lại 50 ứng viên bằng float32 → 0,993 / 1,0. 1 bit: 0,57; chấm lại 200 → 0,96, 500 → 0,98, 1000 → 0,994. Trừ trung bình trước khi lấy dấu không giúp (0,564).
- **Kết quả âm.** 1 bit ở 100 chiều (GloVe) sập: 0,14–0,16, chấm lại 1000 ứng viên chỉ 0,62–0,65. Chấm lại bằng mã 8 bit (không phải float32) không vượt trần của mã 8 bit (~0,80 với thang chung). Thang chung cho 8 bit kém xa thang theo chiều.
- **Tốc độ quét hết trên card (kernel).** float32 7,1 ms (≈430 GB/s, gần trần băng thông) → 8 bit 3,6 ms → 1 bit 0,30 ms (CUDA tay). Nhỏ 4× chỉ nhanh ~2×, nhỏ 32× nhanh ~24×. SynBit thiếu `popc` và `dp4a`: 1 bit chậm 4× và 8 bit nhiều truy vấn chậm 3× so với CUDA tay. Mọi kết quả trên card khớp từng id với NumPy.
- **So với CPU.** SynBit quét hết 8 bit + chấm lại 50: 4,9 ms/truy vấn (1,1 ms khi gộp 16), recall 0,98–0,99. FAISS HNSW 8 bit (M=32, efC=100) dựng 1411 s, 1040 MB, 13–71 ms, recall 0,96–0,99. FAISS quét hết 8 bit 2,5 s/truy vấn (bất thường, chưa rõ lý do: có thể không dùng SIMD trên Windows hoặc CPU bị chiếm) nên không dùng để kết luận.
- **Giới hạn.** Một seed, một bộ truy vấn, máy dùng chung. Bước lấy top-k còn làm một phần trên CPU nên tổng thời gian 1 bit bị kéo; 8 bit thang theo chiều mới đo bằng NumPy, chưa chạy trên card.

## 13/12/2026 — Phép chia Vulkan trong cảnh 3D

- **Nguyên lý.** `rust/src/spirv.rs` ước lượng phần định trị đã chuẩn hoá rồi sửa tối đa hai đơn vị bằng phần dư số nguyên. Ngoài miền chuẩn dùng phép chia 26 bước ban đầu. `rust/src/vulkan.rs` lưu lựa chọn riêng trên từng thiết bị. Thử gộp cả tám phép toán vào một chương trình đã vượt giới hạn tám mảng vì cần thêm hai đầu vào. Tách phép thử bắt buộc khỏi phép thử tăng tốc.
- **Đo xen kẽ.** [Bảng và lệnh chạy lại](../results/rust/vulkan_frame.md), `bench/vulkan_passes.py`, `bench/graphics_frame.py`. Windows 11 26300, RTX 4070, driver 610.88, Rust GNU 1.100.1 release, Python 3.14.5, NumPy 2.5.5. Cảnh cố định 1920 × 1080, mỗi bản ba đợt, mỗi đợt bỏ 3 khung đầu rồi lấy trung vị 21 khung. Trung vị ba đợt tính trên dữ liệu đã ở card, gồm gửi việc và chờ, từ 37,21 xuống 15,73 ms (2,37 lần). Đồng hồ card cho 37,04 và 15,62 ms. Bản tắt chia nhanh 37,04 ms, bản thử sửa thương bằng năm bước 24,60 ms. So sánh trực tiếp không đạt trên card này. Máy dùng chung, hai lượt đo tách phần trước và sau cho 46,95 và 20,85 ms. Chưa đo thời gian hiển thị.
- **Đối chiếu.** Ảnh và chín vùng dữ liệu 1080p khớp từng byte giữa CUDA, Vulkan cũ và mới. Python độc lập kiểm tra ảnh nhỏ và biên số học ở `tests/test_graphics_frame.py` và `tests/test_vulkan_features.py`. Thử thêm 16.777.216 phép chia Vulkan bằng chương trình LOAD, LOAD, FDIV, RET đối chiếu NumPy float32, chuẩn hoá NaN về 0x7FC00000, không lệch. Dùng `default_rng(7)`, tám lần lấy mảng uint32 kích thước (2, 2²¹) trong [0, 2³²). Bốn lần đầu dùng nguyên mẫu bit, bốn lần cuối giữ dấu và phần lẻ rồi đặt số mũ 127. Hai lần cuối thay mẫu số bằng mẫu bit tử số cộng một rồi trừ một ở lần kế tiếp. Một card vật lý, chưa suy rộng sang card khác.

## 13/12/2026 — Máy chủ web: nhiều cột, hai hàng đợi trên card, đổi bảng nóng, khoá truy cập

Nguồn: `server/src/main.rs`, `server/src/batcher.rs`, `rust/src/gpu/pipeline.rs`, `tests/test_web_batch.py`, `bench/web_batch.py`, `docs/WEB.md`.

- **Nguyên lý.** Mỗi hàng có nhiều cột đầu vào (kiểu u32/i32/f32 theo mảng của chương trình); thân nhị phân là các từ 4 byte nối nhau, không phân tích chữ. Card có hai chỗ chứa lô (`--pipeline-depth 2`): lô sau được chuẩn bị trong lúc lô trước còn chạy. Đổi bảng là một lệnh trong cùng hàng đợi với yêu cầu, nên mỗi yêu cầu (kể cả yêu cầu dài đã tách nhiều phần) chỉ thấy một phiên bản bảng; bảng mới nạp lỗi thì giữ bảng cũ. Khoá thường và khoá quản trị tách riêng; nghe ngoài máy mà thiếu khoá thì không khởi động.
- **Đối chiếu.** `tests/test_web_batch.py` so từng hàng với `cpu_ref` (Python độc lập) trên CPU và GPU, gồm lô có một hàng lỗi (500, các lô sau vẫn đúng), 8 đọc song song trong lúc đổi bảng (mỗi đọc chỉ thấy một giá trị đồng nhất, 4 hoặc 17), khoá sai, bảng sai cỡ, client Node. `python -m unittest tests.test_web_batch tests.test_server` 10 bài đạt; `tests/test_rust_core.py` 22 bài đạt.
- **Số đo (`python bench/web_batch.py`).** RTX 4070, driver 610.88, Windows 11, Rust GNU release; 8 kết nối x 20 yêu cầu x 8192 hàng x 3 cột, trung vị 5 vòng sau vòng làm nóng, một lần chạy, máy dùng chung. Một hàng đợi: 49,0 triệu hàng/s; hai hàng đợi: 62,9 triệu hàng/s (+28%), 721 lần gửi chồng. Tải về máy 64 MiB từ card: 16,1 ms (bộ nhớ thường) so với 4,6 ms (bộ nhớ ghim). Hai chế độ đo nối tiếp, chưa lặp nhiều lần nên mức +28% chỉ là một lần đo.
- **Kết quả âm / cần biết.** Lần chạy đầu của bộ 106 bài có một bài chờ thời gian trượt, chạy riêng lại thì đạt (nghi nhiễu do máy bận, chưa có bằng chứng khác). Dựng bằng MSVC không được trên máy này (Git Bash chặn `link.exe`), dùng toolchain GNU.


## Ghi SQLite và tìm SynBit đồng thời trên vector thật (2026-12-13)

Nguồn: `experiments/sql_gpu/concurrent_vectors.py`, `experiments/sql_gpu/results_concurrent.json`, `experiments/sql_gpu/GHI_VA_TIM_VECTOR.md`.

- **Nguyên lý.** Một luồng ghi (SQLite WAL, `synchronous=FULL`, mỗi lô một giao dịch) rồi nén 8 bit và ghi nối đuôi vào cột trên card; chỉ sau khi card xác nhận mới tăng "số hàng đã công bố". Mỗi câu hỏi chốt số hàng này lúc bắt đầu nên không bao giờ thấy lô dở dang. Chỉ hỗ trợ thêm bản ghi; sửa/xoá/đổi thang nén cần quản lý phiên bản riêng.
- **Phương pháp.** 1 triệu vector Cohere 768 chiều, thang nén chung, quét 8 bit + chấm lại 50 ứng viên, trả 10. RTX 4070, driver 610.88, Windows 11 26300, Python 3.14.5, NumPy 2.5.5, SQLite 3.50.4. Lô 1 hàng (2048 hàng), lô 64 và 512 (65536 hàng); 3 vòng đổi thứ tự; lệnh: `OPENBLAS_NUM_THREADS=4 python experiments/sql_gpu/concurrent_vectors.py`.
- **Đối chiếu.** Mọi câu hỏi so từng mã, theo thứ tự, với NumPy độc lập ở đúng số hàng công bố và với phát lại sau khi ngừng ghi: đều khớp. Mã nén trên card và SQLite mở lại khớp từng byte. recall@10 = 0,984 (lô 1), 0,986–0,987 (lô 64, 512).
- **Số đo (p50, 3 vòng).** Tìm 4,2–5,5 ms khi đang ghi so 4,2–4,9 ms khi không ghi; p99 10,6–18,6 ms. Ghi: lô 1 giảm ~1000 → ~430 hàng/s khi có tìm; lô 64 ~9–10 nghìn → ~7,5–8 nghìn; lô 512 ~8–12 nghìn, không phân biệt được với dao động. Từ lúc bắt đầu ghi tới lúc thấy được: 1,3–1,5 ms (lô 1), 4,7–5,3 ms (lô 64), 39–49 ms (lô 512). Nút thắt ghi là SQLite `FULL`, bước đưa lên card chỉ 0,3–7 ms.
- **Giới hạn / kết quả âm.** Máy dùng chung nên giữa các vòng lệch tới 40% (lô 512) và đuôi thất thường (lượt tệ nhất 79 ms); một lần chạy trước đó không lưu cũng có vài lượt tìm chậm bất thường khi đã ngừng ghi. Chỉ 1 luồng ghi + 1 luồng tìm, 1 câu hỏi mỗi lượt, 1 triệu hàng (chưa 64 triệu), chưa đo mất điện hay nhiều agent cùng hỏi.

## Nhiều agent cùng hỏi trong lúc ghi SQLite liên tục (2026-12-13)

Nguồn: `experiments/sql_gpu/concurrent_agents.py`, `experiments/sql_gpu/results_agents.json`, `experiments/sql_gpu/GHI_VA_TIM_VECTOR.md`.

- **Nguyên lý.** Hai cách phục vụ trên cùng chỉ mục 8 bit: xếp hàng (mỗi agent một lượt quét 1 câu, qua một khoá) và gom chung (một luồng gom mọi câu đang chờ, tối đa 8, quét một lượt; không chờ gom, đệm bằng bản sao câu đầu). Mỗi câu chốt số hàng đã công bố lúc quét.
- **Phương pháp.** Như mục ghi + tìm đồng thời (1 triệu vector Cohere, RTX 4070, ghi lô 64 suốt 65.536 hàng, SQLite WAL `FULL`). 1/4/8/16 luồng Python hỏi liên tục không nghỉ; mỗi cấu hình có/không ghi, 2 vòng đổi thứ tự (không ghi: 5 giây). Lệnh: `OPENBLAS_NUM_THREADS=4 python experiments/sql_gpu/concurrent_agents.py` (7 phút 43 giây).
- **Đối chiếu.** Mọi câu trả lời (>50.000) so từng mã, theo thứ tự, với NumPy độc lập ở đúng số hàng công bố: khớp hết. SQLite mở lại và cột trên card khớp từng byte. recall@10 0,986–0,987 khi ghi, 0,984 khi chỉ đọc.
- **Số đo.** 16 agent: gom chung ~700 câu/giây, p50 ~21 ms; xếp hàng ~220–290 câu/giây, p50 53–66 ms. 8 agent: ~310–390 so ~225–280 câu/giây, p50 ~21 so 28–34 ms. 1 agent: xếp hàng 4,4 ms, gom chung 10 ms (quét đủ 8 câu dù chỉ 1 thật) → gom chung chỉ có lợi từ khoảng 8 agent. Ghi lô 64: ~8,3–10,6 nghìn hàng/s khi xếp hàng, ~6,7–8,2 nghìn khi gom chung.
- **Giới hạn / kết quả âm.** Các agent là luồng trong một tiến trình (chung GIL, phần chọn 50 ứng viên và chấm lại chạy CPU cùng tiến trình); nhân gom cố định 8 câu nên thiệt khi ít agent; tải tối đa chứ chưa phải tải rải rác thật; 1 triệu hàng, 1 card, chỉ thêm bản ghi. Đuôi chậm thất thường: một câu 812 ms và một lô ghi 733 ms (gom chung, 8 agent), một câu 305 ms (xếp hàng, 16 agent), chưa rõ nguyên nhân.

## Đo qua HTTP kiểu khách đến đều (vòng hở) (2026-12-13)

Nguồn: `bench/net_open.py`, `server/src/bin/load.rs` (tham số `--rate`), `results/net_open.md`, `results/net_open.json`.

- **Nguyên lý.** Gửi yêu cầu theo một tốc độ cố định, không phụ thuộc vào thời gian máy chủ trả lời. Thời gian chờ được tính từ lúc yêu cầu đáng lẽ được gửi, để tránh lỗi "coordinated omission" của cách đo vòng kín trong `results/net.md`.
- **Phương pháp.** Dùng 1024 kết nối, cho chúng gửi lần lượt theo lịch so le. Mỗi điểm đo là trung vị của 3 lần; mỗi lần làm nóng 1 giây, rồi đo 3 giây. Dữ liệu sinh với seed 2024 và mọi câu trả lời được so với NumPy. Máy dùng i5-13600K, RTX 4070 và Windows 11; máy khách chạy cùng máy chủ khi CPU đang bận 51–52%. Lệnh chạy: `python bench/net_open.py --max-wait-us 0 200`.
- **Lỗi đo đã sửa.** Đồng hồ hẹn giờ của Windows có thể dậy trễ tới khoảng 15 ms. Nếu luôn tính thời gian chờ từ lúc đáng lẽ gửi, p50 bị đẩy lên khoảng 8 ms ở cả SynBit và Node. Cách sửa: chỉ tính từ lúc đáng lẽ gửi khi trả lời trước làm yêu cầu sau bị trễ; nếu kết nối đang rảnh, tính từ lúc thực sự gửi.
- **Số đo.** Ở việc quét 262.144 số có chia việc cho nhiều luồng card, Node 20 tiến trình quá tải từ 5.000/s, với p50 240 ms và p99 2,3 giây. SynBit có p50 2–3 ms và p99 11–43 ms tới 20.000/s, khi máy chủ chờ gom lô 200 µs. Ở việc nhẹ là tìm nhị phân, hai bên tương đương và cùng nghẽn quanh 50.000/s; ở 20.000/s, p99 của Node tốt hơn, 10 ms so với 42–48 ms.
- **Kết quả âm / chưa rõ.** Thời gian chờ gom lô 0 µs và 200 µs không có mức nào luôn tốt hơn. Việc nặng ở 500/s chậm hơn ở 10.000/s, với p50 7,4 ms so với 3,3 ms; nghi do card hạ xung nhịp khi rảnh nhưng chưa chứng minh. p99.9 thường 50–100 ms ở cả hai máy chủ. Lần chạy đầu bị Windows báo lỗi 10055, tức hết bộ đệm mạng. Chưa đo qua hai máy thật, HTTPS hoặc `/batch`.

## Sửa và xoá bản ghi khi đang tìm: ghi đè tại chỗ so với thêm bản mới + đánh dấu (2026-12-13)

Nguồn: `experiments/sql_gpu/concurrent_updates.py`, `experiments/sql_gpu/results_updates.json`, `experiments/sql_gpu/GHI_VA_TIM_VECTOR.md`.

- **Nguyên lý.** Sửa = thêm vector mới ở cuối cột trên card và đánh dấu bản cũ bỏ ở phiên bản b; xoá = chỉ đánh dấu. Mỗi câu hỏi chốt (số hàng, phiên bản) lúc bắt đầu, lấy 64 ứng viên theo điểm 8 bit, bỏ hàng có `dead_at <= phiên bản`, chấm lại float32 lấy 10. Ghi bảng đánh dấu trước khi công bố phiên bản.
- **Phương pháp.** 1 triệu vector Cohere 768 chiều, RTX 4070, driver 610.88, SQLite WAL `FULL`; mỗi lô 64 thao tác (32 thêm, 16 sửa, 16 xoá), 768 lô, 32.768 hàng bị đánh dấu; 1/4/8 luồng Python hỏi liên tục, có/không thao tác, 2 vòng. Lệnh: `OPENBLAS_NUM_THREADS=4 python experiments/sql_gpu/concurrent_updates.py` (6 phút).
- **Đối chiếu.** Khoảng 14.600 câu trả lời so từng mã, theo thứ tự, với NumPy độc lập ở đúng (số hàng, phiên bản): khớp; số ứng viên bị bỏ khớp; SQLite (kể cả nhật ký thao tác dựng lại bảng đánh dấu) và cột trên card khớp từng byte.
- **Kết quả âm (ghi đè tại chỗ).** Ghi đè luân phiên 64 hàng bằng hai bộ vector trong lúc quét (5 giây × 2 vòng, ~3.500–3.900 lần ghi đè): 978/1149 và 1264/1391 lượt quét có hàng có điểm không thuộc {bản cũ, bản mới}; 62.577 và 80.883 hàng lai. Đây là tải dồn dập cố ý; tần suất thật thấp hơn nhưng nguy cơ có thật, vì ghi và quét chạy trên hai hàng đợi không chờ nhau.
- **Số đo (p50, hai vòng).** Có thao tác liên tục: ~8–10,5 nghìn thao tác/giây; tìm chậm thêm ~10–36% (độ trễ p50) (1 agent 4,3–4,5 → 5,0–5,4 ms; 4 agent 15,6–16,3 → 18,0–21,2 ms; 8 agent 31–33 → 39–40 ms); ghi tới lúc thấy được p50 3,9–5,6 ms, p99 47–54 ms.
- **Giới hạn.** Nạn nhân cố ý lấy một nửa từ hàng đầu bảng xếp hạng nên ~28–31/64 ứng viên mỗi câu bị bỏ; với tỷ lệ cao hơn cần tăng số ứng viên hoặc dọn chỉ mục (chưa đo). Hàng đã đánh dấu vẫn chiếm chỗ và bị quét. Một luồng ghi, một card, 1 triệu hàng, chưa đo sập tiến trình/mất điện.

## So đối đầu "tốc độ cực đại" và hai chỗ chép/xin nhớ thừa (2026-12-13)

Nguồn: `bench/duel_bench.py`, `results/duel.md`, `results/duel.json`, `results/duel_before_fix.json` (lượt đầu, trước khi sửa), `bench/transfer_ab.py`, `tests/test_transfers.py`, `docs/BENCHMARKS.md` mục 14.

- **Phương pháp.** 5 bài (Mandelbrot 2048² 1000 vòng; 4 triệu lượt tìm trong 16 triệu; a·x+y 16 triệu; tổng 16 triệu; a·x+y 1024), hạt giống 2026, đối chiếu NumPy (Mandelbrot: vòng lặp float32 viết riêng). Mỗi công cụ một tiến trình, `CUDA_CACHE_DISABLE=1`, trung vị 7 lần (bài nhỏ 200), 3 vòng đổi thứ tự rồi lấy trung vị. RTX 4070, driver 610.88, i5-13600K, Windows 11 26300, Python 3.12.12, NumPy 2.5.5, Taichi 1.7.4, Warp 1.20.1, Numba 0.68.1. Máy dùng chung.
- **Kết quả.** SynBit dẫn hoặc ngang ở "lần đầu" và "trọn gói" so với Taichi và Warp; thua Warp và CUDA viết tay ở "trên card" cho Mandelbrot, a·x+y và lệnh rất nhỏ. Bảng ở BENCHMARKS mục 14.
- **Nguyên lý sửa 1.** Tập mảng kernel có thể ghi đọc được thẳng từ mã lệnh (toán hạng của `STORE`, `ATOMIC_*`), đúng cả với ảnh mã lắp tay hay bị hỏng đã qua `verify`, nên không cần chép về các mảng còn lại. Cả `gpu.rs` và `vulkan_kept`.
- **Nguyên lý sửa 2.** Hồ sơ (profile) 100 lượt "chạy rồi free" 16 triệu số: 0,87 s, trong đó `cuMemFree` 0,36 s, chờ kernel 0,22 s, cấp phát 0,09 s. Đưa vùng của mã bị `free` vào ngăn chờ: 3,19 → 0,63 ms (A/B 5 vòng).
- **Tính đúng.** `tests/test_transfers.py`: mảng ghi/đọc trên CPU, CUDA, Vulkan và ảnh mã nạp lại; cùng vùng nhớ truyền hai lần, mảng không liền; 0 luồng, mảng rỗng; lỗi truy cập rồi gọi lại; dùng lại vùng không lộ dữ liệu cũ; 4 luồng cùng chạy và free. Toàn bộ 453 bài đạt.
- **Kết quả âm / bài học.**
  - Lượt đo đầu (một vòng) cho thấy kernel tìm nhị phân chậm hơn Taichi (7,0 so 4,5 ms); ba vòng sau cho 4,06 so 5,05. Một vòng đo trên máy dùng chung không đủ để kết luận.
  - Bài 1024 số có một lượt ra 0,51 ms; đo riêng lại là 0,07–0,12 ms. Đã thêm `--rounds`.
  - Kernel Warp đầu tiên của bộ đo viết sai (biến vòng lặp khai bằng hằng số Python); đó là lỗi của bộ đo, đã sửa. `array_sum` của Warp không nhận `int32` nên bỏ bài tổng.
  - Vulkan bản cũ, a·x+y trọn gói: 93–215 ms tuỳ tiến trình đã chạy CUDA trước hay chưa. **Chưa giải thích được**; bản mới 55–71 ms.
  - Kernel không trả giá trị (`-> None`) qua `synbit.run` vẫn chép mảng kết quả `n` từ card về, vì `out` chứa giá trị thanh ghi của lệnh `RET` giống các backend khác; chỉ lớp phiên (khi không kiểm lại) bỏ được bước này.

### Đo lại với Taichi tắt `fast_math` (2026-12-14, card đang bận)

- **Cách đo.** Gọi `contend` của `bench/duel_bench.py`, riêng nhánh "strict" thay `ti.init` bằng bản thêm `fast_math=False` (không sửa tệp trong kho); 3 vòng đổi thứ tự, trung vị. RTX 4070, driver 610.88, lúc bắt đầu card bận 71%, dùng 8669 MiB. Chỉ đo CUDA, số không lưu vào `results/`.
- **Đúng sai.** Tắt `fast_math` vẫn khác bản đối chiếu NumPy: Mandelbrot 8388 điểm (mặc định 9818), a·x+y 2.620.750 giá trị (không đổi). SynBit: 0.
- **Lần đầu (ms, SynBit / Taichi mặc định / Taichi strict).** Mandelbrot 22/124/128; tìm nhị phân 39/103/115; a·x+y 46/128/124; tổng 50/184/127; 1024 số 2,9/5,9/5,7. SynBit vẫn khởi động nhanh hơn, 2–6 lần.
- **Kết quả âm: "trên card" không ổn định khi card bận.** SynBit/Taichi mặc định: Mandelbrot 2,30/1,33; tổng 1,33/0,75; a·x+y 1,11/2,09 (lượt 13/12: 0,74/8,62); 1024 số 0,56/0,57 (lượt 13/12: 0,075/0,755). Lợi thế 10 lần ở bài nhỏ và a·x+y của lượt 13/12 **không lặp lại được**; cần đo lại lúc card rảnh trước khi đưa vào bài báo.
- **Phương pháp còn thiếu.** Một máy; 5 bài nhỏ do tác giả SynBit tự viết cho cả ba công cụ; "trên card" của SynBit đi qua lớp phiên còn Taichi gọi kernel trực tiếp (không cùng lượng việc); chưa báo độ phân tán, chỉ trung vị.

### Đo lại với bộ đo đã sửa, máy rảnh (2026-12-15)

Nguồn: `bench/duel_bench.py`, `results/duel_v2.md`, `results/duel_v2.json` (`runs`: tải trước mỗi lượt; `raw`: từng vòng). Lệnh: `.venv-duel\Scripts\python bench\duel_bench.py --wait 180 --out results\duel_v2`. RTX 4070, driver 610.88, Windows 11 26300, Python 3.12.12, Taichi 1.7.4, Warp 1.20.1, hạt giống 2026, mã `3976074` kèm sửa đổi chưa commit (của nhiều phiên).

- **Sửa phương pháp.** (1) Mỗi ô ghi trung vị và khoảng thấp–cao của 5 vòng. (2) So cùng lượng việc bằng "SynBit, bare kernel" (dùng lại mảng ra, chạy và chờ, như Taichi/Warp/CUDA viết tay); số qua lớp phiên báo riêng. (3) Trước mỗi lượt chờ card ≤15% và CPU ≤20% ba mẫu liền; lượt nào phải chạy lúc bận thì báo cáo ghi "không trích dẫn". (4) Tắt giảm tốc tiến trình nền của Windows (EcoQoS). (5) Thêm đối thủ "Taichi, fast_math off". Cả 50 lượt bắt đầu lúc rảnh.
- **Lần đầu** (SynBit / Taichi, ms): Mandelbrot 16,8/115; tìm nhị phân 31/126; a·x+y 46/125; tổng 44/86. SynBit nhanh hơn khoảng 2–7 lần. Bài 1024 số không dùng để so "lần đầu": cùng mã nguồn đã dịch ở bài a·x+y trước đó.
- **Trên card, cùng lượng việc** (SynBit kernel trần / Taichi / Warp / viết tay): Mandelbrot 1,18/1,05/0,82/0,73; tìm nhị phân 4,34/4,75/4,40/5,21; a·x+y 0,46/1,76/0,45/0,44; 1024 số 0,031/0,139/0,016/0,011. Bài tổng chỉ có đường qua phiên: 0,31 so Taichi 0,32.
- **Trọn gói** (SynBit CUDA / Taichi): 5,0/7,7; 20,5/40,7; 34,6/75,7; 12,5/22,9; 0,079/0,27.
- **Khác bản đối chiếu NumPy.** SynBit 0 ở mọi bài. Taichi (kể cả tắt `fast_math`) và Warp đều khác ở Mandelbrot, a·x+y, 1024 số (gộp nhân-cộng).
- **Thua.** Warp và CUDA viết tay nhanh hơn kernel SynBit ở Mandelbrot (1,4–1,6 lần) và 1024 số (2–3 lần); Taichi nhanh hơn ở Mandelbrot (khoảng 12–18%, nhưng kết quả khác đối chiếu).
- **Đính chính số 2026-12-14.** Số "trên card" đo lúc card bận không đáng tin; bài 1024 số qua phiên lúc rảnh là 0,069 so Taichi 0,139 (khoảng 2 lần, không phải 10 lần).
- **Còn thiếu.** Một máy; bài do tác giả SynBit tự viết; không phát hiện được tải xen vào giữa lượt đo; chưa đo trên mã đã commit sạch.

## Băm/mã hoá đợt 2: tối ưu theo trần bộ nhớ, Speck32 thay mã băm cắt ngắn (2026-12-13)

Nguồn: `synbit/hashing.py`, `tests/test_hashing.py` (23 bài, đạt), `bench/hash_bench.py 15` → `results/hash.json`, bản đầy đủ `results/hash.md`. RTX 4070 (driver 610.88), i5-13600K, Python 3.14.5, seed 2026.

- **Phương pháp.** Đo trần trước khi sửa: hai kernel chép 64 MiB (luồng kề nhau đọc/ghi từ kề nhau; mỗi luồng 64 byte như ChaCha20 cũ), trừ phí chạy kernel rỗng, ra GB/s (đọc + ghi). Thuật toán chạy bằng tốc độ phép chép cùng kiểu truy cập thì bị chặn bởi bộ nhớ; chậm hơn hẳn thì bị chặn bởi tính toán. Mỗi thay đổi đo A/B bằng cùng kịch bản (trung vị 21–31 lần, 2–3 lượt), kiểm từng byte so với OpenSSL/hashlib trước khi giữ.
- **Trần đo được (CUDA / Vulkan).** Chép liền 230–300 / 200–226 GB/s; chép rải 64 byte/luồng 115–177 / 150–180 GB/s. ChaCha20 cũ 0,79–0,81 ms ≈ đúng bằng chép rải → bị chặn bởi cách ghi.
- **Kết quả (CUDA, dữ liệu trên card, dùng lại `out`, trước → sau).** SHA-256 1M × 32 byte 3,32 → 0,25–0,28 ms (viết thẳng 64 vòng, lịch thông điệp trong 16 biến thay vì vùng nháp 64 MiB trong bộ nhớ chung; hằng K viết sẵn). SHA-256 64K × 1 KiB 3,95 → 0,61–0,68 ms. ChaCha20 64 MiB 0,80 → 0,45–0,48 ms (2 luồng tính chung một khối, ghi xen kẽ; Vulkan 1,00 → 0,63 ms).
- **Kết quả âm.** ChaCha20 4 luồng/khối 0,57 ms (tính lặp lại lấn phần lợi bộ nhớ). AES bị chặn bởi tra bảng: 2 luồng/khối 1,9 ms, 4 luồng 3,8 ms so với 1,1 ms; 1 bảng T xoay thay 4 bảng: lượt đầu trông nhanh 10%, đo lại 3 lượt thì nằm trong nhiễu (1,02–1,15 so 1,05–1,18 ms) → giữ 4 bảng. Đổi lại SHA-256 dịch lần đầu ~0,5–0,57 s mỗi tiến trình (trước ~90 ms).
- **Lỗi phương pháp đã sửa.** Dùng 32 bit đầu SHA-256 làm khóa `group_by`: 2^20 khóa `u32` khác nhau gộp nhầm 146 cặp (tái hiện bằng hashlib; lý thuyết n²/2^33 ≈ 128). Thêm `speck32_device` (Speck32/64, mã khối 32 bit, một đổi một, đổi ngược bằng `inverse=True`; khớp vector công bố `6574694c → a86842f2` trên cả 4 nơi chạy). 4,2M khóa 0,45–0,94 ms CUDA. Chuỗi Speck32 → `group_by` → ChaCha20 1M dòng: 60–72 ms CUDA, 42–184 ms Vulkan so với 1,7–1,9 s NumPy + OpenSSL (mốc CPU nay tính theo cả mảng, công bằng hơn bản đợt 1 dùng hashlib từng phần tử).
- **Độ tin cậy.** Bản đo cuối chạy khi máy bị phiên khác dùng (~40% CPU; vòng hashlib chậm 3–4× so với đợt 1; số trên card dao động tới 2× giữa hai lượt). Chỉ tin số A/B cùng điều kiện; bảng đầy đủ chỉ tin bậc độ lớn.
- **Bước tiếp có cơ sở đo.** Shared memory/warp shuffle trong ngôn ngữ kernel (ChaCha20 ghi liền không cần tính lặp; bảng AES trong shared memory) — cần đổi phiên bản ảnh mã lệnh; lưu chương trình đã dịch ra đĩa để bỏ ~0,5 s dịch SHA-256.

## AI viết SynBit so với CUDA, Warp, Taichi; sửa chỗ hay vấp rồi đo lại (2026-12-13)

Nguồn: `results/llm_compare.md` (bảng và lệnh chạy lại), `results/llm_compare.json`, `results/llm_compare/` (đáp án từng lượt; `heldout-before`, `heldout-after`, `heldout-swap`, `dev-after`), `bench/llm_compare.py`, `bench/llm_compare_tasks.py`, `bench/llm_compare_heldout.py`, `docs/LANGUAGE_HABITS.md`. RTX 4070 (610.88), Python 3.12.12, warp-lang 1.20.1, taichi 1.7.4, NVRTC 12.9.86, Claude Code CLI 2.1.346, seed dữ liệu 20261213.

- **Phương pháp.** 16 bài một kernel, cùng đề, dữ liệu, đáp án chuẩn và vòng sửa (tối đa 2 lần) cho mọi công cụ; mỗi lần thử chạy ở tiến trình riêng; 3 lượt. Để tránh chỉnh ngôn ngữ cho khớp bộ bài: soạn thêm 16 bài mới trước khi sửa trình dịch, chụp bản cũ (`synbit/` + thư viện Rust + tài liệu, trỏ bằng `SYNBIT_SOURCE`) để đo "trước".
- **So công cụ (trước khi sửa, đúng ngay /48, Sonnet/Haiku).** CUDA 48/48, Taichi 48/47, Warp 39/48, SynBit có tài liệu 46/42, SynBit không tài liệu 34/21. Model đã học CUDA/Taichi khi huấn luyện; lỗi Warp chủ yếu là cộng dồn vào hằng trong vòng lặp động.
- **Nguyên lý rút ra.** Ngôn ngữ dùng cú pháp Python thì model viết theo thói quen Python; phần con bị từ chối nên nhận các cách viết đó khi không đổi được nghĩa chương trình cũ (kiểu số bước dịch, `x: T = v`, `a if c else b`, `~x`), còn thứ cần mã lệnh mới (danh sách riêng từng luồng) thì báo lỗi kèm cách thay.
- **Kết quả sau khi sửa (bộ mới, đúng ngay /48, Sonnet/Haiku).** Có tài liệu 47/38 → 48/48; không tài liệu 34/28 → 36/39; CUDA 48/48. Bộ cũ: có tài liệu 46/42 → 47/46; không tài liệu 34/21 → 41/26. 77 câu trả lời từng hỏng chạy lại nguyên văn: 39 đúng.
- **Tương thích.** 897 đoạn mã nguồn trong kho: 418 đoạn trước đây dịch được cho ra đúng chương trình cũ, 53 đoạn mới dịch được, 0 đoạn mất; 481 bài kiểm thử đạt; `tests/test_python_habits.py` so Python/Rust và CPU/CUDA/Vulkan.
- **Kết quả âm và giới hạn.** Không tài liệu vẫn kém CUDA rõ (Sonnet bộ mới gần như không đổi). Còn lại: trộn `i32`/`u32` (biến gán số trần là `i32`; cố ý không đổi mặc định), `x, y = y, x % y` từng chưa hỗ trợ (hỏng 3/3 lần ở bài `lcm_wrap`); nay đã làm, đo bổ sung `results/llm_compare/heldout-swap` (đúng ngay /48, Sonnet/Haiku: có tài liệu 48/42, không tài liệu 39/39; `lcm_wrap` Sonnet không tài liệu 3 → 0 lần hỏng; Haiku có tài liệu giảm do bài khác, là nhiễu model), ngữ nghĩa so Python và CPU/CUDA/Vulkan ở `tests/test_python_habits.py`. Số "sau" gộp trình dịch và tài liệu mới; bộ mới do cùng người soạn đã biết loại lỗi; chỉ hai model cùng hãng, không cố định được seed model.

## Dọn chỉ mục sau nhiều lần xoá (compaction) — 2026-12-13

- **Mã và số liệu**: `experiments/sql_gpu/compaction.py`, `experiments/sql_gpu/results_compaction.json`; lượt đầu (ước lượng sai) giữ ở `results_compaction_first_estimator.json`. Giải thích dễ hiểu: `experiments/sql_gpu/GHI_VA_TIM_VECTOR.md` mục "Dọn chỉ mục sau nhiều lần xoá".
- **Phương pháp**: RTX 4070 12 GB (máy dùng chung với agent khác nên độ trễ nhiễu), Windows 11 26300, driver 610.88, Python 3.14.5, NumPy 2.5.5. Cohere 1M × 768, nén int8 chung một hệ số. 32 câu hỏi × 3 lần mỗi kiểu xoá; chạy một lượt. Lệnh: `python experiments/sql_gpu/compaction.py` (3 phút 31 giây). Mọi kết quả (chưa dọn, đã dọn, đang dọn) được kiểm bằng NumPy độc lập trên đúng tập hàng sống, bằng nhau từng mã.
- **Nguyên lý**: xoá bằng đánh dấu (tombstone) làm cột trên card không nhỏ đi và buộc mỗi lần tìm phải bỏ hàng chết sau bước chọn ứng viên. Dọn = một nhân gom `dst[w*m+i] = src[w*n + rows[i]]` chạy trên card, rồi đổi con trỏ cột trong lúc giữ khoá; giữ thứ tự hàng nên kết quả không đổi, `vec_row` ánh xạ vị trí mới về hàng gốc.
- **Kết quả chính**:
  - Số ứng viên cố định 64 không đủ khi hàng chết nằm gần câu hỏi: xoá 100 láng giềng/câu (0,3% hàng) làm 32/32 câu không còn 10 hàng sống trong 64 ứng viên. Xoá ngẫu nhiên ≥25% cũng thiếu 50 sống. Cần vòng lấy thêm ứng viên cho tới khi đủ 50 sống; trung bình 64–279 ứng viên, tối đa 1.024.
  - Dọn trên card mất 14–49 ms cho 1M hàng; dựng lại cột từ vector gốc (đọc `base.npy`, nén lại, nạp) mất 4,9–20,7 s, tức nhanh hơn 360–610 lần. Vùng card giảm theo tỷ lệ chết (732 MiB còn 183 MiB khi chết 75%); cần thêm một vùng tạm bằng vùng mới trong lúc gom.
  - p50 tìm giảm ~1,2–2,5 lần sau khi dọn (nhiễu lớn; ô riêng lẻ không đáng tin, xu hướng đáng tin).
  - Dọn lúc 4 agent đang tìm (1 lượt mỗi kiểu, 2.223 câu): vẫn đúng hết; nhân gom 23–34 ms, bước đổi vùng chờ ~23 ms, chỉ 6 lượt hỏi trùng; p50 38–48 ms trong lúc dọn so 25–29 ms trước, sau khi dọn 16–20 ms.
- **Kết quả âm / thất bại**: ước lượng đầu (số ứng viên = 50 × ứng viên đã thấy / hàng sống đã thấy × 1,25) vọt lên 4.000 khi chưa thấy hàng sống nào, làm xoá-láng-giềng-100 và 300 chậm p50 14,3 và 10,7 ms (bản sửa: gấp 4 khi 0 sống; 5,4 và 9,4 ms). Lỗi khác: quên đặt ánh xạ `vec_row` khi đổi sang cột đã dọn nên kết quả sai, kiểm NumPy phát hiện ngay.
- **Giới hạn**: chưa có xoá/thêm trong lúc dọn (cần dịch tombstone sang vị trí mới); chưa đo từ SQLite; chưa đặt ngưỡng nên dọn khi nào; một card; một lượt đo.

## Chế độ nhanh tự chọn cho số thực (`fast=True`, CUDA) — 2026-12-13

- **Mã và số liệu**: `rust/src/ptx.rs` (`translate_with`), `bench/fast_mode_bench.py`, `results/fast_mode.json`, `tests/test_fast_mode.py`; giải thích và bảng số: `results/fast_mode.md`.
- **Nguyên lý**: tính giống hệt từng bit là mặc định (PTX không đổi); bỏ cam kết đó là tuỳ chọn lúc chạy, không ghi vào bitmap. Bật thì card được gộp nhân-cộng (FMA) và chia bằng `div.full.f32`; kiểm tra ngoài mảng và số vòng lặp giữ nguyên.
- **Phương pháp**: RTX 4070, driver 610.88, Windows 11, Python 3.14.5, hạt giống 2026, trung vị 61 lần chạy kernel trần, hai chế độ xen kẽ. Lệnh: `python bench/fast_mode_bench.py`.
- **Kết quả**: lợi 0–14%, chỉ ở bài tính số thực nặng (Mandelbrot 1,13–1,14 lần); qua `Session` chưa đo riêng.
- **Kết quả âm**: `sqrt.approx` không lợi; `div.approx` chỉ hơn `div.full` khoảng 3% mà sai lớn với số chia rất lớn; ptxas không gộp FMA qua lệnh kiểm tra ngoài mảng nên a·x+y không đổi.
- **Giới hạn**: không có ở Vulkan, CPU, gọi theo lô, dòng lệnh, MCP; chưa đo đối đầu lại với Warp/Taichi/CUDA viết tay.

## Nguyên tắc: an toàn và giống hệt là mặc định, tốc độ bật thêm — 2026-12-13

- **Quyết định** (người dùng chốt): kiểm tra ngoài mảng, giới hạn vòng lặp và kết quả giống hệt giữa CPU/CUDA/Vulkan là mặc định và không bao giờ bị tắt. Cách tăng tốc nào không đổi kết quả thì đưa vào mặc định; cách nào đổi kết quả (gộp nhân-cộng, phép gần đúng, đổi thứ tự cộng) chỉ là tuỳ chọn lúc chạy, không ghi vào bitmap.
- **Bằng chứng đầu tiên** (`bench/matmul_gap_bench.py` -> `results/matmul_gap.md`, `results/matmul_gap.json`): nhân ma trận f32 cạnh 1024/2048, RTX 4070, driver 610.88, Python 3.12.12, NVRTC 12.9, hạt giống 2026, trung vị 15 lần × 3 vòng đổi thứ tự. SynBit 2,68/21,3 ms ngang CUDA viết tay không kiểm tra (2,67/20,6). Chia ô 16×16 qua vùng nhớ dùng chung, giữ thứ tự cộng: 0,93/6,58 ms (nhanh 2,9–3,2 lần), **0 ô khác** SynBit. Thêm gộp nhân-cộng: không nhanh hơn, khác 33% số ô.
- **Ý nghĩa**: tăng tốc lớn nhất ở bài này giữ được kết quả giống hệt, nên lời hứa "giống hệt" không buộc phải chậm. Ưu tiên kế tiếp của ngôn ngữ là vùng nhớ dùng chung + đồng bộ trong nhóm luồng.
- **Chưa đo / giới hạn**: cuBLAS không có trên máy (ước tính còn chênh 6–8 lần, chưa kiểm); một bài, chỉ CUDA; bản chia ô cơ bản.
- **Đã cài vùng nhớ dùng chung + `barrier()`** (bitmap v5, `docs/SHARED.md`, `tests/test_shared.py`, 15 bài, 7 đường chạy giống hệt Python đối chiếu). Đo kernel chia ô 16×16 viết bằng SynBit (1024², RTX 4070, driver 610.88, hạt giống 2026, trung vị 15 lần, dữ liệu sẵn trên card, máy đang dùng chung): 2,70 ms -> 1,84 ms (1,47 lần), 0 ô khác. CUDA viết tay cùng kiểu: 0,93 ms. Chênh ~2 lần còn lại do kiểm tra chỉ số mỗi lần đọc/ghi vùng chung (chưa tối ưu; hướng: bỏ kiểm tra khi chứng minh được chỉ số nằm trong mảng).
- **Lỗi khó thấy** (kết quả âm tính có giá trị): đường CUDA C dịch thẳng với `barrier()` treo khi nhóm cuối thiếu luồng (n=1000), dù n=512 chạy tốt. Nguyên nhân: `switch` nhảy vào giữa vòng lặp làm đồ thị nhảy không còn một cửa vào, ptxas tối ưu cao dịch sai (cùng họ lỗi với ghi chú ptxas 610.88 ở trên). Cách tránh: nạp không tối ưu khi có `barrier()` (`synbit/backends.py`).

## Gom câu hỏi vừa cỡ cho ít agent (flex) — 2026-12-13

- **Mã và số liệu**: `experiments/sql_gpu/concurrent_agents.py --flex`, `experiments/sql_gpu/results_agents_flex.json`; giải thích dễ hiểu ở `experiments/sql_gpu/GHI_VA_TIM_VECTOR.md` mục "Ít agent vẫn nhanh".
- **Phương pháp**: Cohere 1M × 768 nén int8, RTX 4070 12 GB dùng chung với agent khác (nhiễu lớn), Windows 11 26300, driver 610.88, Python 3.14.5, NumPy 2.5.5, SQLite 3.50.4 WAL FULL, lô ghi 64. 1/2/3/4/6/8 agent × {xếp hàng, gom cố định 8, flex} × {có ghi, không ghi}, 2 vòng (72 lượt, đảo thứ tự giữa hai vòng). Mỗi câu so NumPy độc lập ở đúng số hàng công bố; cột card cuối lượt so từng mã (67.186 câu, không sai).
- **Nguyên lý**: luồng gom đếm số câu đang chờ k rồi chọn nhân quét hẹp nhất rộng w ∈ {1,2,4,8} với w ≥ k (đệm bằng bản sao câu đầu). Tránh đệm 7 câu giả khi chỉ có 1 câu hỏi.
- **Kết quả**: 1 agent: flex 244 q/s p50 5,9 ms = xếp hàng 240 q/s 5,9 ms; gom cố định 8: 105 q/s 12,9 ms. 3–8 agent: flex 186–270 q/s, p50 15,6–29,6 ms; xếp hàng 107–136 q/s, 28–74,5 ms; gom 8: 75–203 q/s, ~39 ms. Ghi SQLite: flex 9,8–13,8k hàng/s ở ≤4 agent, ~8k ở 6–8 agent (xếp hàng ~9–10k; gom 8 chỉ 6,4–10k).
- **Không kết luận được**: 2 agent. Xếp hàng vòng 1: 108 q/s, vòng 2: 390 q/s; flex ~106 q/s cả hai vòng. Độ trễ rơi vào các nấc 5/18/28/39 ms (card bị tiến trình khác chia thời gian), số tuyệt đối thấp hơn lượt đo `results_agents.json` (xếp hàng 4 agent 136 so ~200 q/s). Chỉ so các cột trong cùng lượt; cần đo lại trên card trống.
- **Giới hạn**: chưa có 16 agent; chưa thử chờ vài ms để gom đầy; chỉ 4 độ rộng cố định.


## Đo lại chỗ nghẽn sau nâng cấp lõi (2026-12-13)

Ở 16 triệu phần tử, `Session.run` mặc định còn 83–124 ms (trước khoảng 19–20 s); tắt kiểm lại 74–95 ms; tắt cả `stats` để giữ kết quả trên card 2,6–4,2 ms. Chỗ nghẽn chuyển từ bước kiểm lại sang phần tải kết quả về và thống kê trên CPU. Một lượt, trung vị 3 lần. Nguồn: `results/bottleneck.md`, `results/bottleneck_2026-12-13_after_core.json`.

## Tóm tắt kết quả ngay trên card (2026-12-13)

- **Vấn đề**: sau khi lõi nhận mảng bằng con trỏ, `Session.run` mặc định tốn thời gian chủ yếu ở việc tải cả kết quả về để tính min/max/tổng.
- **Nguyên lý**: tổng số thực phụ thuộc thứ tự cộng, nên card phải tái hiện cây cộng đôi của NumPy (khối tối đa 128 giá trị, 8 tổng con) bằng f64; máy chỉ gộp tổng khối theo cùng cây (khoảng 0,2 byte/phần tử phải tải). NumPy không cam kết thứ tự này nên có bước tự kiểm, lệch thì quay về cách cũ. Mã: `synbit/card_summary.py`; kiểm thử: `tests/test_card_summary.py`.
- **Kết quả** (RTX 4070, driver 610.88, NumPy 2.5.5, hạt giống 2026, trung vị 7 lần, `PYTHONPATH=. python bench/card_summary_bench.py`): 16 triệu i32 70→15 ms, f32 102→16 ms; 1 triệu f32 5,4→1,3 ms; câu trả lời giống hệt từng bit. Nguồn: `results/card_summary.md`, `results/card_summary.json`.
- **Âm tính**: từ 16 nghìn phần tử trở xuống tải về nhanh hơn, nên ngưỡng là 131.072. Số thực có vô cực/NaN, hoặc min/max bằng 0 với cả hai dấu, vẫn tải về.
- **Còn lại**: khoảng 14 ms ở 16 triệu là chép đầu vào cho bước kiểm lại trên CPU (cProfile).

## Lọc theo cột kèm tìm vector (SynVec, 2026-12-13)

Nguồn: `H:\SynVec\filtered.py`, số liệu `H:\SynVec\results_filtered.json`, giải thích `H:\SynVec\GHI_VA_TIM_VECTOR.md`.

**Phương pháp.** 1M vector Cohere 768 chiều, 8 bit; RTX 4070 12 GB dùng chung với agent khác (số tuyệt đối nhiễu); Windows 11 26300, driver 610.88, Python 3.14.5, NumPy 2.5.5. 4 cột số nguyên tổng hợp, hạt giống 2026: `loai` 0–31 (Zipf ~1/(k+1)), `nam` 2000–2025 đều, `chu` 0–999 đều, `xa` = 0 ở các hàng nằm trong top-100 láng giềng của bất kỳ câu hỏi nào (đối kháng cho lọc sau). Bộ lọc = hội các khoảng. 8 bộ lọc × 32 câu × 3 lượt, p50. Chạy: `cd H:\SynVec; python filtered.py`.

**Ba cách.** post (tìm không lọc, bỏ hàng không thoả, nới ứng viên đến khi đủ 50, tối đa số nhóm = 15.625); pre (nhân `keep` đặt điểm -2147483647 cho hàng không thoả, rồi lấy 50 ứng viên, kiểm trên cột máy, xếp lại float32); part (cột vector + 4 cột riêng cho từng `loai` trên card, truy vấn `loai = x` chỉ quét phần x).

**Kết quả (p50 ms; không lọc 2,42).** pre và part đúng từng mã so với NumPy ở mọi câu. pre 2,9–3,8 ms với bộ lọc ≥1.054 hàng thoả; part 0,61–1,75; post 3,4–4,6 với bộ lọc rộng (≥12%), 10,1 (0,78%), 14,5 và **chỉ 19/32 câu đúng** (0,1%, 1.054 hàng), 13,4 và **0/32 đúng** (36 hàng), p99 73 ms ở `xa = 1`. Dựng 32 phần: 0,124 s, 768.000.000 byte (một bản thứ hai của cột vector).

**Kết quả âm / giới hạn.** (1) Lọc sau không đúng khi bộ lọc hẹp vì ứng viên bị chặn bởi số nhóm. (2) pre chậm 38,6 ms (36 hàng thoả) và 49,1 ms (0 hàng) vì hàng bị loại cùng điểm sàn nên đồng hạng, bước lấy ứng viên gom gần hết hàng; nguyên nhân là suy luận, chưa kiểm bằng đo riêng; cách chữa chưa làm (chỉ mục theo giá trị cột, đếm hàng thoả trước). (3) Thời gian dựng danh sách hàng thoả trên máy cho post (2–5 ms) chưa tính vào cột post. (4) Cột độc lập với nội dung vector; chỉ khoảng số nguyên; chưa có ghi/sửa cột trong lúc tìm; một lượt đo; chưa so với Redis hay Milvus.

## Phân tầng dữ liệu nóng / ấm / lạnh: đo đọc SSD (SynVec, 2026-12-13)

Nguồn: `H:\SynVec\ssd_tier.py`, `H:\SynVec\results_ssd_tier.json`, giải thích `H:\SynVec\PHAN_TANG_DU_LIEU.md`.

**Phương pháp.** Tệp base.npy (1M × 768 float32, 3,07 GB, 3.072 byte/hàng) trên WD Blue SN570 1 TB NVMe (không DRAM riêng); Windows 11 26300; RAM 47,7 GB; Python 3.14.5. Đọc bằng CreateFile với NO_BUFFERING|RANDOM_ACCESS (bỏ bộ nhớ đệm trang), đọc theo sector 4 KB. 200 truy vấn × 50 hàng ngẫu nhiên không lặp, hạt giống 2026; kết quả đọc nguội kiểm khớp byte với mmap. Chạy: `cd H:\SynVec; python ssd_tier.py`.

**Kết quả.** Tuần tự 1,09 s cho 3,07 GB (2,8 GB/s). 50 hàng ngẫu nhiên, 1 luồng: p50 7,2 ms (p95 9,0; p99 10,8). 2/4/8 luồng: p50 13,1/28,6/57,1 ms, tổng ~140–152 truy vấn/s (không tăng theo số luồng). Từ RAM (mmap nóng): p50 0,20 ms (p99 0,45).

**Kết luận / giới hạn.** Xếp lại 50 ứng viên từ SSD (7 ms) gấp ~3 lần bước quét trên card (2,4 ms) và chặn thông lượng ~150 truy vấn/s so với ~700; nên giữ bản float32 ở RAM. Đọc ảnh cột 8 bit 768 MB từ SSD ước ~0,3 s (suy ra từ tốc độ tuần tự, chưa đo trực tiếp, chưa gồm tải lên card) so với dựng lại 5–21 s. Tổng ~150 truy vấn/s có thể do cách đọc đồng bộ của chương trình đo, chưa thử đọc không đồng bộ nhiều yêu cầu. Một ổ, một lượt, ổ dùng chung; chưa đo tải lên card, Linux, hay đối thủ.

## Go gọi thẳng lõi, giữ dữ liệu trên card (2026-12-13)

- **Thiết kế.** `go/core/` nạp `synbit_core` trong tiến trình (Windows: `syscall`, không cần cgo; nơi khác: `dlopen` qua cgo), dùng lại các cổng C sẵn có `synbit_request`, `synbit_run`, `synbit_vulkan_resident`; lõi Rust không đổi. Mảng đi bằng con trỏ, chỉ chương trình và tham số đơn đi bằng JSON. Khoá kernel của `Session` không dùng lại sau lần dựng hỏng. Nguồn: `go/core/`, [GO.md](GO.md).
- **Phương pháp.** `go run ./cmd/corebench` (xem GO.md), go1.27.5, RTX 4070 driver 610.88, i5-13600K, Windows 11; bảng 2^20 số i32, chỉ số `(i*7919) mod n`; 1 nhóm khởi động + 30 nhóm 20 lần gọi, lấy trung vị thời gian trung bình mỗi nhóm; 3 lượt; mọi đáp án so với Go. Tải máy lúc đo không theo dõi. Đồng hồ Windows nhảy cỡ 0,5 ms nên không đo từng lần gọi (bản đo đầu tiên cho trung vị 0 hoặc 520 µs, bỏ).
- **Kết quả và kết quả trái mong đợi.** Bảng trong GO.md. `Session` Vulkan nhanh hơn `Run` gửi lại bảng 2–5 lần, nhưng với 1–1.024 câu không nhanh hơn `synbit-server` CUDA qua HTTP (181–235 µs so với 159–196 µs); ở 16.384 câu nhanh hơn khoảng 2,3 lần. Giải thích (suy luận từ mã, chưa đo tách): mỗi vòng `Write`/`Run`/`Download` gửi và chờ card riêng. `Queue` thay `Run` (đo riêng bằng `go test -bench Session`, 5 lượt) không cải thiện rõ.
- **Giới hạn.** Chưa có phiên giữ dữ liệu CUDA; chưa đo trên máy tại biên thật.
- **Cập nhật cùng ngày.** Đã có phiên CUDA; số mới ở mục "CPU đa nhân, phiên CUDA và ảnh Docker" (thay kết luận "gọi thẳng không nhanh hơn máy chủ").
- **Container (kết quả âm, 2026-12-13).** Docker Desktop WSL2, RTX 4070, `--gpus all`, `go test ./core -run Gather`: `golang:1.22` (glibc) chạy được CUDA; `golang:1.22-alpine` (musl) không — không tìm thấy `libcuda.so.1`, thêm `LD_LIBRARY_PATH=/usr/lib64` và `gcompat` thì `CUDA error 100`. CPU trên Alpine đạt. `rust:alpine` mặc định bỏ `cdylib` (crt-static) mà vẫn `Finished`; cần `RUSTFLAGS="-C target-feature=-crt-static"`. Vulkan trên Alpine chưa thử. Chi tiết: [GO.md](GO.md).

## Ảnh chụp cột 8 bit và khởi động nguội (SynVec, 2026-12-13)

Nguồn: `H:\SynVec\snapshot_cold.py`, `H:\SynVec\results_cold_start.json`, giải thích `H:\SynVec\PHAN_TANG_DU_LIEU.md` mục 7.

**Phương pháp.** Như mục phân tầng SSD (WD SN570 NVMe, Windows 11 26300, RTX 4070 dùng chung, Python 3.14.5, NumPy 2.5.5). 1M × 768, 9.972 hàng xoá (1%, hạt giống 2026), 32 câu hỏi. Mỗi cách bật lại là một tiến trình Python mới (`subprocess`), đo từ lệnh chạy; 3 lần mỗi cách. Đọc không đệm (NO_BUFFERING) trừ biến thể `snapshot_buffered`. Tệp ảnh chụp: tiêu đề 4 KB (magic, phiên bản, n, dim, words, scale, seq, kích thước, CRC32 dữ liệu, CRC32 tiêu đề) + cột 8 bit cột-trước + bảng sống; ghi tệp tạm, fsync, đổi tên. Chạy: `cd H:\SynVec; python snapshot_cold.py --reps 3`.

**Kết quả.** Câu đầu tiên: dựng lại từ float32 7,9–8,3 s (đọc 1,34 + thang 0,5 + nén/tải 5,6–5,9); ảnh chụp không đệm 1,04–1,15 s (đọc 0,39–0,41, CRC 0,06–0,07, tải lên card 0,17); ảnh chụp qua bộ nhớ đệm 0,89–1,06 s. Ghi ảnh chụp 769.007.616 byte: 1,36 s. RAM float32 đầy đủ sau 2,2–2,8 s; trong lúc nạp nền, xếp lại từ SSD p50 ~33 ms (32–45 câu; đuôi tới 127–160 ms ở một lượt), sau đó 2,0–2,5 ms. Mọi câu giống hệt NumPy ở cả ba cách. Bốn tệp hỏng (lật byte ở cột, tiêu đề, bảng sống; cắt cụt 1 MiB) đều bị từ chối.

**Kết quả âm / giới hạn.** Độ trễ xếp lại từ SSD khi luồng nền đang nạp (33 ms) cao gấp ~4,5 lần đo riêng (7,2 ms) vì tranh ổ. Đuôi p95 24–31 ms của vài câu đầu sau dựng lại chưa rõ nguyên nhân. Chưa liên kết seq với nhật ký SQLite (chưa phát lại phần ghi sau ảnh chụp), chưa thử chụp khi đang ghi/tìm, nhiều namespace, Linux. Một ổ, card dùng chung nên số tuyệt đối nhiễu.

## Đo đối đầu SynVec và Redis 8 (1 triệu vector Cohere 768 chiều)
- Phương pháp: 32 câu hỏi, top 10, mỗi câu 3 lần; đáp án chuẩn là float32 chính xác trên CPU (seed 2026, cột lọc tổng hợp như mục "Lọc theo cột"). Máy: RTX 4070 dùng chung, i5-13600K, Windows 11 26300, driver 610.88, Python 3.14.5, NumPy 2.5.4, redis-py 8.2.0 (cần protocol=2). Redis 8.12.2 trong Docker Desktop, 16 luồng tìm kiếm, tắt lưu đĩa. Lệnh: `python redis_bench.py load|flat|synvec|hnsw`. Mã: H:/SynVec/redis_bench.py; số thô: H:/SynVec/results_redis.json; diễn giải: H:/SynVec/SO_VOI_REDIS.md.
- Kết quả (một client, không lọc): Redis FLAT 225 ms (đúng 1.0, dựng 44 s, +3.7 GB); Redis HNSW M=16 EF_C=200: ef50 2.0 ms/0.975, ef200 3.9 ms/0.997, dựng 669 s, +4.0 GB; SynVec 8 bit 2.6 ms/0.984. Thông lượng 16 client: HNSW 2175 q/s, FLAT 31 q/s; SynVec ~700 q/s (gộp lô). Nạp: Redis 33k hàng/s (không bền) vs SynVec ~8k hàng/s (SQLite bền).
- Kết quả âm: SynVec chậm 33–38 ms với lọc <50 hàng hoặc rỗng; độ đúng 0.647 khi lọc loại hàng xóm gần (xa=1); Redis HNSW 0.938 với lọc 2 cột.
- Phát hiện: sau ≥0.2 s im, thẻ đồ họa làm câu hỏi kế tiếp ~72 ms (30 lần chậm hơn); không phải do CPU ngủ (quay vòng vẫn 72 ms); gửi câu giữ nóng mỗi 0.05 s còn ~6 ms nhưng đuôi 90–120 ms. Bài học: tính đáp án chuẩn trước vòng đo, nếu không số đo nhiễu.
- Chưa giải thích: Redis FLAT độ đúng 0.969 (nam≥2013) và 0.0 (xa=1); không dùng để kết luận.

### Chữa ba điểm yếu SynVec sau đo đối đầu Redis (adaptive.py)
- Mã H:/SynVec/adaptive.py; số thô H:/SynVec/results_adaptive.json; chạy `python adaptive.py`. Cùng dữ liệu, máy và đáp án chính xác như mục đo đối đầu Redis; card dùng chung nên nhiễu.
- Lọc hẹp: mọi hàng không thoả cùng điểm thấp nhất nên chọn ứng viên nhặt gần hết các khối (35–59 ms). Ước lượng bằng mẫu cột 1/64 (≤4 hàng khớp) rồi lấy hàng khớp trên CPU và chấm float32: 4–8 ms, độ đúng 1.0.
- Độ đúng xa=1: 0.647 → 1.0 nhờ lấy thêm ứng viên khi top-10 nằm sát cuối danh sách (ngưỡng 0.5: 0.95; 0.25: 1.0; 0.1: 1.0 nhưng chậm hơn). Giá: không lọc 2.3 → ~3.5 ms, độ đúng 0.984 → 0.997.
- Giữ ấm card: card ở P8/210 MHz khi im; luồng nền quét mỗi 2–5 ms đưa độ trễ sau 1 s im từ 84 ms về ~5 ms, chiếm ~40% card. nvidia-smi -lmc bị từ chối (cần quản trị).
- Bẫy đo: tính đáp án chuẩn xen giữa các lượt đo làm card hạ xung nhịp và làm hỏng số đo; phải tính sau vòng đo và đánh thức card trước mỗi vòng.

## CPU đa nhân, phiên CUDA và ảnh Docker (2026-12-13)

Máy: RTX 4070 driver 610.88, i5-13600K (20 luồng), Windows 11; Docker 29.8.0 (Docker Desktop WSL2); go1.27.5.

### CPU chạy đa nhân, giữ kết quả từng bit
- **Nguyên tắc.** Chỉ chia luồng khi mọi lệnh đọc/ghi/nguyên tử trên mảng bị ghi dùng đúng r0 (số thứ tự luồng) và r0 không bao giờ bị gán: phân tích tĩnh, bảo thủ (`independent` trong `rust/src/cpu.rs`). Khi đó thứ tự luồng không quan sát được.
- **Lỗi giống hệt tuần tự.** Trước khi chia, chụp phần sẽ bị ghi; một luồng lỗi thì khôi phục và chạy lại tuần tự từ đó, nên thông báo lỗi và dữ liệu dở dang không đổi.
- **Không phạt việc nhỏ.** Chạy tuần tự theo khối gấp đôi; quá 1 ms mới mở nhân phụ.
- **Số đo** (trung vị 7 lần gọi `rust_core.run`, `SYNBIT_CPU_THREADS=1` so với mặc định, kết quả trùng nhau): vòng 200 bước × 200k luồng 1142 → 156 ms (7,3 lần); `a[i]=a[i]*3+1` × 16M 441 → 89 ms (4,9 lần); 1k luồng 0,069 → 0,075 ms; 100k luồng 3,23 → 3,39 ms. Một lượt. Kiểm: `tests/test_cpu_parallel.py`.
- **Kết quả âm / giới hạn.** 100k luồng nhẹ không lợi. Chương trình ghi theo chỉ số tính ra (đếm tần suất, sắp xếp) vẫn một nhân. Mở luồng mới mỗi lần gọi, chưa thử bể luồng.

### Phiên CUDA (giữ dữ liệu và kernel trên card)
- **Thiết kế.** `rust/src/gpu/session.rs`, cổng C `synbit_cuda_resident`, cùng giao thức JSON với Vulkan. Ngữ cảnh được đẩy/lấy ở mỗi lệnh (Go đổi luồng hệ điều hành tuỳ ý); khối đối số mỗi lần chạy đi qua vòng 64 ô bộ nhớ ghim bằng chép bất đồng bộ, nên xếp hàng không phải chờ.
- **Số đo** (`go run ./cmd/corebench`, phương pháp như mục Go ở trên, 3 lượt, lượt cuối card rảnh 0%): bảng trong [GO.md](GO.md). `Session` CUDA 52–79 µs cho 1 câu, so với `synbit-server` qua HTTP 168–246 µs và `Session` Vulkan 189–262 µs. Lượt đầu tiên bị bỏ vì card đang bận 31% (279/177/236 µs).
- **Lỗi tìm ra khi làm.** Lớp bọc Go ghi nhớ khoá kernel cả khi lần chạy đầu có 0 luồng (lõi chưa dựng kernel), nên lần sau báo "unknown kernel"; ảnh hưởng cả phiên Vulkan cũ. Đã sửa, có `TestSessionEmptyRunAndMisuse`.

### Đóng gói Docker
- **Thiết kế.** Dựng hai chặng (`rust:1-bookworm` → `debian:bookworm-slim` + python3-numpy), ảnh 256 MB, người dùng thường (uid 10001), driver NVIDIA do `--gpus all` cấp. Chọn Debian vì musl không dùng được driver NVIDIA (mục Container ở trên).
- **Kiểm chứng.** `SYNBIT_DOCKER_IMAGE=synbit:local python -m unittest tests.test_docker`; CUDA và CPU trong ảnh trả cùng đáp án; `go test ./...` với cgo và `-race` đạt trong container có card. Chưa đo tốc độ trong container; chưa thử máy Linux thật, ARM, AMD/Intel.

### Kiểm tra độc lập (2026-12-13): 5 lỗi mà bộ kiểm của người viết không bắt được
- **Phương pháp.** Một phiên kiểm riêng chỉ đọc: fuzz CPU 420 s (6.165 ca, 3.567 ca độc lập, 936 ca đối chiếu `cpu_ref`), 1.553 kịch bản / 124.240 thao tác so CUDA với Vulkan khi chạy ngay, stress 8 luồng chung một phiên.
- **Tìm ra và đã sửa.** (1) Cửa C `synbit_run` không từ chối mảng chồng nhau, nên từ Node, CPU đa nhân cho khác một nhân ở ~196.000/200.000 phần tử. (2) Phiên CUDA chờ ngầm khi nới mảng, báo lỗi xếp hàng nhầm lệnh (khác Vulkan); nay giải phóng bộ nhớ trễ. (3) Go dùng mảng của phiên khác mà không báo, trả số sai. (4) Luồng phụ không kế thừa chế độ số thực của luồng gọi (flush-to-zero); nay chế độ khác mặc định thì chạy một nhân. (5) Go gửi lại chương trình với khoá mới sau mỗi lần lỗi trước lần thành công đầu.
- **Bài học.** So hai phiên chỉ bằng lệnh chạy ngay không thấy khác biệt nằm ở lệnh xếp hàng; điều kiện "không chồng nhau" ghi trong chú thích phải được kiểm ở cửa vào.

### Còn mở: bit của NaN khác nhau giữa CPU và card (synGraph báo, 2026-12-13)
- Số liệu của synGraph (chưa tự đo lại ở đây): 196 cặp × 6 phép, 78 từ lệch và cả 78 là NaN (0/0: CPU `ffc00000`, card `7fffffff`; 0/nan: CPU `7fc00000`, card `7fffffff`). Giá trị hữu hạn và vô cực giống từng bit.
- Hướng quyết định: không chấp nhận lệch (trái quy tắc bit-identical); chuẩn hoá NaN do phép tính sinh ra ở CPU và `cpu_ref` về `7fffffff` cho khớp card, nên đường GPU không chậm đi. **Chưa làm.** Trước khi làm phải đo riêng neg/abs/min/max, NaN đi qua đọc/ghi, và card Vulkan khác NVIDIA.

## Benchmarks Game: SynBit so với Rust và Go nhanh nhất (2026-12-14)
- **Phương pháp.** Một ảnh Docker chung (`bench/benchgame/Dockerfile`: Debian 12, rustc 1.100.1 `target-cpu=native`, go 1.27.5 `GOAMD64=v3`, Python 3.11.2, NumPy 1.24.2), Docker Desktop WSL2 nhân 6.6.87.2, 16/20 luồng i5-13600K, RTX 4070 driver 610.88. Rust/Go là chương trình nhanh nhất trên trang Benchmarks Game, không sửa (mandelbrot Rust #4/Go #4, spectral-norm Rust #6/Go #4, fannkuch-redux Rust #6/Go #3; các bản Rust có SIMD viết tay). Đo cả tiến trình, kết quả ra /dev/null, trung vị 5 lần (1 lần nếu >20 s), giây CPU từ `wait4`. Đầu ra mỗi bên so với đầu ra của Rust. Lệnh: `bench/benchgame/run.py`, `bench/benchgame/hot.py`. Nguồn: `results/benchgame.md`, `results/benchgame.json`.
- **Kết quả (s): Rust / Go / SynBit card / SynBit đã chạy sẵn / SynBit CPU** (đủ 10 bài, 08:41–08:55). fannkuch-redux 12: 0,83 / 4,62 (16 nhân 1,81) / 0,52 / 0,27 / 244. fasta 25M: 0,50 / 0,80 / 0,34 / 0,14 / 2,6. k-nucleotide 25M: 0,62 / 1,04 / 0,64 / 0,42 / 11,8. mandelbrot 16000: 0,16 / 0,61 / 0,27 / 0,047 / 31,5. spectral-norm 5500: 0,14 / 0,27 / 0,30 / 0,046 / 6,0. revcomp 10M: 0,052 / 0,073 / 0,52 / 0,36 / 1,57. Chỉ Rust/Go: binary-trees 0,44 / 2,57; n-body 1,20 / 1,70; pidigits 0,45 / 0,44; regex-redux 0,50 / 1,11. Mở card trong WSL2 ~0,17 s. Máy còn vài nhân bận việc nền; lệch giữa 5 lần phần lớn vài phần trăm.
- **Giới hạn của phép so.** Card so với CPU; trên cùng CPU, bộ chạy thông dịch của SynBit chậm hơn Rust 5–290 lần (k-nucleotide có `atomic_add` chỉ chạy 1 nhân: giây CPU = giây thực). SynBit chỉ có f32 còn đề bài dùng f64: mandelbrot lệch 5.426/256 triệu điểm ảnh, spectral-norm 1.274224138 so với 1.274224153. Bốn bài còn lại trùng từng byte.
- **Nút thắt đo được.** Bài nặng đầu vào thua vì phần máy chủ chứ không vì card: k-nucleotide đọc/kiểm tệp bằng Python 368/548 ms; revcomp 171 ms đọc + 232 ms mở card và chép 100 MB, trong khi Rust xong cả bài 52 ms (`phases_ms` trong `results/benchgame.json`).
- **Cách viết đáng ghi.** fannkuch: không có mảng riêng cho mỗi luồng, nên hoán vị và bộ đếm nằm trong thanh ghi dưới dạng ô 4 bit của hai u32 (n ≤ 12 để n! vừa i32); 2^18 luồng, mỗi luồng một khối chỉ số. spectral-norm: cộng Kahan trong kernel, f32 cộng thường chỉ đúng 5 chữ số (1.274222710), Kahan đúng 7 mà thời gian không đổi.
- **Cách viết cho bài chuỗi.** fasta: bộ sinh số `x -> 3877x + 29573 mod 139968` đủ chu kỳ nên ký tự thứ n lấy từ một bảng 139968 phần tử, mỗi luồng ghi 4 byte độc lập. revcomp: vị trí byte vào suy ra từ vị trí byte ra (dòng đúng 60 chữ). k-nucleotide: mỗi luồng một đoạn 512 chữ, cửa sổ 2 bit/chữ; cặp đếm bằng `atomic_add` vào 4096 bảng con.
- **Không làm được (kết quả âm).** n-body (5 vật, 50 triệu bước nối tiếp, f64), binary-trees (cấp phát, đệ quy), regex-redux (biểu thức chính quy), pidigits (số lớn).
- **Bẫy khi đo.** Hàm phụ lấy kiểu tham số theo đối số truyền vào: gọi `put(x, i, 0)` với hằng `0` làm tham số thành i32 và báo lỗi "u32 / i32" ở dòng trong hàm phụ; phải viết `u32(0)`. Trên Git Bash, `docker run -v` cần `MSYS_NO_PATHCONV=1`.

- **Bẫy khi đo: máy không rảnh (2026-12-14).** Khoảng 12 tiến trình kiểm thử Node bị treo (dự án khác) chiếm chừng 9 trong 20 luồng của máy từ 12/12; `docker stats` không thấy vì chúng chạy trên Windows. Ảnh hưởng đo được trên bảng 3 bài đo lần đầu (trước → sau khi tắt, giây): Rust spectral-norm 0,40 → 0,14, fannkuch 1,45 → 0,83, mandelbrot 0,22 → 0,16; SynBit card 0,30 → 0,30, 0,67 → 0,52, 0,37 → 0,27. Nhiễu làm lợi cho bên chạy card và đã đảo một kết luận (spectral-norm). Bảng trên là số đo lại sau khi tắt. Trước khi đo phải xem tải của cả máy Windows, không chỉ của container. Nguồn: đo `Get-Process` 5 giây, `results/benchgame.md`.

## Bản thử dịch ra mã máy CPU: C + gcc, scalar và 8 làn AVX2 (2026-12-14)
- **Phương pháp.** `experiments/cpu_native/` (chưa gắn vào SynBit): bytecode -> C -> gcc 12.2 `-O3 -fno-tree-slp-vectorize -march=native -ffp-contract=off` + OpenMP, trong ảnh `synbit-benchgame`, i5-13600K/WSL2 16 luồng. Đo cả tiến trình (gồm gcc), trung vị 5 lần, `bench.py`; đối chiếu ngẫu nhiên `check.py --programs 150 --seed 1|2|3`. Nguồn: `experiments/cpu_native/README.md`, `experiments/cpu_native/results/cpu_native.json`.
- **Kết quả (s): Rust / scalar / vector / thông dịch.** mandelbrot 0,21 / 2,68 / 2,50 / 50,3; spectral-norm 0,29 / 1,68 / 1,47 / 9,5; fannkuch-12 1,26 / 6,20 / 71,6 / 348. Mã máy giống từng byte với SynBit trên card ở cả ba bài; 772 lượt ngẫu nhiên, 0 lệch.
- **Kết quả âm.** Dự đoán "JIT chậm 1,5–3 lần, thêm SIMD thì ngang Rust" không đạt: còn chậm 5–12 lần. Vector hoá chung (min-pc + mặt nạ) chỉ lợi 1,4–2,2 lần ở kernel đơn lẻ (một luồng), và chậm hơn scalar ~11 lần khi rẽ nhánh nhiều (fannkuch). Nguyên nhân khoảng cách chưa đo tách.
- **Bẫy.** gcc 12.2 `-O3` (bước SLP) dịch sai một số mã vector: seed 1, chương trình 108; `-O1`/`-O2`/`-O3 -fno-tree-slp-vectorize` đúng.
- **Đáp số sai thầm lặng của Vulkan trên CPU: nguyên nhân và cách chặn (2026-12-14).** lavapipe 22.3.6 cho fannkuch-12 sai, không báo lỗi. Nguyên nhân xác nhận bằng đo (vòng lặp đứng ở 65535) và bằng mã nguồn Mesa (`LP_MAX_TGSI_LOOP_ITERATIONS`, `loop_limiter`; có tới 24.3.4, hết từ 25.0.0): mỗi luồng chỉ được khoảng 65535 vòng cộng dồn. Lõi nay chạy thử vòng lặp 2^18 bước một lần cho mỗi tiến trình và thiết bị (RTX 4070 ~7,5 ms, lavapipe 25.0.7 ~23 ms); thiết bị cắt sớm bị từ chối với mọi chương trình có vòng lặp. Đã loại: đặt cờ phát hiện trong shader, vì trình dịch gấp bỏ cờ và các làn dùng chung bộ đếm. Giới hạn: không thấy thiết bị cắt sau 2^18. Nguồn: `rust/src/vulkan.rs`, `tests/test_vulkan_cpu_device.py`, `experiments/cpu_native/README.md`.
- **Đo lại.** Bảng scalar/vector ở trên đo khi máy còn tiến trình nền treo chiếm CPU (đã tắt sáng 2026-12-14); dùng số ở các mục ISPC dưới đây. Kiểu tốt nhất cho mỗi bài chậm hơn Rust 4–5 lần tính cả tiến trình.
- **ISPC 1.32.0 (Intel), phương pháp (2026-12-14).** `experiments/cpu_native/ispc.py`: dựng lại cấu trúc từ bytecode, tách giá trị chung/riêng theo làn, `--opt=disable-fma`, không fast-math. Mốc so: `hand.c` viết tay AVX2, cùng phép tính f32 và thứ tự, không kiểm tra an toàn. i5-13600K/WSL2; `kernel_bench.py` (9 lần, xen kẽ), `bench.py` (5 lần, cả tiến trình), `ablate.py` (7 lần). Máy có việc nền nhẹ. Số thô: `experiments/cpu_native/results/{kernels,cpu_native_ispc,ablate}.json`.
- **ISPC, kết quả.** Chỉ phần tính, một luồng (ms), viết tay / ispc8 / scalar: spectral-norm 4,8 / 7,0 / 53; mandelbrot 109 / 327 / 941; fannkuch-10 — / 202 / 175. Cả tiến trình, 16 luồng (s), Rust / scalar / ispc8: 0,17 / 0,93 / 0,85; 0,18 / 2,41 / 0,96; 0,91 / 3,73 / 6,10. Đối chiếu ngẫu nhiên seed 2, 3: 876 lượt, 284 lỗi, 0 lệch.
- **ISPC, tách nguyên nhân và kết quả âm.** Giới hạn vòng lặp tốn ~0 (325,3 so với 325,1 ms). Giữ giá trị của làn đã dừng là phần tốn lớn nhất: thêm vào bản viết tay thì 108 → 226 ms. Giả thuyết "các làn lệch nhịp vì mỗi luồng ôm 32 điểm ảnh" sai (mỗi luồng một điểm ảnh: 341 ms). ispc16 trên AVX2 luôn chậm hơn ispc8. Rẽ nhánh nhiều (fannkuch) thì ISPC chậm hơn scalar, nên phải chọn theo chương trình.
- **ISPC đưa vào SynBit (2026-12-14).** `synbit/ispc_cpu.py`, `ispc_translate.py`; chỉ chương trình có luồng độc lập, ≥1024 luồng; còn lại và mọi lượt lỗi chạy bằng bộ thông dịch Rust. ISPC 1.32.0, `-O3 --opt=disable-fma --cpu=haswell`, avx2-i32x8, i5-13600K, Windows 11 26300. 547 kiểm thử (3 bỏ qua) đạt với ISPC bật. Đối chiếu từng bit với bộ thông dịch: mọi phép số thực (đơn và nối đôi) trên 28 giá trị đặc biệt, 99.300 lượt dịch, 0 lệch; sau lần sửa cuối thêm 7.500 chương trình bytecode ngẫu nhiên (5 seed) và 3.000 chương trình mã nguồn (seed 41, 42), 0 lệch.
- **ISPC trong SynBit, tốc độ (2026-12-14, cả tiến trình trên Windows, gồm mở Python).** `bench/benchgame/synbit/*.py <cỡ> --backend cpu`, `SYNBIT_CPU_ISPC=0` so với `1`; giây, trung vị các lượt sau lượt đầu (mandelbrot, spectral-norm 5 lượt; fannkuch 2 lượt), lượt đầu trong ngoặc gồm lúc dịch. mandelbrot-4000: 2,02 → 0,30 (0,69); spectral-norm-5500: 10,31 → 0,71 (1,36); fannkuch-11: 62 → 1,8 (3,9). Đáp số trùng từng byte. Máy đang có tiến trình khác dùng khoảng 3–4/20 luồng, số fannkuch thông dịch dao động 40–62 s: chỉ đọc theo cỡ. Không so được với bảng Rust (đo trong Linux, cỡ khác).
- **Lỗi ISPC 1.32 đã gặp (kết quả âm, cả năm cho đáp số sai, treo hoặc sập mà không báo).** (1) `break` dưới điều kiện `uniform` bỏ luôn luồng đã `continue`; (2) vòng lặp mọi luồng đã `return` quay mãi; (3) biến `uniform` còn đổi sau khi luồng cuối rời vòng; (4) trong đoạn có mặt nạ (nhóm cuối không đủ 8) lệnh chọn `s != s ? ... : ...` sau `sqrt` bị bỏ, lộ mã NaN x86 `ffc00000` (mã máy: nhóm đủ có `vcmpnleps`+`vblendvps`, nhóm cuối chỉ còn `vsqrtps`); tránh bằng thử NaN trên bit nguyên; (5) chỉ số `u32` liên tiếp được tải thành một vectơ từ địa chỉ làn đầu kể cả làn bị che, `0xFFFFFFFF` hiểu thành 4 tỷ và đọc ngoài vùng nhớ; tránh bằng ép `int32`, và giới hạn mảng 2^29 phần tử vì địa chỉ 32 bit. Nguồn: chú thích trong `ispc_translate.py`, `tests/test_ispc_cpu.py`.
- **NaN và backend auto (2026-12-14).** NaN của + − × ÷ nay là `7fffffff` trên CPU/cpu_ref/CUDA/Vulkan/ISPC (thay mục "còn mở" về NaN); SQRT giữ `7fc00000`. Thêm backend `auto` (`rust/src/auto.rs`): kết quả âm — ngoại suy thời gian card theo cỡ việc đẩy nhầm việc lớn sang CPU. Phiên CUDA từ chối cấp phát khi card còn trống <1/16. Chưa có số đo tốc độ sạch (card bận).

## CSDL vector SynVec hoàn chỉnh: gộp câu nhiều agent, chịu lỗi (2026-12-14)
- **Nguồn.** Mã `H:/SynVec/synvec/`, mô tả `H:/SynVec/CSDL.md`, kiểm thử `H:/SynVec/tests/` (54; CPU bỏ qua 2), số thô `H:/SynVec/results_db.json`, `H:/SynVec/results_db_agents.json`.
- **Phương pháp.** RTX 4070 12 GB driver 610.88 (dùng chung), i5-13600K, Windows 11 26300, Python 3.14.5, NumPy 2.5.4; 1M vector Cohere 768 chiều, 32 câu, top 10, cột lọc tổng hợp seed 2026. `python bench_agents.py --root <tạm> --seconds 5` (1–16 agent, 9 bộ lọc trộn, so từng câu trả lời với lúc hỏi một mình; "có ghi" ~930 hàng/s ghi rồi xoá) và `python bench_db.py --root <tạm>`. Mỗi ô agent là một lượt 5 s: sai số ước chừng ±15%, chưa lặp nhiều lần.
- **Nguyên tắc gộp câu (flat combining).** Không có luồng điều phối, không chờ đủ lô: luồng nào thấy rảnh thì dẫn, lấy tối đa 8 việc đang chờ, mỗi đoạn quét một lần với bộ lọc/k/c riêng. Kết quả giống hệt hỏi từng câu.
- **Kết quả.** 16 agent: thư viện 235→510 câu/s (p50 67→31 ms), HTTP 191→511 (80→30), HTTP có ghi 178→377 (89→41); 1 agent không đổi; 0 câu sai. Một người: p50 3,3 ms, recall@10 0,9969; nạp 24k hàng/s; mở từ ảnh chụp 1,4 s, dựng lại 22 s; đoạn chép tạm 349 ms; CPU 830 ms.
- **Kết quả âm / bài học.** (1) Bản gộp đầu tiên lấy ứng viên riêng từng câu nên gần như không lợi (16 agent 182→204 câu/s); phải gộp cả bước chọn ngưỡng và gom hàng trên card. (2) Chấm lại bằng BLAS không giống từng bit: vector trùng nhau lệch 1 ulp theo vị trí hàng, thứ tự (điểm, id) đổi theo cách chia đoạn. (3) Sửa bằng `np.cumsum` theo hàng thì đúng nhưng chậm, kéo thông lượng gộp từ ~510 xuống ~360 câu/s (16 agent); chuyển vị rồi `np.add.reduce` theo cụm 32 hàng cho đúng từng bit cùng thứ tự và nhanh hơn 4–6 lần (800×768: 4,8→0,8 ms). NumPy cộng theo cặp khi chỉ còn 1 cột, nên bộ đệm luôn ≥ 2 cột.
- **Chịu lỗi (phiên kiểm độc lập tìm, đã sửa, giữ trong `tests/test_faults.py`).** Thông số tạo sai làm máy chủ không khởi động; tên khác hoa/thường dùng chung thư mục trên NTFS; lỗi giữa lúc đổi chỉ mục để lại chỉ mục thiếu (nay đánh dấu stale rồi dựng lại); bị giết giữa tạo/khôi phục; xoá khi bản sao đang đọc.
- **Bẫy Windows.** Đổi tên thư mục hoặc tệp vừa ghi đôi lúc bị `PermissionError` (đo: 5/1500 lần `os.replace` tệp 1 MiB, chờ lâu nhất 7 ms; nhiều khả năng do phần mềm quét, chưa xác định tiến trình giữ). Cách xử lý: dựng bằng đổi tên tệp `data.new`→`data.db` thay vì đổi tên thư mục, và thử lại tối đa 2 s.
- **Giới hạn so với Milvus/Qdrant/Redis/MongoDB.** Một máy, ≤1024 chiều, cột chỉ int32, id số nguyên, không chỉ mục đồ thị, không phân mảnh/tự chuyển máy. Chỉ Redis được đo đối đầu (mục trên); ba hệ kia mới so theo tài liệu.
- **Vòng kiểm độc lập thứ hai (2026-12-14).** Gộp câu và chấm lại điểm đạt (15.276 câu đối chiếu từng bit, 0 sai; `exact_dot` 16.835 hàng, 0 bit lệch); tìm thêm 2 lỗi nặng ở đường dọn khi mở (bộ duy nhất của dự án) và lô rỗng qua thư viện, cùng vài lỗi nhỏ; đã sửa, kiểm thử giữ trong `tests/test_faults.py`. Bài học: kiểm thử "bị giết giữa chừng" phải có cả trường hợp không còn bộ anh em.
- **Kết quả âm: GIL.** 12 luồng cùng tiến trình hỏi liên tục một bộ rỗng làm ghi 100 hàng mất 10 s (card) / 1,6 s (CPU), do SQLite nhả/lấy lại khoá chung của Python theo từng hàng trong khi các luồng hỏi chiếm CPU. Bộ 1000 hàng: ghi 1000 hàng 0,032 s (~1.400 câu/s cùng lúc). Đo bằng kịch bản tạm ngoài kho mã (16 chiều, `segment_rows=65536`, một lượt), chưa đo qua HTTP.

## SynVec: các lượt gộp câu chạy gối nhau, trần lượt 16 (2026-12-15)
- **Nguồn.** `H:/SynVec/synvec/collection.py` (`_finish`), `kernels.py` (`WIDTHS`, `DEFAULT_BATCH`), `tests/test_batch.py`; đo bằng `bench_agents.py`, `bench_batch.py`; số thô `results_db_agents.json`, `results_batch_overlap.json`, `results_batch_width.json`.
- **Phương pháp.** RTX 4070, i5-13600K, Windows 11 26300, Python 3.14.5, NumPy 2.5.4; 1M vector Cohere 768 chiều, top 10, 9 bộ lọc trộn. Cũ/mới: ba lượt xen kẽ, mỗi lượt một tiến trình riêng (kịch bản tạm giữ bản mã cũ, không lưu trong kho), lấy trung vị, so dấu kết quả từng bit. Trần 8/16: đổi xen kẽ trong cùng tiến trình, 5 lượt × 3 s. Số đo lúc phiên khác đang chạy benchmark thấp hơn rõ nên đã bỏ, đo lại lúc máy rảnh.
- **Nguyên tắc.** ctypes nhả GIL khi chờ card, nên phần Python sau khi quét (gộp ứng viên, chốt) của lượt N chạy ở luồng người hỏi, ngoài khoá, cùng lúc card quét lượt N+1. Giữ tham chiếu mảng cột lúc quét để đáp án vẫn đúng thời điểm quét. Phân rã trước khi làm (16 agent, chu kỳ 7,0 ms): chờ card 3,3; xếp việc ~1,5; gộp 0,94; chốt 0,5 ms.
- **Kết quả.** Cùng `max_batch` 8, câu/s cũ → mới: 1 agent 282→283; 8: 799→969; 16: 1206→1493; 32: 1173→1406 (+14–24% từ 8 đến 32 agent), đáp án trùng từng bit. So với hỏi từng câu ở 16 agent: thư viện 389→1435, HTTP 366→1217, HTTP có ghi 302→935; 0 câu sai.
- **Trần 16.** `search_many` 256 câu: 1427→1746 câu/s; 16 agent 1452→1335, 24: 1047→994 (8 tốt hơn); 32: 904→1091, 64: 1047→1120. Mặc định giữ 8, 16 là tuỳ chọn.
- **Kết quả âm.** (1) Lượt 32 câu: chờ card 10,9 ms so với 4,9 ms ở 16, không lợi. (2) Gộp ứng viên lười (lấy `ask.c` trước, thiếu thì gộp lại) chậm hơn và nhiễu hơn, đã bỏ. (3) Một người gọi `search_many` một mình không gối lượt. (4) "CPU lượt 16 chậm hơn 8" (49 so với 39 ms/câu) không lặp lại được (lần đo sau 35,5 so với 38,6): không kết luận.
- **Kiểm độc lập (cùng nhà cung cấp mô hình).** Đạt: 145 kiểm thử (bỏ qua 5 khi có card); đối chiếu từng bit max_batch 1..16 × CPU/card/chép tạm, 0 lệch; 113 kịch bản ghi/xoá/dọn/đóng chen giữa quét và chốt, 0 lỗi (cài lỗi đọc cột hiện tại thì 26/49 kịch bản đỏ); 20 luồng đọc kèm ghi 40 s × 6 cấu hình, ~36.000 câu, 0 sai.

## SynVec tìm theo văn bản: mô hình tạo vector và xếp hạng lại cùng card (2026-12-14)
- **Nguồn.** `H:/SynVec/synvec/models.py`, `text.py`; kiểm thử `H:/SynVec/tests/test_text.py` (mô hình giả), `test_models.py` (mô hình thật); đo `H:/SynVec/bench_models.py` → `H:/SynVec/results_models.json`; mô tả `H:/SynVec/CSDL.md` mục 9. 70 kiểm thử đạt 70/70 khi có mô hình thật.
- **Phương pháp.** RTX 4070 12 GB driver 610.88 (dùng chung, ứng dụng khác giữ ~3,5 GB), Windows 11 26300, Python 3.14.5, torch 2.14.1+cu130, transformers 5.27.1, numpy 2.5.4. Mô hình: `intfloat/multilingual-e5-base` @ `d128750597153bb5987e10b1c3493a34e5a4502a` (768 chiều, gộp trung bình), `BAAI/bge-reranker-v2-m3` @ `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`; `max_length` 512. Ngữ liệu: 138 đoạn từ `H:/SynVec/*.md` (đổi khi tài liệu đổi), 69 câu hỏi = 8 từ đầu của đoạn, 50 ứng viên, 16 agent. Lệnh: `.venv/Scripts/python bench_models.py H:/SynVec-models`. Hai lượt; không có seed (đầu vào tất định).
- **Nguyên tắc.** Gộp lô mô hình dùng lại flat combining của gộp câu (không chờ đủ lô). Vì gộp lô và float16 làm đổi bit nên đều là tuỳ chọn lúc chạy, mặc định `batch=1`, float32. Bộ sưu tập ghi dấu mô hình (tệp + cách gộp + tiền tố đoạn + độ dài) để không trộn vector của hai mô hình; `dtype` không nằm trong dấu.
- **Tính tất định (96 đoạn/cặp, so với chạy từng câu).** Chạy lại `batch=1`: 0 khác. float32 lô 2/8/32: vector khác 96/96 (tối đa 5e-7), điểm xếp hạng khác 79–84/96 (tối đa 1,8e-5). float16: vector khác 53–93/96 (tối đa 7e-4), điểm khác 34–40/96 (tối đa 0,012). Chưa tách nguyên nhân giữa đệm cho bằng độ dài và kích thước lô.
- **Thời gian.** Một câu (float32): tách token 0,23 ms, mô hình 6,3 ms, chép về CPU 0,07 ms, tìm vector 1,7 ms, đọc văn bản 0,2 ms; trọn vẹn 7–8 ms. Xếp hạng lại 50 đoạn: 0,63–0,66 s (mô hình ~0,6 s, chép về 4 ms). Nạp: 129–160 → 477–494 đoạn/s (lô 1 → 32); float16 → 1330–1400. 16 agent không xếp hạng: 116–120 → 571–650 câu/s (lô 1 → 8); có xếp hạng: 1,4 → 2,3 (float32), 1,7–1,8 → 5,7–6,0 (float16). Đỉnh bộ nhớ card 4,1–4,3 GB (float32), 2,1 GB (float16; đo lại sau khi sửa lỗi không giải phóng mô hình, `results_models.json`; số 3,4 GB cũ là sai). Hai lượt lệch nhau tới ~40% ở một số ô: chỉ nên đọc theo cỡ.
- **Hệ quả cho "tất cả trên card".** Vector câu hỏi vẫn qua CPU; phần chép này ~1% thời gian, nên truyền thẳng card→card chưa đáng làm. Nút thắt là chính mô hình xếp hạng lại.
- **Kết quả âm / bẫy.** (1) Tệp `kernels.py` ở gốc SynBit che gói `kernels` của Hugging Face mà transformers cần (`ImportError: CUDAProperties`), do thư mục SynBit được chèn vào đầu `sys.path`; nay thêm vào cuối (`synvec/paths.py`, `synvec_paths.py`, `experiments/quant_1m/speed.py`). (2) Python của venv trên Windows là tiến trình vỏ: bài kiểm "bị giết giữa chừng" chỉ giết vỏ, tiến trình thật còn giữ khoá; nay tiến trình con tự báo PID. (3) Bản đo đầu bấm giờ xếp hạng lại bằng một lô 50 cặp, không phải cách chạy mặc định; lô đó (float32, 1,07 s) còn chậm hơn chạy từng cặp. (4) `batch=32` không hơn `batch=8` khi hỏi đồng thời.
- **Chưa làm.** Chưa so với dịch vụ nhúng ngoài hay Milvus/Qdrant có mô hình. Chất lượng và thời gian theo số ứng viên: xem mục dưới.

## SynVec: độ đúng tìm kiếm tiếng Việt và giá của xếp hạng lại (2026-12-14)
- **Nguồn.** `H:/SynVec/eval_vi.py` (chế độ mặc định chấm độ đúng, `--speed` đo thời gian); số thô `H:/SynVec/results_eval_vi.json`, `results_eval_vi_speed.json`; mô tả `H:/SynVec/CSDL.md` mục 9. Máy, phiên bản và hai mô hình như mục trên, thêm pyarrow 26.0.1.
- **Dữ liệu.** (1) `GreenNode/zalo-ai-legal-text-retrieval-vn` @ `12d76d4d04b94ceada970fcfbe7fec20bfa97389` (MIT): 61.425 điều luật, 788 câu (793 cặp đúng); 10.870 điều dài quá 512 token bị cắt; 1.433 điều trùng chữ với điều khác. (2) `taidng/UIT-ViQuAD2.0` @ `406f09a45cc106a8f7b7fd0c25078883fe58cb1f` (thẻ dữ liệu không ghi giấy phép; chỉ dùng đo, không phát hành lại): kho = đoạn văn phân biệt của cả ba tập (tiêu đề + đoạn, 5.317), 1.000 câu có đáp án của tập kiểm định; 43 đoạn bị cắt. SHA-256 tệp tải về đã đối chiếu với mã LFS của Hugging Face.
- **Phương pháp.** Ghi kho qua SynVec, hỏi qua `TextSearch`; chỉ mục int8 được đối chiếu với tích vô hướng float32 đầy đủ. Điểm xếp hạng lại tính một lần cho 100 đoạn đầu (lô 8), thứ tự ở 10/20/50/100 suy ra từ cùng điểm đó; đường sản phẩm (lô 1) so lại trên 30 câu. Thước đo: recall@1/5/10, MRR@10, nDCG@10; sai số 95% của mức tăng recall@1 tính theo cặp từng câu. Thứ tự câu: `numpy.random.default_rng(42)`. Lệnh: `.venv/Scripts/python -I -X utf8 eval_vi.py H:/SynVec-models H:/SynVec-data [--speed]`.
- **Độ đúng (recall@1 / @5 / @10, %).** ViQuAD: vector 64,6/86,0/91,0; xếp lại 10: 82,1/90,6/91,0; 20: 82,9/92,2/93,1; 50: 85,3/95,1/96,4; 100: 86,1/96,1/97,2. Zalo: vector 43,4/68,9/77,2; 10: 56,5/75,3/77,2; 20: 58,9/80,3/84,7; 50: 60,2/84,6/90,2; 100: 60,4/84,2/90,6. Mức tăng recall@1: ViQuAD +17,5 đến +21,5 (±2,7–2,9), Zalo +13,1 đến +17,0 (±3,1–3,3). nDCG@10 (vector → xếp lại 50): 0,781 → 0,915 và 0,598 → 0,755.
- **float16 và chỉ mục.** float16 (lô 8) cho mọi thước đo giống float32 tới 4 chữ số trên cả hai bộ, dù điểm từng cặp lệch tới ~0,012. Chỉ mục int8 + chấm lại: trùng 99,98–100% trong 100 đầu, thước đo y hệt tính đầy đủ.
- **Đối chiếu ngoài.** Dựng `VieQuADRetrieval` như MTEB 1.38.41 (đoạn văn và câu trả lời đều là tài liệu đúng, 2.048 câu, 2.490 tài liệu): nDCG@10 0,5765, recall@1 0,3252, recall@10 0,6255, MRR@10 0,7509; công bố cho `multilingual-e5-base`: 0,57648 / 0,3252 / 0,62549 / 0,750884 (embeddings-benchmark/results, thư mục `d13f1b27baf31030b7fd040960d60d909913633f`). Xác nhận tiền tố, cách gộp và đường tìm. Chưa có số công bố để đối chiếu cho bộ Zalo và cho xếp hạng lại.
- **Thời gian một câu có xếp hạng lại (ms, p50 của 30 câu, hai lượt, khoảng gộp hai bộ; k = 10).** Ứng viên 10/20/50/100: float32 lô 1 (mặc định) 240–260 / 460–520 / 1170–1940 / 2310–2670; float32 lô 8 160–290 / 300–440 / 680–1070 / 1330–2070; float16 lô 1 220–250 / 470–500 / 1120–1210 / 2030–2320; float16 lô 8 74–100 / 110–160 / 250–350 / 450–640. Máy dùng chung card; CPU đang bận ~50% lúc đo.
- **Kết luận.** Xếp hạng lại đáng chờ; 50 ứng viên gần đạt trần (100 tốn gấp đôi, recall@1 chỉ hơn 0,2–0,8 điểm). float16 kèm lô 8 ở 20–100 ứng viên nhanh hơn mặc định khoảng 3–5 lần mà độ đúng không đổi; chỉ float16 thì gần như không nhanh hơn. Vẫn là tuỳ chọn lúc chạy vì đổi bit.
- **Kết quả âm / bẫy.** (1) Đường sản phẩm khác thứ tự ở 1/30 câu Zalo: hai điều luật trùng chữ, lô 1 cho điểm bằng nhau (xếp theo id), lô 8 đệm khác độ dài nên lệch và đổi chỗ; cùng tập kết quả. (2) Bộ nhớ riêng của tiến trình trên Windows tính cả cấp phát card: nạp hai mô hình float32 ~6,3 GB; ghi kho lô 32 đẩy tiến trình tới 14,2 GB và bị công cụ canh (trần 12 GB) giết; lô 8 + trả bộ đệm sau mỗi 1.000 đoạn giữ đỉnh ~9 GB. (3) Mô hình đã `del` không được giải phóng vì mô hình ↔ hàng đợi gộp trỏ vòng nhau; phải `gc.collect()` trước `empty_cache()` (`bench_models.release`). Lỗi này làm số bộ nhớ card float16 của mục trên bị sai. (4) Lượt đo thời gian đầu ngay sau khi ghi 61 nghìn đoạn cho số vọt tới 1,4 s ở 10 ứng viên (thật ~0,26 s); phải chạy nóng và đo hai lượt.
- **Hạn chế.** Câu hỏi ViQuAD viết khi đang nhìn đoạn văn (dễ hơn thực tế); Zalo chỉ tính điều được đánh dấu; mỗi cấu hình độ đúng chạy một lần; chưa thử chia đoạn, mô hình xếp hạng nhỏ hơn, hay mô hình tiếng Việt riêng.

## Nhân ma trận chia ô: kết quả âm, và ba việc nhỏ đã làm (2026-12-14)

- **Âm tính có giá trị** (`experiments/matmul_shared/try2x2.py`, `results/matmul_gap.md` mục cập nhật). Cài thử lõi nhân ma trận chia ô 32×32 qua vùng nhớ dùng chung (mỗi luồng 2×2 ô, kẹp chỉ số cho kích thước lẻ, khởi tạo tổng bằng `-0.0` để giữ dấu của tích bằng 0) và nối vào `ndarray.matmul`. Kết quả giống từng bit với lõi cũ (CUDA, Vulkan, `float32` có NaN/inf/±0), nhưng **không nhanh hơn** lõi mặc định mỗi luồng khối 4×4 (1024²: 0,83 so 0,85 ms; 2048²: 5,68 so 4,95 ms). Đã gỡ khỏi đường mặc định. Bài học: ước lượng "SynBit thua 3 lần" lấy từ lõi mỗi luồng một ô đã lỗi thời khi lõi 4×4 vào mặc định (0,85/4,95 ms so với CUDA viết tay 0,83/6,52 ms). Khi trích số cho bài báo phải ghi rõ đường chạy đo.
- **Chi phí mỗi lần gọi nhỏ** giảm khoảng một nửa (`results/dispatch.md`): nhớ kết quả giải mã mã lệnh và phần dựng mã gộp theo hình dạng đồ thị. CUDA `verify=False` 1.024 phần tử 0,67 → 0,33 ms. Cách tìm: `cProfile` 300 lượt (dựng mã ~40% phía Python).
- **JS/TS có vùng nhớ dùng chung và `barrier()`** (`node/parser.ts`, `node/desugar.ts`, `docs/NODE.md`): mã lệnh sinh ra trùng từng lệnh với bản Python, kết quả giống hệt trên CPU/CUDA/Vulkan (`node/tests/test_node.ts`). Sau đó thêm `do…while` (cờ lượt đầu, `continue` vẫn tới điều kiện), `switch` (thành chuỗi `if`/`else`; báo lỗi khi rơi xuyên nhóm hoặc `break` lồng) và `**` (gọi `pow`, chỉ số thực f32) — `node/parser.ts`, kiểm thử `node/tests/test_node.ts` trên CPU/CUDA/Vulkan. Số nguyên chia bằng `idiv`.
- **Nâng giới hạn thanh ghi 64 → 256 (định dạng v6) và mỗi luồng khối 7×7** (`tests/test_registers_v6.py`, `experiments/matmul_shared/bigger_tiles.py`, `tile_size_ab.py`, `experiments/regs_v6/interp_regs_ab.py`). Trường thanh ghi của lệnh vốn đã 8 bit nên 256 mã hoá được; chỉ cần đổi giới hạn kiểm tra và nhãn phiên bản. Quy tắc: chương trình vừa trong 64 thanh ghi vẫn ghi đúng các phiên bản cũ, từng byte không đổi; chỉ chương trình cần 65–256 mới ghi phiên bản 6 (cùng phần đầu như v5). Ảnh mang nhãn thấp hơn 6 mà khai báo hơn 64 thanh ghi bị từ chối. Trình biên dịch Python và Rust vẫn gộp thanh ghi khi quá 64 rồi mới chấp nhận tới 256, và kiểm thử so từng từ mã lệnh hai bên. Kiểm thử mới: 100 và 255 giá trị sống cùng lúc (đúng 256 thanh ghi), vòng lặp giữ 90 giá trị, lỗi biên và hết ngân sách vòng lặp, chạy 7 đường (Python, CPU, CUDA, Vulkan, phiên dịch, CUDA C, thông dịch) cho kết quả giống hệt. Bộ thông dịch CUDA mảng `r[256]` thay `r[64]`: 8,5 so 8,6 ms (4 triệu luồng, vòng 64 bước), không đổi. Kết quả nhân ma trận (CUDA, RTX 4070, 610.88, hạt giống 2026, kernel trần, giống từng bit với 4×4): 1024² 0,865 → 0,545 ms (TILE=7, 97 thanh ghi); 2048² 5,35 → 3,48; 4096² 44,1 → 32,0 (TILE=8, 118 thanh ghi: 30,2). TILE=5 62 thanh ghi, TILE=6 78. Qua đường `@` (gồm tải kết quả, xen kẽ 3 vòng, trung vị 9 lần): CUDA 1024 2,29 → 1,99, 2048 10,33 → 8,40, 3000 28,2 → 25,1 ms; Vulkan ngang hoặc hơi nhanh (3000: 61,0 → 53,7), không tệ hơn đáng kể ở mọi cỡ đo. Chọn TILE=7. Cũng vượt CUDA viết tay chia ô 16×16 (6,5 ms ở 2048²). Rủi ro chưa đo: card có ít thanh ghi hơn (iGPU/AMD) có thể chạy ít luồng cùng lúc hơn với 97 thanh ghi. Trước đó (âm tính, đã thay): 6×6 và 8×8 không dịch được vì 4×4 dùng 63/64 thanh ghi, 5×5 chỉ nhanh không ổn định.

## Chuyển dữ liệu giữa các khối thuật toán: bỏ chép khỏi card (2026-12-14)

- **Phát hiện.** `synbit.array` sắp xếp (`sort`, `argsort`, `unique`) gọi `synbit.tables` qua NumPy (`synbit/array.py`, `_tabled`): dữ liệu đang ở trên card bị tải về, tải lên cho `tables`, tải kết quả về, rồi mới đưa lại vào phiên. Đã sửa (`unique` sắp xếp qua `sort` nên cũng được), xem mục dưới.
- **Số đo** (`python experiments/interop_card/sort_transfer.py`; RTX 4070, driver 610.88, i5-13600K, card đang dùng chung; 16.777.216 số `i32`, hạt giống 2026, 5 lượt sau 1 lượt làm nóng). Qua `synbit.array`: 67 MB lên, 134 MB xuống trong lời gọi sắp xếp (chưa gồm lần đưa kết quả lại lên card khi kernel sau dùng), trung vị 128–138 ms. `synbit.tables` trên mảng đã ở card: 0 MB, 70–71 ms. Hai bên đo đến khi sắp xếp xong, không đọc kết quả của `tables`.
- **Giao thức mạng và ngôn ngữ.** Chưa có số đo mới cho HTTP; kết luận cũ còn nguyên (`results/transport_split.md`). Khoảng trống chức năng lúc khảo sát: sắp xếp/gom nhóm/ghép bảng chỉ gọi được từ Python, Node chưa có phiên giữ dữ liệu cho CUDA (cả hai đã làm, xem mục dưới); `synbit-server` chạy một chương trình và một bảng cho mỗi tiến trình.

### Sắp xếp qua `synbit.array` không còn chép khỏi card

- **Cách làm** (`synbit/card_order.py`, `synbit/array.py` `_tabled`). Phiên và khối bảng dùng chung ngữ cảnh chính của card CUDA nên đưa thẳng vùng nhớ của phiên cho kernel bảng, không chép. Kết quả ghi vào vùng nhớ lấy từ chính kho của phiên. Vulkan: phiên là một ngữ cảnh của lõi Rust nên lõi tự sắp xếp tại chỗ. Áp dụng khi mảng lớn hơn ngưỡng "chạy trên máy chủ nhanh hơn" (`tables.HOST_ROWS`) và ngữ cảnh dùng một card.
- **Số đo sau sửa** (cùng lệnh, cùng máy, cùng 16.777.216 số): 0 MB ở cả hai đường; khi card bị việc khác chiếm 92%: `synbit.array` 69 ms, `synbit.tables` 70 ms; hai lượt khác 85 so 83 ms và 91 so 97 ms (dao động theo tải). Trước sửa: 128–138 ms.
- **Kết quả âm / bẫy.** (1) Cho kernel bảng tự cấp vùng kết quả rồi giao cho phiên làm kho vùng trống của phiên phình dần (không ai lấy lại): bài kiểm thử đo được 524.288 > 131.072 byte sau 30 lượt. Sửa: lấy vùng kết quả từ kho của phiên. (2) Mảng NumPy 2 có thuộc tính `.device` (chuỗi `"cpu"`), nên không được nhận biết mảng trên card bằng `getattr(x, "device")`.
- **Kiểm thử:** `tests/test_array_tables.py` (CUDA và Vulkan; giống từng bit với đường máy chủ cho `i32`/`u32`/`f32`/`bool`).

### Sắp xếp, gom nhóm, ghép bảng cho Node.js và Go

- **Nguyên lý.** Không viết lại thuật toán cho từng ngôn ngữ. Kernel vẫn là mã trong `synbit/tables.py`, được dịch sẵn thành dữ liệu nhúng vào lõi Rust (`python -m synbit.native_tables` → `rust/src/tables_kernels.json`); phần điều phối các bước viết một lần bằng Rust (`rust/src/tables.rs`), dùng chung cho CUDA và Vulkan. Node và Go gọi qua giao diện C sẵn có (`synbit_cuda_resident`, `synbit_vulkan_resident`). Bản Python giữ làm đối chứng độc lập cho phần điều phối. Sửa kernel bảng thì phải chạy lại lệnh sinh; `tests/test_native_tables.py` báo nếu tệp nhúng bị cũ.
- **Số đo** (`python experiments/interop_card/native_tables.py`; RTX 4070, driver 610.88, card bị việc khác chiếm ~20%; 4.194.304 hàng, hạt giống 2026, trung vị 6 lượt sau 1 lượt bỏ; mili giây, lõi Rust / `synbit.tables`):

| Phép | CUDA | Vulkan |
|---|---|---|
| sắp xếp | 16,14 / 14,15 | 12,79 / 13,98 |
| gom 1000 nhóm, đếm | 12,03 / 11,44 | 10,81 / 25,05 |
| gom 1000 nhóm, cộng nguyên | 12,88 / 13,26 | 13,33 / 25,38 |
| gom 1000 nhóm, cộng `f32` | 12,69 / 15,25 | 12,92 / 22,70 |
| gom nhiều nhóm, cộng nguyên | 17,64 / 23,11 | 23,52 / 61,18 |
| ghép, khóa phải không trùng | 5,80 / 5,29 | 12,21 / 17,30 |
| ghép, khóa phải trùng | 5,56 / 9,66 | 13,20 / 21,29 |

- **Hạn chế.** CUDA sắp xếp qua lõi Rust chậm hơn bản Python ~14% trong lượt đo này (chưa tìm nguyên nhân). Go mới chạy thử trên CUDA trong container Linux, chưa trên Windows/Vulkan.

## POPC/DP4A (định dạng 7) và top-k gộp trên card (2026-12-14)

- Kết quả khớp giữa Python, CPU, ISPC, CUDA (cả nhánh không dùng `dp4a`), Vulkan (`tests/test_popc_dp4a.py`; RTX 4070, driver 610.88). Chưa đo tốc độ riêng của hai lệnh.
- `top_k_indices_rows`, 16 × 1M `int32`: đầu vào đã ở trên card 8,8–9,2 ms so với 20,9–21,7 ms khi chép từ NumPy (`results/top_k_indices.md`).

## Máy chủ nối nhiều chương trình trên card (`--then`, 2026-12-14)

- **Nguyên lý.** Mỗi bước sau nhận vùng kết quả của bước trước làm mảng đầu vào; trên CUDA các lượt chạy nằm chung một hàng đợi của lô nên không có lần đồng bộ hay chép nào ở giữa, mỗi bước có ô mã lỗi riêng (`rust/src/gpu/pipeline.rs`). Vulkan và CPU chạy cùng chuỗi trong `server/src/batcher.rs`; luật hình dạng dùng chung (`gpu::check_chain`).
- **Số đo** (`python experiments/interop_card/server_chain.py --backend gpu|vulkan|cpu`; RTX 4070, driver 610.88, Windows 11; bảng 1.048.576 số `i32`, hạt giống 2026, ba bước tra bảng, trung vị 60 lần gọi, client và máy chủ cùng máy, `--max-wait-us` 200; đáp án đối chiếu NumPy). Mili giây, một máy chủ nối / ba máy chủ gọi lần lượt:

| Số hàng | CUDA | Vulkan | CPU |
|---|---|---|---|
| 1 | 0,50 / 1,65 | 0,62 / 1,94 | 0,33 / 0,96 |
| 1024 | 0,51 / 1,62 | 0,64 / 2,05 | 0,41 / 1,10 |
| 65536 | 1,04 / 4,17 | 1,65 / 4,27 | 9,05 / 12,57 |

- **Cách đọc.** Phần lợi gồm cả hai lượt HTTP và hai lần chờ gom lô bớt được, không riêng việc chép dữ liệu; qua mạng thật khoảng cách sẽ khác.
- **Kiểm thử:** `tests/test_server_chain.py` (thứ tự bước, sau `--reduce`, lỗi ở bước sau rồi chạy tiếp, từ chối chuỗi sai kiểu hoặc ghi vào bảng).

## SynVec: giữ dữ liệu trên card, mỗi thao tác chờ card một lần (2026-12-14)

- **Nguyên lý.** Đo trước: đếm mọi lần `sync`/`upload`/`download` của một câu tìm (`H:\SynVec\bench_io.py`). Bản đầu chờ card ~5 lần và chép xuống ~110 KB mỗi câu vì chép điểm về máy để chọn ứng viên và chấm lại float32. Bản mới giữ vector float32 trên card, chọn top-k và chấm lại ngay trên card (tích 4 số một lệnh, top-k gộp của SynBit).
- **Số đo** (RTX 4070 dùng chung 57–76% với tiến trình khác, Windows 11 26300, driver 610.88, Python 3.14.5; 1M × 768 Cohere, trung vị; số thô `H:\SynVec\results_io.json`): tìm 1 câu 8,1 → 4,8 ms (chờ 4,9 → 1, xuống 110 → 13 KB); gộp 8 câu 23,8 → 6,8 ms; ghi 1 hàng 2,8 → 1,5 ms. Băm kết quả giống từng bit trước/sau.
- **Đánh đổi.** Ghi chép lên nhiều byte hơn (100 hàng: 77 → 377 KB) vì kèm vector float32; thiếu chỗ trên card thì đoạn đó quay về đường cũ.
- **Bẫy đã gặp.** Nhân chấm điểm mới hỏng khi đoạn lớn, và một phép chia trình biên dịch SynBit không nhận; sửa bằng cách viết lại phép chia và thu hẹp biến thể (xem `synvec/kernels.py`).

## SynVec: vector dài 1536/3072 chiều (2026-12-14)

- **Phương pháp.** `H:\SynVec\bench_dims.py`: 1M vector giả (256 cụm Gauss chuẩn hoá, hạt giống 2026), 32 câu hỏi = hàng có sẵn + nhiễu, đối chiếu tích vô hướng float32 trên CPU. RTX 4070 dùng chung, Windows 11 26300, driver 610.88. Số thô `H:\SynVec\results_dims.json`.
- **Kết quả.** Tìm 1 câu: 768 chiều 4,8 ms, 1536 chiều 7,0 ms, 3072 chiều 32 ms; gộp 8 câu mỗi câu 0,9 / 1,3 / 5,5 ms. Độ đúng top-10 = 1,0 ở cả hai (dữ liệu giả, dễ).
- **Cách đọc.** Bước nhảy ở 3072 do bản float32 (12 GB) không vừa card nên hai đoạn chấm lại trên máy, không do quét 8 bit. Hạn chế: dữ liệu giả, chưa có nhúng thật 1536/3072.

## Sàn độ trễ giữa hai tiến trình và chép từ vùng nhớ chung lên card (2026-12-14)

- **Phương pháp.** `python bench/ipc_floor_bench.py --json ...`, 3 lần, RTX 4070 driver 610.88, i5-13600K, Windows 11 26300, Python 3.14.5, NumPy 2.5.4, seed 2024, card bận 56–74% và CPU 21–48% do việc khác. Nguồn và bảng: `results/ipc_floor.md`, số thô `results/ipc_floor*.json`.
- **Kết quả.** Một lượt 64 byte: TCP cùng máy 19–32 µs, đường ống 16–23 µs, vùng nhớ chung có đánh thức 19–23 µs, vùng nhớ chung quay chờ 0,8–0,9 µs. Chép 64 MB từ vùng nhớ chung do tiến trình khác ghi lên card: chưa ghim 1,9–6,1 GB/s, đã ghim 15–16 GB/s, phí ghim 10 ms; nội dung khớp.
- **Kết quả trái trực giác.** Vùng nhớ chung mà bên nhận ngủ rồi được đánh thức không nhanh hơn TCP; phần lợi đến từ quay chờ (tốn một nhân) và bớt chép.
- **Quyết định đề xuất.** Đường vùng nhớ chung cho cùng máy, giữ HTTP cho khác máy; chỉ giữ bản thử nếu nhanh hơn HTTP từ 2 lần. Chưa cài đặt. Nguồn: `docs/TU_VAN_GIAO_THUC.md`.

## SynVec: tìm theo từ khoá và tìm lai (2026-12-14)

- **Nguyên tắc.** Không tự viết chỉ mục chữ: dùng bảng ảo FTS5 của SQLite (`fts`, khoá dòng = id vector), cập nhật trong cùng giao dịch ghi nên chữ và vector không bao giờ lệch nhau. Xếp hạng BM25. Từ người dùng gõ được tách theo khoảng trắng, mỗi từ bọc trong dấu nháy kép, nên toán tử FTS5 không có tác dụng. Tìm lai gộp hạng của vector và của từ khoá bằng RRF (hằng 60), không cần chuẩn hoá điểm hai bên. Nguồn: `H:\SynVec\synvec\keyword.py`, `store.py`, `collection.py`.
- **Phương pháp.** `python bench_keyword.py` (200k dòng, 128 chiều, dữ liệu tổng hợp), RTX 4070, i5-13600K, Windows 11, Python 3.14.5. Có 10 truy vấn khởi động để card lên xung. Số thô: `H:\SynVec\results_keyword.json`. Kiểm thử: `tests/test_keyword.py` (24 ca, chạy cả khi không có card).
- **Kết quả.** Nạp hàng loạt không chữ 59.458 dòng/s, có chữ 16.349 dòng/s. Ghi 1 dòng: 1,40 → 1,63 ms. Từ hiếm 0,18 ms; từ phổ biến 127 ms; 3 từ phổ biến “bất kỳ” 180 ms, “tất cả” 139 ms. Chỉ vector 2,65 ms, tìm lai 2,26 ms.
- **Hạn chế đã biết (ghi thẳng).** (1) Tìm từ khoá chạy trên CPU qua SQLite, không dùng card. (2) Từ phổ biến chậm, tỉ lệ theo số dòng chứa từ. (3) Bộ tách `unicode61` không tách được chữ Hán/Thái liền nhau và không đổi đ→d (một ca kiểm thử từng đòi “den” khớp “đen”, đã bỏ vì sai kỳ vọng). (4) Chưa có gốc từ, từ đồng nghĩa. (5) Chưa có cột chữ để lọc. (6) Chưa thử bộ tách `trigram` và chưa đo với 1M văn bản dài.

## ISPC so với Rust, cùng môi trường, và các điểm nghẽn (2026-12-14)

- **Cách đo.** Cùng ảnh Docker và máy với `results/benchgame.md` (Debian 12 trong WSL2, 16 luồng, i5-13600K); ISPC 1.32.0 bản Linux chép vào container, `SYNBIT_ISPC` trỏ tới. Cả tiến trình, trung vị 5 lần, lần chạy đầu (dịch ISPC) ghi riêng. Mã `bench/benchgame/ispc_vs_rust.py`, số `results/ispc_vs_rust.md`.
- **Số đo.** Rust so với SynBit+ISPC (lần sau): mandelbrot-16000 0,156 / 1,02 s; spectral-norm-5500 0,141 / 0,80 s; fannkuch-12 0,79 / 6,31 s. Rust nhanh hơn 5,7–8 lần. Bộ chạy CPU cũ của SynBit: 31,5 / 6,0 / 244 s (nhanh hơn 30 / 7 / 39 lần nhờ ISPC).
- **Cách đọc.** Khoảng cách còn lại do thuật toán (Rust chính thức dùng f64, nhóm điểm, hoán vị theo khối; SynBit là kernel theo từng luồng, f32) và chất lượng mã sinh ra. Rust, ISPC và C dùng chung lõi LLVM, nên "dịch sang Rust" không hứa nhanh hơn ISPC với cùng thuật toán.
- **Điểm nghẽn đã đo** (Windows, i5-13600K, máy còn việc nền, SYNBIT_CPU_THREADS đổi): spectral-norm 5500 một luồng 1,40 s, 8 luồng 0,53 s, 16 luồng 0,64 s (nhiều luồng hơn lại chậm); mỗi lần gọi kernel tốn thêm 0,3 ms (1 luồng) đến 2,3 ms (16 luồng) để dựng luồng; chia việc thành 16 miếng mỗi luồng thay vì 64 đưa spectral-norm 16 luồng từ 0,64 xuống 0,48 s, mandelbrot không đổi (đã thử rồi trả mã về cũ, chưa áp dụng). Khoảng 40 chu kỳ mỗi vòng lặp ở mỗi làn so với khoảng 16 chu kỳ của chuỗi cộng bù sai số: phần dư chưa tách được nguyên nhân (kiểm tra biên, đếm vòng lặp hay chia).
- **Bẫy.** Tệp ISPC trong thư mục gắn từ Windows không chạy được trong container (thiếu quyền thực thi): chép vào `/tmp` rồi `chmod +x`. Tarball Linux giải trên Windows báo lỗi liên kết tượng trưng nhưng tệp `ispc` vẫn dùng được.

### Chia việc cho các luồng CPU của ISPC (2026-12-14)

- **Việc làm.** Số miếng việc mỗi luồng của đường ISPC thành hằng số `CHUNKS_PER_WORKER` (`synbit/ispc_cpu.py`), đổi từ 64 sang 16. Kết quả không đổi từng bit; 547+ kiểm thử và 17 ca ISPC đạt.
- **Số đo** (Linux trong Docker, 16 luồng, cả tiến trình, trung vị 10 lần xen kẽ; mã `bench/benchgame/ispc_chunks.py`, bảng `results/ispc_vs_rust.md`): 64 / 16 / 4 miếng: mandelbrot-16000 0,980 / 0,971 / 0,999 s; spectral-norm-5500 0,822 / 0,534 / 0,393 s; fannkuch-12 6,345 / 6,426 / 6,896 s.
- **Đánh đổi.** Miếng to hơn bớt phí lấy việc nhưng chia kém đều khi có nhân nhanh và nhân chậm (fannkuch chậm 9% ở 4). Chọn 16 vì lợi cho spectral-norm 1,5 lần mà hai bài kia ±1%. Nguyên nhân chính xác (khóa của Python giữa các luồng, hay phí lấy việc) chưa tách riêng; ở Windows thử trước đó 64 → 16 cho 0,64 → 0,48 s.
- **Chưa làm.** Chọn số miếng theo chi phí mỗi luồng; giữ luồng sống giữa các lần gọi (mỗi lần gọi tốn 0,3–2,3 ms để dựng luồng).

## SynVec: chấm lại float32 từ SSD, đọc song song (2026-12-14)

- **Vấn đề.** Vector 3072 chiều × 1 triệu = 12 GB float32 không vừa card 12 GB; vector nằm trong tệp, chấm lại trên CPU qua memmap. Mỗi câu chấm lại ~65 hàng × 12 KB; lỗi trang của memmap nối đuôi nhau nên ổ SSD chỉ có hàng đợi sâu 1.
- **Cách làm.** Từ 16 hàng trở lên, 16 luồng đọc trước các hàng cần (`readinto` thả khoá GIL) chỉ để làm ấm bộ nhớ đệm, rồi chấm lại như cũ; không đổi byte nào nên điểm giống hệt. Mã: `H:\SynVec\synvec\collection.py` (`prefetch_rows`), kiểm thử `tests/test_dims.py::test_parallel_prefetch_changes_no_result`.
- **Phương pháp.** `python bench_prefetch.py --root <thư mục>` (1M×3072 giả, 64 cụm Gauss, hạt giống 1/7, hạn mức card 3,4 GB: chỉ mục 8 bit trên card, float32 không), RTX 4070, i5-13600K, 48 GB RAM, Windows 11. Tắt/bật xen kẽ 3 lượt × 40 câu.
- **Kết quả.** Tìm 1 câu: tắt 17,0–17,4 ms, bật 15,5–16,5 ms (≈6%). Lần đo trước khi bộ nhớ đệm nguội hơn: 19–21 → 15 ms. Chia thời gian: quét card ~12,5 ms, chấm lại CPU ~7,9 ms/câu (so với 1,2 ms ở 300k hàng, nơi tệp nằm hẳn trong RAM).
- **Hạn chế.** RAM 48 GB nên tệp gần như nằm sẵn trong bộ nhớ đệm: chưa đo được trường hợp ổ nguội thật (Windows không có cách thả bộ nhớ đệm đơn giản); lợi ích có thể lớn hơn ở đó. Cải thiện nhỏ, không đổi bậc; muốn đổi bậc ở 3072 chiều cần chia nhóm (chỉ quét vài nhóm) hoặc card lớn hơn.

## Kiểm thử trên ARM 64 bit thật (2026-12-14)

- **Máy.** Runner của GitHub `ubuntu-24.04` (x86-64) và `ubuntu-24.04-arm` (aarch64), không có card, Python 3.12, numpy; lệnh `python -m synbit.rust_core build` rồi `python -m unittest discover -s tests -v` (`.github/workflows/cpu-arm.yml`). Mã 3976074, lượt chạy `lightesis-labs/SynBit` số 49301209896.
- **Kết quả.** Cả hai kiến trúc: 567 bài, 0 lỗi, 164 bỏ qua. Chứng tỏ lõi Rust CPU cho cùng kết quả với bản Python chuẩn trên ARM ở các bài đã chạy; không nói gì về tốc độ hay đường có card.
- **Kết quả âm tính trước đó.** Lượt đầu (mã 1f83b33, số 49254342927) đỏ 8 bài vì `tests/test_core_upgrade.py` đòi card NVIDIA mà không tự bỏ qua.

### Luồng sống giữa các lần gọi: đo xong, không cần (2026-12-14)

- **Giả thuyết ban đầu:** dựng luồng mỗi lần gọi tốn 1–2 ms. **Đo (Windows, kernel nhỏ 5500 luồng, `bench/benchgame/ispc_chunks.py` và đo tay):** phí một lần gọi 0,28 / 0,91 / 1,6 ms ứng 1 / 8 / 16 luồng, tức 16 / 115 / 230 miếng việc: khoảng 6 µs mỗi miếng, còn dựng luồng chỉ chiếm phần nhỏ.
- **Làm:** dựng luồng phụ bằng `_thread` (không chờ báo chạy), không giữ luồng sống: `tests/test_flow_stream.py` đòi không còn luồng nào sau lần chạy, và nhờ vậy khỏi cần cơ chế tắt luồng rảnh. spectral-norm (Linux, 16 miếng) 0,534 → 0,485 s; hai bài kia trong sai số.
- **Đã làm sau đó:** cỡ miếng theo tốc độ các miếng đầu (xem "Đổi NaN đúng chỗ, chia miếng theo tốc độ" bên dưới). **Chưa làm:** đưa vòng chia miếng vào mã ISPC để bỏ phí 6 µs mỗi miếng.

## SynVec: chia nhóm theo miền, biên đoạn, đoạn nóng lên card (2026-12-14)

- **Nguyên tắc.** Dữ liệu lớn hơn card thì cách tốt là đừng quét phần không liên quan, nhưng không đánh đổi độ đúng. Mỗi đoạn nhớ biên min–max của từng cột lọc; câu hỏi có lọc bỏ qua đoạn mà bộ lọc nằm ngoài biên (chắc chắn không có hàng thoả) nên kết quả giống hệt từng bit. Tuỳ chọn `partition_by` xếp hàng cùng giá trị cột chung đoạn để biên chặt. Đúng/sai không phụ thuộc cách xếp đoạn, chỉ tốc độ, nên bản sao hay mở lại từ ảnh chụp có xếp khác cũng không sai. Đoạn nóng (độ nóng giảm dần 0,99 mỗi lượt) đổi chỗ với đoạn nguội trong card, mỗi 8 lượt một đoạn, ngưỡng 2× + 4 để khỏi đổi qua đổi lại. Mã: `H:\SynVec\synvec\collection.py` (`_groups`, `_to_scan`, `_build_generation`), `database.py` (`rebalance`).
- **Phương pháp.** `python bench_partition.py --root <thư mục> --rows 400000 --budget-mb 160 --big-budget-mb 3000 --queries 120`: 400k vector 768 chiều, 64 cụm Gauss chuẩn hoá, hạt giống 2026, 16 miền xen kẽ khi ghi; 80% câu hỏi vào 2 miền nóng; RTX 4070, i5-13600K, Windows 11, Python 3.14.5. Script tự kiểm kết quả hai cách giống hệt từng bit. Số thô: `H:\SynVec\results_partition.json`. Lần đầu thử 1M hàng bị dừng vì hết RAM máy (Python 8,5 GB: mảng gốc + ghi nhiều bản) nên giảm còn 400k.
- **Kết quả.** Hạn mức card 160 MB (mã 8 bit cả bộ ~310 MB): không chia nhóm 118,8 ms (p95 183) vì phải chép cả bộ lên card mỗi câu; chia nhóm 8,6 ms (p95 19,8), 6/16 đoạn trên card, bỏ qua 15 đoạn mỗi câu. Hạn mức 3000 MB (vừa hết): 2,0 so với 2,1 ms, không lợi không hại. Kết quả giống hệt từng bit.
- **Kiểm thử.** `tests/test_partition.py` (14 ca): đúng bản tham chiếu và bản không chia nhóm ở card/chép tạm/CPU; đoạn chỉ chứa một giá trị; bỏ qua đúng số đoạn; quá 256 giá trị (thử với 3) vào đoạn chung; dọn, ảnh chụp, mở lại, dựng lại từ SQLite; giá trị âm; bộ rỗng; ghi/dọn/tìm đồng thời; đoạn nóng lên card; bản sao kế thừa `partition_by`.
- **Hạn chế / chưa làm.** Chỉ có lợi khi câu hỏi có lọc theo cột chia nhóm. Chưa đo nhiều nghìn miền (mỗi miền một đoạn tối thiểu `segment_rows/64` hàng, tốn card), miền phân bố đều, hay SSD nguội. Chia nhóm theo độ giống (IVF) khi không có lọc làm kết quả gần đúng, nên nếu làm phải là tuỳ chọn lúc hỏi, mặc định vẫn chính xác.

## Cách viết chương trình ảnh hưởng tốc độ nhiều như bộ dịch (2026-12-14)

- **Cách làm.** Viết lại ba bài Benchmarks Game của SynBit theo cấu trúc bản Rust, không đổi SynBit, đầu ra giống từng bit: mandelbrot nhóm 8 điểm và hỏi thoát mỗi 4 vòng; fannkuch đảo/xoay hoán vị bằng dịch bit số phép cố định; spectral-norm 2 hàng mỗi luồng trên CPU. Mã `bench/benchgame/synbit/`, số liệu và phương pháp `results/ispc_vs_rust.md`.
- **Kết quả (Linux, i5-13600K, ISPC 1.32.0, cả tiến trình).** CPU: mandelbrot 1,135 → 0,836 s, spectral-norm 0,999 → 0,875 s, fannkuch-12 8,044 → 1,797 s (Rust 1,032 s). Card RTX 4070: fannkuch 0,745 → 0,499 s. Phần lớn lợi ích đến từ bỏ rẽ nhánh phụ thuộc dữ liệu trong vòng trong (làn SIMD/card phải chờ nhau).
- **Kết quả âm tính.** spectral-norm: 4 hàng mỗi luồng không hơn 2; trên card gộp hàng làm chậm (2 hàng 1,5 lần, 4 hàng 2,5 lần) vì còn ít luồng. Dưới `MIN_THREADS` luồng thì CPU quay về bộ thông dịch, nên gộp hàng chỉ khi còn đủ luồng.
- **Bẫy đo trên Windows.** Tiến trình chạy nền bị Windows dồn sang nhân tiết kiệm điện sau khoảng 2 giây tải (chỉ còn ~8 nhân bận, tổng giây CPU tăng 13 → 23 mỗi lượt), mandelbrot-16000 0,8 → 3,1 s. Tắt bằng `SetProcessInformation(ProcessPowerThrottling)` thì ổn định 0,77 s; các số Linux không dùng số Windows.
- **Hai nghi vấn về bộ dịch ISPC** đã đo, xem mục dưới.

### Đổi NaN đúng chỗ, chia miếng theo tốc độ (2026-12-14)

Số liệu và phương pháp: `results/ispc_vs_rust.md`. Máy i5-13600K, RTX 4070, ISPC 1.32.0, Docker Debian 12.

- **Nguyên lý (NaN).** Bốn backend phải cho cùng một mẫu bit NaN, nhưng chỉ cần đúng ở nơi bit quan sát được. Phép số thực, so sánh số thực, đổi sang số nguyên và căn bậc hai cho cùng kết quả với mọi NaN. Vì thế phân tích theo biến: biến chỉ nhận kết quả số thực (hoặc bản sao, hằng số hợp lệ) giữ NaN thô của x86 và được sửa lúc đọc bit; biến có thể chứa bit khác (nạp từ mảng, tham số) giữ cách cũ, để không làm đổi NaN mà chương trình tự mang theo.
- **Kết quả.** Đây là chi phí lớn nhất của vòng lặp số thực: mandelbrot 0,872 → 0,438 s (cả tiến trình); một luồng, chặn trên: mandelbrot 233 → 57 ms, spectral-norm 23 → 11 ms.
- **Nguyên lý (chia miếng).** Phí giao một miếng (khoảng 6 µs, qua Python) lấn át khi cả lần gọi chỉ vài ms: spectral-norm 16 luồng 324 ms, chậm hơn 4 luồng 223 ms. Gộp miếng cho đủ khoảng 0,2 ms (tối thiểu 4 miếng mỗi luồng) và gọi luồng phụ ngay khi thấy phần còn lại dài: phần tính 304 → 218 ms.
- **Cả hai (trung vị 15 lần).** mandelbrot 0,719 → 0,345 s, spectral-norm 0,443 → 0,258 s (Rust 0,181 / 0,141 s), fannkuch không đổi.
- **Kiểm thử.** `tests/test_ispc_cpu.py`: 120 chương trình ngẫu nhiên nhiều NaN và một kernel cho NaN đi ra bằng mọi đường, so từng bit với bộ thông dịch.
- **Kết quả âm tính.** Đọc một lần khi mọi làn cùng chỉ số (`reduce_equal`) không lợi, fannkuch chậm 27%; bỏ đếm vòng lặp lợi không đáng kể.
- **Bẫy đo.** (1) `bench/benchgame/synbit/common.py` chèn thư mục gốc vào `sys.path`, nên đặt `PYTHONPATH` sang bản SynBit khác không có tác dụng: lần so đầu tiên cả hai phía chạy cùng một bản. Kiểm `__file__` của mô-đun trước khi tin số. (2) Gắn mã từ ổ Windows vào container cộng tới 0,4 s cho phía SynBit; chép vào ổ của container trước khi đo.
- **Chưa đo.** Phí đổi NaN trên CUDA và Vulkan.

## Giữ vùng nhớ tạm của phép bảng trong phiên CUDA (2026-12-14)

Phương pháp đầy đủ: `docs/TAI_NGUYEN.md`; mã đo `experiments/interop_card/sort_gap.py` (40 lượt, hạt giống 2026, RTX 4070, driver 610.88, CPU máy còn bận ~38%).

- **Nguyên lý.** Cấp rồi trả mảng tạm trên card mỗi lần sắp xếp/gom nhóm/ghép bảng mất 1–8 ms; phiên giữ lại (tối đa 128 MiB, 64 mảng) và dùng lại khi đúng cỡ. Mảng tạm luôn được ghi trước khi đọc nên kết quả không đổi.
- **Số đo (sort, cũ → mới).** 1M số u32: 8,0 → 5,0–6,2 ms; 4M: 18,6 → 13,3–14,4 ms.
- **Kết quả âm.** 16M: mảng tạm vượt 128 MiB nên gần như không lợi (81 → 80–100 ms, hai lần đo lệch nhau 20 ms, không kết luận được).

## Máy chủ khi nhiều nơi gọi cùng lúc (2026-12-14)

Số liệu và phương pháp: `results/net_load.md` (mã `bench/net_load.py`, số thô `results/net_load.json`; i5-13600K, RTX 4070, Windows 11; trung vị 3 lần × 3 giây).

- **Kết quả.** Việc quét 16.384 số, bộ gọi cùng máy, 1 → 1.024 kết nối: 771 → 112.322 yêu cầu/giây, p99 1,6 → 17 ms. Máy chủ gom các yêu cầu thành lô.
- **Kết quả âm.** Từ container Docker, 1.024 kết nối mở cùng lúc thỉnh thoảng bị từ chối; tăng hàng chờ kết nối lên 4.096 không chữa được (5/10 lượt vẫn lỗi), đã trả mã về cũ. Nghi do lớp chuyển tiếp của Docker, chưa chứng minh.
- **Chưa đo.** Qua mạng thật bằng máy thứ hai.

## SynVec: tìm gần đúng bằng gom cụm và chỉ mục 1 bit, quét CPU mã máy (2026-12-14)

- **Nguyên tắc.** Tìm chính xác luôn là mặc định và giống hệt từng bit trên card, CPU mã máy và NumPy; gần đúng chỉ bật theo từng câu (`probe`, `coarse`) và độ đúng được đo, không hứa. Gom cụm chỉ quyết định hàng nằm ở đoạn nào, nên không làm đổi kết quả tìm chính xác. Cụm gán lại bằng tích vô hướng float64 khi hai tâm sát nút để xếp lại/mở lại vẫn ra cùng cụm. Tâm trùng nhau bị bỏ. Mã: `H:\SynVec\synvec\clusters.py`, `collection.py` (`build_clusters`), `synvec/native/scan.rs`.
- **Phương pháp.** `python bench_approx.py --root <thư mục tạm> --rows 400000 --queries 60`: 400k vector 768 chiều, 158 cụm, hạt giống cố định, i5-13600K 20 luồng, RTX 4070, Windows 11, Python 3.14.5; script tự kiểm hash kết quả giống hệt giữa các đường. Số thô: `H:\SynVec\results_approx.json`.
- **Kết quả.** CPU mã máy chính xác 21,5 ms (một đoạn) so với NumPy 275 ms (12,8 lần). Có gom cụm: `probe=4` 4,6 ms/độ đúng 0,80; `probe=16` 10 ms/0,96; `probe=64` 21 ms/≈1,0 (chính xác 43 ms). Chỉ mục 1 bit: `coarse=500` 10,8 ms/0,98.
- **Kết quả âm tính.** Trên card, 158 đoạn nhỏ làm tìm chính xác (116 ms) chậm hơn CPU mã máy (43 ms) vì phí gọi mỗi đoạn; gom cụm có ích cho card khi dùng `probe`. Hai lần kiểm phá độc lập (33 hạt giống, 12 luồng, hơn 3800 ca so NumPy/int64) không tìm thấy lỗi sai kết quả; còn vài lỗi nhỏ đã sửa (ví dụ số cụm báo về chưa trừ cụm trùng).

## CPU: chia miếng việc bằng mã máy, lợi nhỏ (2026-12-15)

- **Giả thuyết:** phí ~6 µs mỗi miếng việc (gọi ctypes + kiểm tra bằng Python) là một phần lớn khoảng cách 6–8 lần với Rust. **Cách thử:** chuyển vòng lấy miếng xuống ISPC (`drain`, bộ đếm nguyên tử chung), miếng nhỏ hơn (16 → 64 mỗi luồng).
- **Kết quả (âm tính một phần):** thời gian kernel giảm chỉ 3–11% (mandelbrot 266 → 246 ms, spectral-norm 190 → 170, fannkuch 1362 → 1269), toàn tiến trình 0–5%. Kết quả giống từng bit; mặc định giữ cách mới. Phí gọi không phải chỗ nghẽn chính; còn lại là chất lượng mã sinh ra.
- **Phương pháp:** máy Windows i5-13600K 20 luồng, ISPC 1.32.0, trung vị 7 lần chạy xen kẽ, kết xuất so từng byte giữa các cách. Chạy lại: `python bench/benchgame/ispc_drain.py 7`. Nguồn: `results/ispc_vs_rust.md` (mục cuối), `synbit/ispc_cpu.py`, `tests/test_ispc_cpu.py`.

## SynVec: thử 1 triệu vector, gom cụm làm tìm chính xác trên card chậm 50 lần (2026-12-14)


- **Phương pháp.** `python bench_approx.py --root <thư mục tạm> --rows 1000000 --queries 40 --out <tệp>`; i5-13600K 20 luồng, RTX 4070, Windows 11, Python 3.14.5; 250 cụm. Số thô: `H:\SynVec\results_approx_1m.json`.
- **Kết quả.** Không gom cụm, tìm chính xác trên card 3,2 ms; sau khi gom thành 250 đoạn là 159 ms (chậm 50 lần); CPU mã máy 53 → 92 ms. `probe=16` 13,6 ms / độ đúng 0,97; `probe=64` 49 ms / 0,998.
- **Âm tính: chọn cụm thích ứng.** Thí nghiệm 200 câu, 400k hàng, 158 cụm: quét mọi cụm có điểm tâm >= tốt nhất − λ (λ 0,02–0,1) hoặc quét tới đủ R hàng cho độ đúng bằng hoặc thấp hơn quét P cụm cố định ở cùng số hàng (P=16: 49k hàng, 0,9475; λ=0,04: 63k hàng, 0,961 ≈ nội suy). Không đưa vào mã.
- **Phí gọi card theo đoạn.** cProfile: mỗi đoạn xếp 4 nhân và ~16 lần chép tham số. Bỏ chép lặp tham số chung và chỉ giữ c_max ứng viên đầu khi gộp: 116 → 111 ms (rất ít). Phần còn lại ở lõi SynBit; cần nhân quét nhiều đoạn một lần gọi. Mã: `synvec/collection.py` (`_merge`), `synvec/kernels.py` (`_send`).
- **Chưa làm.** Nén 4 bit: chỉ có ích khi dữ liệu lớn hơn nhiều so với card; bộ dữ liệu tối đa 1 triệu nên không đo được.
- **Gộp cụm thành ít đoạn (`groups`, 2026-12-14).** Nguyên nhân tìm chính xác chậm sau gom cụm là phí gọi card mỗi đoạn (250 đoạn). Gộp các cụm gần nhau (k-means trên các tâm, hạt giống cố định) thành G đoạn; probe quét cả đoạn của cụm được chọn nên độ đúng không thấp hơn. 1 triệu hàng, card, 40 câu thời gian / 100 câu độ đúng so với tìm chính xác: 250 đoạn: chính xác 181 ms, probe=16 15,3 ms / 0,97; groups=40: 39 ms, 10,5 ms / 0,985; groups=16: 22 ms, 8,5 ms / 0,99 (probe=4: 0,80 → 0,93). CPU không lợi (đoạn nhỏ hơi tốt hơn). Mã: `synvec/clusters.py` (`group_map`), kiểm thử `tests/test_approx.py::TestClusters::test_groups_share_segments`. Hạn chế: thí nghiệm một bộ dữ liệu (Cohere 1M), một hạt giống.
- **Âm tính của groups.** Khi card chật (ngân sách 300 MB), đoạn lớn không vừa nên phải chép tạm: `probe=16` 69 ms so với 26 ms của 250 đoạn nhỏ. Số thô: `H:\SynVec\results_approx_1m_groups16.json`.

## Đổi vòng lặp truy hồi tuyến tính thành lũy thừa ma trận (2026-12-15)

- **Nguyên tắc.** Trạng thái mới = ma trận × trạng thái cũ thì m bước gộp được trong khoảng log₂(m) lần bình phương. Số nguyên modulo 2^32 có tính kết hợp nên giống từng bit; số thực thì không, nên chỉ được là tuỳ chọn lúc chạy. Ý tưởng chung không mới.
- **Kết quả.** Fibonacci, 1.048.576 luồng, RTX 4070: 16.384 bước nhanh 86–95 lần; 256 bước 2,2–3,7 lần; 4 bước chậm hơn. f32 `x = a*x + b`: nhanh tương tự ở vòng dài nhưng từ 256 bước lệch bit ở mọi ô (lệch tương đối tới 3,9e-05 ở 16.384 bước).
- **Phương pháp, số đầy đủ, giới hạn:** `results/loop_to_matrix.md`; mã `experiments/loop_to_matrix/recurrence.py`.
- **Tự nhận ra (đã làm, cả trình biên dịch Python và Rust, sinh cùng chuỗi lệnh).** Phương pháp: không phân tích hệ số, mà chạy chính thân vòng lặp trên trạng thái 0 và các trạng thái đơn vị để đọc ra ma trận và phần cộng thêm; lũy thừa bằng bình phương tới (số bước − 1); chạy thân vòng lặp thêm một lần để mọi biến kết thúc đúng như vòng lặp thường. Điều kiện nhận và ngưỡng: `results/loop_to_matrix.md`, `synbit/linear_loops.py`, `rust/src/compiler/linear_loops.rs`.
- **Kết quả tự đổi.** CUDA 16.384 bước: 230 / 122 / 46 lần (1 / 2 / 4 giá trị mang sang); CPU: 3,9 / 1,5 / 2,7 lần. Mã: `experiments/loop_to_matrix/auto.py`.
- **Kết quả âm tính.** Nhiều lệnh `JZ` tới cùng một nhãn làm đồ thị điều khiển mất cấu trúc: ISPC rơi về trình thông dịch, CPU chậm đi 2–5 lần dù vòng lặp không được nhảy. Gộp điều kiện thành một cờ, một `JZ`.
- **Giới hạn.** Một vòng lặp mỗi kernel (cú nhảy tiêu ít ngân sách vòng lặp hơn, vòng lặp khác sẽ nhận thấy); chỉ số nguyên; phân tích thận trọng (ví dụ phép chia có dính biến đếm bị từ chối, dù biến nhận kết quả không mang sang bước sau).
- **Phạm vi áp dụng.** Trong 307 kernel khác nhau lấy từ mã đo, ví dụ và kiểm thử của kho (15/12/2026; dịch có và không có phép đổi rồi so mã lệnh), 127 kernel có vòng lặp, chỉ 9 được đổi, phần lớn là kernel kiểm thử. Lợi ích chỉ cho một lớp bài hẹp, không phải tăng tốc chung.

## Phí mở chương trình đường CPU (15/12)

- `platform.machine()` trên Windows hỏi WMI mất 35–110 ms; dịch lại sang ISPC chỉ để tính khóa bộ lưu mất 78–88 ms. Đã sửa trong `synbit/ispc_cpu.py`.
- Trước → sau (cả tiến trình, Windows, trung vị 9 lần): mandelbrot 525 → 386, spectral-norm 316 → 275, fannkuch 1403 → 1266 ms; Rust cùng máy 234 / 109 / 778 ms.
- Nguồn và cách đo: `results/ispc_vs_rust.md` (mục cuối).

## SynVec: lọc theo nhãn, chương trình điểm chạy trên card, hết hạn (2026-12-15)

- **Nguồn.** Mã `H:/SynVec/synvec/{schema,programs,errors}.py`, `kernels.py` (nhân FILTER và KEYS), `collection.py`, `database.py`, `store.py`; mô tả `H:/SynVec/CSDL.md` mục 3a và 7; kiểm thử `H:/SynVec/tests/{oracle,test_filters,test_programs,test_search_ops}.py`; đo `H:/SynVec/bench_features.py` → `results_features.json`.
- **Nguyên tắc.** Việc nặng chạy ngay trên card của máy chủ biên, lớp ứng dụng chỉ gửi câu hỏi và nhận top k. Không tắt kiểm biên và ngân sách vòng lặp; card, chép tạm và CPU giống từng bit. Nhãn chữ được đánh số thứ tự trong bảng `labels` (không băm, không đụng độ) nên cùng nhân lọc với cột số. Bộ lọc OR/NOT/in/tags dịch sang mã hậu tố chạy bằng một nhân trên card (giới hạn sâu 12, 200 nút, 10.000 giá trị để chồng giữ dưới 32 bit); phần là khoảng số hoặc bằng một nhãn vẫn đi đường biên min–max.
- **Chương trình điểm.** Tập con Python do trình dịch SynBit đọc (không `exec`), tối đa 10.000 lần nhảy ngược mỗi hàng; hết ngân sách chỉ làm câu đó lỗi. Hai vòng: vòng 1 trên mọi hàng với `sim` ước lượng từ mã 8 bit, vòng 2 với `sim` chính xác; vì vậy ngưỡng trong chương trình áp lên số ước lượng, ngưỡng chính xác dùng `min_score`. `SKIP` dịch thành NaN.
- **Phương pháp kiểm.** Bộ đối chứng độc lập `tests/oracle.py` viết lại bộ lọc, chương trình điểm (hàm Python f32), group/MMR/min_score/exclude/ttl bằng Python thuần; so với card, chép tạm và CPU. Bộ đủ: 179 bài (có card), 210 bài (`SYNVEC_TEST_GPU=none`).
- **Số đo (1M × 768 Cohere, card dùng chung, tải 64% từ ứng dụng khác, i5-13600K, Windows 11; 32 câu × 3 lượt, k=10; hạt giống 2026).** Thường 4,3 ms (lần khác 5,6); lọc chữ/số/tags/OR/NOT 4–6 ms; loại 1000 id 4,8; chương trình điểm 6,0; chương trình + OR + loại id 5,6; `diversity` 7,4; `group_by` 5–10 (nhiễu). Lọc phức tạp gần như không tốn thêm. Chênh dưới 2 ms không tin được.
- **Kết quả âm / lưu ý.** (1) Bản đo trước (2,6 ms khi card rảnh) không so thẳng được với số này. (2) Bộ đối chứng "không cột" xen kẽ ra chậm hơn bộ có cột (8,7 so 4,4 ms): nhiễu, không kết luận. (3) `diversity` làm thông lượng 8 người xuống ~270 câu/giây vì chấm lại bằng số thực từng vòng. (4) Chưa đo lại Redis; chưa đo qua HTTP.
- **Bẫy.** `_options` (chọn chương trình cho câu hỏi) không được lấy khoá chung của bộ: chờ khoá làm câu lỡ lượt gộp đang gom và test treo. Chia số nguyên cho 0 trả 0 (không phải lỗi) nên không dùng được để gây lỗi chạy. Ghi nhãn: SQLite commit rồi mới nhớ nhãn trong bộ nhớ, nên `labels_of` phải lấy `wlock` (không thì bản sao thấy hàng nhưng mất nhãn).
- **Giữ card không ngủ.** Luồng giữ ấm trước chạy mãi (chiếm ~40% thời gian card); nay chỉ chạy trong 10 giây sau câu hỏi gần nhất (`keep_warm_idle_s`); câu đầu sau khi im lâu chịu độ trễ khởi động.

## SynVec: quét CPU một lượt, chọn ứng viên ngay trong nhân (2026-12-15)

- **Nguồn.** `H:/SynVec/synvec/native/scan.rs`, `tests/test_native.py`, `bench_cpu.py`, `results_cpu_scan.json`.
- **Phương pháp.** 1M × 768, 32 câu, k=10, lọc `g` 10%, 3 lượt xen kẽ cũ/mới (commit 48bf26a cộng quét mới), i5-13600K (20 luồng), DDR4-3200, Windows 11, Python 3.14.5, NumPy 2.5.4, rustc 1.100.1; máy tải 13–94% do việc khác. So mã băm của mọi (id, điểm): giống từng bit ở cả 6 lượt.
- **Kết quả (p50, ms).** Một câu 110 → 52; k=100 165 → 66; `coarse=500` 57 → 21; `search_many` 8 câu 83 → 14 mỗi câu; 8 người hỏi cùng lúc 12 → 52 câu/giây. Nhân `synvec_select` chấm, lọc và chọn ứng viên trong một lượt đọc, không dựng mảng điểm cả đoạn; AVX-VNNI (dò lúc chạy), dự phòng AVX2 rồi vòng lặp thường.
- **Giới hạn và âm tính.** Một câu bị chặn bởi băng thông RAM (~23 GB/s, ~33 ms để đọc 768 MB), nên gộp lô lợi hơn. Không viết chấm lại float64 bằng mã máy (`exact_dot` chỉ 0,07–1,7 ms cho 50–800 hàng); không thêm luồng trong Rust; chưa làm AVX-512 VNNI (máy không có để kiểm); ARM mới kiểm kiểu khi dịch, chưa chạy máy thật. Lượt có chương trình điểm vẫn đi đường cũ. Ghi nhận: tính lọc + chọn trên mảng điểm cả đoạn của bản cũ tốn ~50 ms mỗi câu.

## Bớt chép dữ liệu ở synbit-server và thư viện Python (15/12)

- Thư viện gửi mảng 65 nghìn – 1 triệu hàng nhanh hơn 20–40% (1M hàng: 23–29 → 16–18 ms; RTX 4070, Windows); đáp án không đổi, giao thức không đổi. `--max-batch` lớn chỉ lợi thêm 7–10% nên giữ mặc định.
- Nguồn: `results/transport_split.md`, `bench/transport_ab.py`.


## Lệnh đảo byte cho fannkuch: không làm (15/12/2026, kết quả âm)

- ISPC đã tự dùng lệnh đảo byte: mã máy của kernel fannkuch (`ispc --emit-asm`) có 12 lệnh `vpshufb`, LLVM nhận ra cách đảo byte viết bằng dịch bit. Thêm opcode đảo byte 32 bit không rút ngắn được đường CPU; bản Rust dùng `pshufb` xáo 16 byte một lượt, muốn tương đương cần kiểu vector 128 bit. Nguồn: `results/ispc_vs_rust.md`.

## ISPC tự tải, chạy trên ARM 64 bit, chống bị hạ tốc trên Windows (15/12/2026)

- **Tự tải trình biên dịch.** Lần đầu cần, `synbit/ispc_setup.py` tải ISPC 1.32.0 bản chính thức (Windows x86-64, Linux x86-64, Linux aarch64), kiểm SHA-256 ghim sẵn trong mã, giải nén vào thư mục tạm rồi đổi tên một lượt; sai mã băm thì không cài gì. Chỉ giữ `bin/ispc` và `LICENSE.txt`: đã thử trên Windows, `ispc.exe` đứng một mình biên dịch và chạy được kernel qua SynBit, các tệp `.dll`/`.so`/`ispcrt` không cần. Tắt bằng `SYNBIT_ISPC_DOWNLOAD=0`. Lệnh tải thử: Windows 158 MB trong 9 s. Nguồn: `synbit/ispc_setup.py`, `tests/test_ispc_setup.py`.
- **Docker.** Ảnh mặc định không kèm ISPC (554 MB; `synbit-server` không dùng ISPC); `--build-arg ISPC=1` thành 848 MB. Trong ảnh có ISPC: một phép cộng kernel nhỏ thông dịch 4,5 ms, ISPC 0,8 ms, cùng tổng. Nguồn: `Dockerfile`, `docs/DOCKER.md`.
- **ARM 64 bit.** Đích dịch `neon-i32x4 --cpu=cortex-a53` (4 làn; x86 là `avx2-i32x8 --cpu=haswell`, 8 làn). Kiểm bằng giả lập QEMU linux/arm64 trong Docker Desktop (lõi Rust dịch chéo bằng `gcc-aarch64-linux-gnu`): 31 bài kiểm của ISPC, bộ cài và nguồn điện đạt, 3 bài chỉ dành Windows bị bỏ qua, gồm cả so từng bit số thực/NaN ngẫu nhiên và chương trình ngẫu nhiên (720 s). Trên Linux x86-64 trong Docker: 31 bài, 28 đạt, 3 bỏ qua. **Chưa đo tốc độ trên ARM thật** (QEMU chậm, vô nghĩa); `bench/arm_cpu.py` và `.github/workflows/cpu-arm.yml` sẽ đo khi chạy trên runner `ubuntu-24.04-arm`.
- **`bench/arm_cpu.py`.** Chạy mandelbrot 4000, spectral-norm 2000, fannkuch-redux 11 với `SYNBIT_CPU_ISPC=0` so với bật, cùng thư mục bộ nhớ đệm, 1 lượt khởi động không tính, trung vị 3 lần; báo lỗi nếu đầu ra khác từng byte hoặc kernel không được dịch. Thử trên Windows i5-13600K (20 luồng): 707 → 65 ms (10,9 lần), 682 → 93 ms (7,3 lần), 2874 → 166 ms (17,3 lần), đầu ra trùng. Một lượt đo, máy có việc nền nhẹ.
- **Windows hạ tốc luồng tính (EcoQoS).** Tiến trình chạy nền hoặc không có cửa sổ bị Windows đẩy sang chế độ tiết kiệm điện, nên chạy lặp lại chậm dần (fannkuch-12 gọi lặp: 1,1 → 4,3 s). `synbit/power.py` tạm tắt chế độ này trong lúc chạy CPU (`SetProcessInformation`), đếm tham chiếu, chỉ làm khi máy chủ chưa tự đặt chính sách, trả lại sau lượt cuối; `SYNBIT_CPU_FULL_SPEED=0` tắt hẳn. Đo xen kẽ (mỗi bên 15 s, bỏ 5 s đầu, trung vị, tải ~54%): tắt 70/56/62 ms, bật 41/42/52 ms (~1,4 lần). Đánh đổi: có thể tốn điện hơn. Chưa đo trước/sau riêng cho fannkuch-12 lặp lại. Nguồn: `synbit/power.py`, `tests/test_power.py`, `results/ispc_vs_rust.md`.
- **Gặp khi làm.** (1) Chạy kiểm thử ARM giả lập vượt 590 s thì mất đầu ra: phải chạy nền ghi tệp nhật ký. (2) Kernel thử phải khai báo kiểu `def tên(i: index, a: u32s) -> kiểu` và mảng `uint32`. (3) Bộ kiểm toàn bộ trên Windows: 622 bài, 1 lỗi ở `tests/test_client.py` (WinError 10053, kết nối bị ngắt) do phần máy chủ/khách của việc khác đang sửa dở; chạy riêng 5/5 lần đều đạt.

- **Quét DFA chuỗi dài (15/12/2026).** Chia chuỗi thành khúc, mỗi khúc tính cho mọi trạng thái đầu rồi ghép: 4,2 triệu ký tự, S=4: 294 → 0,54 ms so với một luồng card tuần tự (giống từng bit). Chưa có đối chứng CPU, nên chỉ là bằng chứng tính khả thi; ghép tuần tự quá nhiều khúc thành nút cổ chai. Nguồn: `results/loop_to_matrix.md`, `experiments/loop_to_matrix/dfa_scan.py`.

- **Định dạng đưa bảng lên card (15/12/2026).** 1.048.576 dòng × 3 cột số: JSON bản ghi 1.293 ms, JSON cột 786, CSV 689, cột thô 11,7 (numpy) / 5,9 (FileReader). Phần chậm là phân tích chữ bằng Python, nên đây là cận trên của khoảng cách; chưa so Arrow/simdjson. Nguồn: `results/loop_to_matrix.md`, `experiments/loop_to_matrix/format_load.py`.

- **Thêm Arrow (15/12/2026, pyarrow 26.0.1).** 1.048.576 dòng: CSV Arrow 85 ms (so 750 ms bản Python), JSON từng dòng Arrow 194 (so 1.318), Parquet 33–40, IPC 27, cột thô 6–17. Khoảng cách với cột thô còn 4–30 lần; IPC đủ gần để dùng thay vì định dạng mới. Dữ liệu ngẫu nhiên nên chưa phản ánh nén. Nguồn: `results/loop_to_matrix.md`, `experiments/loop_to_matrix/format_load.py`.

## Tệp cột tự mô tả SBCL và truy cập ngẫu nhiên (2026-12-15)

- **Nguyên tắc.** Phần chậm khi đưa bảng lên card là đọc chữ, không phải chép; nên dùng cột thô căn hàng 4096 byte kèm tiêu đề có CRC32 (tên, kiểu, số dòng, bit hiện diện) để vừa nhanh vừa tự mô tả. Mã: `synbit/columns.py`, kiểm thử `tests/test_columns.py` (16 ca, gồm tệp hỏng, ghi lại thất bại giữ tệp cũ, 3 ca trên card).
- **Số đo** (RTX 4070, Windows 11, tệp trong bộ đệm hệ điều hành, trung vị 7 lần, một lần chạy): 1.048.576 dòng × 3 cột: mở tệp + đưa lên card 4,9 ms (cột thô qua `FileReader` 5,9–6,4; Arrow IPC 27; JSON 786–1.318); 16,7 triệu dòng 73,8 ms. Nguồn: `results/columns.md`, `experiments/loop_to_matrix/columns_load.py`.
- **Truy cập ngẫu nhiên.** Cột liên tục nên không cần chỉ mục. Khi dữ liệu còn ở tệp/RAM, CPU mmap nhanh nhất ở mọi k đã đo (1 triệu dòng từ cột 16,7 triệu: 12,9 ms so với 18,3 ms chép cả cột lên card rồi gom); seek+read từng dòng chậm hơn hàng nghìn lần (k=10.000: 28,9–34,8 ms so với 0,025–0,036). GPU chỉ có lợi khi cột đã nằm sẵn trên card (0,03–0,3 ms). Nguồn: `experiments/loop_to_matrix/column_random_access.py`.
- **Chưa đo / hạn chế.** Tệp lạnh trên đĩa (đọc ngẫu nhiên có thể là một lần đọc đĩa mỗi dòng); đo "chỉ gom" N=1M, k=10.000 dao động 0,03–1,0 ms chưa rõ nguyên nhân; tốc độ ghi 16,7 triệu dòng 3,4 s chưa phân tích.
- **Bẫy Windows.** `os.replace` lỗi khi tệp đích đang mmap; `mmap.close()` lỗi khi còn mảng NumPy nhìn vào nó. Ghi lại thất bại không được làm mất tệp cũ (kiểm trong `tests/test_columns.py`).
- **Từ thư viện thành đường giao tiếp (2026-12-15).** Tệp cột dùng được ở streaming (`ColumnRef`), máy khách (gửi thẳng vùng mmap, không chép) và máy chủ Rust (`--table x.sbcl --column tên`, kiểu cột phải khớp bảng chương trình, lỗi bị chặn trước khi mở cổng). Nguyên tắc giữ hai bản cài đặt độc lập mà không lệch: một tệp mẫu cố định `tests/data/sample.sbcl` do Python ghi; Python phải ghi lại đúng từng byte, Rust phải ghi lại đúng từng byte và đọc ngược (`rust/src/columns.rs`, `tests/test_columns.py`). Cột có dòng thiếu bị từ chối ở streaming và máy chủ vì giá trị thiếu lưu bằng 0, đọc nhầm thành số liệu thật. Kiểm thử: `tests/test_streaming.py`, `tests/test_server.py`, `tests/test_client.py`. Chưa làm: nhận tệp cột qua `PUT /table`, thử máy chủ với card, đo tệp lạnh. Cách build Rust trên máy này: bộ GNU (`cargo +stable-x86_64-pc-windows-gnu`) từ PowerShell vì `link.exe` của Git Bash gây xung đột.
- **Nạp ảnh chụp SynVec / synGraph bằng tệp cột (2026-12-15, chỉ đo, chưa tích hợp).** Ảnh chụp SynVec thật (1.013.692 vector, 795 MB, tệp trong bộ đệm): cách hiện tại đọc + CRC + chép + dựng từ điển ≈1,4 s, chép lên card thêm ≈0,14 s; tệp cột đưa mã lên card 0,17–0,19 s, id+cột lọc sang CPU và dựng từ điển 0,32 s, kiểm CRC 0,77 s (1 luồng) → 0,25 s (8 luồng). Có kiểm CRC ≈2 lần, không kiểm ≈3 lần; CRC là bắt buộc ở SynVec nên số công bằng là số có kiểm. synGraph (dữ liệu tổng hợp 1 triệu bản ghi): npz 447 ms so với tệp cột 211 ms, dùng thẳng vùng ánh xạ 0,4 ms. Chia thành 192 cột làm đưa lên card chậm 3 lần (522 so 185 ms; mỗi cột một lần cấp vùng + chờ). Chưa đo tệp lạnh cho cách hiện tại, chưa đo cả quá trình mở kho. Nguồn: `results/snapshot_columns.md`, `experiments/snapshot_columns/snapshot_vs_columns.py`.
- **Dựng bảng id → vị trí khi nạp ảnh chụp (2026-12-15, 1.013.692 id).** Hiện tại 228 ms; bỏ `int()` từng dòng 185 ms (cùng kết quả); giá trị là một số nguyên 94 ms; mảng sắp xếp + `searchsorted` 85 ms và tra nhanh hơn 6 lần nhưng bất biến nên không hợp với thêm/xoá liên tục. Nguồn: `results/snapshot_columns.md`, `experiments/snapshot_columns/id_map.py`.
- **Kiểm CRC song song mà không đổi định dạng (2026-12-15).** Chia cột thành khối 4 MiB, tính CRC từng khối trên nhiều luồng, ghép bằng `crc32_combine` (tự cài, vì `zlib` của Python không có). Bản đầu **không nhanh hơn** (633 so 774 ms) vì mỗi lần ghép dựng lại ma trận bằng Python thuần; nhớ ma trận theo độ dài khối thì còn ~6 µs mỗi lần ghép và 8 luồng đạt 249 ms (3×). Nguồn: `synbit/columns.py` (`Table.verify(workers=)`), `tests/test_columns.py`, `results/snapshot_columns.md`.
- **Min/max theo khúc trong tệp cột (zone map, SBCL v2, 2026-12-15).** Tính lúc ghi, lưu một khối sau tiêu đề, có CRC; đọc ra bằng `Table.chunk_bounds`. Nguyên tắc để hai bản cài đặt ghi giống từng byte và không bao giờ bỏ qua nhầm: chỉ tính trên dòng có mặt; khúc rỗng ghi (lớn nhất, nhỏ nhất) nên nhỏ nhất > lớn nhất; `f32` có NaN ghi (-inf, +inf); `-0.0` chuẩn hóa thành `+0.0`; chỉ dùng cho so sánh, không cho `!=`. Khi số dòng khúc người dùng không là bội của khúc đã ghi, trả khoảng phủ rộng hơn (an toàn, kém chặt). CRC của khối kiểm lần dùng đầu để min/max hỏng bị từ chối. Tệp v1 vẫn đọc được, trả `None`. Lợi ích đo ở nguyên mẫu (cột 67 triệu dòng đã sắp theo thời gian): xem `results/columns_cold.md` (`bench/columns_zonemap.py`); chỉ có lợi khi dữ liệu có thứ tự. Mã: `synbit/columns.py`, `rust/src/columns.rs`, kiểm thử `tests/test_columns.py` (21 ca), `rust::columns::tests` (9 ca), tệp mẫu `tests/data/sample.sbcl` + `sample_v1.sbcl`. Chưa làm: bỏ qua khúc trong streaming.

## SynVec: nhiều người hỏi cùng lúc ở 1 triệu vector (2026-12-15)

Nguồn: `H:\SynVec\bench_concurrency.py` (`results_concurrency.json`), `bench_batch_cap.py` (`results_batch_cap.json`), `synvec/batching.py`, `synvec/kernels.py` (`query_bits`), `tests/test_concurrency.py`; bảng đầy đủ ở `H:\SynVec\CSDL.md` mục 7.

- **Phương pháp.** 1 triệu vector Cohere 768 chiều, RTX 4070 dùng chung với ứng dụng khác (nhiễu ±10–15%), luồng Python hỏi liên tục 1/2/4/8/16/32 luồng, ghi q/s, p50/p95, cỡ lượt trung bình, số nhân CPU. So hai cấu hình thì chạy xen kẽ 3 vòng trong cùng một lần chạy rồi lấy trung vị (chạy tuần tự các cấu hình cho kết quả lệch do card nóng/nhiễu). Lệnh: `cd H:\SynVec; python bench_concurrency.py`, `python bench_batch_cap.py`.
- **Điểm nghẽn tìm được.** (1) Đường quét chính xác: đoạn quét trên card giữ khoá là đường găng (~5,5–7 ms một lượt 8 câu khi đồng thời, so 4,4 ms khi một mình); phần chốt kết quả mỗi câu tốn 2,1 ms khi đồng thời so 0,2 ms một mình do nhiều luồng Python tranh GIL. Chữa: người dẫn lượt làm nốt phần chốt cho cả lượt ngoài khoá (còn ~0,3 ms), 16 luồng ~1.040 → ~1.340 câu/giây. (2) Đường 1 bit chậm (~250 câu/giây) vì đóng gói mã bằng vòng lặp Python 192 lần/câu (~2,6 ms CPU); `np.packbits` cho kết quả giống từng bit (kiểm thử với số từ 8, 13, 24, 192, 200) và ~1.400–1.600 câu/giây.
- **Cỡ lượt.** Lượt cố định 8 hơn 16 ở 12–16 luồng (hai lượt gối nhau), 16 hơn ở ≥24 luồng. Chọn theo hàng chờ (≤12 chờ: tối đa 8; nhiều hơn: 16) cho bằng hoặc hơn cố định 8 ở mọi mức: 24 luồng 1.391 → 1.509, 32 luồng 1.382 → 1.794 câu/giây. Kết quả trả về không đổi (kiểm thử đối chiếu bản tham chiếu).
- **Kết quả âm.** Đường cụm/probe chỉ ~105–120 câu/giây ở 1–32 luồng (250 đoạn nhỏ, ~33 lần chạy nhân + ~74 lần chép lên card mỗi câu; gộp lô không giúp) — không nhanh hơn quét chính xác trên card này, nên không bật gần đúng mặc định khi tải cao (còn làm đổi kết quả, trái nguyên tắc dự án). Thử đổi chu kỳ chuyển luồng của Python (`setswitchinterval`) không cho kết quả rõ ràng so với nhiễu. Trần của card ~1.800 câu/giây (lượt 16 câu chờ ~8,9 ms; nhân do SynBit biên dịch, không dùng tensor core).
- **Giới hạn.** Các luồng cùng một tiến trình Python (chung GIL). Đã đo lại Redis và qua cổng mạng ở mục "SynVec: mạng, đối đầu Redis cạnh nhau..." bên dưới (số Redis cũ ~1.900–2.200 bị chặn bởi người hỏi một tiến trình).

## SynVec: tensor core, tìm gần đúng theo cụm và chi phí Python (2026-12-15)

Nguồn: `H:\SynVec\synvec\tensor.py` (nhân PTX viết tay), `tests/test_tensor.py`, `bench_tensor.py` (`results_tensor.json`), `bench_probe.py` (`results_probe.json`), `bench_card_breakdown.py` (`results_card_breakdown.json`); bảng đầy đủ ở `H:\SynVec\CSDL.md` mục 7.

- **Nguyên tắc.** Điểm 8 bit là số nguyên (tích dot4 cộng dồn int32), nên đổi nhân sang tensor core (`mma.sync.m16n8k32.s8.s8.s32`, mỗi từ 32 bit của một hàng đúng bằng một thanh ghi A của mma, không cần xếp lại) cho kết quả **giống hệt từng bit**, không phải lựa chọn làm đổi kết quả. Nhân tự kiểm kích thước từng bộ đệm một lần ở đầu nhân (sai → mã lỗi 1, không đọc/ghi), kẹp hàng ngoài phạm vi, bỏ qua cả warp khi 16 hàng đều bị lọc. Tắt bằng `SYNVEC_TENSOR=0`; chỉ bật khi card ≥ sm_80.
- **Phương pháp.** RTX 4070 (sm_89) dùng chung với ứng dụng khác (nhiễu ±10–15%); 1 triệu vector Cohere 768 chiều; nhân đo riêng (trung vị, ms) rồi đo từ đầu đến cuối 3 vòng xen kẽ trong cùng một lần chạy, 3 giây mỗi ô, kiểm câu trả lời của 16 câu giống nhau giữa ba cấu hình trước khi đo. Lệnh: `cd H:\SynVec; python bench_tensor.py`.
- **Kết quả nhân.** Lượt 1/2/4/8/16/32 câu: dot4 1,69/1,72/1,75/1,85–1,90/2,94–2,97/7,71 ms; tensor core 1,68/1,69/1,72/2,50–2,53/1,84–1,85/1,98 ms. Lượt ≤8 tensor core hòa hoặc chậm hơn (1 ô mma mỗi hàng) nên chỉ dùng từ lượt 16.
- **Kết quả âm/trung tính (đầu đến cuối).** Thông lượng chỉ +0–5% (16 luồng 1.394 → 1.411 câu/giây; 32 luồng 1.829 → 1.862), trong sai số đo. Lượt tối đa 32 thắng 15% ở 24 luồng nhưng không lặp lại ở 32 luồng (1.440–1.800), nên không đổi mặc định 16. Lý do: nhân chấm điểm chỉ ~1/4 thời gian một lượt (còn chọn ứng viên, chấm lại float64, chép về, tranh khoá card ~92% bận).
- **Tìm gần đúng theo cụm không thắng quét chính xác ở quy mô này.** 200.000 vector: quét chính xác 469 câu/giây (1 luồng), 1.544 (16 luồng); gom cụm + probe tốt nhất 700 (độ trùng 0,83) và 557 (độ trùng 0,99) ở 16 luồng với 8 đoạn. Chi phí cố định mỗi lần gọi card ~2 ms ≫ thời gian quét 200.000 vector (~0,4 ms); mỗi đoạn thêm ~1,2 ms. Giả thuyết chưa kiểm: probe chỉ có lợi khi thời gian quét vượt chi phí cố định (vài chục triệu vector). Đo ở 1 triệu vector trước đó (250 đoạn nhỏ): 105–120 câu/giây (`results_concurrency.json`).
- **Chi phí Python.** Lấy mẫu mỗi 1 ms ngăn xếp các luồng (200.000 vector, 16 luồng, 1,3 nhân CPU): ~80% chờ; chuẩn hoá + lượng tử hoá câu hỏi ~10%, người dẫn lượt ~6%, gộp ứng viên ~3%. Không đáng chuyển sang Rust ở bước này (trần ~10–15%, lại phải giữ đúng phép tính float).
- **Sự cố đo đạc đáng ghi.** Các bài đo 1 triệu vector để thư mục tạm trên ổ C; các lần chạy trước bỏ lại ~22 GB làm ổ C đầy, bài đo kẹt hàng chục phút không báo lỗi rõ (cuối cùng "No space left on device"). Mọi bài đo giờ xoá thư mục tạm khi xong.

## SynVec: mạng, đối đầu Redis cạnh nhau, mở nhanh, 8 triệu vector, RAM (2026-12-15)

Nguồn: `H:\SynVec\bench_http.py` (`results_http.json`, nhãn `windows_gpu_1m_15-12`), `bench_redis_net.py` (`results_redis_net.json`), `bench_reopen.py` (`results_reopen.json`), `bench_scale.py` (`results_scale.json`), `bench_memory.py` (`results_memory.json`), `synvec/collection.py` (`crc32_of`, `_load_snapshot_from`), `tests/test_snapshot_load.py`. Bảng đầy đủ: `H:\SynVec\CSDL.md` mục 7 (cuối), `SO_VOI_REDIS.md` mục 9.

- **Phương pháp chung.** 1 triệu vector Cohere 768 chiều, top 10, RTX 4070 12 GB dùng chung (nhiễu ±10–20%), Windows 11, Python 3.14.5, Redis 8 (Docker Desktop, `--save "" --appendonly no`), người hỏi ở 8 tiến trình riêng, mỗi người một kết nối giữ nguyên, ô 5 giây × 3 lượt lấy trung vị. Độ đúng Redis so với đáp án float32 chính xác (32 câu).
- **Kết quả: Redis HNSW nhanh hơn SynVec chính xác 3–6 lần ở 1 triệu vector.** SynVec qua HTTP: 180/691/975/1.314 câu/giây ở 1/8/16/32 người (p50 5,3/11,7/15,9/23,7 ms). Redis ef=50: 1.055/4.386/3.770/5.992 (độ đúng 0,94); ef=100: 709/3.312/4.101/3.744 (độ đúng 0,98), p50 0,85–7 ms. Số Redis cũ (~2.000) bị chặn bởi tiến trình người hỏi Python một tiến trình nhiều luồng (GIL) — bài học phương pháp: đo thông lượng phải để người hỏi ở nhiều tiến trình. Cổng HTTP làm giảm khoảng 30% so với gọi trong tiến trình (~1.430 ở 16 luồng).
- **Mở lại.** Tính CRC32 song song (khối 4 MB, 8 luồng, `crc32_combine`) + ánh xạ tệp + dựng bảng id rẻ hơn: trung vị 3,1 s → 2,0 s ở ảnh chụp 780 MB (10 lần xen kẽ mỗi bản). Định dạng không đổi. Đóng góp lớn nhất còn lại là đọc/chép/lên card (~1,4 s theo phân tích của nhóm cột, `H:\SynBit\results\snapshot_columns.md`); định dạng cột đơn dự kiến ~0,75 s chưa áp dụng.
- **Quy mô 8 triệu (dữ liệu tổng hợp, kết quả không đại diện cho dữ liệu thật).** 8 bản Cohere, mỗi bản hoán vị chiều riêng; 65 GB đĩa; card ~8 GB trống không chứa hết. Quét chính xác 33 câu/giây một người (28,6 ms), 110 ở 16 luồng. Gom cụm 16 nhóm dò 4: độ đúng 1,0, 8,8 ms (nhanh 3,3 lần), 125 câu/giây (+13%). 32 nhóm: độ đúng giảm (0,87–0,99) và quét chính xác rơi xuống 1,2 câu/giây (không đủ chỗ trên card). Thời gian gom cụm 580–640 s mỗi cấu hình, nạp 1.046 s. Kết luận: gom cụm bắt đầu thắng độ trễ khi dữ liệu vượt xa VRAM, nhưng thông lượng bị PCIe chặn (~100–125 câu/giây).
- **RAM.** Có card 4,0 GB đang dùng (riêng 5,8 GB), trong đó ~3 GB là trang tệp vector float32 hệ điều hành giữ tạm khi tải lên card; không card ~1 GB đang dùng (116 câu/giây). Chưa làm xếp lại bằng float16 vì đổi kết quả (phải là công tắc lúc chạy, mặc định tắt).
- **Sự cố đo đạc.** Thư mục tạm đặt ở ổ H (ổ C đầy 90%); mọi bài đo xoá thư mục tạm của chính nó khi xong.


## Gối đầu đọc tệp cột với tính toán trên card (2026-12-15)
- Đo bằng `bench/columns_overlap.py`, kết quả ở `results/columns_overlap.md` (RTX 4070, tệp nằm trong bộ đệm, 11 lần lấy số giữa, kết quả luôn bằng kết quả chuẩn).
- Gối đầu nhanh hơn đọc tuần tự 1,04–1,48 lần; đọc thẳng đĩa thêm 1,2–1,5 lần; khúc 4 triệu dòng tốt hơn khúc 1 triệu.
- Dữ liệu đã nằm trên card thì bài nặng 67 triệu dòng chỉ 11,6 ms so với 152–368 ms từ tệp: nút thắt là đưa dữ liệu lên card.

## Giữ cột trên card giữa các lần gọi (2026-12-15)
- `bench/columns_resident.py`, kết quả `results/columns_resident.md`. Cột 67 triệu dòng: đọc tệp mỗi lần 69 ms, tải một lần 90 ms, mỗi câu sau đó 0,9 ms; hoà vốn sau ~1,3 câu. Hướng tiếp: bộ đệm cột tự động trên card có hạn mức dung lượng.
- Bộ đệm cột tự động (`synbit/column_cache.py`): LRU theo hạn mức byte, khoá theo (đường dẫn, cột, mtime, kích thước). 67 triệu dòng: câu đầu 126 ms, các câu sau 1,9 ms. Cố ý bỏ qua f32 `add` để giữ bit kết quả như đường chia khúc. Xem `results/columns_resident.md`.

## Nối hai bước trên card trong thư viện (2026-12-15)
- `bench/chain_card.py`, `results/chain_card.md`: giữ kết quả bước 1 trên card nhanh hơn chép về máy 6 lần (65k–1M dòng) đến 30 lần (16M dòng; 0,79 so với 23,7 ms). Phần nối đã có sẵn, chỉ cần tránh `get()` giữa chuỗi.
- Số 16M dòng thấp hơn 1M chỉ là nhiễu: chuỗi hai bước phẳng ~0,5–0,9 ms từ 1K đến 16M dòng (phí cố định của các lượt gọi card), rồi tăng tới 1,08 ms ở 67M (~250 GB/s). `collect` chạy lười nên không đo riêng được bước 1.
- Phí cố định ~0,5 ms của chuỗi nối nằm ở phía Python, không ở số lượt gọi card: cProfile 300 lượt gọi (`/tmp/prof.py`) cho thấy ~40% là `copy.deepcopy` trong `synbit/blocks.py::_expr`. Thêm `lru_cache` (hàm thuần của ba chuỗi, kết quả giống hệt) đưa chuỗi 1M dòng từ ~0,55–0,65 xuống ~0,35 ms; 1K–4M dòng còn 0,26–0,36 ms (số giữa 31 lần đo; kiểm thử `test_blocks`, `test_streaming`, `test_column_cache` đều qua). Bài học: đo hồ sơ phía máy chủ trước khi giảm số lượt gọi card. Nguồn: `results/chain_card.md`.
- Lưu đệm thêm bảy hàm dựng mã kernel (hàm thuần của `Flow` băm được): chuỗi 1M dòng giữa 5 lần chạy 0,34 → 0,27 ms, lời gọi hàm Python 367K → 281K mỗi 300 lượt; kết quả giống hệt. Còn lại ~0,25 ms là ba lượt chạy card. Nguồn: `results/chain_card.md`.

## Cỡ khúc tự chọn (`rows="auto"`, 2026-12-15)
- `bench/chunk_sweep.py`, `results/chunk_sweep.md`: cột 67 triệu dòng, khúc 64K→16M dòng: bài nhẹ 1357→71 ms, bài nặng 3212→78 ms. `auto` nhanh hơn mặc định 4M từ 0,98× đến 1,41× (nặng 1,16–1,41×).
- Nguyên lý: cỡ khúc là hàm xác định của độ dài cột, không đo thời gian lúc chạy, vì f32 `add` phụ thuộc cỡ khúc (kết quả phải lặp lại từng bit). Kết quả âm: chọn thích nghi theo thời gian bị loại vì lý do này.
- Vulkan (`bench/chunk_vulkan.py`, `results/chunk_sweep.md`): `auto` nhanh 1,26× ở 16M dòng, 0,87–0,98× ở 64M dòng (CUDA 1,19–1,44×); kết quả bằng nhau. Nguyên nhân (2026-12-16, `bench/vulkan_steps.py`, `bench/vulkan_upload.py`, `bench/vulkan_ahead.py`): trên Vulkan gần hết thời gian là CPU chép byte (đọc tệp ánh xạ + chép vào bộ đệm trung gian ~5 GB/s, đồng bộ); kernel và chờ chỉ 2–5 ms trên 64M dòng, nên khúc to không có phí cố định nào để bớt. Phụ: khúc 64 MB vượt hạn mức giữ bộ đệm 64 MiB nên xin lại mỗi khúc (16–37 ms so với 12–14 ms). Âm tính: dùng lại một bộ đệm cho mọi khúc giảm thời gian gửi 124→89 ms nhưng tổng không đổi (chờ đọc tệp) nên bỏ. Nhiễu 64M dòng 120–310 ms trong ngày (máy thiếu RAM trống). Bộ đệm cột và `auto` qua kiểm thử trên cả hai card.
- Vulkan đọc tệp thẳng vào vùng gửi lên card (2026-12-16; `rust/src/vulkan.rs` thao tác `upload_file`, `synbit/streaming.py` `_vulkan_file`, `bench/vulkan_file.py`, `results/chunk_sweep.md`). Bỏ một lần chép bằng CPU: tệp → vùng trung gian (4 luồng đọc, mỗi phần ≥ 8 MB), rồi card chép lên. Vùng trung gian nay được map một lần cho cả đời bộ đệm. 64M dòng i32, khúc 4M, tệp đã trong bộ nhớ đệm hệ điều hành, 9 lần xen kẽ, máy yên: 83–84 ms so với 98–99 ms (số giữa); CPU tiến trình 47–62 ms so với 141–156 ms (ít hơn 2,5–3 lần); tổng giống từng bit. Lúc máy bận (CPU 30–65%, phiên khác dùng card) hai đường ngang nhau trong nhiễu (150–155 so với 158–159 ms); CUDA FileReader 112–116 ms. Đọc 256 MB từ bộ nhớ đệm tệp vào RAM thường: 1 luồng 77–95 ms, 4 luồng 41–46 ms. Âm tính một phần: map một lần thay vì map mỗi lần chỉ nhanh ~7% (đọc vào vùng trung gian 60–74 so với 62–80 ms), vẫn chậm hơn RAM thường mà chưa rõ lý do. Còn lại mỗi 64M dòng: đọc ~60–75 ms + card chép ~18–25 ms nối tiếp, kernel 2–5 ms. Chưa đo tệp nguội, Linux, card AMD/Intel.
- Vùng gửi Vulkan: nguyên nhân, hai vùng luân phiên, tệp nguội (2026-12-16; `rust/src/vulkan.rs` `Staging`/`upload_file`/`upload_end`, `synbit/streaming.py` `_vulkan_file`, `bench/vulkan_file.py`, `bench/vulkan_cold.py`, `results/chunk_sweep.md` các mục "Vì sao đọc vào vùng gửi…", "Hai vùng gửi luân phiên", "Tệp nguội"). RTX 4070, Windows 11.
  - Âm tính: "vùng gửi chậm hơn RAM thường" là sai. Đo cùng khúc 64 MB trong Rust lúc máy yên: đọc vào vùng gửi 15–18 ms, vào RAM thường 15–18 ms; memcpy 6–9 ms ở cả hai. Con số cũ so hai phép đo khác điều kiện.
  - Bộ nhớ không có bộ nhớ đệm CPU (cờ 0x6) cho vùng chỉ ghi nhanh hơn ~10% so với loại có bộ nhớ đệm (0xe): 76–82 so với 85–92 ms, 64M dòng.
  - Hai vùng gửi luân phiên, đọc khúc sau trong lúc card chép khúc trước: 64M dòng, khúc 4M, 63–72 ms so với 86–93 ms trước đó (~25%). `bench/vulkan_file.py` 64M nhẹ: Vulkan đọc tệp 79 ms, Vulkan memmap 138 ms, CUDA đọc tệp 95 ms; giống từng bit.
  - Tệp nguội: làm nguội không cần quyền quản trị, bằng cách ghi lại y nguyên từng khối qua handle `FILE_FLAG_NO_BUFFERING`. 1 GB, Samsung PM9A1: Vulkan đọc tệp 638 ms, memmap 1275 ms, CUDA 619 ms, đọc thường 1 luồng 778 ms. WD SN570: 851–914 / 1358–1448 / 729–843 / 949–1180 ms. Khi tệp nguội, đĩa là chỗ nghẽn.
  - Âm tính: 8 luồng đọc, mỗi phần 2 MB, không hơn 4 luồng mỗi phần 8 MB với tệp nguội (816–867 so với 833–883 ms).
  - Sau đó đã làm đọc thẳng không qua bộ nhớ đệm tệp (mục kế). Chưa kiểm: Linux, HDD, card AMD/Intel.
- Vulkan đọc trước nhiều khúc, đọc thẳng từ đĩa, bỏ vùng nhớ thừa (2026-12-16; `rust/src/vulkan.rs` `Staging`/`fill`/`read_parallel`/`with_host`, `synbit/streaming.py` `_vulkan_file`/`AHEAD_BYTES`, `bench/vulkan_cold.py`, `tests/test_streaming.py`, `results/chunk_sweep.md` mục "Đọc trước nhiều khúc, đọc thẳng từ đĩa, bỏ vùng nhớ thừa"). RTX 4070, Windows 11; ổ H: WD SN570, ổ C: Samsung PM9A1. Số giữa của 4 lần, các cách chạy xen kẽ; tệp nguội làm bằng cách ghi lại qua `FILE_FLAG_NO_BUFFERING`.
  - Đọc trước: Python báo danh sách khúc kế tiếp, Rust đọc trước tối đa `ahead` khúc (trần 8 khúc, 128 MB, ít nhất 1) vào các vùng gửi riêng; sai thứ tự thì chờ xong rồi bỏ. Lệnh: `python bench/vulkan_cold.py <thư mục> 4 0,1,2,4` (máy bận, chỉ so giữa các cột). 1 GB trên H:, nguội: ahead 0/1/2/4 = 1387/1120/818/801 ms; nóng 1068/661/469/441 ms. C:, nguội: 1288/1040/749/653 ms. ahead=2 nhanh hơn bản trước (ahead=1) ~30%.
  - Trần 128 MB chứ không 64 MB: khúc 64 MB, 1 GB trên H: nguội, ahead 1/2/3 = 867/587/595 ms; trần 64 MB sẽ chặn ở 1 khúc. Nguyên nhân lợi (nhiều lần đọc cùng lúc) chưa kiểm riêng; âm tính đã biết: tách một lần đọc thành nhiều luồng hơn không hơn.
  - Đọc thẳng (`direct=True`, Windows): căn vị trí, cỡ và địa chỉ theo 4096 byte, đọc cả sector bao quanh rồi cho card chép từ chỗ lệch; dữ liệu .npy bắt đầu ở byte 128. Lệnh `python bench/vulkan_cold.py <thư mục> 4`, máy rảnh. 1 GB nguội: H: 552 → 381 ms (~2,7 GB/s), C: 488 → 261 ms (~3,9 GB/s); 256 MB nguội H: 137 → 105, C: 124 → 90 ms. Kết quả giống từng bit.
  - Âm tính, lý do để tuỳ chọn: tệp nóng thì đọc thẳng vẫn xuống đĩa (nóng ≈ nguội, bằng chứng thật sự bỏ bộ nhớ đệm) nên chậm hơn: 1 GB H: 375 so với 344 ms, 256 MB H: 97 so với 56 ms. Windows không có cách rẻ để biết tệp đang nóng; nguyên tắc chung với mục SynVec bên dưới: tối ưu cho đĩa nguội thành chi phí khi dữ liệu nóng.
  - Bỏ vùng sinh đôi trong RAM của mảng giữ trên card cho tới khi CPU thật sự đọc/ghi: bộ nhớ đã cấp lúc chạy 256 MB theo khúc +83 → +66 MB (khúc 16 MB), +322 → +258 MB (khúc 64 MB), giảm đúng một khúc; thời gian không đổi (54–72 ms, nhiễu). Đo `PeakPagefileUsage` trong tiến trình mới.
  - Kiểm: 594 kiểm thử của 49 mô-đun có Vulkan đạt (9 bỏ qua). Cài lỗi thử đều bị bắt: chép từ chỗ lệch 0 (7 hỏng), đọc tiếp sau lần đọc ngắn ở cuối tệp (2 lỗi), hai lần đọc trước dùng chung vùng gửi (10 hỏng). Chưa kiểm: Linux `O_DIRECT`, HDD, sector > 4 KB, card AMD/Intel.

## SynVec: chi phí Python của đọc trước vector, và khoá card (15/12/2026, lượt 2)

- Phương pháp: cProfile một luồng (1.000 hàng, không card), bao đo thời gian quanh từng lệnh `kern.*` khi 16 luồng hỏi (200.000 × 768, RTX 4070 dùng chung), bench_http 1 triệu vector xen kẽ bản cũ/mới 3 vòng. Mã: `H:/SynVec/synvec/collection.py` (`prefetch_rows`, `_resident`), số thô `H:/SynVec-work/http_prefetch.json`, ghi chép `H:/SynVec/CSDL.md`.
- Nguyên tắc: một tối ưu cho ổ đĩa nguội (đọc trước song song) thành chi phí thuần khi dữ liệu đã nằm trong bộ nhớ đệm; phải đo xem hàng đang nóng hay nguội thay vì luôn làm. Kết quả không đổi vì chỉ làm ấm bộ nhớ đệm.
- Kết quả: không card 1.000 hàng 1,37 → 0,40 ms/câu; 200.000 hàng 16 luồng 292 → 441–475 câu/giây. Có card 1 triệu vector: chỉ 1 người hỏi nhanh hơn (p50 5,07 → 4,32 ms), nhiều người không đổi.
- Kết quả âm/giới hạn: có card, chấm lại float32 đã ở trên card nên không hưởng lợi; 82% thời gian tường nằm trong khoá card, ~1/3 trong đó là xếp lệnh và kéo kết quả khi card rảnh (trần gối lượt ~1,4× ở 200.000 hàng, chưa làm vì cần nhân đôi vùng nhớ).


### SynVec: đệm kết quả chính xác cho câu hỏi lặp (15/12/2026, lượt 3)

- **Nguyên tắc.** Tăng thông lượng mà kết quả vẫn y hệt: đệm theo (vector, k, bộ lọc, tuỳ chọn) gắn với một số phiên bản của bộ sưu tập; mọi thay đổi chỉ mục/cấu hình tăng phiên bản. Chỉ cất khi phiên bản không đổi trong lúc tính (đọc trước, kiểm lại lúc cất), trả bản sao. Bộ có ttl bỏ qua. Nguồn: `H:/SynVec/synvec/cache.py`, `collection.py::_ask/_cache_keys`.
- **Số đo** (`H:/SynVec/bench_cache.py`, 200.000 × 768, RTX 4070 dùng chung, 16 luồng, 6 giây mỗi ca): không đệm 1.246–1.343 câu/giây; đệm bật, vector luôn mới 1.188–1.241 (chi phí 0–7%, trong nhiễu); 2.000 câu khác nhau lặp 10.889; 200 câu khác nhau lặp 14.644.
- **Kết quả âm tính / bẫy.** (1) Đệm làm hỏng các bài kiểm thử đếm lượt quét và hàng chờ vì chúng hỏi lặp cố ý: một bài chờ hàng chờ đầy treo vô hạn (câu trúng đệm không bao giờ xếp hàng). Cách xử lý: các bài đó đặt `result_cache=0`. (2) Độ nóng đoạn (rebalance) tính theo lượt quét thật nên câu trúng đệm không làm đoạn nóng lên; đúng về ngữ nghĩa nhưng bài kiểm thử phải tắt đệm. (3) `searches` phải cộng cả câu trúng đệm, nếu không số đo theo người thuê sai. (4) Lợi ích chỉ có khi có câu lặp y hệt; không giúp tải toàn câu mới.
- **Tái hiện.** `cd H:\SynVec; python bench_cache.py 200000 <thư mục tạm>`; kiểm thử `python -X utf8 -m unittest discover -s tests` (247 bài, ~350 giây có card).

## SynVec: mở vòng float64 trên card; vì sao không gối lượt (15/12/2026, lượt 3)

- **Nguyên tắc.** Tối ưu card không được đổi kết quả: giữ nguyên thứ tự `mul.rn` rồi `add.rn` từng chiều (không FMA, không cộng lại thứ tự), chỉ nạp bộ nhớ trước theo khối 8. Nguồn: `H:/SynVec/synvec/kernels.py` (`_exact_source`, `EXACT_UNROLL`).
- **Số đo** (200.000 hàng × 768, RTX 4070 dùng chung với ứng dụng khác, `H:/SynVec-work/prof/stage.py 200000 6`): bước chấm lại float64 ~0,6 ms → ~0,15 ms mỗi lượt (m = 6). Toàn vòng (`lock.py 200000 16`): 1.680 câu/giây so với 1.762 trước đó, tức không khác trong nhiễu; `finish` vẫn 1,3 ms/lượt vì chờ quét điểm dao động 1–8 ms theo tải card chung.
- **Kết quả âm tính.** (1) Tiết kiệm 0,5 ms trên 2,7 ms/lượt không hiện ra ở thông lượng trên card dùng chung. (2) Gối lượt N+1 lên lượt N (double buffer) đã phân tích và không làm: ô trạng thái lỗi chung bị `begin()` xoá nên mất quy tắc "lỗi chỉ làm hỏng câu của nó", `d_scores` dùng chung với bộ nhớ nới ứng viên, bản chép D2H trên luồng mặc định chờ kernel lượt sau; lợi tối đa ~1,3 lần, rủi ro cao.
- **Tái hiện.** `cd H:\SynVec; python -X utf8 -m unittest discover -s tests` (247 bài + bài mới về chiều quanh ranh giới khối 8, `tests/test_dims.py`).

## SynVec: làn nhanh HTTP bằng Rust, đã thử và bỏ (15/12/2026, lượt 4)

- **Giả thuyết.** Qua HTTP 16 người hỏi mất ~30% thông lượng so với gọi trong tiến trình (1.130–1.240 so với ~1.700 câu/giây ở 200.000 × 768) vì luồng ổ cắm của Python tranh GIL với luồng đang xếp lệnh card (lượt trên card 4,2–4,9 ms so với 2,7 ms; khoá card bị giữ 87% thời gian, `H:/SynVec-work/prof/httpturn.py`).
- **Phương pháp.** Làn nhanh Rust chỉ dùng thư viện chuẩn: luồng Rust đọc khung (đầu + Content-Length) ngoài GIL, gọi Python một lần mỗi yêu cầu, trả kết nối cho Python với yêu cầu lạ; mã và bài kiểm thử ở `H:/SynVec-work/front-lane/` (`front.rs`, `test_front.py`, `lane.patch`). Đo: `bench_http.py --rows 200000 --gpu 0 --clients 16 --workloads search --seconds 4 --rounds 2`, xen kẽ bật/tắt, đệm kết quả tắt; RTX 4070 dùng chung, Windows 11, Python 3.14, rustc 1.100 (bộ công cụ GNU).
- **Kết quả âm tính.** Tắt 1.164 / 1.133, bật 1.171 / 1.069 câu/giây; lượt trên card 4,5–4,8 ms (tắt) và 5,0–5,3 ms (bật); `health` và bộ sưu tập nhỏ không nhanh hơn. Điểm nghẽn là công việc Python của mỗi yêu cầu (JSON → mảng → câu trả lời), không phải đọc ổ cắm. Thử thêm: `sys.setswitchinterval(0.0005/0.0001)` tệ hơn; `PyDLL` thay `CDLL` cho lệnh card không đổi.
- **Bài học phương pháp.** Một đo nhỏ (`front.answer` 16 luồng chỉ chậm hơn `col.search` ~5% trên bộ nhỏ) đã gợi ý ổ cắm không phải thủ phạm; nên đo trước phần "công việc Python mỗi yêu cầu" khi đang tranh luồng với luồng giữ khoá, rồi mới viết mã mới.
- **Đính chính (16/12/2026).** Lượt đo trên đã gửi `vector_b64` và chạy khi Windows đang bóp tốc độ tiến trình nền; kết luận "nghẽn ở JSON → mảng" không đúng, xem mục kế tiếp. Bật/tắt làn Rust chưa được đo lại ở đủ tốc độ.

## SynVec: ảnh chụp không chặn câu tìm, gộp fsync cho ghi đồng thời (16/12/2026)

- **Cách đo.** 768 chiều, RTX 4070, Windows 11, Python 3.14.5, tắt EcoQoS, trong tiến trình, đệm kết quả tắt; bản cũ và bản mới chạy xen kẽ. Lệnh: `H:/SynVec-work/prof/stalls.py 1000000` (1 triệu hàng, 8 luồng hỏi, 2 lượt mỗi bản) và `H:/SynVec-work/prof/writers_ab.py` (bộ nhỏ, 5 giây mỗi ca, 5 lượt mỗi bản).
- **Nguyên lý 1.** Chỉ mục chỉ-thêm (hàng dưới `used` bất biến, riêng cờ còn sống đổi tại chỗ) cho phép chốt ảnh chụp bằng một lần chép phần khả biến nhỏ rồi ghi đĩa ngoài khoá. Câu tìm chậm nhất khi đang chụp: 4.050/2.708 ms → 28/72 ms (không chụp: 13–39 ms). Tệp ảnh chụp giống bản cũ từng byte trên cùng dữ liệu (so SHA-256).
- **Nguyên lý 2.** Gộp giao dịch kiểu leader/follower (group commit), giữ `synchronous=FULL`. 16 người ghi lẻ: trung vị 1.642 → 7.654 hàng/s trên bộ nhỏ; 941/910 → 5.203/2.773 trên bộ 1 triệu hàng. 1 người ghi: 1.955 → 1.970 (không đổi, như dự đoán).
- **Bài học đo lường.** p99 gần như không lộ lỗi ảnh chụp (11–13 ms) vì chỉ vài câu dính; phải nhìn độ trễ lớn nhất. fsync dao động gần 5 lần giữa các lúc đo (1 người: 392–2.113 hàng/s), nên so một lượt trước với một lượt sau có thể kết luận sai; cần chạy xen kẽ.
- **Nguồn.** `H:/SynVec/CSDL.md` (đoạn "Hai điểm nghẽn ngoài đường đọc thuần"), `H:/SynVec/synvec/collection.py`, `H:/SynVec/tests/test_snapshot_online.py`, `H:/SynVec/tests/test_group_commit.py`.

## SynVec: đo từng bước một yêu cầu HTTP; EcoQoS là biến gây nhiễu lớn (16/12/2026)

- **Phương pháp.** Bấm giờ từng bước trong máy chủ thật, 200.000 × 768, `vector_b64`, k = 10, đệm kết quả tắt, người hỏi ở tiến trình riêng, 6 giây mỗi ca, 2 vòng (`H:/SynVec-work/prof/steps.py 200000`, thêm `--as-is` để giữ chế độ bóp). RTX 4070 (driver 610.88) dùng chung, Windows 11, Python 3.14.5, NumPy 2.5.4, 20 luồng CPU, seed 1.
- **Chi phí từng bước (1 người).** Tìm (card + kết quả) 1,70–1,90 ms; phần đầu 18 µs, kiểm khoá 10, nhận thân 9, vỏ JSON 10, base64 12, JSON trả lời 20, số đo 6, gửi 46. Ngoài tìm kiếm chỉ ~0,17 ms, không đáng viết lại bằng Rust.
- **Ablation EcoQoS (16 người, câu/giây).** Đủ tốc độ: HTTP 2.465/2.701, không ổ cắm 3.194/2.918, gọi thẳng 3.630/3.411. Để Windows bóp: HTTP 1.082/1.146, không ổ cắm 1.484/1.458, gọi thẳng 1.834/1.617. Chạy lại đủ tốc độ ngay sau: HTTP 2.540/2.654.
- **Áp dụng.** `synvec serve` mặc định xin đủ tốc độ (`full_speed: false` để tắt). Máy chủ thật, xen kẽ 2 vòng, 5 giây: tắt 1.172/1.182 câu/giây (p50 12,3/13,0 ms), bật 2.192/1.708 (p50 6,9/7,8 ms) (`H:/SynVec-work/prof/serve_ab.py`). Chưa đo điện năng.
- **Bài học phương pháp.** Đo thông lượng trên Windows 11 từ tiến trình nền phải kiểm soát EcoQoS cho cả máy chủ lẫn người hỏi (`bench_http.py` đã làm); nếu không, "điểm nghẽn" suy ra có thể là sản phẩm của bộ lập lịch. Nguồn: `H:/SynVec/CSDL.md`, `H:/SynVec/synvec/fullspeed.py`.

## Nhân ma trận int8 qua tensor core trong lõi (2026-12-16)

- **Nguyên lý.** Tích số nguyên cộng int32 không phụ thuộc thứ tự cộng, nên đổi sang tensor core (`mma.sync.m16n8k32.s8`) cho kết quả giống từng giá trị với NumPy (kể cả tràn int32, cùng cuốn vòng). Vì thế là đường mặc định; số thực (f16/f32) thì đổi kết quả nên chỉ có thể là lựa chọn lúc chạy. Chọn làm phép cấp cao từ Python chứ **không** thêm lệnh vào bộ lệnh (không đổi định dạng chương trình): tensor core chạy theo cả warp 32 luồng, trái mô hình mỗi luồng một phần tử, và CPU/Vulkan sẽ cần ngữ nghĩa nhóm.
- **Kết quả** (RTX 4070, driver 610.88, NumPy 2.5, hạt giống 2026, trung vị 15 lần, card dùng chung ~40% bận): chỉ nhân 1024²/2048²/4096² = 0,145/0,303/1,53 ms (4096² ≈ 90–100 nghìn tỉ phép/giây); trọn gói 3,5/14,2/42,7 ms; NumPy f32 BLAS 18,9/94,7/484 ms. Chi tiết, lệnh: `results/int8_matmul.md`, `bench/int8_matmul_bench.py`, `tests/test_int8_matmul.py`.
- **Ablation tối ưu nhân.** Bản đầu (ô 16×32 mỗi warp, đọc thẳng bộ nhớ chung): 4096² 6,59 ms (≈ 20,8 nghìn tỉ phép/giây). Bản chia ô qua vùng nhớ dùng chung (khối 64×64, đệm 20 từ/hàng chống đụng bank): 1,53 ms, nhanh ~4,3–4,8 lần.
- **Bài học đo lường (kết quả âm tính về "nhân chậm").** Trọn gói 4096² ở bản đầu là 700 ms. Đo từng bước cho thấy thủ phạm là máy chủ: chuyển vị B int8 bằng NumPy ~110–124 ms, cắt kết quả ~11 ms, đệm ~6 ms; không phải nhân. Chuyển đệm/chuyển vị lên card và cắt trong nhân: 42–46 ms. Rút ra: ở cỡ lớn chi phí sao chép trên máy chủ có thể lấn nhân; luôn tách "chỉ nhân" khỏi "trọn gói". Một phần 700 ms có thể là nhiễu từ phiên khác trên cùng card.
- **Đường chạy khắp nơi.** Chương trình SynBit dùng `dot4` (một luồng một phần tử) chạy trên CPU/Vulkan/CUDA, khớp NumPy từng giá trị: 1024² trọn gói CPU 38,4 / Vulkan 24,8 / CUDA không tensor 15,3 ms, so tensor 3,5 ms và NumPy int32 ~1,6–1,9 s (`results/int8_matmul.md`, một lượt đo).
- **f16 là lựa chọn bật khi chạy, không phải mặc định.** Tích f16×f16 chính xác trong f32; sai lệch chỉ đến từ thứ tự/độ chính xác cộng của tensor core, nên đổi kết quả so với NumPy → theo quy tắc dự án chỉ gọi rõ (`synbit/f16_matmul.py`), không card sm_80+ thì báo `NoTensorCore`, không lùi âm thầm. Cùng card/cỡ/dữ liệu lặp lại giống từng bit; số nguyên nhỏ (tổng < 2^24) khớp NumPy từng bit. Số đo (RTX 4070, hạt giống 2026, N(0,1), trung vị 15 lần; `PYTHONPATH=. python bench/f16_matmul_bench.py 15`): chỉ nhân 1024²/2048²/4096² = 0,083/0,48/3,0 ms (4096² ≈ 46 nghìn tỉ phép/giây); NumPy f32 BLAS 5,5/37,7/518 ms. **Kết quả đáng ghi:** sai số tensor f16 lớn hơn BLAS f32 khoảng 1,6–10 lần (2048²: 1,2e-3 so với 1,2e-4) nhưng dưới 1,3% cận lý thuyết `|a|@|b|·K·2^-23`. Nguồn: `results/f16_matmul.md`, `tests/test_f16_matmul.py`.
- **Vulkan cooperative matrix (đã vào lõi, 2026-12-16).** RTX 4070 (driver 610.88, Vulkan 1.4.341) báo `VK_KHR_cooperative_matrix` s8×s8→s32 cỡ 16×16×32 (`experiments/coop_matrix/probe.py`). SPIR-V tự lắp bằng tay (không có trình biên dịch shader) trong `rust/src/coop.rs`; tích lũy số nguyên nên **khớp NumPy int32 từng giá trị**, kể cả tràn int32 (K=140000) và cạnh lẻ; là phép cấp máy, không đổi định dạng chương trình. **Chia ô là yếu tố chính:** chỉ nhân, 4096², mỗi nhóm luồng tính khối (16·tm)×(16·tn): 1×1 ≈ 10, 2×2 ≈ 20, 4×2 ≈ 26, **4×4 ≈ 30–41**, 8×4 ≈ 5 (tràn thanh ghi), 4×8 ≈ 14–30 nghìn tỉ phép/giây; CUDA tensor đã chia ô 90–100. Các số 2–8 nghìn tỉ của bản không chia ô bị card dùng chung làm nhiễu: đo trên máy dùng chung phải lặp lại nhiều lần. **Bẫy:** vùng nhớ máy đọc kết quả về không có `HOST_CACHED` thì 4096² trọn gói 351 ms, có thì 79 ms (BLAS float32 494 ms). Lệnh: `PYTHONPATH=. python bench/int8_matmul_bench.py 9 --coop`; `python experiments/coop_matrix/int8_coop.py 4x4 1024 2048 4096`; hạt giống 2026 (`default_rng`). Chưa thử AMD/Intel. Nguồn: `results/int8_matmul.md`, `rust/src/coop.rs`, `tests/test_int8_matmul.py`.
- **Chưa làm.** So với cuBLAS/cutlass, card AMD/Intel cho đường Vulkan, tải vector, cho người gọi đưa sẵn mảng kết quả.

### Số nguyên nhỏ, ít chép, tự chọn ô, cách đo (2026-12-17)

- **Nguyên lý.** Bốn hướng cùng giữ kết quả giống từng bit nên đều vào đường mặc định: (1) bớt chép qua lại: `Weights` giữ B (trọng số) trên card, vùng nhớ chỉ lớn lên và dùng lại, chỉ gửi byte thật (đệm số 0 làm trên card); (2) int4 trên tensor core (`mma.m16n8k64.s4`), vẫn là số nguyên chính xác; (3) tự đo cỡ ô Vulkan trên từng card và ghi nhớ theo tên card; (4) đo theo trần phần cứng: trần chép (byte / tốc độ đường nối đo tại chỗ) và % đỉnh tính toán (đỉnh do người chạy đưa vào, `--peak-tops`).
- **int4 không cần nhân riêng.** Với cùng số byte mỗi hàng, cách xếp từ 32 bit vào `mma` của s4 k64 trùng s8 k32, nên một khuôn `mm<BITS>` phục vụ cả hai; gói hai số 4 bit vào một byte trên card (nửa thấp = k chẵn). Giá trị ngoài [-8, 7] bị nhân đệm báo (mã 2 → `ValueError`), không âm thầm cắt.
- **Kết quả** (RTX 4070, driver 610.88, Windows 11, NumPy 2.5, hạt giống 2026; máy dùng chung: CPU 13–91%, card 3–30% do phiên khác): chỉ nhân CUDA chạy liền 4096² int8 1,455 ms ≈ 94 nghìn tỉ phép/giây ≈ 40% của 233 (int8 dày theo các trang thông số bên thứ ba; NVIDIA ghi 466 "AI TOPS" là số có thưa); int4 0,74–0,85 ms ≈ 160–170. Trọn gói 4096² int8 10,3 ms / giữ B 6,7 ms / int4 8,7 ms so với trần chép 7,3 ms và NumPy f32 441 ms. Vulkan ô 4×4 trọn gói 4096² 42–56 ms (card bận). Nguồn: `results/int8_matmul.md`, `bench/int8_matmul_bench.py`.
- **Kết quả âm / bẫy đo.** (a) `.copy()` thừa sau khi tải kết quả về: 64 MB vào bộ nhớ mới tốn ~15 ms do cấp trang lần đầu, trọn gói 4096² 44 → ~10–23 ms khi bỏ. (b) Card nghỉ hạ xung nhịp (210–495 MHz, P5): xen giữa NumPy làm "chỉ nhân" 2048² ra 3,0 ms thay vì 0,21 ms, nên "chỉ nhân" phải đo liền nhau, còn so sánh trọn gói thì xen kẽ. (c) Tự chọn ô đo lần lượt từng ô khi card đang nguội cho thứ tự sai (1×1 2,77 ms giảm đều ~0,24 ms mỗi ô theo thứ tự đo); đo xen kẽ theo vòng sau một vòng nóng máy thì đúng (4×4 0,073 … 1×1 0,237 ms ở 1024³). Nguồn: `synbit/int8_matmul.py` (`tune_coop`), `results/int8_matmul.md`.
- **Kiểm thử.** 31 bài int8/int4 (mọi đường, mọi cỡ ô cùng kết quả, vùng dùng lại lớn → nhỏ → lớn, `Weights`, ghi nhớ ô, ép ô bằng `SYNBIT_COOP_TILE`) + 9 bài f16: đạt. Chưa thử int4 tràn int32 (cần K > 33 triệu). Nguồn: `tests/test_int8_matmul.py`.
- **Cần người dùng.** Đo trên card AMD/Intel/máy khác, bài đo do người ngoài viết, một lần đo lúc máy rảnh hoàn toàn.

### Nạp trước, lượng tử lại trên card, kiểm Freivalds, thưa 2:4 (2026-12-17, chiều)

- **Nguyên lý.** Cả bốn cách đều giữ kết quả giống từng bit (chỉ có phép số nguyên), nên đều nằm trong đường mặc định, không phải bật riêng. "An toàn mà vẫn nhanh": phép kiểm kết quả rẻ hơn tính lại nhiều lần.
- **Lượng tử lại trên card (requant).** s = c + bias[n] (int32, tràn thì quay vòng); p = int64(s)·mult + (shift > 0 ? 2^(shift−1) : 0); y = kẹp(p >> shift, lo, hi), shift 0..62. Bảng N×3 int32 (bias, mult, shift) được tạo một lần, khóa chỉ đọc, card nhớ bảng đã gửi. Tải về 1 byte thay vì 4 byte mỗi ô. Python (NumPy int64) là bản đối chiếu.
- **Nạp trước (cp.async 2 tầng).** Hai ô 128×128 (256 luồng) và 64×128. Luật chọn: dùng 128×128 nếu số khối ≥ một "đợt" (số khối mỗi SM × số SM, hỏi driver), không thì 64×128.
- **Thưa 2:4 (`mma.sp`).** Mỗi nhóm 4 trọng số giữ 2. Mỗi 128 phần tử K lưu 64 byte giá trị + 4 từ chỉ mục; tính Cᵀ = Ws·Aᵀ. Chỉ cho int8 trên CUDA. Nguồn bố cục: PTX ISA 8.5 (https://docs.nvidia.com/cuda/pdf/ptx_isa_8.5.pdf), CUTLASS `cutlass/arch/mma_sparse_sm80.h`.
- **Kiểm Freivalds.** Hai vectơ ngẫu nhiên uint64, tính mod 2^64: kiểm A·(B·r) = C·r. Kết quả đúng thì không bao giờ báo sai. Kết quả sai thì lọt với xác suất ≤ 2^-66, với điều kiện K ≤ 131071 (int8) hoặc ≤ 33554431 (int4) để int32 không tràn. Trên card: u = B·r làm một lần, sau đó tính v = A·u và w = C·r rồi tải về so. Sai thì báo lỗi `ResultMismatch`.
- **Cách đo.** RTX 4070 (46 SM, compute 8.9), driver 610.88, NVRTC 12.9, Windows 11, hạt giống 2026. Lệnh: `bench/int8_matmul_bench.py --only tech --runs 7` (và `--runs 9` cho hai cỡ nhỏ sau khi sửa). "Chỉ nhân" = 20 lần chạy liền rồi mới chờ, chia 20; lấy nhỏ nhất của 21 vòng xen kẽ. Máy dùng chung (CPU ~41%).
- **Kết quả chỉ nhân (ms; dày / dày+requant / 2:4 / 2:4+requant).** 16×4096²: 0,036 / 0,037 / 0,031 / 0,031. 256×4096²: 0,095 / 0,095 / 0,071 / 0,078 (90 → 121 nghìn tỉ phép/giây). 1024³: 0,035 / 0,036 / 0,031 / 0,036. 2048³: 0,153 / 0,151 / 0,118 / 0,141. 4096³: 1,012 / 1,029 / 0,890 / 0,956 (136 → 154). Requant gần như không tốn thêm trong nhân.
- **Kết quả trọn gói (ms; int32 / requant / +kiểm / 2:4 / 2:4+requant+kiểm).** 4096³: 8,53 / 4,51 / 7,36 / 8,09 / 4,88. 2048³: 4,40 / 2,81 / 4,15 / 3,97 / 2,91. 256×4096²: 0,725 / 0,497 / 0,763 / 0,646 / 0,636. 16×4096²: 0,278 / 0,261 / 0,393 / 0,271 / 0,381. Mọi dòng khớp NumPy (bỏ kiểm 4096³ vì quá lớn cho CPU). Ở cỡ lớn, tải về chiếm phần lớn thời gian nên requant giảm ~45%. Kiểm Freivalds tốn ~0,1 ms ở cỡ nhỏ, còn ở cỡ lớn rẻ hơn tính lại hàng trăm lần.
- **Kết quả âm.** (a) Không có `#pragma unroll` thì biến cộng dồn bị đẩy ra bộ nhớ, chậm ~1,5×. (b) Nạp `.cg` chậm ~40% so với `.ca`. (c) 3 hoặc 4 tầng nạp trước, ô 64×64 có cp.async, `ldmatrix`, và nhân thưa 256 luồng đều không nhanh hơn. (d) Ở 1024³, 2:4 gần như không lợi (ô quá ít). (e) Requant ở M=16 lúc đầu chậm hơn int32 (0,38 so với 0,30 ms) vì mỗi lần gọi đều dựng lại bảng và gửi lại. Sửa bằng cách card nhớ bảng, Requant giữ bảng chỉ đọc: còn 0,261 so với 0,278. (f) Bẫy đo: chờ card sau mỗi lần chạy cộng thêm ~0,2 ms trên Windows (16×4096² ra 0,27 thay vì 0,036 ms).
- **Kiểm thử.** 45 bài int8/int4 + 9 bài f16 đạt. Các bài gồm: requant so với NumPy, bảng đổi thì gửi lại, tham số sai bị từ chối, Freivalds bắt lỗi cố ý, 2:4 so với nhân dày, dữ liệu hỏng/vượt biên báo lỗi. Nguồn: `tests/test_int8_matmul.py`, `synbit/int8_matmul.py`, `results/int8_matmul.md`, `docs/INT8_MATMUL.md`.
- **Giới hạn.** Requant và kiểm trên Vulkan/dot4 chạy ở máy chủ. Máy dùng chung nên số đo có nhiễu. (Đường thưa trên Vulkan: xem mục dưới.)

### Thưa 2:4 trên Vulkan không cần lệnh nhân thưa (2026-12-17, tối)

- **Nguyên lý.** Vulkan không có lệnh nhân thưa; các phần mở rộng ma trận hợp tác chỉ có nhân dày ([VK_KHR_cooperative_matrix](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html), [VK_NV_cooperative_matrix2](https://docs.vulkan.org/features/latest/features/proposals/VK_NV_cooperative_matrix2.html), [VK_EXT_cooperative_matrix_maintenance1](https://www.phoronix.com/news/Vulkan-1.4.359)). Vẫn được lợi từ 2:4 bằng cách giữ B nén trên card (5/8 số byte) và bung trong nhân vào vùng nhớ dùng chung trước khi nhân dày. Số phép nhân không giảm, chỉ giảm số byte đọc; phép tính số nguyên giống hệt nên kết quả giống từng giá trị với CPU/CUDA.
- **Bố cục.** Mỗi bước K 32 hàng, mỗi cột: 4 từ giá trị (2 byte mỗi nhóm 4) + 1 từ chỉ số (4 bit mỗi nhóm). Nhân bung ghi 8 từ dày mỗi cột vào vùng chung chia hai nửa chẵn/lẻ (4 KB ở ô 4×4), một rào chặn mỗi bước. Bẫy: nạp ma trận hợp tác từ con trỏ u32 tính bước nhảy theo số u32. Nguồn: `rust/src/coop.rs` (`kernel(..., sparse)`, `pack_2_4`), `docs/INT8_MATMUL.md` mục 3.
- **Cách đo.** RTX 4070, driver 610.88, Vulkan 1.4.341, ô 4×4, hạt giống 2026, cùng một B đã `prune_2_4` giữ dày và giữ nén; thời gian nhân theo đồng hồ card, nhỏ nhất của 15 lần. Lệnh: `bench/int8_matmul_bench.py --only sparse`.
- **Kết quả (dày → 2:4, ms).** 16×4096²: 0,137 → 0,117 (0,85). 256×4096²: 0,262 → 0,208 (0,79). 2048³: 0,504 → 0,388 (0,77). 4096³: 3,33–3,37 → 2,56–2,58 (0,77; 41 → 54 nghìn tỉ phép/giây hiệu dụng). 2:4 nhanh hơn ở mọi cỡ ô thử (4×4, 2×4, 4×2, 2×2, 1×4). Ô tốt nhất đổi theo cỡ: M=16 hợp 2×4 (0,101 / 0,075), 2048³ hợp 4×4. Nguồn: `results/int8_matmul.md` mục "2026-12-17 (tối)".
- **Kiểm thử.** Mọi cách đặt 0/1/2 số khác 0 mỗi nhóm, giá trị cực trị, nhóm cuối thiếu, mọi cỡ ô, tràn int32 (K = 140000), lõi từ chối B không theo mẫu. 47 bài int8/int4 + 9 bài f16 đạt; cả bộ 766 bài đạt (15 bỏ qua). Nguồn: `tests/test_int8_matmul.py`.
- **Câu hỏi mở / âm tính.** Chưa tách được tốc độ đến từ việc đọc ít byte hơn hay từ việc đi qua vùng nhớ chung. Nếu là vì vùng nhớ chung thì B dày đi qua vùng nhớ chung có thể cũng nhanh hơn (chưa thử). Bẫy đo: card hạ xung nhịp khi CPU tính bản NumPy để so (16×4096² ra 0,64 thay vì 0,14 ms). Chỉ đo trên một card NVIDIA, chưa thử AMD/Intel.

### Chọn cỡ ô Vulkan theo cỡ kết quả (2026-12-17, khuya)

- **Nguyên lý.** Cỡ ô tốt nhất phụ thuộc hình của kết quả (M × N quyết định số nhóm luồng và hướng đọc B), không phụ thuộc K. Nên chia lớp theo (M, N) — số khối 64 làm tròn lên lũy thừa 2, tối đa 4096 — đo mỗi lớp một lần ở K = 1024 và ghi nhớ theo tên card. Không dùng số nhân xử lý (SM) của card vì Vulkan không cho biết theo cách chung cho mọi hãng; đo trực tiếp thì đúng cho mọi card.
- **Cách đo.** RTX 4070, driver và Vulkan như mục trên, hạt giống 2026, 9 ô xen kẽ theo vòng sau một vòng nóng máy, ms nhân nhỏ nhất của 5 vòng theo đồng hồ card. Lệnh: `PYTHONPATH=. python bench/int8_matmul_bench.py --only tiles --runs 5`.
- **Bằng chứng K không đổi thứ hạng.** 16 hình M ∈ {16,128,512,2048} × N ∈ {512,4096} × K ∈ {1024,4096}: ô nhanh nhất trùng nhau ở hai K trong cả 8 cặp. Ô chọn ở K = 1024 trùng ô nhanh nhất thật ở cả 8 hình của bảng.
- **Kết quả so với một ô 4×4 cho cả card.** 16×1024×512: 1×1, 0,031 → 0,013 ms (2,41×). 16×4096²: 2×4, 0,147 → 0,100 (1,47×). 512×4096×512: 2×4, 0,115 → 0,090 (1,27×). Từ 128×4096² trở lên 4×4 vẫn nhanh nhất (1,00×). Giá lần đo đầu mỗi lớp: 27 ms (512×512) đến 898 ms (4096×4096).
- **Giới hạn.** Đường 2:4 dùng chung bảng ô của đường dày. Một card. Nguồn: `synbit/int8_matmul.py` (`shape_class`, `_coop_tile`, `tune_coop`), `results/int8_matmul.md`, `tests/test_int8_matmul.py`.

## SynVec: giảm độ trễ đuôi khi dọn và khi nạp lô (16/12/2026)

- **Phương pháp.** 600.000 × 768, lô 20.000 hàng, 8 luồng hỏi trong tiến trình, seed 1; đo lần lượt: nạp, chỉ hỏi, hỏi + nạp lô, hỏi + dọn. RTX 4070 (driver 610.88), Windows 11, Python 3.14.5. Bản cũ/mới xen kẽ, 3 cặp (cặp đầu chưa có tối ưu FTS). Lệnh: `SYNBIT_ROOT=H:/SynBit SYNVEC_DIR=<bản> python -X utf8 more.py 600000` trong `H:/SynVec-work/prof`.
- **Kết quả (trước → sau, từng lượt).** Câu chậm nhất khi dọn 4.869/1.130/4.389 → 703/473/765 ms. Câu chậm nhất khi nạp lô 234/193/224 → 96/122/126 ms; p99 187/142/151 → 36/60/70 ms. Nạp 20.908/25.850/25.157 → 36.431/26.747/31.721 hàng/s (nhiễu lớn). Thời gian dọn xong không cải thiện ổn định.
- **Nguyên lý / bẫy.** (1) CPython `mmap.flush` trên Windows không nhả GIL: flush 681 ms làm luồng khác đứng 681 ms, trong khi `os.fsync` 967 ms chỉ làm đứng 3 ms; gọi `FlushViewOfFile` qua ctypes để nhả. (2) `truncate` để nới tệp trên Windows ghi số 0 thật (237 ms cho +384 MB); nới bằng `mmap` dài hơn tệp mất 5 ms. (3) Nới đoạn đang nằm trên card bằng chép DtoD thay vì tải lại (tải lại: 949 ms cho 1 triệu chỗ, giữ khoá). (4) Phần thuần tính toán (nén 8 bit, 73–80 ms/20k hàng) đưa ra ngoài khoá, chạy song song với giao dịch SQLite.
- **Ablation / âm tính (SQLite, 15 lô × 20k).** `executemany` không nhanh hơn; trang 16/32/64 KB giảm thời gian commit nhưng tăng thời gian chèn, tổng không lợi; `cache_size` 256 MB lợi tối đa ~10%. Bỏ `DELETE` FTS theo từng hàng khi bảng FTS rỗng tiết kiệm ~38–60 ms/lô. Script: `H:/SynVec-work/prof/store_ab.py`.
- **Kiểm tính đúng.** Băm kết quả tìm trên card và băm tệp ảnh chụp sau nạp/xoá/dọn (300k × 128) giống hệt bản trước (`same_answers.py`); 273 kiểm thử đạt, 6 bỏ qua. Nhánh flush trên Linux không đổi và chưa đo.
- **Nguồn.** `H:/SynVec/CSDL.md` (đoạn "Câu tìm đứng khi dọn và khi nạp lô lớn"), `H:/SynVec/synvec/{collection,database,store}.py`, `H:/SynVec/tests/test_stalls.py`.

## SynVec: tách luồng dữ liệu và luồng chỉ mục khi nạp — kết quả âm tính (16/12/2026)

- **Giả thuyết.** Cho giao dịch SQLite của lô N+1 chạy gối với cập nhật chỉ mục của lô N sẽ tăng tốc nạp.
- **Phương pháp.** 600.000 × 768, lô 20.000, seed 1, RTX 4070, Windows 11, Python 3.14.5, mỗi lượt một tiến trình mới, 3 vòng xen kẽ, vá lúc chạy. Có ablation bỏ hẳn cập nhật chỉ mục để đo trần. Lệnh: `python -X utf8 lanes.py` trong `H:/SynVec-work/prof`.
- **Kết quả (trung vị, hàng/s).** 1 người: 39.280; 1 người + chỉ mục chạy nền: 41.320 (+5%, trong nhiễu, mất read-your-writes); 4 người: 35.132; 4 người + gối lô: 28.837 (không lợi, dao động 28–41k); bỏ hẳn chỉ mục: 44.851 (+14%).
- **Kết luận.** Trần Amdahl thấp vì ghi SQLite chiếm phần lớn thời gian; không giữ. Nguồn: `H:/SynVec/CSDL.md` (đoạn "Tách luồng dữ liệu và luồng chỉ mục khi nạp").

## SynVec: bỏ ghi trùng vector khi nạp (bản thử 16/12, áp dụng 17/12/2026)

- Nguyên lý: vector float32 đang nằm cả trong BLOB SQLite (WAL rồi checkpoint) lẫn tệp memmap của chỉ mục. Bản thử ghi vector của lô vào tệp nối đuôi, fsync song song với các INSERT và xong trước COMMIT; SQLite chỉ giữ vị trí 8 byte.
- Cách đo: Windows 11, 768 chiều, seed 1, tắt EcoQoS, mỗi lượt một tiến trình mới, 3 vòng xen kẽ, lấy trung vị. `H:/SynVec-work/prof/once.py` (biến N = hàng mỗi lô, B = số lô, MODES).
- Số liệu: lô 20k hàng 39,1k → 82,1k hàng/giây (2,1 lần; trần không ghi vector 96,6k); kho bền 2,64 → 2,03 GB. Lô 2k: 36,8k → 69,7k. Lô 1 hàng: 1.154 → 543 (âm tính: thêm một fsync nối tiếp), nên chỉ dùng tệp cho lô ≥ 512 hàng: lô 1 hàng 1.096 so 1.066, lô 20k 77,7k so 39,9k.
- Ablation âm tính: chỉ đổi page_size 16 KB không nhanh hơn (38,1k); tệp nối đuôi + 16 KB chậm hơn tệp nối đuôi + 4 KB (61,0k so 82,1k).
- **Đã áp dụng 17/12/2026** (phát lại, sao lưu/khôi phục, chép sang máy khác, gom tệp). Đo mã thật so với mã ở commit `12578e3`, cùng máy, 768 chiều, seed 1, mỗi lượt một tiến trình mới, 3 lượt xen kẽ, trung vị: lô 20k (620k hàng) 36.297 → 65.000 hàng/giây (1,79 lần; từng lượt 36,3/33,9/38,3k so 65,0/64,9/78,1k), kho bền 2,554 → 1,927 GB (−25%); lô 100: 26.793 → 24.161 (khoảng các lượt chồng nhau, cùng đường ghi cũ); lô 1: 1.164 → 1.134. Lệnh: `python -X utf8 once_real.py` trong `H:/SynVec-work/prof`.
- Kiểm chứng độ bền: giết tiến trình tại từng điểm (trước khi ghi vector, giữa chừng, trước/sau COMMIT, giữa lúc gom, trước khi xoá tệp cũ) trong `H:/SynVec/tests/test_vector_files.py`; và 100 lần giết ở lúc ngẫu nhiên khi đang ghi lô lớn + gom liên tục (5.007.600 hàng, 1.163 lần gom), so từng byte: 0 mất, 0 sai, 160 s (`H:/SynVec-work/prof/killvec.py`). Giới hạn: giết tiến trình không xoá cache trang của hệ điều hành, chưa thử rút điện máy thật.
- SynVec nút thắt phía máy (17/12): phần card một lượt 16 câu ~3,3 ms trong cả đường ~8–9 ms; begin+finish rỗng 0,045 ms nên gộp nhân lợi tối đa ~1 ms. Chỉ xếp 2c ứng viên thay vì ~800 (và bỏ deepcopy ở đệm): A/B 5 cặp xen kẽ, lượt 16 câu 8,87 → 7,76 ms, 32 luồng 1.556 → 1.768 câu/s, 1 câu không đổi. Nguồn: `H:/SynVec/CSDL.md` mục 8, `H:/SynVec-work/prof/ab.py`.
- Bài học tương thích: bản mã cũ mở được kho mới mà không báo gì và tạo bản sao lưu thiếu toàn bộ vector (thử thật). Đổi cách lưu phải kèm cách làm bản cũ từ chối mở; ở đây `meta.dim` mang thêm lời nhắn để `int()` của bản cũ lỗi. Nguồn: `H:/SynVec/CSDL.md` mục 7.

## Việc nhỏ trên CPU: phí chia mẩu lớn hơn phần tính (17/12/2026)

- Nguyên tắc: chi phí giao một mẩu ở lớp Python (vài µs) đặt sàn cho cỡ mẩu; mẩu tính theo tỉ lệ `n` mà không có sàn thì việc nhỏ bị cắt vụn.
- Kết quả: mẩu lớn dần khi lần chạy còn rẻ: 10k luồng 0,862 → 0,050 ms, 100k 0,852 → 0,120 ms, giống từng bit. Phát hiện bằng cProfile (200 lần gọi 10k luồng sinh 62.000 lời gọi mẩu). Số đo, lệnh, giới hạn: `results/ispc_vs_rust.md` mục "Việc nhỏ bị cắt quá vụn"; mã `synbit/ispc_cpu.py` `_each`, kiểm `tests/test_ispc_cpu.py`.

## Rul (.rl) 1.3.1: cách đạt tốc độ CPU (đọc tài liệu, 17/12/2026)

- Dịch sẵn ra mã máy (tự viết, không LLVM), nhân AVX2/NEON gộp phép trên khối 1024 phần tử, nhiều lõi; số công bố thiếu phần cứng và lệnh chạy, mốc C một lõi. Chưa đọc mã nguồn, chưa đo. Chi tiết và hướng rút ra cho SynBit: `docs/DOI_THU.md` mục "So với Rul".


## Phí cố định của máy khách Python (2026-12-17)
- Phát hiện: `http.client` thêm khoảng 160 µs mỗi lần gọi, không phụ thuộc cỡ mảng. Thay bằng socket trực tiếp thì phần thừa còn 24–66 µs (thư viện nhanh hơn 1,45–1,65 lần cho việc nhỏ), đáp án không đổi.
- Cách đo, số liệu, giới hạn: `results/client_small.md`; chạy lại `bench/client_small_bench.py`; mã ở `synbit/client.py`.

## SynVec: chỉ mục đồ thị trên card, viết bằng SynBit (17/12/2026)

- **Thiết kế.** Kiểu CAGRA: KNN=64 bằng điểm int8 quét toàn bộ, cắt cạnh theo số "đường vòng", 16 cạnh xuôi + 16 cạnh ngược; tìm beam bằng một nhóm 256 luồng / câu (nhân SynBit dùng `shared`, `barrier`, `dot4`), điểm chọn đường là số nguyên, hạt giống `default_rng(1)` nên kết quả lặp lại được. Gần đúng nên chỉ bật lúc chạy (`graph=L`), không lưu vào chương trình. Ứng viên chấm lại float64 trên card bằng đúng nhân PTX của đường chính xác.
- **Số đo.** 1.000.000 × 768 (Cohere), RTX 4070 driver 610.88, Windows 11; HTTP, 8 tiến trình hỏi, 32 câu, 3 × 5 s; recall@10 trên 512 câu so với float32. L = chính xác/32/64/128: recall 0,9994/0,929/0,972/0,990; p50 một người 3,91/1,31/1,91/3,21 ms; câu/s 32 người 2150/2360/2079/2636; 8 người 908/1938/1774/1242. Dựng 219 s, 854 MB trên card. Lệnh: `python -X utf8 -u bench_graph.py`; số thô `H:/SynVec/results_graph_net.json`.
- **Ablation / âm tính.** Chấm lại ứng viên đồ thị trên CPU (đọc `vectors` qua memmap, dưới khoá chung): ~316–400 µs/câu, khiến đồ thị chậm hơn chính xác ở 16–32 người (32 người: 1201/1052/962 câu/s cho L=32/64/128, chính xác 2134). Chuyển sang card (thêm một lượt chờ card mỗi lượt câu hỏi) và chốt kết quả ngoài khoá: trong tiến trình L=64 32 luồng 932 → 2052 câu/s (`H:/SynVec-work/prof/graphhost.py 1000000`).
- **Lưu đĩa.** `graph.bin` giữ cạnh và vị trí nút (130 MB ở 1 triệu), không chép lại mã vector: lúc nạp đối chiếu CRC32 của id và mã int8 các nút, và mọi hàng còn sống trước mốc lúc dựng phải có trong đồ thị; nhờ vậy không phụ thuộc cách các đoạn được tái tạo (ảnh chụp hay phát lại SQLite). `build_graph` tự chụp chỉ mục trước khi ghi, nên tắt đột ngột vẫn nạp được. Đo trong một tiến trình, 1.000.000 × 768, RTX 4070 driver 610.88, 3 lượt: mở có đồ thị 9,4 / 7,3 / 6,7 s, không có 3,0 / 2,7 / 2,9 s, dựng 230 s; kết quả `graph=64` (200 câu, cả điểm) giống hệt trước khi đóng. Lệnh: `python H:/SynVec-work/prof/graphreload.py`.
- **Nguồn.** `H:/SynVec/synvec/{graph,collection,kernels}.py`, `H:/SynVec/tests/test_graph.py` (chấm trên card và trên máy giống từng bit), `H:/SynVec/CSDL.md` mục 3.

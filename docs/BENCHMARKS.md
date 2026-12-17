# Số đo (benchmark) của SynBit

Tài liệu này gom các số đo chính, cách đo, cách đo lại, và quan trọng không kém là **những chỗ SynBit thua hoặc không đáng dùng**. Bảng đầy đủ và số thô nằm trong thư mục `results/` (mỗi mục dưới đây có ghi nguồn). Bản ghi chép dài hơn kèm bài học: [PAPER_NOTES.md](PAPER_NOTES.md). Nếu chưa quen các từ như kernel, luồng, JIT, hãy xem [từ điển nhanh](NGUYEN_LY.md#1-từ-điển-nhanh).

## Mục lục

0. [Cách đọc các con số](#0-cách-đọc-các-con-số)
1. [So với C++ và CUDA viết tay](#1-so-với-c-và-cuda-viết-tay)
2. [So với Python và NumPy](#2-so-với-python-và-numpy)
3. [Lớp mảng kiểu NumPy](#3-lớp-mảng-kiểu-numpy)
4. [Chi phí chuẩn bị](#4-chi-phí-chuẩn-bị-và-độ-trễ)
5. [Vào ra dữ liệu](#5-vào-ra-dữ-liệu)
6. [Cách xếp việc, nhiều luồng và gom lô](#6-cách-xếp-việc-nhiều-luồng-và-gom-lô)
7. [Máy chủ HTTP gom lô](#7-máy-chủ-http-gom-lô-trên-gpu-so-với-node)
8. [Bảng dữ liệu: sắp xếp, gom nhóm, ghép bảng, chọn k](#8-bảng-dữ-liệu-sắp-xếp-gom-nhóm-ghép-bảng-chọn-k)
9. [Bài toán nặng: lượng tử, đồ họa, đồ thị, embedding](#9-bài-toán-nặng-lượng-tử-đồ-họa-đồ-thị-embedding)
10. [Định dạng lưu chương trình](#10-định-dạng-lưu-chương-trình)
11. [Mô hình AI viết kernel](#11-mô-hình-ai-viết-kernel)
12. [Cách đo lại](#12-cách-đo-lại)
13. [Những gì chưa đo](#13-những-gì-chưa-đo)
14. [So đối đầu với Taichi, Warp, Numba](#14-so-đối-đầu-với-taichi-warp-numba)
15. [Benchmarks Game: so với Rust và Go](#15-benchmarks-game-so-với-rust-và-go)
16. [Chạy nhanh trên CPU bằng ISPC](#16-chạy-nhanh-trên-cpu-bằng-ispc)
17. [Sau khi nâng cấp lõi](#17-sau-khi-nâng-cấp-lõi)
18. [Gom nhóm, tra cứu, lọc trùng so với DuckDB](#18-gom-nhóm-tra-cứu-lọc-trùng-so-với-duckdb)
19. [Hàm toán, băm, và các phép đo lẻ](#19-hàm-toán-băm-và-các-phép-đo-lẻ)

## 0. Cách đọc các con số

- **Máy đo:** Windows 11, CPU Intel i5-13600K (20 luồng), card NVIDIA GeForce RTX 4070 12 GB, driver 610.88, Python 3.14, NumPy 2.5, Rust 1.100. **Chưa đo** card AMD hay Intel, chưa đo macOS; Linux mới đo qua WSL2 (mục 17).
- **Máy dùng chung:** lúc đo, nhiều phiên khác cùng chạy việc nên số có dao động. Cùng một chương trình C++ có lúc chậm hơn 1,5 đến 3 lần giữa hai phiên; nhiều ô dao động hơn 2 lần. **Chỉ nên tin các chênh lệch lớn và chiều hướng của kết quả, đừng tin con số tới hàng đơn vị.** Cách giảm nhiễu: đo xen kẽ bản cũ với bản mới trong cùng phiên, lấy trung vị, xem `nvidia-smi` trước khi đo.
- **"Dữ liệu đã nằm trên card":** thời gian không gồm việc chép qua lại giữa RAM và card, tạo ngữ cảnh, biên dịch. Khi tính cả những việc đó và gọi từ Python thì kết quả khác nhiều (xem mục 2).
- **Đúng sai:** mọi phép đo đều phải ra kết quả trùng bản đối chiếu, nếu không bộ đo dừng lại.
- **Hạt giống ngẫu nhiên** cố định (thường là 2024 hoặc 2026) và được ghi trong từng tệp kết quả.
- **Trung vị:** con số "ở giữa" của nhiều lần đo, ít bị ảnh hưởng bởi một lần chạy bất thường.

## 1. So với C++ và CUDA viết tay

Mã đo: `bench/run_bench.py --rust`. Bảng đầy đủ: `results/rust/report.md`; bản tóm tắt: `results/rust/tomtat.md`. Đơn vị là mili giây (ms), càng nhỏ càng nhanh. "C++ tốt nhất" là C++ chạy 20 luồng, có dùng AVX2 nếu bài đó hưởng lợi.

<p align="center">
  <img src="assets/bd-so-voi-cpp.png" width="780" alt="Biểu đồ thời gian của C++, SynBit CUDA và SynBit Vulkan (thang log)">
</p>

| Bài toán | C++ tốt nhất | CUDA viết tay | SynBit (PTX) | SynBit (Vulkan) |
|---|---:|---:|---:|---:|
| Vẽ Mandelbrot 2048×2048, 1000 vòng | 53,22 | 18,73 | **1,13** (46,9 lần) | 1,58 (33,7 lần) |
| Tìm 1 số trong 67 triệu số | 14,61 | 1,05 | 0,91 (16,0 lần) | **0,72** (20,3 lần) |
| 4 triệu lượt tìm trong 16 triệu số đã sắp xếp | 511,90 | 6,03 | **4,24** (120,8 lần) | 4,70 (108,9 lần) |
| Sắp xếp 16 triệu số | 98,76 | 46,84 | 49,10 (2,0 lần) | **39,45** (2,5 lần) |
| Đếm cách xếp 15 quân hậu (tìm quay lui) | 177,76 | **37,34** | 54,01 (3,3 lần) | 49,87 (3,6 lần) |

Số trong ngoặc là nhanh gấp mấy lần C++ tốt nhất.

**Đọc cho đúng:**

- **Chép dữ liệu chưa tính.** Chép qua lại giữa RAM và card mất thêm khoảng 38 ms (tìm 1 số), 24 ms (sắp xếp), 16 ms (tìm nhiều lượt), 4,8 ms (Mandelbrot). Nếu chỉ chạy một lần rồi bỏ, việc sắp xếp và tìm 1 số trên card **không nhanh hơn** C++.
- **Card lợi nhất** khi có rất nhiều phép tính giống nhau và độc lập (tìm nhiều lượt, vẽ fractal).
- **Bài 15 quân hậu** khó cho card vì mỗi nhánh tìm dài ngắn khác nhau, các luồng phải chờ nhau. SynBit thua bản viết tay ở bài này (54 so với 37 ms).
- **Mandelbrot:** bản CUDA viết tay trong bài đo chậm hơn SynBit (18,73 so với 1,13 ms) và số của nó không ổn định (0,8 đến 19 ms trong `tomtat.md`). Chưa điều tra nguyên nhân, nên **đừng đọc đây là "SynBit nhanh hơn CUDA viết tay nói chung"**. Ở bài tìm kiếm và sắp xếp, hai bên ngang nhau.
- **Số C++ trong `tomtat.md`** lấy từ lần đo lúc máy rảnh (ví dụ 73 ms cho 15 quân hậu) để không làm SynBit trông đẹp hơn thực tế. `report.md` là lần đo lúc máy bận (177,76 ms), nên hai tệp chênh nhau là có chủ ý.
- **Dịch của driver (JIT)** mất khoảng 8,5 ms mỗi chương trình và được tính riêng (mục 4).

### Thí nghiệm bỏ từng phần: cấu trúc điều khiển trong SPIR-V

Đo xen kẽ thư viện cũ và mới 3 lần trong một phiên (`results/rust/tomtat.md`):

| Bài | Dịch thành một vòng `switch` lớn | Dựng lại vòng lặp và `if` |
|---|---:|---:|
| 15 quân hậu | 445 ms | 50 đến 52 ms |
| Mandelbrot | 5,2 đến 7,2 ms | 1,75 đến 1,82 ms |
| Quét, tra bảng, sắp xếp | không đổi | không đổi |

### Đã thử nhưng không có lợi

- Đọc độ dài và địa chỉ mảng một lần ở đầu kernel: chỉ nhanh thêm 2 đến 5%, nằm trong mức nhiễu.
- Đổi dạng nhánh, giảm ngân sách trước, thoát lỗi sớm: không lợi gì; thoát lỗi tại chỗ còn chậm hơn (58,7 so với 54 ms).
- Kiểm tra ngân sách vòng lặp tốn khoảng 9% và là bắt buộc.

## 2. So với Python và NumPy

Mã: `bench/python_vs_synbit.py`, kết quả: `results/python_vs_synbit.md`. Cùng một hàm tính được chạy bằng bốn cách: CPython (từng luồng một), NumPy viết tay, SynBit trên CPU, và SynBit trên CUDA/Vulkan. Trung vị 3 lần sau khi làm nóng.

| Tình huống | Kết quả |
|---|---|
| Dữ liệu đã trên card, việc nặng tính toán | SynBit nhanh hơn CPython **400 đến 30.000 lần**. Ví dụ Mandelbrot 1 triệu điểm: CPython 6,7 giây, NumPy 6,9 giây, CUDA 0,2 ms |
| Tra bảng hoặc phép `a*x+y`, dữ liệu đã trên card | Khoảng 100 đến 2000 lần so với CPython |
| **Gọi từ Python với mảng mới mỗi lần** | Lợi ích gần như mất hết. 1 triệu lượt tra bảng mất 1,1 giây (CUDA/Vulkan), trong khi `searchsorted` của NumPy chỉ 54 ms. Phép `a*x+y` 1 triệu phần tử: 1,0 giây so với 3 ms của NumPy |
| Bộ thông dịch CPU của Rust | Chỉ nhanh hơn CPython 1 đến 3 lần. Nó dùng để đối chiếu, không phải để chạy nhanh |

> **Lưu ý:** bảng và đoạn dưới đo **trước** khi nâng cấp lõi ngày 13/12/2026 (truyền mảng bằng con trỏ, giữ ngữ cảnh card). Hai chỗ nghẽn JSON và tạo ngữ cảnh nay đã được gỡ, xem [mục 17](#17-sau-khi-nâng-cấp-lõi). Bảng này chưa được đo lại.

**Chỗ nghẽn thật:** khi gọi từ Python, thời gian chủ yếu mất ở chép dữ liệu qua JSON và tạo ngữ cảnh card mỗi lần, không phải ở card. Cách khắc phục là **phiên giữ dữ liệu trên card**: bài tìm nhị phân 1 triệu lượt trong bảng 1 triệu số, gọi lẻ mất 721 ms, qua phiên CUDA giữ sẵn dữ liệu chỉ 25 ms (nhanh khoảng 28 lần). Vulkan từ 950 xuống 47 ms.

**Kết luận:** việc đơn giản, bị giới hạn bởi tốc độ bộ nhớ, **nên ở lại với NumPy**. SynBit đáng dùng cho việc nặng tính toán, hoặc khi dữ liệu nằm lâu trên card.

## 3. Lớp mảng kiểu NumPy

Mã: `bench/array_bench.py 7`, kết quả: `results/array.md`. Số thực `f32` ngẫu nhiên, hạt giống 2026, trung vị 7 lần, thời gian tính tới khi giá trị về lại Python.

<p align="center">
  <img src="assets/bd-lop-mang.png" width="640" alt="NumPy so với CUDA trên mảng 16 triệu phần tử">
</p>

**Mảng 16.777.216 phần tử (ms; khoảng giá trị qua hai lượt đo):**

| Phép | NumPy | CUDA | Vulkan |
|---|---:|---:|---:|
| `where(x>0, x*2+1, 0).sum()` | 379 đến 398 | 109 đến 112 | 60 đến 139 |
| Tích vô hướng `dot(x, y)` | **35 đến 48** | 95 đến 108 | 78 đến 129 |
| Tạo cả mảng `where(...)` | 343 đến 441 | **16 đến 29** | 28 đến 33 |
| 20 phép nối tiếp rồi `sum` | 1874 đến 2004 | **68 đến 86** | 96 đến 114 |

- **Mảng 1.048.576 phần tử:** NumPy thắng `where().sum()` (21 đến 29 so với 40 đến 46 ms CUDA) và thắng rất xa ở `dot` (0,2 đến 0,9 so với 37 ms). Card thắng khi tạo cả mảng (5 đến 7 so với 21 đến 36 ms).
- **Mảng 65.536 phần tử:** NumPy thắng mọi phép, từ 10 lần đến hàng nghìn lần.

### Mảng nhiều chiều

Mã: `bench/ndarray_bench.py 15`, kết quả: `results/ndarray.md` (ma trận vuông `f32`, trung vị 15 lần).

<p align="center">
  <img src="assets/bd-nhan-ma-tran.png" width="560" alt="Nhân ma trận: NumPy so với CUDA theo cỡ ma trận">
</p>

| Cạnh | Phép | NumPy | CUDA | Vulkan |
|---|---|---:|---:|---:|
| 256 | nhân ma trận | **0,19** | 1,41 | 1,20 |
| 1024 | nhân ma trận | 31,6 | **15,1** | 18,5 |
| 2048 | nhân ma trận | 139,8 | **74,7** | 104,3 |
| 2048 | cộng theo hàng | 6,0 | **3,0** | 3,0 |
| 2048 | cộng theo cột | **1,9** | 3,8 | 4,3 |
| 2048 | chuyển vị rồi cộng | **37,3** | 66,7 | 44,2 |

Mỗi lời gọi có chi phí cố định khoảng 0,6 đến 1 ms, nên ma trận nhỏ thua NumPy.

### Bài học đo: kết quả xấu ban đầu và cách sửa

Bản đầu thua NumPy ở mọi phép. Nguyên nhân **không** nằm ở kernel (chỉ khoảng 23 ms) mà ở "phiên" quanh nó: tính lại mã băm của mảng chỉ đọc, thống kê toàn bộ kết quả, chép thừa dữ liệu. Sau khi bỏ ba việc đó, nhân ma trận 2048² từ 120 xuống 47 ms (đo bằng cProfile). Gộp cộng, min, max vào chính kernel tính phần tử đưa phép `where+sum` 16 triệu phần tử từ 1366 ms xuống 120 ms. Cộng theo cột bằng cách đọc cách quãng thay vì chuyển vị trước: từ 122 xuống 20 ms (ma trận 1024²).

## 4. Chi phí chuẩn bị và độ trễ

Mã: `bench/launch_latency.py`, kết quả: `results/launch_latency_*.json`. Dùng 64 chương trình, mỗi chương trình 29 lệnh, tắt bộ nhớ đệm biên dịch của CUDA (mọi lần dịch đều "nguội"), trung vị 3 lần.

| Giai đoạn (cho một chương trình) | Thời gian (ms) |
|---|---:|
| Từ mã nguồn thành chương trình | 0,35 |
| Từ ảnh thành chương trình | 0,125 |
| Từ chương trình sinh PTX | 0,033 |
| **Driver dịch (JIT)** | **8,5** |
| Tạo ngữ cảnh CUDA (một lần) | khoảng 55 đến 60 |

- **Chỗ nghẽn là driver dịch (JIT)**, không phải đọc ảnh hay sinh PTX. Với 64 chương trình, JIT tốn 498 ms. Một lần chạy bộ thông dịch cho cả 64 chương trình chỉ 0,5 ms.
- **Việc nhỏ** thì bộ thông dịch thắng về tổng thời gian; chỉ nên JIT khi phần chạy chậm thêm hơn 8,5 ms. Với 1 triệu luồng, bản PTX chạy 0,136 ms còn thông dịch 1,0 đến 1,5 ms.
- **Kết quả không tốt:** dịch bằng nhiều luồng không nhanh hơn (driver làm lần lượt); tắt tối ưu (O0) không giảm thời gian dịch mà làm chạy chậm đi 3,3 lần ở 1 triệu luồng.

## 5. Vào ra dữ liệu

Mã: `bench/bandwidth.py`, `bench/fileio_bench.py`, `bench/streaming_bench.py`; kết quả: `results/bandwidth.md`, `results/fileio.md`, `results/streaming.md`.

| Đường truyền | Tốc độ (GB/s) |
|---|---:|
| Ổ cứng quay | 0,13 |
| SSD NVMe | 3,5 đến 6,0 |
| RAM sang card (dùng bộ nhớ ghim) | 7,5 đến 11,5 (thông thường chỉ 1,4 đến 1,7) |
| Card đọc bộ nhớ của chính nó | 182 đến 362 |

- Đọc tệp 1 GB lên card: 2,6 đến 3,6 GB/s. Khi tệp đã nằm trong bộ đệm hệ điều hành: 2,1 đến 4,6 so với 0,38 đến 1,4 khi dùng cách thường (`open().read()` rồi chép).
- Xử lý theo khúc (256 triệu số `f32`, mỗi khúc 4 triệu): CUDA 0,70 đến 0,81 giây so với 0,44 đến 0,48 giây khi cả mảng đã trong RAM.
- **Hệ quả:** đường vào ra chậm hơn bộ nhớ của card từ 30 lần trở lên, nên dữ liệu dùng lại phải nằm sẵn trên card; gói nhỏ (4 KB) phải gom lô.
- **Kết quả không tốt:** trên ổ cứng quay, thêm luồng đọc không giúp ích gì; đọc bỏ qua bộ đệm chậm hơn 27 lần khi tệp đã nằm trong bộ đệm. PCIe 4.0 x16 chỉ đạt khoảng 13 GB/s ở mức cao nhất, chưa rõ lý do. Máy đang bận lúc đo, cần đo lại khi rảnh trước khi đưa vào bài báo.

## 6. Cách xếp việc, nhiều luồng và gom lô

- **Vòng lặp tuần tự hay song song** (`bench/parallel_patterns.py`). Cộng 4 triệu số `u32`: một luồng dùng `for` mất 282 đến 285 ms; chia cho 16.384 luồng rồi gộp hai đợt chỉ mất 0,19 đến 0,36 ms. Cùng tổng số vòng lặp, xếp 32 luồng liền nhau cùng số vòng thì nhanh hơn xen kẽ (0,32 đến 0,44 so với 0,58 đến 0,69 ms), vì cả nhóm 32 luồng phải chờ luồng dài nhất. Việc chia theo khối liền hay đan xen: không khác biệt rõ, nằm trong nhiễu.
- **Chạy chồng nhiều việc trên một card CUDA** (`tests/test_overlap.py`). Với 8 luồng Python, 1 triệu số: từ 188 lên 248 việc/giây; 4 luồng với 10 nghìn số: từ 590 lên 779. Việc nhẹ không nhanh thêm đáng kể vì chỗ nghẽn là Python. Nhiễu rất lớn nên mức lợi 30 đến 70% chỉ đáng tin về chiều hướng, không đáng tin về con số.
- **Gom lô** (`bench/serve_bench.py`). Bảng 16,7 triệu số, 1.048.576 lượt tìm: GPU với lô 16.384 đạt 53 triệu yêu cầu/giây, lô 262.144 đạt 190 triệu. Node 20 luồng: 5,3 triệu; NumPy 1 luồng: 5,8 triệu. Gửi từng yêu cầu lẻ qua Python chỉ đạt 0,1 triệu/giây: **tầng nhận yêu cầu bằng Python mới là chỗ nghẽn, không phải card**.

## 7. Máy chủ HTTP gom lô trên GPU so với Node

Mã: thư mục `server/`, `bench/net_bench.py`; kết quả: `results/net.md`. Công cụ bắn tải chạy cùng máy; mỗi kết nối gửi một yêu cầu rồi chờ trả lời.

| Việc | Số kết nối | SynBit GPU | Node (20 tiến trình) |
|---|---:|---:|---:|
| Quét 262.144 số, mỗi yêu cầu một luồng card | 1024 | 26,9 nghìn/s (p99: 51 ms) | 6,8 nghìn/s (p99: 2,1 giây) |
| Như trên | 64 | 2,2 nghìn/s | **5,8 nghìn/s** |
| Như trên, chia mỗi yêu cầu cho nhiều luồng card (`--reduce`) | 1024 | 47,1 nghìn/s | 4,6 nghìn/s |
| Như trên | 64 | 19,9 nghìn/s | 4,3 nghìn/s |
| Tìm nhị phân (việc nhẹ), quét 16.384 số (việc vừa) | | **Node ngang hoặc hơn** | |

"p99" là thời gian chờ của 1% yêu cầu chậm nhất. Card chỉ thắng khi có rất nhiều yêu cầu chờ cùng lúc. Số dao động hơn 2 lần theo tải máy. Chưa so với Go, chưa có HTTPS. Hai lần đo bị đứt vì Windows báo hết bộ đệm mạng, chưa rõ nguyên nhân.

## 8. Bảng dữ liệu: sắp xếp, gom nhóm, ghép bảng, chọn k

Mã: `bench/tables_bench.py 7`, `bench/topk_bench.py`; kết quả: `results/tables_bench.json`, `results/topk.md`.

- **16 triệu số `i32`, CUDA:** sắp xếp 82 đến 105 ms, gom nhóm 100 đến 117 ms, ghép bảng 55 đến 98 ms. NumPy một luồng: 4950 đến 8000 ms. Với 65.536 phần tử, NumPy bằng hoặc nhanh hơn. Vulkan: 220 đến 720 ms, nghẽn vì mỗi lần chạy kernel tốn cố định khoảng 0,6 đến 0,8 ms.
- **Thử nghiệm sắp xếp theo cơ số:** chia 8 bit mỗi lượt với 4096 phần tử mỗi luồng là tốt nhất ở 16 triệu (khoảng 77 đến 85 ms); 256 phần tử mỗi luồng chậm hơn nhiều (~190 ms). Chia 11 hoặc 16 bit chỉ lợi khoảng 10% ở 65 nghìn phần tử rồi thua ở cỡ lớn.
- **Gộp lệnh gửi cho Vulkan:** sắp xếp 65 nghìn phần tử từ 4,5 xuống 1,7 ms; ghép bảng 1 triệu từ 95 xuống 23 ms.
- **Chọn k giá trị lớn nhất** (16,8 triệu số `uint32`, trung vị 7 lần): trên card (cơ số) với k=100 mất 12,6 ms, so với NumPy 21 đến 55 ms và sắp xếp cả mảng 207 ms. Với k=1 hoặc mảng từ 1 triệu phần tử trở xuống, NumPy nhanh hơn. Trên CPU (`np.partition`): k=100 mất 21,3 ms so với 94,8 ms khi sắp xếp cả mảng.
- **Tự đo ngưỡng:** ngưỡng chung "đủ lớn để gửi lên card" đo được là 32.768 dòng (CUDA) và 65.536 dòng (Vulkan). Riêng chọn k cần ngưỡng cao hơn nhiều: 4.194.304 dòng khi dữ liệu ở máy, 2.097.152 khi đã ở trên card.

## 9. Bài toán nặng: lượng tử, đồ họa, đồ thị, embedding

| Bài | Số đo chính | Nguồn |
|---|---|---|
| Mô phỏng lượng tử 27 qubit (trạng thái 1 GB), CUDA | Khoảng 7 ms mỗi cổng; đo 1 qubit 21 ms; lấy 1000 mẫu 39 ms. Vulkan chậm hơn 10 đến 40 lần | `results/quantum_sim.md` |
| Lan truyền trên đồ thị mờ 3 bước, 1 triệu nút / 20 triệu cạnh | CUDA khoảng 5 ms, NumPy khoảng 530 ms, kết quả giống từng bit | `results/graph_fuzzy.md` |
| Chấm điểm embedding: 500.000 vector × 768 chiều, 16 truy vấn, được xem toàn bộ | CUDA 15,1 đến 15,8 ms, NumPy 399 đến 509 ms | `results/embedding_pipeline.md` |
| Như trên nhưng chỉ 1% vector được xem, quyền xếp liền nhau | 0,27 ms so với NumPy 107 ms. Nếu quyền xếp xen kẽ chỉ nhanh khoảng 2,5 lần | `results/fused_rank.md` |
| Vẽ 720p bằng dò tia trên hàm khoảng cách | SynBit CUDA 1,33 ms; CUDA C++ cùng thuật toán 0,72 ms (ảnh trùng từng điểm); C++ dùng `sqrtf` 0,24 ms (lệch 2 điểm ảnh) | `results/graphics.md` |
| Khung 3D 5 kernel, 1080p | 6,9 ms (chạy lần lượt), 6,6 ms (chạy song song); Vulkan 79 ms | `results/graphics_frame.md` |

**Kết quả không tốt và bài học trong nhóm này:**

- **Lượng tử:** chép toàn bộ xác suất về máy rồi lấy mẫu mất 8,1 giây; lấy mẫu hai bước (cộng nhóm ngay trên card, chỉ chép nhóm trúng) còn 0,04 giây. Chưa làm nóng card thì số đo sai khoảng 20 lần.
- **Đồ thị:** cách "một luồng một nút" sụp ở nút có 631 nghìn cạnh vào (450 ms, ngang NumPy). Cắt mỗi hàng thành mảnh tối đa 32 cạnh còn 10 ms.
- **Khung 3D:** chạy ba kernel song song chỉ lợi 2 đến 6% vì từng kernel đã lấp đầy card. Chi phí tăng gần tuyến tính theo số khối (1080p: 3, 12, 48 khối mất 8,1, 32,5, 147 ms) cho đến khi thêm bước lọc khối theo ô lưới (192 khối: từ 473 xuống 59 ms).
- **Chưa so** với cuStateVec hay Qiskit Aer (lượng tử), Milvus hay cuGraph (đồ thị), FAISS-GPU hay cuVS (embedding).

## 10. Định dạng lưu chương trình

Cơ chế ảnh tự sửa lỗi và kênh in giấy đã được bỏ ngày 13/12/2026; chương trình nay lưu thành dãy byte kèm CRC32 (chỉ phát hiện lỗi). Trên 9 chương trình mẫu (321 lệnh): dãy byte 1816 byte, ảnh đóng bit 3432 byte, dãy byte nén zlib 1299 byte. Các số đo độ chịu lỗi của ảnh là số lịch sử, xem [PAPER_NOTES.md](PAPER_NOTES.md); mã đo tương ứng không còn trong kho.

## 11. Mô hình AI viết kernel

Mã: `bench/agent_tasks.py`; kết quả: `results/llm_write.md`. 16 bài, mỗi bài viết một kernel, chấm bằng đáp án NumPy trên CPU, CUDA và Vulkan (cùng tỉ lệ). Mỗi cấu hình chỉ chạy một lượt, không cố định hạt giống.

| Mô hình | Có tài liệu `AGENT_SPEC.md` | Không có tài liệu |
|---|---|---|
| Sonnet 5.5 | Đúng ngay 16/16 | 11/16, sau khi sửa 16/16 |
| Haiku 5.5 | 15/16, sau khi sửa 16/16 | 10/16, sau khi sửa 15/16 |

Khi thêm thư viện toán vào tài liệu, số token đầu ra giảm khoảng 5 đến 8 lần mà vẫn đúng 8/8 bài (`--suite library`).

**So với công cụ khác trên 16 bài khó hơn, 3 lượt** ([chi tiết](../results/llm_compare.md)), đúng ngay trên 48:

| Mô hình | CUDA | Taichi | Warp | SynBit có tài liệu | SynBit không tài liệu |
|---|---|---|---|---|---|
| Sonnet 5.5 | 48 | 48 | 39 | 46 | 34 |
| Haiku 5.5 | 48 | 47 | 48 | 42 | 21 |

SynBit chưa phải công cụ AI viết đúng nhất; lỗi hay gặp là trộn `i32`/`u32` và cú pháp Python chưa hỗ trợ.

**Sau khi sửa các chỗ hay vấp** ([đã sửa gì](LANGUAGE_HABITS.md)), đúng ngay trên 48, trước → sau, trên 16 bài mới
soạn trước khi sửa: có tài liệu Sonnet 47 → 48, Haiku 38 → 48 (CUDA 48); không tài liệu Sonnet 34 → 36,
Haiku 28 → 39. Trên bộ bài cũ: có tài liệu 46 → 47 và 42 → 46; không tài liệu 34 → 41 và 21 → 26.

## 12. Cách đo lại

```powershell
# Dựng lõi Rust và chạy kiểm thử
.venv/Scripts/python.exe -m synbit.rust_core build
.venv/Scripts/python.exe -m unittest discover -s tests -v

# So với C++ và CUDA viết tay (ghi ra results/rust/report.md)
.venv/Scripts/python.exe bench/run_bench.py --rust

# Từng nhóm riêng
PYTHONPATH=. python bench/python_vs_synbit.py
PYTHONPATH=. python bench/array_bench.py 7
PYTHONPATH=. python bench/ndarray_bench.py 15
PYTHONPATH=. python bench/tables_bench.py 7
PYTHONPATH=. python bench/launch_latency.py --programs 64 --json out.json
python bench/serve_bench.py            # thêm --quick cho bản nhỏ

# Vẽ lại các biểu đồ trong tài liệu (cần matplotlib)
python docs/assets/ve_bieu_do.py
```

**Trước khi đo:** xem `nvidia-smi` và mức dùng CPU; làm nóng card (chưa làm nóng có thể sai tới 20 lần); chạy xen kẽ hai bản cần so sánh; ghi lại phiên bản driver và phần mềm cùng kết quả. Một vài phép đo tạm chưa lưu thành tệp trong kho; chúng được ghi rõ là "chạy một lần" trong [PAPER_NOTES.md](PAPER_NOTES.md).

## 13. Những gì chưa đo

- Card AMD, Intel và các driver khác; Linux và macOS.
- Kernel dài hàng trăm lệnh (thời gian định vị lỗi tăng theo số lệnh).
- So đối đầu với Slang, Futhark: [DOI_THU.md](DOI_THU.md) mới chỉ đối chiếu tài liệu, chưa đo. Taichi, Warp, Numba đã đo ở [mục 14](#14-so-đối-đầu-với-taichi-warp-numba).
- Đo lại các số băng thông và chép dữ liệu khi máy rảnh, trước khi đưa vào bài báo.

## 14. So đối đầu với Taichi, Warp, Numba

Cùng bài, cùng dữ liệu (hạt giống 2026), mỗi công cụ chạy trong tiến trình riêng, tắt bộ nhớ đệm kernel trên đĩa. 3 vòng, mỗi vòng đổi thứ tự, lấy trung vị. Python 3.12.12, Taichi 1.7.4, Warp 1.20.1, Numba 0.68.1, RTX 4070. Bảng đầy đủ (có cả Vulkan, Numba, NumPy): [results/duel.md](../results/duel.md).

Lượt đo mới hơn (5 vòng, có khoảng thấp–cao, chỉ chạy khi máy rảnh, có phần so cùng lượng việc): [results/duel_v2.md](../results/duel_v2.md). Bảng dưới là lượt cũ.

Đơn vị mili giây, càng nhỏ càng tốt. "Trên card" là dữ liệu đã nằm sẵn trên card; "trọn gói" là đưa mảng NumPy vào, lấy mảng NumPy ra; "lần đầu" gồm cả dịch kernel.

| Bài | Đo | SynBit (CUDA) | Warp | Taichi | CUDA viết tay |
|---|---|---:|---:|---:|---:|
| Mandelbrot 2048² | lần đầu | 22 | 393 | 170 | 8,6 |
| | trên card | 1,10 | 0,93 | 1,10 | 0,76 |
| | trọn gói | 7,8 | 8,4 | 12,8 | |
| 4 triệu lượt tìm nhị phân | lần đầu | 36 | 187 | 166 | 24 |
| | trên card | 4,45 | 4,58 | 5,05 | 4,37 |
| | trọn gói | 27,5 | 27,8 | 66,7 | |
| a·x+y, 16 triệu số | lần đầu | 68 | 179 | 186 | 52 |
| | trên card | 0,74 | 0,55 | 8,62 | 0,50 |
| | trọn gói | 57,9 | 58,1 | 301 | |
| Tổng 16 triệu số nguyên | lần đầu | 55 | không có | 436 | |
| | trên card | 0,51 | không có | 2,01 | |
| | trọn gói | 14,9 | không có | 63 | |
| a·x+y, 1024 số | lần đầu | 0,90 | 11,4 | 8,6 | 0,74 |
| | trên card | 0,075 | 0,050 | 0,755 | 0,010 |
| | trọn gói | 0,092 | 0,30 | 2,51 | |

**Đúng sai.** SynBit và CUDA viết tay trùng từng giá trị với bản đối chiếu. Warp và Taichi lệch ở hai bài số thực (khoảng 2,6 triệu trên 16 triệu giá trị của a·x+y; hàng nghìn điểm ảnh Mandelbrot), do chế độ mặc định cho phép gộp nhân-cộng hoặc nới luật số thực. Đây là đánh đổi: SynBit giữ kết quả giống hệt nhau giữa CPU, CUDA, Vulkan nên không dùng các cách đó.

**Chỗ SynBit thua.**

- Mandelbrot trên card: chậm hơn CUDA viết tay khoảng 45%, hơn Warp khoảng 18%.
- a·x+y trên card: 0,74 so với 0,55 (Warp) và 0,50 (viết tay). Lớp phiên còn tốn thêm khoảng 0,26 ms so với gọi kernel trần (0,48).
- Gọi rất nhỏ: 0,075 so với 0,050 (Warp) và 0,010 (viết tay). Đây là phần Python của lớp phiên.
- Trọn gói a·x+y và tổng: Numba trên CPU nhanh hơn mọi công cụ GPU (31 và 8 ms) vì không phải chép dữ liệu qua card. Việc nhỏ và đơn giản, dữ liệu đang ở RAM, thì không nên đẩy lên card.

### Hai chỗ chậm đã gỡ trong đợt này

1. Sau khi chạy, `synbit.run` chép **mọi** mảng từ card về, kể cả mảng kernel không hề sửa. Nay chỉ chép mảng có lệnh ghi (`STORE`, phép cộng/min/max nguyên tử). Cả CUDA và Vulkan.
2. `Session.free` trả vùng nhớ card cho trình điều khiển, lần chạy sau xin lại. Nay vùng được giữ lại để dùng cho lần sau (tối đa 64 vùng, trong trần `resident_bytes`).

Đo xen kẽ bản cũ và bản mới, 5 vòng (`bench/transfer_ab.py`, mili giây):

| Việc | Cũ | Mới |
|---|---:|---:|
| Trọn gói a·x+y 16 triệu, CUDA | 74,8 | 53,5 |
| Trọn gói tìm nhị phân, CUDA | 43,9 | 26,9 |
| Phiên: chạy rồi `free`, 16 triệu, CUDA | 3,19 | 0,63 |
| Phiên: chạy rồi `free`, 1024, CUDA | 0,14 | 0,11 |
| Trọn gói a·x+y 16 triệu, Vulkan | 209 | 71 |
| Trọn gói tìm nhị phân, Vulkan | 126 | 69 |
| Phiên: chạy rồi `free`, 16 triệu, Vulkan | 2,59 | 1,78 |

Số Vulkan của bản cũ dao động mạnh theo tình huống (a·x+y từ 93 đến 215 ms, tuỳ trước đó tiến trình đã dùng CUDA hay chưa); **chưa rõ nguyên nhân**. Bản mới ổn định ở 55 đến 71 ms và nhanh hơn trong mọi tình huống đã đo.

```powershell
# Đối đầu (cần môi trường riêng, xem đầu tệp bench/duel_bench.py)
.venv-duel\Scripts\python bench\duel_bench.py
# Cũ so mới: cần một bản synbit_core dựng từ mã trước thay đổi
.venv-duel\Scripts\python bench\transfer_ab.py duong\dan\synbit_core_cu.dll
```

## 15. Benchmarks Game: so với Rust và Go

Đo đủ 10 bài của [Benchmarks Game](https://benchmarksgame-team.pages.debian.net/benchmarksgame/). Rust và Go dùng **chương trình nhanh nhất của mỗi ngôn ngữ trên trang đó, không sửa**; cả ba bên chạy trong **cùng một ảnh Docker** (Debian 12, 16 luồng CPU i5-13600K, RTX 4070). Thời gian là cả tiến trình, kể cả khởi động, như trang gốc; cột "đã chạy sẵn" bỏ mở Python, mở card và biên dịch. Chi tiết và cách đo lại: [results/benchgame.md](../results/benchgame.md).

| Bài (cỡ) | Rust | Go | SynBit trên card | Đã chạy sẵn | SynBit trên CPU |
|---|---|---|---|---|---|
| fannkuch-redux (12) | 0,83 s | 4,62 s | **0,52 s** | 0,27 s | 244 s |
| fasta (25 triệu) | 0,50 s | 0,80 s | **0,34 s** | 0,14 s | 2,6 s |
| k-nucleotide (tệp 25 triệu) | **0,62 s** | 1,04 s | 0,64 s | 0,42 s | 12 s |
| mandelbrot (16000) | **0,16 s** | 0,61 s | 0,27 s | 0,05 s | 32 s |
| spectral-norm (5500) | **0,14 s** | 0,27 s | 0,30 s | 0,05 s | 6,0 s |
| reverse-complement (tệp 10 triệu) | **0,05 s** | 0,07 s | 0,52 s | 0,36 s | 1,6 s |

- Đây là **card so với CPU**. Trên cùng CPU, bộ chạy CPU của SynBit (chạy từng lệnh, để đối chiếu) chậm hơn Rust 5–290 lần.
- Bốn bài trùng khớp từng byte: fannkuch-redux, fasta, k-nucleotide, reverse-complement. SynBit chỉ có số thực 32 bit còn đề bài dùng 64 bit: mandelbrot lệch 0,002% điểm ảnh, spectral-norm đúng 7 số sau dấu phẩy.
- SynBit không làm n-body (50 triệu bước nối tiếp), binary-trees (cấp phát, đệ quy), regex-redux (biểu thức chính quy), pidigits (số nguyên rất lớn).
- Cột "SynBit trên CPU" đo **trước khi có ISPC** (mục 16). Chưa đo lại bảng này với ISPC.

## 16. Chạy nhanh trên CPU bằng ISPC

Nếu máy có ISPC, Python và lõi Rust đều tự dịch chương trình đủ điều kiện ra mã máy khi chạy trên CPU. Go, Node, máy chủ và chế độ tự chọn dùng chung lõi Rust. Xem [điều kiện](TONG_QUAN_KY_THUAT.md#chạy-nhanh-trên-cpu-bằng-ispc), [số đo riêng cho lõi Rust](../results/ispc_vs_rust.md) và [phương pháp](PAPER_NOTES.md).

Đo ngày 14/12/2026: ISPC 1.32.0, i5-13600K, Windows 11; cả tiến trình (gồm mở Python), giây, trung vị các lượt sau lượt đầu; máy đang có việc khác chiếm khoảng 3–4 trên 20 luồng.

| Bài (cỡ) | Bộ chạy cũ | Có ISPC | Nhanh hơn | Lượt đầu (gồm lúc dịch) |
|---|---:|---:|---:|---:|
| mandelbrot (4000) | 2,02 | 0,30 | khoảng 7 lần | 0,69 |
| spectral-norm (5500) | 10,31 | 0,71 | khoảng 15 lần | 1,36 |
| fannkuch-redux (11) | 62 | 1,8 | khoảng 34 lần | 3,9 |

- Số bộ chạy cũ ở fannkuch dao động 40–62 giây: chỉ đọc theo cỡ lớn nhỏ.
- **Không so được** với bảng ở mục 15 (đo trên Linux, cỡ khác). Ở bản thử nghiệm trước khi gắn vào SynBit, kiểu tốt nhất cho mỗi bài vẫn chậm hơn Rust 4–5 lần (cả tiến trình).
- ISPC không phải lúc nào cũng lợi: ở bản thử, fannkuch rẽ nhánh nhiều chạy bằng 8 làn chậm hơn chạy từng luồng.

## 17. Sau khi nâng cấp lõi

Bốn thay đổi: truyền mảng bằng con trỏ thay vì chữ (JSON), giữ ngữ cảnh CUDA, phiên Vulkan giữ sẵn, nới giới hạn thanh ghi. Nguồn: [results/core_upgrade.md](../results/core_upgrade.md). Trung vị ms cả lời gọi từ Python, gồm chép dữ liệu (Windows 11, RTX 4070).

| Đường chạy | Số phần tử | Cũ | Mới |
|---|---:|---:|---:|
| CPU | 4.194.304 | 12.145 | 101 |
| CUDA | 1.024 | 284 | 0,22 |
| CUDA | 4.194.304 | 7.896 | 36 |
| Vulkan | 4.194.304 | 6.690 | 68 |

Trên Linux (WSL2), đường mới ở 4 triệu phần tử: CPU 78,9 ms, CUDA 12,8 ms, Vulkan 18,1 ms (Vulkan ở đó chỉ là bản giả lập trên CPU, không phải card).

**Tóm tắt kết quả ngay trên card** ([results/card_summary.md](../results/card_summary.md)): `Session.run` tính tổng, min, max trên card thay vì tải cả mảng về. Ở 16,8 triệu số: `i32` 70,3 → 14,8 ms, `f32` 101,5 → 16,3 ms. Ở 16 nghìn phần tử trở xuống cách cũ nhanh hơn, nên chỉ bật từ 131.072.

## 18. Gom nhóm, tra cứu, lọc trùng so với DuckDB

Nguồn: [results/hashmap.md](../results/hashmap.md). 16,8 triệu dòng, DuckDB 2.0.1 dùng 20 luồng, CUDA tính cả chép lên và đọc về, trung vị 5 vòng (ms).

| Việc | DuckDB | SynBit CUDA |
|---|---:|---:|
| Gom nhóm và cộng | 482 | 201 |
| Tra cứu (DuckDB trả thứ tự bất kỳ) | 408 | 101 |
| Lọc trùng, ít giá trị | 439 | 123 |
| Lọc trùng, gần như mọi giá trị khác nhau | 1.224 | 240 |

**Chỗ thua:** ở 4,2 triệu dòng, DuckDB thắng khi lọc trùng ít giá trị (68 so với 81 ms). Ở 16–65 nghìn dòng, NumPy nhanh hơn CUDA. Khi khóa tra là chỉ số liền nhau, NumPy đọc thẳng (66–68 ms) nhanh hơn tra trên CUDA (101 ms).

## 19. Hàm toán, băm, và các phép đo lẻ

- **Hàm toán** ([results/math_speed.md](../results/math_speed.md)), 4,2 triệu số, dữ liệu đã trên card, lần nhanh nhất trong 5: `exp` 0,20 ms (NumPy một luồng 33 ms), `sin` 0,05 ms (25 ms), `pow` 0,17 ms (129 ms). Chưa gồm chép dữ liệu. Sai số lớn nhất so với NumPy: `pow` 15 đơn vị chữ số cuối, các hàm còn lại tối đa 6.
- **Băm** ([results/hash.md](../results/hash.md)): SHA-256 1 triệu khối 32 byte, dữ liệu trên card: 3,32 → 0,25–0,28 ms sau tối ưu.
- **Chế độ `fast=True`** ([results/fast_mode.md](../results/fast_mode.md)): chỉ nhanh thêm 0 đến 14%, đổi lại kết quả không còn giống từng bit. Mặc định tắt.
- **Cách xếp dữ liệu** ([results/vec_score.md](../results/vec_score.md)): chấm 200.000 vector 768 chiều, xếp theo cột mất 1,49 ms, theo hàng 5,34 ms, cùng phép tính.
- **Nhân ma trận** ([results/matmul_gap.md](../results/matmul_gap.md)): khoảng cách cũ đã đóng. Bản CUDA viết tay chia ô 16×16 nhanh hơn kernel SynBit "mỗi luồng một ô" 2,9–3,2 lần, nhưng phép `@` mặc định của `synbit.ndarray` (mỗi luồng khối 7×7, từ 2026-12-14) nhanh hơn bản viết tay đó mà vẫn giống từng bit và còn kiểm tra biên. Đo lại 2026-12-16, chỉ phần tính, card bận chừng 28%: 1024² 0,51 ms so 0,85 ms; 2048² 4,39 ms so 6,50 ms (lúc card rảnh trước đó 3,48 ms). Chạy lại: `.venv-duel\Scripts\python experiments\matmul_shared\bigger_tiles.py 2048` và `bench\matmul_gap_bench.py --stdout`. Chưa so với cuBLAS (máy không có).
- **Mảng nhỏ** ([results/dispatch.md](../results/dispatch.md)): CPU và card hòa nhau quanh 1.000–4.000 phần tử; tự chuyển mảng nhỏ sang CPU không đáng.
- **Máy chủ HTTP** ([results/transport_split.md](../results/transport_split.md)): việc nặng có 70–95% thời gian là tính, nên đổi giao thức gần như không giúp; chưa làm giao thức mới.

# SynVec/SynGraph so với Milvus: độ nhẹ khi đóng gói cho máy biên (2026-12-14)

Tệp riêng vì `docs/PAPER_NOTES.md` đang được phiên khác giữ; khi rảnh có thể chép mục này sang đó.

Người dùng đã chốt: bản đóng gói phải chạy được cả máy có lẫn không có card NVIDIA.

## Một tệp exe cho cả SynVec và synGraph (bản ngày 14/12, khoảng 22:20)

- Công cụ: PyInstaller 6.22.3, Python 3.14.5, NumPy 2.5.5, Windows 11; mã SynVec và synGraph trong thư mục làm việc lúc đó (cả hai còn đang được sửa, chưa commit hết), lõi `synbit_core.dll`, mã máy quét `synvec_scan.dll`. Không gồm torch/transformers (chưa có tìm theo văn bản).
- Dựng: `powershell -ExecutionPolicy Bypass -File bench\edge_pack\build.ps1 -Out <thư mục>`; ra `synedge.exe` (23 MB) với hai lệnh `synedge vec ...` và `synedge graph <cấu hình.json>`.
- Bấm đúp `synedge.exe` (không tham số) là tự kiểm: chạy thử cả hai dịch vụ bằng dữ liệu giả trên chính máy đó, in ĐẠT/KHÔNG ĐẠT (`selfcheck.py`). Đã đạt trên máy đo, cả khi có và khi ẩn card. Bản dựng để thử máy khác: `dist/may-bien/synedge.exe` (không đưa vào git).
- Thử: `python bench\edge_pack\try_edge.py <synedge.exe>` (chạy với `PATH` chỉ còn thư mục Windows, cần NumPy ở máy đo).
- `launcher.py` tự thêm `"compute": "auto"` cho synGraph (dùng card, không được thì CPU); bản thân máy chủ synGraph chỉ nhận chọn sẵn một kiểu.

| Việc | Có card RTX 4070 | Tắt card |
|---|---|---|
| SynVec 20.000×768: khởi động / một câu / RAM | 1,07 s / 2,2 ms / 254 MB | 0,54 s / 2,8 ms / 103 MB |
| synGraph 5.000×128×2 trường: tìm / đi 2 bước / RAM | 3,6 ms / 3,4 ms / 252 MB | 2,2 ms / 15 ms / 92 MB |

- SynVec: kết quả có card và tắt card giống hệt nhau.
- synGraph: cùng khoá, cùng thứ tự, nhưng điểm lệch tối đa 3,6e-7 (phép nhân trên CPU cộng theo thứ tự khác card). Chưa giống từng bit; đã báo phiên synGraph.
- "Tắt card" là giả lập bằng `CUDA_VISIBLE_DEVICES=-1`. **Chưa thử trên máy thật không có trình điều khiển NVIDIA, chưa thử trên máy sạch** (máy đo không bật Windows Sandbox). Kiểm thay thế: `bench/edge_pack/imports.py` cho thấy các tệp mã máy chỉ đòi thư viện có sẵn của Windows lúc nạp, không đòi `nvcuda`/`vulkan-1`; thư viện Visual C++ nằm sẵn trong exe.
- Bẫy của kiểu một tệp: mỗi lần chạy exe tự giải nén vào `%TEMP%\_MEI*` (khoảng 48 MB); bị tắt ép thì thư mục ở lại. Sau các lượt thử trong ngày có 38 thư mục, 1,8 GB (đã dọn). Bản chạy lâu dài trên máy biên nên tắt dịch vụ đúng cách, hoặc dựng kiểu một thư mục (`--onedir`) rồi đóng thành trình cài đặt.
- Lỗi đã gặp: khi đầu ra bị chuyển hướng trên Windows, `synvec init` sập vì in tiếng Việt bằng cp1252 và mất khoá quản trị. Phiên SynVec đã sửa trong `synvec/__main__.py`; thử lại bằng exe không vá đạt.

- Bản đang giữ dựng lúc 22:25 ngày 14/12 (mã SynVec đến 22:23); `try_edge.py` chạy lại lúc 22:33 cho cùng kết quả như bảng trên. Phiên SynVec lúc đó vẫn đang chạy bộ kiểm thử đầy đủ và có một lượt kiểm phá độc lập, nên đây là bản thử, chưa phải bản chốt.

## Máy không card: thời gian theo số đoạn

Qua exe, gọi HTTP, 768 chiều, số ngẫu nhiên seed 7, top 10, tìm chính xác (không gom cụm). CPU i5-13600K; "4 nhân" là ghim vào 4 nhân hiệu năng (mặt nạ 0x55). Lệnh: `python bench\edge_pack\cpu_limit.py <synedge.exe>`. Tải máy lúc đo: trước khi có mã máy 34–76%, sau 11–38%, nên tỷ số chỉ là gần đúng. Số thô: `results/edge_pack_cpu_limit.json` (trước) và `results/edge_pack_cpu_native.json` (sau).

Mỗi ô ghi theo thứ tự 20 luồng / 4 nhân.

| Số đoạn | Một câu trước (ms) | Một câu có mã máy (ms) | 8 người hỏi trước (câu/giây) | 8 người hỏi sau (câu/giây) | RAM sau (MB) |
|---|---|---|---|---|---|
| 20.000 | 16 / 18 | 2,3 / 2,3 | 125 / 147 | 383 / 544 | 150 |
| 100.000 | 92 / 80 | 9,2 / 7,3 | 34 / 39 | 180 / 263 | 280 |
| 200.000 | 175 / 191 | 18 / 13 | 21 / 19 | 91 / 125 | 480 |
| 500.000 | 434 / 454 | 33 / 32 | 8 / 8 | 50 / 47 | 1.240 |

Mã máy dùng lệnh AVX2 và tự kiểm chip lúc chạy; chip không có AVX2 thì quét theo đường thường. Chưa đo trên chip cũ hay ARM.
## Vì sao đường quét CPU từng chậm (đo trước khi ghép mã máy)

`bench/edge_pack/scan_probe.py`, 100.000×768, một câu, chỉ riêng bước quét 8 bit (`dot.rs` là đoạn AVX2 thử, dựng bằng toolchain `stable-x86_64-pc-windows-gnu` như `synbit.rust_core.build`):

| Cách | 20 luồng | 4 nhân |
|---|---|---|
| `synvec.kernels.cpu_scores` hiện tại (NumPy) | 66–77 ms | 94 ms |
| NumPy, xếp theo hàng | 59–64 ms | 68 ms |
| Đoạn AVX2 riêng | 4,0 ms | 7,4 ms |

Điểm số nguyên giống hệt nhau. `OPENBLAS_NUM_THREADS=1` không cải thiện. Phiên SynVec sau đó đã ghép mã máy (`synvec/native/scan.rs`); số trọn câu hỏi ở mục trên.

## RAM đo trong tiến trình Python

- 100.000×128, CPU: `synvec.Database(gpu=None)` nạp và tìm 50 câu 154 MB (khoảng 53 MB là dữ liệu thử); mở kho synGraph rỗng 84 MB.
- `docker stats` cùng lúc: Milvus 2.6.22 một container của bài so (100.000×128) 300–440 MB. Cụm Milvus đang chạy của ứng dụng đầu (Milvus + etcd + MinIO, dữ liệu khác) 1,9–2,7 GB. Khác dữ liệu nên chỉ so được bậc độ lớn.

## Tốc độ so với Milvus (mới có SynGraph, chưa có SynVec)

Nguồn: `H:\synGraph-compare\results\run_clustered_100000.log`. SynGraph được gọi ngay trong tiến trình, Milvus gọi qua mạng nội bộ vào Docker.

| Việc (100.000×128) | SynGraph card | SynGraph CPU | Milvus HNSW |
|---|---|---|---|
| Một câu tìm, giữa (ms) | 1,2 | 9,6 | 4,5 |
| 8 luồng cùng hỏi (câu/giây) | 706 | 167 | 1.078 |
| Tìm theo lô 100 (câu/giây) | 804 | 129 | 5.400–8.300 |
| Đi 2 bước quan hệ (ms) | 0,11 | 0,13 | 15 |
| Ghi một lô 256 (giây) | 0,27 | 0,73 | 0,01 |

Đi 2 bước nhanh là nhờ bảng cạnh tính sẵn, không phải nhờ tìm vector nhanh hơn.

## Chưa có

- So tốc độ trực tiếp SynVec với Milvus.
- Thử trên máy sạch, máy không có trình điều khiển NVIDIA, chip cũ, ARM, Linux.

## Lưu ý khi cấu hình exe: gom cụm (15/12/2026)

Exe không gom cụm mặc định. Nếu dùng card, **đừng bật gom cụm cho tìm chính xác**: SynVec đo 1 triệu vector, tìm chính xác trên card 3,2 ms,
sau khi gom 250 đoạn là 159 ms (chậm 50 lần, do phí gọi card theo từng đoạn). Gom cụm chỉ nên dùng cùng `probe` (tìm gần đúng) hoặc khi không có card. Nếu cần gom cụm trên card, dùng `groups` ≈ 16 (gộp cụm thành ít đoạn): tìm chính xác sau gom cụm 181 → 22 ms, `probe=16` 8,5 ms/độ đúng 0,99; nhưng khi card chật (ngân sách 300 MB) lại chậm hơn (69 so với 26 ms).
Số liệu và cách đo: mục "SynVec: thử 1 triệu vector" cuối `docs/PAPER_NOTES.md`.

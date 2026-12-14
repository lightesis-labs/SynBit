# Thí nghiệm: nén 8 bit và 1 bit trên 1 triệu vector thật (2026-12-13)

Câu hỏi: nén vector xuống 8 bit (4 lần nhỏ hơn) hoặc 1 bit (32 lần nhỏ hơn) thì mất bao nhiêu
độ đúng, nhanh hơn bao nhiêu trên card so với cách truyền thống (CPU, chỉ mục HNSW), và nếu
cần giữ độ đúng thì phải chấm lại bao nhiêu ứng viên? Thư mục này tách riêng, không sửa thư viện.

## Dữ liệu (thật, không phải số ngẫu nhiên)

| Tên | Nguồn | Số chiều | Ghi chú |
|---|---|---|---|
| `cohere` | Cohere, embedding đoạn văn Wikipedia (bộ 1 triệu dạng VectorDBBench: `shuffle_train`, `test`, `neighbors`) | 768 | giống embedding văn bản hiện đại |
| `glove` | GloVe-100 (ann-benchmarks, `glove-100-angular`), lấy 1.000.000 vector đầu | 100 | từ ngữ, ít chiều |

Mọi vector chuẩn hoá độ dài 1, điểm = tích trong (= cosine). 1000 truy vấn đầu của mỗi bộ,
đáp án đúng = top-10 chính xác bằng float32 quét hết. Tham số nén học từ mẫu 100 nghìn vector,
không nhìn truy vấn. Với `cohere`, đáp án tự tính khớp 100% (recall 1,0) với đáp án công bố kèm bộ dữ liệu (`gt_vs_published_top10` trong `recall_cohere.json`).

## Cách chạy lại

```
cd H:\SynBit
.venv\Scripts\python -I experiments\quant_1m\convert.py cohere experiments\quant_1m\data   # đổi parquet/hdf5 -> .npy
.venv\Scripts\python experiments\quant_1m\recall.py cohere     # độ đúng (NumPy) -> recall_cohere.json, data\cohere\ref.npz
.venv\Scripts\python experiments\quant_1m\speed.py cohere      # tốc độ trên card -> speed_cohere.json
.venv\Scripts\python experiments\quant_1m\cpu.py cohere        # FAISS trên CPU -> cpu_cohere.json
```

Thay `cohere` bằng `glove` cho bộ kia. Dữ liệu (6,7 GB) và thư viện FAISS cài riêng (`pylib`) nằm ngoài git.
`cpu.py` xây HNSW 1 triệu vector mất ~24 phút (20 luồng), nên chạy riêng và không chạy cùng `speed.py`.

Máy: RTX 4070 (12 GB, driver 610.88), CPU 20 luồng, FAISS 1.16.1, một lần chạy, một bộ truy vấn,
nhưng **máy dùng chung với các phiên khác nên thời gian nhiễu** (cùng một ô có khi lệch 2 lần).
Tin thứ hạng và bậc độ lớn hơn là từng con số lẻ.

## Cách nén

- **8 bit**: `round(x * 127 / T)`, một thang chung T = phân vị 99,9% của |x| (`int8`); hoặc mỗi chiều một
  thang riêng (`int8_per_dim`, trừ trung bình rồi chia theo chiều). Điểm = tích trong số nguyên.
- **1 bit**: dấu của `x` (`bit_sign`) hoặc dấu của `x − trung bình` (`bit_mean`); điểm = −khoảng cách Hamming.
- **Chấm lại**: lấy `c` ứng viên theo điểm nén, chấm lại bằng float32 gốc (ở RAM máy) rồi lấy top-10.

## Độ đúng: recall@10 so với quét float32 chính xác (1000 truy vấn)

`cohere` (768 chiều, 1 triệu vector):

| Cách | VRAM | Không chấm lại | Chấm lại float32 từ 50 ứng viên | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|---|
| float32 | 3072 MB | 1,000 | | | | | |
| 8 bit, thang chung | 768 MB | 0,800 | 0,993 | 0,999 | 1,0 | 1,0 | 1,0 |
| 8 bit, thang theo chiều | 768 MB | 0,989 | 1,0 | 1,0 | 1,0 | 1,0 | 1,0 |
| 1 bit (dấu) | 96 MB | 0,570 | 0,874 | 0,928 | 0,960 | 0,984 | 0,994 |
| 1 bit (trừ trung bình) | 96 MB | 0,564 | 0,871 | 0,927 | 0,957 | 0,980 | 0,991 |

- Chấm lại bằng chính mã 8 bit thay vì float32 thì **không vượt được trần của mã đó** (1 bit → chỉ lên 0,79–0,80).
  Muốn đạt 0,99 phải chấm lại bằng float32 gốc, tức giữ bản gốc ở RAM máy (3 GB, không tốn VRAM).
- Trừ trung bình trước khi lấy dấu **không giúp** ở bộ này (0,564 so với 0,570): embedding đã gần quanh 0.

`glove` (100 chiều): 8 bit thang chung 0,954; thang theo chiều 0,974 (chấm lại 50 → 0,998 / 1,0).
**1 bit sập**: 0,137 (dấu) / 0,155 (trừ trung bình), kể cả chấm lại 1000 ứng viên chỉ đạt 0,62–0,65.
Ít chiều thì 1 bit không đủ chỗ chứa thông tin hướng.

## Tốc độ quét hết 1 triệu vector 768 chiều trên card (`cohere`)

Chỉ phần chấm điểm (kernel, ms) — số sạch nhất:

| Mã | VRAM | CUDA viết tay | SynBit | CUDA + lệnh `dp4a` |
|---|---|---|---|---|
| float32, 1 truy vấn | 3072 MB | 7,1 | 7,7 | |
| 8 bit, 1 truy vấn | 768 MB | 3,6 | 4,1 | 4,3 |
| 8 bit, 16 truy vấn cùng lúc | 768 MB | 8,7 | 9,6 | 3,2 |
| 1 bit, 1 truy vấn | 96 MB | 0,30 | 1,24 | |
| 1 bit, 16 truy vấn cùng lúc | 96 MB | 0,63 | 4,19 | |

- Float32 đọc 3 GB trong 7,1 ms ≈ 430 GB/s, gần trần băng thông RTX 4070 (~500 GB/s): quét hết là bài toán **băng thông**.
  Vì vậy nén nhỏ 4 lần chỉ nhanh ~2 lần (8 bit; phần tính toán số nguyên không còn rẻ), nén 32 lần nhanh ~24 lần (1 bit, CUDA).
- SynBit chưa có lệnh `popc` (đếm bit) và `dp4a` (nhân 4 số 8 bit), nên 1 bit chậm hơn CUDA tay 4 lần và
  8 bit nhiều truy vấn chậm hơn `dp4a` 3 lần. Chưa chạm tới mức trần của card; thêm hai lệnh này vào ngôn ngữ là bước kế tiếp.
- Kết quả trên card **khớp từng id** với NumPy (cột `ids_equal_numpy`, kiểm top-1000 cho mọi cấu hình).

Tổng thời gian một truy vấn (chấm điểm + lấy top-k + chấm lại; số nhiễu, 1 truy vấn / mỗi truy vấn khi gộp 16):

| Cách | ms mỗi truy vấn | recall@10 (24 / 384 truy vấn kiểm) |
|---|---|---|
| float32, SynBit | 10,8 / 1,39 | 1,0 |
| 8 bit, SynBit, không chấm lại | 3,2 / 0,85 | 0,79 |
| 8 bit, SynBit, chấm lại 50 bằng float32 | 4,9 / 1,09 | 0,98 / 0,99 |
| 1 bit, SynBit, chấm lại 200 | 7,2 / 1,52 | 0,94 / 0,95 |
| 1 bit, SynBit, chấm lại 1000 | 9,2 / 5,9 | 0,99 |

Bước lấy top-k hiện làm một phần trên CPU (`np.partition` các khối) và chấm lại đọc float32 qua
`memmap`, nên tổng thời gian 1 bit bị bước này kéo (chấm lại 1000 ứng viên tốn hơn cả quét). Chưa tối ưu.

## So với cách truyền thống trên CPU (FAISS, 20 luồng) — `cohere`

| Cách | ms / truy vấn (1 / 16 cùng lúc) | recall@10 | Bộ nhớ | Dựng |
|---|---|---|---|---|
| NumPy float32 quét hết | 187 / 692 (cả lô) | 1,0 | 3 GB | 0 |
| FAISS `IndexScalarQuantizer` 8 bit quét hết | 2527 / 4599 (cả lô) | 0,992 | 768 MB | 1 s |
| FAISS `IndexBinaryFlat` 1 bit quét hết | 70 / 160 (cả lô) | 0,54 | 96 MB | |
| (như trên, chấm lại 500 bằng float32) | 96 / 230 (cả lô) | 0,975 | | |
| FAISS HNSW 8 bit, `efSearch`=64 | 13,0 / 26,2 (cả lô) | 0,9585 | 1040 MB | **1411 s** |
| FAISS HNSW 8 bit, `efSearch`=128 | 12,9 / 51,0 (cả lô) | 0,970 | | |
| FAISS HNSW 8 bit, `efSearch`=512, 100 ứng viên | 70 / 133 (cả lô) | 0,9915 | | |
| **SynBit trên card, 8 bit quét hết + chấm lại 50** | **4,9 / 1,09 mỗi truy vấn** | **0,98 / 0,99** | 768 MB VRAM | ~19 s nạp |

(Cột "cả lô" là thời gian cả lô 16 truy vấn; chia 16 để so với SynBit.)

- Quét hết trên card (chính xác, không chỉ mục) **nhanh hơn HNSW trên CPU ~2,6 lần ở độ đúng cao hơn** (0,98 so với 0,96),
  và không phải dựng chỉ mục 24 phút. Khi dồn 16 truy vấn, mỗi truy vấn chỉ ~1 ms so với 1,6–8 ms của HNSW.
- FAISS 8 bit quét hết chậm bất thường (2,5 s/truy vấn): bản `faiss-cpu` cho Windows có vẻ không dùng SIMD cho
  mã 8 bit tích trong, hoặc CPU bị phiên khác chiếm. Không dùng con số này kết luận "FAISS chậm"; so với HNSW và NumPy thì đáng tin hơn.
- `glove` (100 chiều): FAISS HNSW 8 bit dựng 304 s, recall@10 0,72–0,95 ở 0,9–16 ms; quét hết trên card 1,1 ms (float32, recall 1,0), 1,3–1,9 ms
  (8 bit bằng CUDA tay, recall 0,97) — SynBit 8 bit đo được 6,5 ms nhưng số nhiễu (kernel chỉ 1,0 ms). Số đầy đủ ở `speed_glove.json`, `cpu_glove.json`.

## Kết luận và khuyến nghị

1. **8 bit là điểm cân bằng tốt nhất**: VRAM giảm 4 lần, nhanh ~2 lần, chỉ cần chấm lại ~50 ứng viên bằng float32 để đạt
   0,99. Dùng **thang theo chiều** (0,989 không cần chấm lại) thay vì một thang chung (0,80); bước này chỉ đổi cách mã hoá, kernel giữ nguyên
   (chia mỗi chiều của vector cho thang, nhân truy vấn với thang rồi mới nén) — **chưa chạy trên card**, mới đo bằng NumPy.
2. **1 bit chỉ đáng dùng khi ≥ 768 chiều** và phải chấm lại 200–500 ứng viên bằng float32 (0,96–0,98). Lợi: 32 lần nhỏ hơn
   (1 triệu vector chỉ 96 MB, 100 triệu vector vừa 9,6 GB VRAM) và quét 0,3 ms. Cái giá: giữ bản gốc ở RAM/ổ đĩa.
   Ở 100 chiều thì không dùng được.
3. Muốn lên 100 triệu vector: 8 bit = 77 GB (không vừa 12 GB), 1 bit = 9,6 GB (vừa) — khi đó 1 bit + chấm lại là con đường duy nhất để index nằm sẵn trên card.
4. Việc kế: thêm `popc`, `dp4a` vào SynBit; đo 8 bit thang theo chiều trên card; làm lấy top-k hoàn toàn trên card; đo lại khi máy rảnh.

## Tệp

`convert.py` (đổi dữ liệu) · `recall.py` (độ đúng, NumPy độc lập) · `speed.py` (card: SynBit, CUDA tay, `dp4a`) ·
`cpu.py` (FAISS) · `recall_*.json`, `speed_*.json`, `cpu_*.json` (số thô) · `*.log` (nhật ký chạy, không đưa vào git).

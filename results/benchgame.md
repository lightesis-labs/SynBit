# SynBit so với Rust và Go trên 10 bài của Benchmarks Game

Đo ngày 14/12/2026 (08:41–08:55 giờ Việt Nam). Số thô: [benchgame.json](benchgame.json). Mã: `bench/benchgame/`.

## Tóm tắt

- Rust và Go chạy đủ 10 bài. SynBit chạy được **6 bài**; 4 bài còn lại không chia được cho card (xem cuối).
- **Tính cả khởi động** (cách của Benchmarks Game): SynBit trên card nhanh hơn Rust ở 2 bài (fannkuch-redux 1,6 lần,
  fasta 1,5 lần), ngang ở 1 bài (k-nucleotide), chậm hơn ở 3 bài (mandelbrot 1,6 lần, spectral-norm 2,1 lần,
  reverse-complement 10 lần).
- **Khi chương trình đã chạy sẵn** (bỏ mở Python, mở card, biên dịch): SynBit nhanh hơn Rust 1,5–3,7 lần ở 5 bài,
  vẫn chậm hơn 7 lần ở reverse-complement (bài chỉ chép và đổi chữ, thời gian nằm ở đọc và chuyển dữ liệu).
- So với Go: SynBit trên card nhanh hơn ở fannkuch-redux, fasta, k-nucleotide, mandelbrot; chậm hơn ở spectral-norm
  và reverse-complement.
- Đây là **card so với CPU**. Trên cùng CPU, SynBit chậm hơn Rust 5–290 lần.
- Số trong tệp này đo với chương trình SynBit cũ. Cùng ngày, mandelbrot, spectral-norm và fannkuch-redux đã được viết
  lại và nhanh hơn: xem [ispc_vs_rust.md](ispc_vs_rust.md).

## Cùng một môi trường cho cả ba bên

Tất cả chạy trong **cùng một ảnh Docker** (`bench/benchgame/Dockerfile`), trên cùng một máy:

| | |
|---|---|
| Hệ điều hành trong ảnh | Debian 12 (bookworm), nhân Linux 6.6.87.2 của WSL2 (Docker Desktop trên Windows 11) |
| CPU | Intel i5-13600K; máy ảo WSL2 cấp **16 luồng** (máy thật có 20) cho mọi bên |
| Card | NVIDIA GeForce RTX 4070 12 GB, driver 610.88 (`--gpus all`) |
| Rust | rustc 1.100.1, `opt-level=3`, `codegen-units=1`, `-C target-cpu=native`, rayon 1.x |
| Go | go 1.27.5, `GOAMD64=v3` |
| SynBit | lõi Rust dựng trong ảnh, Python 3.11.2, NumPy 1.24.2 |

- **Rust và Go dùng chương trình nhanh nhất của mỗi ngôn ngữ trên trang Benchmarks Game, không sửa** (tải ngày
  13–14/12/2026 từ benchmarksgame-team.pages.debian.net). Trang gốc dựng cho CPU cũ của họ (`ivybridge`,
  `GOAMD64=v2`); ở đây cả hai được dựng cho CPU của máy này để không bên nào bị thiệt.
- Bản Go fannkuch-redux nhanh nhất ghi cứng 4 nhân; bảng có thêm số khi đổi đúng con số đó thành 16.
- **SynBit** viết lại bằng tập con Python của SynBit (`bench/benchgame/synbit/`), chạy trên card (CUDA) và trên bộ
  chạy CPU của chính SynBit. Phần đọc, ghi tệp và dựng bảng phụ chạy bằng Python/NumPy trên CPU.
- Cách tính giờ giống Benchmarks Game: **cả tiến trình**, kể cả khởi động, kết quả đổ vào `/dev/null`. Lần chạy để
  kiểm kết quả cũng là lần khởi động nóng; sau đó lấy trung vị của 5 lần (một lần quá 20 giây thì chỉ đo 1 lần).
  "Giây CPU" là tổng thời gian các nhân CPU làm việc.

### Độ sạch của máy

Máy là máy đang dùng hằng ngày, còn vài nhân bận việc nền (dịch vụ, container khác, trình diệt virus). Giữa 5 lần đo,
phần lớn chỉ lệch vài phần trăm; ngoại lệ có một lần chậm hẳn ở SynBit trên card (reverse-complement 0,97 giây,
k-nucleotide 0,94, spectral-norm 0,43), trung vị không bị ảnh hưởng.

**Các số công bố trước đó trong ngày đã sai lệch** vì khoảng 12 tiến trình kiểm thử bị treo của một dự án khác chiếm
chừng 9 nhân CPU từ 12/12 (đã tắt trước lượt đo này). Rust bị chậm nhiều nhất: spectral-norm 0,40 → 0,14 giây,
fannkuch-redux 1,45 → 0,83. Vì vậy kết luận cũ "SynBit nhanh hơn Rust ở spectral-norm" là không đúng.

## Kết quả cả tiến trình (giây, trung vị)

**In đậm** là nhanh nhất trong hàng.

| Bài (cỡ) | Rust | Go | SynBit trên card | SynBit trên CPU | Kết quả SynBit |
|---|---|---|---|---|---|
| fannkuch-redux (12) | 0,83 | 4,62 (16 nhân: 1,81) | **0,52** | 244 | trùng khớp |
| fasta (25 triệu) | 0,50 | 0,80 | **0,34** | 2,58 | trùng khớp |
| k-nucleotide (tệp fasta 25 triệu) | **0,62** | 1,04 | 0,64 | 11,8 | trùng khớp |
| mandelbrot (16000) | **0,16** | 0,61 | 0,27 | 31,5 | lệch 5.426 / 256 triệu điểm ảnh (0,002%) |
| spectral-norm (5500) | **0,14** | 0,27 | 0,30 | 6,0 | 1.274224138 so với 1.274224153 |
| reverse-complement (tệp fasta 10 triệu) | **0,052** | 0,073 | 0,52 | 1,57 | trùng khớp |
| binary-trees (21) | **0,44** | 2,57 | không làm | | |
| n-body (50 triệu) | **1,20** | 1,70 | không làm | | |
| pidigits (10000) | 0,45 | **0,44** | không làm | | |
| regex-redux (tệp fasta 5 triệu) | **0,50** | 1,11 | không làm | | |

Giây CPU khi SynBit chạy trên card chỉ 0,17–0,56 (CPU gần như rảnh); Rust cùng các bài đó tốn 0,12–12,5.

## Khi chương trình đã chạy sẵn

`bench/benchgame/hot.py` chạy lại cả bài trong một tiến trình đã mở card và đã biên dịch: đọc đầu vào, chép lên card,
tính, chép về, ghi ra `/dev/null`. Đây là thời gian một máy chủ hay phiên làm việc phải trả cho mỗi lần. Rust khởi
động gần như tức thì nên giữ số cả tiến trình.

| Bài | SynBit đã chạy sẵn (giây, trung vị) | Rust | SynBit so với Rust |
|---|---|---|---|
| mandelbrot | 0,047 | 0,162 | nhanh hơn 3,4 lần |
| spectral-norm | 0,046 | 0,142 | nhanh hơn 3,1 lần |
| fannkuch-redux | 0,266 | 0,834 | nhanh hơn 3,1 lần |
| fasta | 0,135 | 0,500 | nhanh hơn 3,7 lần |
| k-nucleotide | 0,420 | 0,624 | nhanh hơn 1,5 lần |
| reverse-complement | 0,356 (nhanh nhất 0,279) | 0,052 | chậm hơn 7 lần |

Mở card cộng một lần chạy nhỏ tốn ~0,17 giây trong WSL2.

### Thời gian đi đâu (SynBit trên card, cả tiến trình, mili giây)

Lấy từ `phases_ms` trong `benchgame.json`; "tính" gồm cả mở card và chép dữ liệu.

| Bài | Đọc/chuẩn bị bằng Python | Biên dịch | Tính |
|---|---|---|---|
| fannkuch-redux | – | 27 | 400 |
| fasta | 12 | 10 | 210 |
| k-nucleotide | 368 | 11 | 145 |
| mandelbrot | – | 10 | 143 |
| reverse-complement | 171 | 10 | 232 |
| spectral-norm | – | 13 | 179 |

k-nucleotide: phần lớn thời gian là đọc và kiểm tệp 250 MB bằng Python, không phải card.

## Đọc kết quả cho công bằng

1. **Card so với CPU**, không phải ngôn ngữ so với ngôn ngữ trên cùng một con chip. Cột "SynBit trên CPU" mới là so
   cùng phần cứng: bộ chạy CPU của SynBit là bản đối chiếu chạy từng lệnh một (thông dịch), dùng để kiểm kết quả.
   Riêng k-nucleotide trên CPU chỉ dùng 1 nhân (giây CPU bằng giây thực).
2. **Số thực 32 bit so với 64 bit.** SynBit chỉ có f32; đề bài và bản Rust/Go dùng f64. Vì thế mandelbrot và
   spectral-norm của SynBit **không qua được bước so từng byte** của Benchmarks Game (lệch rất ít, ghi ở bảng). Một
   bản Rust dùng f32 có thể còn nhanh hơn, chưa đo.
3. **Phép so sạch nhất** là bốn bài trùng khớp từng byte: fannkuch-redux, fasta, k-nucleotide, reverse-complement.
4. **Thuật toán của SynBit được viết lại cho card**, không chép nguyên cách làm của bản CPU. fasta dùng việc bộ sinh
   số có chu kỳ 139968 để mỗi luồng tính riêng phần của mình.
5. spectral-norm dùng Kahan (cộng có bù sai số) trong kernel; cộng thường bằng f32 chỉ ra 1.274222710.

## Bốn bài SynBit không làm

- **n-body**: 5 thiên thể, 50 triệu bước nối tiếp nhau, f64. Không có gì để chia cho hàng nghìn luồng của card.
- **binary-trees**: cấp phát và giải phóng hàng triệu nút cây; SynBit không có cấp phát bộ nhớ hay đệ quy.
- **regex-redux**: biểu thức chính quy và thay chuỗi; SynBit không có bộ máy đó.
- **pidigits**: một chuỗi phép tính số nguyên rất lớn (GMP) nối tiếp nhau.

## Đo lại

Trước khi đo, xem tải của **cả máy** (không chỉ `docker stats`).

```sh
docker build -f bench/benchgame/Dockerfile -t synbit-benchgame .
docker run --rm --gpus all -v "${PWD}/results:/results" -v bgdata:/data synbit-benchgame     # ~14 phút, ghi results/benchgame.json
docker run --rm --gpus all -v bgdata:/data synbit-benchgame python3 bench/benchgame/hot.py   # khi chương trình đã chạy sẵn
```

Trên Git Bash của Windows thêm `MSYS_NO_PATHCONV=1` trước `docker run` và dùng đường dẫn dạng `H:/...` cho `-v`.
Ở cỡ nhỏ (fannkuch 9, fasta và tệp 20000, mandelbrot 200, spectral-norm 100), cả sáu chương trình SynBit trên card
và CPU đã được so với bản Rust: bốn bài trùng từng byte, mandelbrot và spectral-norm lệch do f32.

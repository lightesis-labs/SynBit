<p align="center">
  <img src="docs/assets/avatar.png" width="200" alt="SynBit: lưới ô vuông sáng song song">
</p>

<h1 align="center">SynBit</h1>

<p align="center">
  <b>Unlock the Full Power of Edge Computing.</b><br>
  <b>Khai phóng toàn bộ sức mạnh tính toán tại biên.</b><br>
  A high-performance computing runtime designed to maximize edge hardware capabilities and enable the development of efficient, secure, and reliable computational algorithms.<br>
  Hiện nhận đầu vào Python và TypeScript/JavaScript, chạy song song trên hàng nghìn nhân card đồ họa (NVIDIA hoặc mọi card có Vulkan). Kế hoạch mở rộng sang các ngôn ngữ thông dụng khác.
</p>

<p align="center">
  <b>Bốn trụ cột:</b> Hardware Utilization (tối đa hóa năng lực phần cứng) · Computational Efficiency (tối ưu tốc độ, bộ nhớ, năng lượng) · Security by Design (an toàn từ kiến trúc) · Execution Reliability (thực thi ổn định, đáng tin cậy)
</p>

<p align="center">
  <a href="docs/NGUYEN_LY.md">Nguyên lý</a> ·
  <a href="docs/BENCHMARKS.md">Số đo (benchmark)</a> ·
  <a href="docs/HO_TRO_PHAN_CUNG.md">Phần cứng hỗ trợ</a> ·
  <a href="docs/TONG_QUAN_KY_THUAT.md">Tài liệu kỹ thuật</a> ·
  <a href="CONTRIBUTING.md">Đóng góp</a> ·
  <a href="LICENSE">Giấy phép MIT</a>
</p>

---

## SynBit dùng để làm gì?

Hãy hình dung bạn có một việc rất lặp lại, ví dụ tính màu cho 4 triệu điểm ảnh, hoặc tra 4 triệu số trong một cái bảng lớn.

- **CPU** (bộ xử lý của máy tính) giống một người thợ giỏi: ít người nhưng mỗi người làm được việc phức tạp. Việc lặp lại 4 triệu lần thì họ làm lần lượt, hoặc chia cho vài chục người.
- **GPU** (card đồ họa) giống một xưởng có hàng nghìn công nhân đơn giản. Mỗi người làm một phần nhỏ, tất cả làm cùng lúc.

<p align="center">
  <img src="docs/assets/cpu-vs-gpu.png" width="640" alt="CPU: một người thợ khuân từng thùng. GPU: hàng nghìn nhân nhỏ làm cùng lúc">
</p>

Vấn đề là để sai khiến GPU thường phải học CUDA C++ hay ngôn ngữ đổ bóng, cài bộ công cụ nặng, và mỗi hãng card một kiểu. **SynBit làm việc đó đơn giản hơn:**

1. Bạn chỉ viết **một hàm nhỏ cho một phần tử** bằng Python hoặc TypeScript/JavaScript (ví dụ tính một điểm ảnh).
2. SynBit chạy hàm đó cho hàng triệu phần tử cùng lúc trên GPU.
3. Không cần cài CUDA Toolkit hay Vulkan SDK để chạy. SynBit tự sinh mã cho card.

## Ba ý tưởng chính

### 1. Viết bằng Python, chạy song song

Trình biên dịch (viết bằng Rust) đọc hàm Python của bạn, kiểm tra chặt chẽ rồi sinh thẳng mã cho card: **PTX** cho card NVIDIA, **SPIR-V** cho Vulkan (hỗ trợ nhiều hãng). Driver của card dịch tiếp thành mã máy.

### 2. Chương trình là một dãy byte nhỏ gọn

Sau khi biên dịch, chương trình là các lệnh 32 bit, kèm một mã kiểm tra (CRC32) ở cuối. Tệp bị hỏng thì SynBit báo lỗi rõ ràng và không chạy (mã này phát hiện lỗi, không tự sửa và không phải chữ ký chống giả mạo). Trước đây chương trình được lưu dạng ảnh tự sửa lỗi; cơ chế đó đã được bỏ ngày 13/12/2026, nên các tệp ảnh cũ cần biên dịch lại từ mã nguồn.

### 3. Mọi nơi chạy cho ra cùng một kết quả, từng bit

Cùng một chương trình chạy trên CPU, card NVIDIA hoặc Vulkan phải cho **đúng cùng kết quả đến từng bit**, kể cả khi có lỗi hoặc tệp chương trình bị hỏng. Để chắc chắn, dự án có một bản cài đặt Python viết riêng, độc lập, làm thước đối chiếu.

## Ví dụ ngắn

```python
import numpy as np
import synbit

# Viết hàm cho MỘT phần tử: nhân đôi giá trị tại vị trí i
chuong_trinh = synbit.compile_source('''
def twice(i: index, values: u32s) -> u32:
    return values[i] * 2
''')

du_lieu = synbit.encode(chuong_trinh)              # thành dãy byte để lưu hoặc gửi
chuong_trinh = synbit.decode(du_lieu)              # đọc lại, báo lỗi nếu bị hỏng

values = np.arange(100, dtype=np.uint32)
ket_qua = synbit.run(chuong_trinh, len(values), arrays=[values])   # chạy trên card NVIDIA
```

Cùng chương trình chạy bằng Vulkan: `rust_core.run(chuong_trinh, n, arrays=[...], backend="vulkan")`.

Nếu bạn quen NumPy, có sẵn lớp mảng gần giống NumPy, phép tính được gom lại thành một lần chạy trên card:

```python
import synbit.array as sb       # mảng một chiều
import synbit.ndarray as nd     # mảng nhiều chiều, nhân ma trận
```

## Ngôn ngữ được hỗ trợ

| Ngôn ngữ | Viết hàm tính | Gọi chạy chương trình | Hướng dẫn |
|---|---|---|---|
| Python | Có (đầu vào đầu tiên, đầy đủ nhất) | Có | [docs/SU_DUNG.md](docs/SU_DUNG.md) |
| TypeScript / JavaScript (Node.js 24 trở lên) | Có | Có | [docs/NODE.md](docs/NODE.md) |
| Go | Chưa | Có: chạy tệp chương trình đã biên dịch sẵn | [docs/GO.md](docs/GO.md) |
| Ngôn ngữ thông dụng khác | Dự kiến, chưa làm | | |

Cả Python và TypeScript/JavaScript đều chỉ nhận **một tập con** của ngôn ngữ (số, mảng số, `if`, vòng lặp, hàm toán), không chuyển được chương trình bất kỳ.

## Có nhanh không?

Một vài kết quả tiêu biểu (card RTX 4070; so với C++ tốt nhất chạy trên CPU 20 luồng; dữ liệu đã nằm sẵn trên card):

<p align="center">
  <img src="docs/assets/bd-so-voi-cpp.png" width="760" alt="Biểu đồ thời gian: SynBit CUDA và Vulkan so với C++">
</p>

| Bài toán | C++ (ms) | SynBit CUDA (ms) | SynBit Vulkan (ms) |
|---|---:|---:|---:|
| Vẽ Mandelbrot 2048×2048 | 53,2 | 1,13 (nhanh 46,9 lần) | 1,58 (33,7 lần) |
| 4 triệu lượt tìm trong 16 triệu số | 511,9 | 4,24 (120,8 lần) | 4,70 (108,9 lần) |
| Sắp xếp 16 triệu số | 98,8 | 49,1 (2,0 lần) | 39,5 (2,5 lần) |
| Đếm cách xếp 15 quân hậu | 177,8 | 54,0 (3,3 lần) | 49,9 (3,6 lần) |

**Hãy đọc kỹ giới hạn, vì đây là phần quan trọng nhất:**

- Các số trên **chưa tính thời gian chép dữ liệu** từ RAM sang card và ngược lại. Nếu chỉ chạy một lần với dữ liệu mới, thời gian chép thường lấn át và card có thể **không** nhanh hơn.
- Với việc đơn giản trên mảng nhỏ, **NumPy vẫn nhanh hơn**.
- Card chỉ có lợi khi có rất nhiều phép tính giống nhau và độc lập, trên dữ liệu lớn hoặc dữ liệu nằm lâu trên card.
- Mới đo trên **một máy** (Windows 11, RTX 4070). Máy lúc đó còn chạy việc khác nên số có dao động.

Phân tích đầy đủ, gồm cả những chỗ SynBit thua: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Cài đặt và chạy thử

Dùng thử nhanh (chi tiết ở [docs/SU_DUNG.md](docs/SU_DUNG.md)):

```powershell
git clone https://github.com/lightesis-labs/SynBit.git
cd SynBit
pip install .                                     # từ thư mục dự án; cần Rust để dựng lõi
synbit doctor                                     # máy này chạy được bằng gì
synbit run examples/squares.py -n 8               # chạy một tệp kernel
pip install ".[mcp]"; synbit mcp                  # cổng cho trợ lý AI
```

Để phát triển, cần cài: Rust (qua rustup), Python 3, NumPy. Cần card NVIDIA có driver CUDA, hoặc driver Vulkan 1.2 trở lên.

```powershell
.venv/Scripts/python.exe -m synbit.rust_core build           # dựng lõi Rust
.venv/Scripts/python.exe -m unittest discover -s tests -v    # chạy kiểm thử
.venv/Scripts/python.exe bench/run_bench.py --rust           # đo và so với C++ và CUDA viết tay
```

Dự án được thử đầy đủ trên Windows 11 với RTX 4070; Linux trong Docker và trên chip ARM (chỉ CPU) mới thử một phần. Card AMD/Intel và macOS **chưa được kiểm chứng**, xem [docs/HO_TRO_PHAN_CUNG.md](docs/HO_TRO_PHAN_CUNG.md).

**Linux bằng Docker** (không cần cài Rust hay Python, xem [docs/DOCKER.md](docs/DOCKER.md)):

```sh
docker build -t synbit .
docker run --rm --gpus all -p 127.0.0.1:8080:8080 -e SYNBIT_TOKEN=khoa-cua-ban synbit
```

Chạy trên CPU, hàm tính mà các luồng không ảnh hưởng nhau được tự chia cho mọi nhân,
kết quả giống hệt chạy một nhân. `SYNBIT_CPU_THREADS=1` giữ một nhân.

Khi gọi từ Python, hàm đủ lớn (từ 1024 luồng) và không có luồng nào ảnh hưởng nhau được tự dịch ra
mã máy, nhanh hơn nhiều lần, kết quả vẫn giống từng bit. Việc dịch dùng [ISPC](https://github.com/ispc/ispc)
(của Intel, giấy phép BSD-3): **lần đầu cần đến, SynBit tự tải bản chính thức về** (khoảng 160 MB, có
kiểm mã SHA-256). Tải trước bằng `synbit setup-cpu`; không cho tự tải: `SYNBIT_ISPC_DOWNLOAD=0`.
Cần x86-64 có AVX2 (Windows, Linux) hoặc ARM 64 bit (Linux), và một trình ghép thư viện
(Windows: có sẵn trong bộ Rust; Linux: `cc` hoặc `ld`). Thiếu thì vẫn chạy đúng, chỉ chậm hơn.
Xem [cách hoạt động và giới hạn](docs/TONG_QUAN_KY_THUAT.md#chạy-nhanh-trên-cpu-bằng-ispc).

## Những gì có sẵn

| Nhóm | Nội dung |
|---|---|
| Lõi | Trình biên dịch, định dạng lưu chương trình, chạy trên CPU (có tùy chọn ISPC để nhanh hơn), CUDA, Vulkan, bản Python đối chiếu |
| Khối dựng sẵn | Biến đổi (map), lọc (filter), gộp (reduce), cộng dồn (scan), sắp xếp, gom nhóm, ghép bảng, chọn k giá trị lớn nhất |
| Lớp mảng kiểu NumPy | Mảng một và nhiều chiều, nhân ma trận |
| Dữ liệu lớn | Đọc tệp lớn thẳng lên card, xử lý từng khúc khi dữ liệu lớn hơn bộ nhớ |
| Ứng dụng mẫu | Mô phỏng lượng tử, đồ họa dò tia, đồ thị mờ, tìm embedding có lọc quyền, máy chủ HTTP gom lô |
| Dành cho AI | Phiên JSON để mô hình AI viết, chạy và kiểm tra kernel |

## Tài liệu

| Bạn muốn biết | Đọc |
|---|---|
| Cài đặt và cách dùng | [docs/SU_DUNG.md](docs/SU_DUNG.md) |
| Dùng từ Node.js và TypeScript | [docs/NODE.md](docs/NODE.md) |
| Chuyển thuật toán tuần tự sang chạy song song, có ví dụ | [docs/THIET_KE_THUAT_TOAN.md](docs/THIET_KE_THUAT_TOAN.md) |
| Ý tưởng và lý do thiết kế, giải thích dễ hiểu | [docs/NGUYEN_LY.md](docs/NGUYEN_LY.md) |
| Số đo, cách đo, cả kết quả không tốt | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) |
| Chi tiết kỹ thuật (bộ lệnh, Vulkan, lỗi driver, cách dùng từng phần) | [docs/TONG_QUAN_KY_THUAT.md](docs/TONG_QUAN_KY_THUAT.md) |
| Viết như NumPy | [docs/ARRAY.md](docs/ARRAY.md), [docs/NDARRAY.md](docs/NDARRAY.md) |
| Gọi thẳng từ Go, chạy bằng Docker | [docs/GO.md](docs/GO.md), [docs/DOCKER.md](docs/DOCKER.md) |
| Map, filter, reduce, scan, sắp xếp, ghép bảng | [docs/BLOCKS.md](docs/BLOCKS.md) |
| Phép cộng nguyên tử và phát hiện ghi đè | [docs/ATOMIC.md](docs/ATOMIC.md) |
| Vùng nhớ dùng chung và đợi nhau trong nhóm luồng | [docs/SHARED.md](docs/SHARED.md) |
| Giao diện cho mô hình AI | [docs/AGENT_SPEC.md](docs/AGENT_SPEC.md) |
| Hướng dẫn cho AI viết mã dùng SynBit trong dự án | [docs/CHO_AI_CODING.md](docs/CHO_AI_CODING.md) |
| Quản lý bộ nhớ card | [docs/TAI_NGUYEN.md](docs/TAI_NGUYEN.md) |
| So với Taichi, Warp, Slang, Futhark | [docs/DOI_THU.md](docs/DOI_THU.md) |
| Nâng cấp lõi: truyền mảng bằng con trỏ, giữ ngữ cảnh card, căn bậc hai, chạy trên Linux | [results/core_upgrade.md](results/core_upgrade.md) |
| Ghi chú cho bài báo | [docs/PAPER_NOTES.md](docs/PAPER_NOTES.md) |

## Tầm nhìn

Mục tiêu dài hạn: để **mô hình AI tự sinh ra chương trình**, rồi chương trình đó **chạy thẳng trên GPU** với hiệu suất tối đa, không qua các lớp trung gian. Vì vậy SynBit tập trung vào: bộ lệnh dễ kiểm tra tự động, kết quả giống nhau từng bit giữa các đường chạy, và sinh mã GPU trực tiếp để không tốn thêm thời gian.

## Trạng thái dự án

Đây là dự án nghiên cứu, đang phát triển. Những điều **chưa làm**: thử card AMD/Intel, thử Linux cài thẳng trên máy có card (đã chạy được trên Linux trong WSL2 và trên máy ARM chỉ có CPU) và macOS, đo đối đầu với Slang và Futhark (đã đo với Taichi, Warp, Numba). Mọi góp ý và báo lỗi đều được hoan nghênh, xem [CONTRIBUTING.md](CONTRIBUTING.md).

## Giấy phép

Mã nguồn phát hành theo [giấy phép MIT](LICENSE): bạn được dùng, sửa, phân phối, kể cả cho mục đích thương mại, miễn giữ lại dòng bản quyền.

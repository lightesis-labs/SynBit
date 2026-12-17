# SynBit: tổng quan kỹ thuật

Đây là tài liệu tra cứu cho người muốn dựng, dùng và hiểu sâu từng phần của SynBit. Nếu bạn mới làm quen, hãy đọc [SynBit là gì, dùng vào đâu](GIOI_THIEU.md) trước, rồi đến [NGUYEN_LY.md](NGUYEN_LY.md).

SynBit biên dịch một tập con của Python (có khai báo kiểu), hoặc của TypeScript/JavaScript ([NODE.md](NODE.md)), thành các lệnh 32 bit đã được kiểm tra, lưu chúng thành một dãy byte có mã kiểm tra, rồi sinh mã cho card đồ họa trực tiếp bằng Rust: **PTX** cho CUDA (card NVIDIA) và **SPIR-V** cho Vulkan (card của mọi hãng). Driver của card tự dịch tiếp thành mã máy cho đúng loại card đang cắm.

## Mục lục

- [Dựng và kiểm tra](#dựng-và-kiểm-tra)
- [Cách dùng](#cách-dùng)
- [Ranh giới của phép đo](#ranh-giới-của-phép-đo)
- [Đường chạy Vulkan](#đường-chạy-vulkan)
- [Chọn k giá trị lớn nhất](#chọn-k-giá-trị-lớn-nhất)
- [Tìm embedding có lọc quyền và độ mới](#tìm-embedding-có-lọc-quyền-và-độ-mới)
- [Viết như NumPy](#viết-như-numpy)
- [Đọc tệp nhị phân thẳng lên card](#đọc-tệp-nhị-phân-thẳng-lên-card)
- [Máy chủ nhận yêu cầu qua mạng](#máy-chủ-nhận-yêu-cầu-qua-mạng)
- [Mô phỏng trạng thái lượng tử](#mô-phỏng-trạng-thái-lượng-tử)

## Dựng và kiểm tra

Cần cài Rust (qua rustup) và các gói Python dùng cho bản đối chiếu: NumPy, `nvidia-cuda-nvrtc-cu12`, `ziglang`. Hai gói sau chỉ cần để so với CUDA C++ và C++, không cần cho môi trường chạy Rust độc lập.

```powershell
.venv/Scripts/python.exe -m synbit.rust_core build
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe bench/run_bench.py --rust
```

- Trên Windows, công cụ dựng dùng bộ công cụ Rust loại GNU kèm trình liên kết đi theo, khi trình liên kết của Visual Studio không có sẵn. Nó tìm vị trí bộ công cụ qua `rustc` và chỉ đổi biến `PATH` trong tiến trình dựng.
- `Cargo.lock` cố định phiên bản các thư viện. Thư viện `libloading` 0.8.6 dùng sẵn các tệp nhập cho Windows nên không cần trình ráp GNU bên ngoài. Hệ khác có thể dùng thẳng Cargo.
- **Mới thử trên Windows với RTX 4070.**
- Bộ đo Rust ghi `results/rust/report.md` và `results/rust/results.json`; kết quả đo bản trước được để riêng. Nếu một đường chạy ra kết quả khác, bộ đo dừng lại.

## Cách dùng

```python
import numpy as np
import synbit
from synbit.backends import Runner
from synbit.cuda import Gpu

p = synbit.compile_source('''
def twice(i: index, values: u32s) -> u32:
    return values[i] * 2
''')
saved = synbit.encode(p)   # bytes
p = synbit.decode(saved)   # báo lỗi nếu bị hỏng
values = np.arange(100, dtype=np.uint32)

# Đường Rust đầy đủ: nạp driver, cấp bộ nhớ, chạy và dọn dẹp.
answer = synbit.run(p, len(values), arrays=[values])

# Cùng chương trình qua Vulkan (không gắn với một hãng card).
from synbit import rust_core
assert np.array_equal(answer, rust_core.run(p, len(values), arrays=[values.copy()], backend="vulkan"))

# Dùng lại vùng nhớ card và điều phối lần chạy; Rust sinh PTX.
runner = Runner(Gpu(), p)  # chế độ mặc định hiện là 'rust'
assert np.array_equal(answer, runner.run(len(values), arrays=[values]))
```

**Phân công giữa Python và Rust.** Bộ phân tích cú pháp chuẩn của Python tạo cây cú pháp. Rust lo kiểm tra kiểu, chia thanh ghi, sinh lệnh, kiểm tra chương trình, đóng và mở tệp chương trình (kèm CRC32), chạy trên CPU, và sinh PTX, SPIR-V. Việc điều phối sắp xếp nhiều lượt vẫn do Python làm. Các bản cài đặt Python gốc vẫn được giữ trong các tệp cũ để làm bản đối chiếu độc lập.

**Tương thích ngược.** Chương trình cũ giữ nguyên 42 mã lệnh và định dạng phiên bản 2. Khi nhiều luồng cùng cập nhật một ô số nguyên, dùng `atomic_add`, `atomic_min` hoặc `atomic_max`. Chỉ chương trình dùng các lệnh này mới được ghi thành phiên bản 3. Xem [ví dụ và cách phát hiện ghi đè](ATOMIC.md).

**Chạy độc lập không cần Python.** Tệp `rust/target/release/synbit.exe` nhận một yêu cầu JSON qua đầu vào chuẩn và trả JSON. Các thao tác hỗ trợ: `compile`, `verify`, `encode`, `decode`, `ptx`, `spirv`, `cpu`, `gpu` (CUDA) và `vulkan`. Trình biên dịch ở chế độ này nhận cây cú pháp có cấu trúc, không nhận mã nguồn Python. Thư viện Rust xuất cùng chức năng dưới dạng module Rust thông thường và một giao diện C nhỏ. Đặt biến `SYNBIT_CORE_LIBRARY` để chọn thư viện động khác.

## Ranh giới của phép đo

- Thời gian trên card gồm cả việc khởi chạy và chờ đồng bộ, với dữ liệu đã nằm sẵn trong bộ nhớ card.
- Bộ đo dùng chung một bộ nạp driver Python cho mọi kernel CUDA sinh ra; Rust cung cấp trình biên dịch, định dạng lưu và PTX. Các bài kiểm thử đối chiếu riêng kiểm tra trọn bộ chạy CUDA độc lập của Rust.
- Giao diện JSON sao chép dữ liệu và tạo ngữ cảnh card riêng cho **mỗi lần gọi**. Khi làm việc lặp lại, hãy dùng đường vùng nhớ dùng lại.
- Thời gian tạo ngữ cảnh, phân tích nguồn, đọc tệp chương trình, biên dịch và chép dữ liệu lớn **không** nằm trong thời gian kernel. Thời gian biên dịch có thể được lợi từ bộ nhớ đệm của driver NVIDIA.
- PTX trực tiếp hiện dùng bộ lệnh nền của PTX 7.0 / sm_50, driver tự tối ưu cho đúng card. Chưa tận dụng tensor core, thuật toán dùng bộ nhớ chia sẻ hay lệnh riêng của từng đời card. Giới hạn vòng lặp, kiểm tra mảng, các phép số thực làm tròn riêng từng bước và các lỗi tường minh vẫn được giữ.
- Bộ giám sát giờ của hệ điều hành vẫn áp dụng cho kernel chạy lâu. Độ dài và địa chỉ mảng được đọc một lần khi kernel bắt đầu.

**Một lỗi của driver NVIDIA (610.88).** Bộ tối ưu dịch sai một chương trình ráp tay có vòng lặp được vào từ hai chỗ: nó báo hết ngân sách vòng lặp trong khi CPU, Python và Vulkan thì không. Vì thế các đồ thị nhảy kiểu này được nạp với tối ưu tắt (`CU_JIT_OPTIMIZATION_LEVEL=0`), cả ở Rust lẫn ở bộ chạy Python. Trình biên dịch không bao giờ sinh ra kiểu này, nên mã bình thường vẫn được tối ưu đầy đủ.

**Vòng lặp truy hồi số nguyên.** Kernel có một vòng lặp mà các giá trị mang sang bước sau chỉ kết hợp tuyến tính (kiểu Fibonacci, bộ sinh số giả ngẫu nhiên) được trình biên dịch tự đổi thành lũy thừa ma trận khi số bước đủ lớn; kết quả giống từng bit và giới hạn vòng lặp vẫn được giữ. Số thực không đổi. Điều kiện và số đo: [results/loop_to_matrix.md](../results/loop_to_matrix.md).

**Giới hạn của mã kiểm tra.** CRC32 phát hiện tệp chương trình bị hỏng nhưng không sửa được, **không** phải xác thực mật mã và không bảo đảm chống mọi kiểu hỏng nhiều bit. Số thực theo chuẩn IEEE; các bit "tải" bên trong NaN không giống nhau giữa các bộ xử lý.

## Đường chạy Vulkan

Vulkan chỉ cần driver Vulkan 1.2, không cần SDK, bộ biên dịch shader hay bộ công cụ của hãng. Rust viết SPIR-V 1.3 thẳng từ chương trình. Để khớp với CPU và CUDA đến từng bit, nó:

- yêu cầu driver giữ số không có dấu, vô cực, NaN và làm tròn gần nhất; card không bảo đảm sẽ bị từ chối;
- đánh dấu cộng, trừ, nhân số thực là không được gộp (không có FMA ngầm);
- thử phép chia nhanh và phép so sánh trực tiếp độc lập trên mỗi card. Với phép chia nhanh, `OpFDiv` chỉ ước lượng thương vì có thể sai tới 2,5 đơn vị ở chữ số cuối. SynBit tính phần dư bằng số nguyên để sửa thương. Khi phép thử tương ứng thất bại, SynBit chia bằng số nguyên hoặc so sánh trên mẫu bit. Xem [kết quả đo cảnh 3D](../results/rust/vulkan_frame.md).
- tính chia và lấy dư có dấu từ giá trị tuyệt đối, vì `OpSRem` của NVIDIA sai với toán hạng âm;
- trên card không hứa giữ số cực nhỏ (RTX 4070 là một ví dụ), thử cộng, trừ, nhân trên số cực nhỏ một lần mỗi tiến trình so với CPU, và từ chối chạy nếu có kết quả lệch.

Lỗi vượt biên mảng, hết ngân sách vòng lặp và chương trình sai dạng được báo giống các đường chạy khác. `rust_core.run` giữ phiên Vulkan và chương trình đã dịch riêng cho mỗi card, tải dữ liệu lên và tải kết quả về trong mỗi lần gọi. `rust_core.vulkan_steps` nhận mảng NumPy và chạy một dãy chương trình trên các vùng nhớ dùng chung. Dữ liệu ở lại card giữa các bước. Bộ đo dùng hàm này.

**Dựng lại vòng lặp.** Vòng lặp và nhánh được nhận ra từ các lệnh nhảy (`rust/src/structure.rs`) rồi phát ra thành luồng điều khiển có cấu trúc của SPIR-V, nên chương trình do trình biên dịch sinh ra chạy như vòng lặp bình thường. Chương trình có các lệnh nhảy không lồng nhau (chỉ do hỏng hoặc ráp tay mới ra) thì chuyển về một `switch` trong một vòng lặp, mỗi khối lệnh một nhánh: vẫn đúng nhưng chậm hơn nhiều khi các luồng đi đường khác nhau.

**Driver cắt vòng lặp mà không báo.** Driver Vulkan chạy trên CPU của Mesa (lavapipe) trước bản 25.0 dừng mỗi luồng sau khoảng 65535 vòng lặp và không báo gì, nên đáp số có thể sai. Trước chương trình có vòng lặp đầu tiên, SynBit chạy thử một vòng lặp dài trên thiết bị (một lần cho mỗi tiến trình, khoảng 7,5 ms trên RTX 4070). Thiết bị cắt sớm thì SynBit từ chối chương trình có vòng lặp và báo lỗi rõ ràng (`tests/test_vulkan_cpu_device.py`). Chi tiết: [experiments/cpu_native/README.md](../experiments/cpu_native/README.md).

`bench/run_bench.py --rust` so Vulkan với C++, CUDA viết tay và PTX trực tiếp (`results/rust/report.md`). Việc dựng lại cấu trúc đưa bài 15 quân hậu trên RTX 4070 từ 445 xuống 50 ms, Mandelbrot từ 5 đến 7 xuống 1,8 ms; tìm kiếm và sắp xếp vốn đã ngang CUDA nên không đổi. Mới thử trên driver Windows của NVIDIA. Mã SPIR-V của các chương trình ngẫu nhiên có cấu trúc, bị hỏng và nhảy ngẫu nhiên đều qua `spirv-val` (bản Khronos, `--target-env vulkan1.1`).

## Chạy nhanh trên CPU bằng ISPC

[ISPC](https://github.com/ispc/ispc/releases) dịch chương trình ra mã máy để mỗi nhân xử lý
8 phần tử cùng lúc trên x86-64 hoặc 4 trên ARM. Go, Node, C, Rust, máy chủ và `run_timed`
dùng chung đường này trong lõi Rust. Chế độ `auto` cũng dùng khi chọn CPU và bỏ thời gian dịch
khỏi số đo so với card. Python gọi trực tiếp `backend="cpu"` vẫn có bản dịch độc lập để đối chiếu.

**Khi nào dùng.** Phải đủ mọi điều kiện, thiếu một điều thì chạy bằng bộ chạy cũ, không báo gì:

- các luồng không ảnh hưởng nhau (không vùng nhớ dùng chung, không rào chờ, mảng bị ghi chỉ đọc/ghi ở phần tử của chính luồng);
- các lệnh nhảy tạo thành `if` và vòng lặp lồng nhau mà bộ dịch nhận được;
- từ 1024 luồng trở lên (dịch lần đầu mất vài phần mười giây);
- máy x86-64 có AVX2 (Windows hoặc Linux), hoặc ARM 64 bit chạy Linux; tìm được ISPC và trình ghép thư viện
  (Windows: `rust-lld` có sẵn trong bộ Rust, hoặc `lld-link`; Linux: `cc` hoặc `ld`). Không cần trình biên
  dịch C. Trên ARM mã được dịch cho NEON, mức chip thấp nhất là Cortex-A53; macOS chưa có.

**Vẫn an toàn và giống từng bit.** Kiểm tra ngoài mảng và giới hạn vòng lặp còn nguyên; số thực không gộp
phép nhân-cộng, không xấp xỉ. Gặp lỗi thì khôi phục các mảng đã bị ghi rồi chạy lại bằng bộ chạy cũ, nên
thông báo lỗi và dữ liệu dở dang y hệt trước đây. Lõi Rust khôi phục cả vùng kết quả mà ứng dụng
truyền vào. Nếu dịch hỏng, Python phát cảnh báo còn Rust ghi nguyên nhân vào luồng báo lỗi.

**Cài đặt.** ISPC được tìm ở `SYNBIT_ISPC`, rồi PATH, rồi thư mục dữ liệu (`%LOCALAPPDATA%\synbit\ispc`
hoặc `~/.cache/synbit/ispc`). Lõi Rust chỉ dùng công cụ đã cài, không tự tải qua mạng.
Khi còn thiếu ISPC, **Python gọi trực tiếp CPU** có thể tự tải bản 1.32.0
chính thức từ GitHub (`synbit/ispc_setup.py`): tệp tải về 140–160 MB, so đúng mã SHA-256 ghi trong mã nguồn
rồi mới giải nén; chỉ giữ chương trình `ispc` và giấy phép, vào `<thư mục dữ liệu>/ispc/1.32.0`. Mỗi tiến
trình chỉ thử tải một lần; không có mạng thì có cảnh báo và chạy đường thường. Tải trước: `synbit setup-cpu`.
Không cho tự tải: `SYNBIT_ISPC_DOWNLOAD=0` (đặt `SYNBIT_ISPC` cũng là không tải). `synbit doctor` cho biết
đang dùng ISPC nào hoặc vì sao không, mà không tải gì. Mã đã dịch lưu ở `<thư mục dữ liệu>/cpu` (đổi bằng `SYNBIT_CACHE_DIR`), tên tệp
là mã băm của mã nguồn, cờ dịch và bản ISPC nên đổi bất cứ thứ gì cũng dịch lại. Đây là thư viện được nạp
thẳng vào chương trình: thư mục đó phải chỉ mình người dùng ghi được. Trình ghép khác: `SYNBIT_LINKER`.
Tắt hẳn: `SYNBIT_CPU_ISPC=0`.

**Giới hạn.** Mảng đầu vào hoặc đầu ra lớn hơn 2²⁹ phần tử dùng bộ chạy cũ
vì ISPC tính địa chỉ bằng số 32 bit. Rust cũng dùng bộ chạy cũ khi việc phân tích chương trình
đòi hỏi quá nhiều bộ nhớ. Hai bản dịch lưu mã máy riêng, nên lần đầu gọi từ mỗi bên có thể mất
thêm thời gian. Việc chỉ chạy một lần có thể chậm hơn.

**Luồng hệ điều hành.** Lượt chạy ngắn (dưới 2 ms) nằm gọn trên luồng đang gọi; lâu hơn mới mở thêm luồng phụ
(tổng số theo `SYNBIT_CPU_THREADS`), xong lượt thì đóng hết.

**Windows hạ tốc tiến trình chạy nền.** Windows 11 có thể cho tiến trình không có cửa sổ chạy ở mức tiết
kiệm điện sau vài giây, làm lượt chạy lâu chậm đi nhiều lần. Trong lúc có lượt chạy CPU từ Python, SynBit
xin tắt việc hạ tốc đó (`synbit/power.py`), xong thì trả lại như cũ; chương trình chủ đã tự đặt chính sách
thì SynBit không đổi. Máy có thể tốn điện hơn trong lúc tính. Tắt việc này: `SYNBIT_CPU_FULL_SPEED=0`.
Máy chủ `synbit-server` và lời gọi thẳng lõi Rust không làm việc này. Số đo:
[results/ispc_vs_rust.md](../results/ispc_vs_rust.md).

**Hai lỗi nữa đã gặp khi chạy cả bộ kiểm thử** (ISPC 1.32): (a) phép thử "không phải số" viết bằng so sánh số thực
(`s != s`) bị bỏ mất ở đoạn chỉ một phần nhóm còn chạy, nên kết quả giữ mã NaN riêng của CPU; nay nhận NaN bằng
cách xét các bit. (b) Đọc mảng ở vị trí `t - 1` mà luồng 0 đã bỏ qua vẫn làm sập, vì ISPC tải cả nhóm từ địa chỉ của
làn đầu và hiểu `-1` không dấu là 4 tỷ; nay vị trí được đưa vào dạng có dấu.

**Ba lỗi của ISPC 1.32 đã phải tránh** (cả ba cho đáp số sai hoặc treo mà không báo gì). Chúng xảy ra khi
biến hoặc điều kiện "chung cho cả nhóm" (`uniform`) gặp việc từng luồng rời đi riêng: (1) `break` dưới điều kiện
chung làm vòng lặp kết thúc luôn cho cả luồng đã `continue`; (2) vòng lặp mà mọi luồng đã `return` thì quay mãi;
(3) biến chung vẫn bị cộng thêm sau khi luồng cuối cùng đã rời vòng lặp. Cách tránh: nếu có một lệnh nhảy nào
có thể làm các luồng trong nhóm đi khác nhau thì dịch toàn bộ biến và điều kiện theo từng luồng; chỉ chương
trình mà các luồng luôn đi cùng nhau mới dùng biến chung. Khi sửa một trong hai bộ dịch
(`synbit/ispc_translate.py`, `rust/src/ispc_translate.rs`), chạy cả `tests/test_ispc_cpu.py`
và `tests/test_ispc_rust.py`.

## Chọn k giá trị lớn nhất

`from synbit.selection import top_k` cho phép gọi `top_k(mang, k)` trên CPU, hoặc `top_k(mang, k, backend="gpu")` để chọn theo cơ số (radix select) trên card; kết quả giống từng bit. Trên card chỉ có lợi khi mảng lớn (vài triệu phần tử trở lên) và k không quá nhỏ; với k=1, NumPy nhanh hơn.

Hàm nhận mảng số nguyên hoặc số thực một chiều, trả về đúng `k` giá trị theo thứ tự giảm dần, giữ các giá trị trùng và giữ nguyên mảng đầu vào. NaN đứng đầu, giống khi đảo kết quả sắp xếp của NumPy. Với 16,8 triệu số nguyên không dấu, lấy 100 giá trị mất 21,3 ms so với 94,8 ms khi sắp xếp cả mảng. [Cách đo và số liệu](PAPER_NOTES.md#chọn-k-giá-trị-lớn-nhất-trên-cpu).

## Tìm embedding có lọc quyền và độ mới

`synbit.embedding.EmbeddingIndex` (chỉ CUDA) chấm điểm nhiều truy vấn trong một lượt đọc, bỏ qua các vector không được xem, cộng điểm độ mới và trả về top-K chính xác cho từng truy vấn. [Cách dùng và số đo](../results/embedding_pipeline.md).

## Viết như NumPy

`import synbit.array as sb` cho mảng một chiều kiểu NumPy: phép tính được ghi lại và gộp thành một kernel khi cần giá trị, chạy trên CPU (để kiểm tra), CUDA hoặc Vulkan. Phép đơn giản thì NumPy vẫn nhanh hơn; card có lợi với chuỗi phép dài trên mảng lớn. [Cách dùng và khác biệt](ARRAY.md), [số đo](../results/array.md).

`import synbit.ndarray as nd` thêm mảng hai hay nhiều chiều: đổi hình, chuyển vị, tự giãn, cộng theo trục, nhân ma trận. [Cách dùng](NDARRAY.md), [số đo](../results/ndarray.md).

## Đọc tệp nhị phân thẳng lên card

`synbit/fileio.py` (`FileReader`) đọc tệp bằng nhiều luồng qua bộ nhớ ghim và chép lên card trong lúc vẫn đang đọc; `chunks()` xử lý tệp lớn hơn bộ nhớ card. Cách dùng và số đo: `results/fileio.md`. Kiểm thử: `python -m unittest tests.test_fileio`.

Với bảng nhiều cột, `synbit/columns.py` ghi và đọc tệp cột tự mô tả (định dạng SBCL): tiêu đề có CRC32 (tên, kiểu `i32`/`u32`/`f32`, số dòng), dữ liệu mỗi cột căn hàng 4096 byte, giá trị thiếu lưu bằng bit, kèm min/max theo khúc từng cột (phiên bản 2, `Table.chunk_bounds`, để sau này bỏ qua khúc khi lọc; chưa nối vào streaming). CPU đọc thẳng qua mmap không chép; `to_gpu` đưa cột (hoặc một khoảng dòng) lên card bằng `FileReader`. Lấy dòng ngẫu nhiên không cần chỉ mục vì mỗi cột liên tục (`Table.take`); số đo và hạn chế (Windows, tệp lạnh chưa đo): `results/columns.md`. Dùng được ở streaming (`columns.ColumnRef(đường_dẫn, "cột")` thay cho đường dẫn `.npy`), máy khách (`client.batch(table.column("q"))` gửi thẳng không chép) và máy chủ (`--table bang.sbcl --column ten_cot`, kiểu cột phải khớp bảng của chương trình); bản Rust ở `rust/src/columns.rs`, đối chiếu với Python bằng tệp mẫu `tests/data/sample.sbcl`. Cột có dòng thiếu bị từ chối ở các đường này. Kiểm thử: `python -m unittest tests.test_columns tests.test_streaming tests.test_server`.

Với phép lọc, biến đổi, gộp trên dữ liệu lớn hơn RAM hoặc bộ nhớ card, `synbit/streaming.py` chạy một `Flow` theo từng khúc trên mảng hay tệp `.npy`. Cách dùng và số đo: `results/streaming.md`.

## Máy chủ nhận yêu cầu qua mạng

`server/` là máy chủ HTTP viết bằng Rust: gom các yêu cầu `GET /?q=<số>` đang chờ thành một lô và chạy một kernel trên card cho cả lô. Kernel có dạng `f(i, table, queries)`.

- Dựng: `cargo build --release` trong `server/` (Windows: thêm `+stable-x86_64-pc-windows-gnu`).
- Các tùy chọn xem ở đầu `server/src/main.rs`; so sánh với Node: `results/net.md`.
- Việc nặng nên chia cho nhiều luồng card: thêm `--reduce` (kernel thứ hai gộp kết quả từng phần); mẫu `nearest_part` và `nearest_join` trong `bench/net_bench.py`, số đo trong `results/net.md`.
- Kiểm thử: `python -m unittest discover -s tests -p test_server.py`.

## Mô phỏng trạng thái lượng tử

`synbit/quantum.py` mô phỏng vector trạng thái `n` qubit (2^n biên độ phức `f32`) bằng năm kernel SynBit bình thường: không thêm lệnh mới, định dạng phiên bản 2 không đổi. Có cổng một qubit với số điều khiển tùy ý, tính xác suất, đo một qubit kèm sụp trạng thái, và lấy mẫu hai bước (cộng xác suất theo nhóm ngay trên card, chỉ chép về các nhóm được chọn).

Các đường chạy gồm `numpy` (bản đối chiếu độc lập, không dùng SynBit), `python`, `cpu`, `gpu` (CUDA) và `vulkan`. Tất cả giống nhau từng bit (`tests/test_quantum.py`). Giới hạn 30 qubit do chỉ số kiểu `i32`. Số đo và bài học, kể cả những chi phí của Vulkan đã gỡ (bộ đệm đầu ra cấp lại mỗi lần chạy, vùng nhớ đọc về không được đệm): `results/quantum_sim.md`. Vulkan mới đo trên card NVIDIA. Ghi chú thiết kế: `docs/TU_VAN_LUONG_TU.md`.

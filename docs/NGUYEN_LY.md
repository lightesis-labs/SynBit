# Nguyên lý hoạt động của SynBit

Tài liệu này giải thích SynBit chạy thế nào và **vì sao** được thiết kế như vậy, bằng lời dễ hiểu. Chỗ nào có khẳng định kỹ thuật, tài liệu ghi rõ nguồn (tệp mã, bài kiểm thử hoặc kết quả đo) để bạn tự kiểm tra. Số đo nằm ở [BENCHMARKS.md](BENCHMARKS.md).

## Mục lục

1. [Từ điển nhanh](#1-từ-điển-nhanh)
2. [Bức tranh tổng thể](#2-bức-tranh-tổng-thể)
3. [Cách nghĩ song song: một hàm, nhiều luồng](#3-cách-nghĩ-song-song-một-hàm-nhiều-luồng)
4. [Bộ lệnh và các lớp bảo vệ](#4-bộ-lệnh-và-các-lớp-bảo-vệ)
5. [Định dạng lưu chương trình](#5-định-dạng-lưu-chương-trình)
6. [Sinh mã cho card đồ họa](#6-sinh-mã-cho-card-đồ-họa)
7. [Làm sao để mọi nơi ra cùng một kết quả](#7-làm-sao-để-mọi-nơi-ra-cùng-một-kết-quả)
8. [Từ một hàm đơn lẻ đến thư viện](#8-từ-một-hàm-đơn-lẻ-đến-thư-viện)
9. [Thiết kế cho AI viết mã](#9-thiết-kế-cho-ai-viết-mã)
10. [Giới hạn đã biết](#10-giới-hạn-đã-biết)

## 1. Từ điển nhanh

| Từ | Nghĩa dễ hiểu |
|---|---|
| **CPU** | Bộ xử lý chính của máy tính. Ít nhân nhưng mỗi nhân làm được việc phức tạp. |
| **GPU / card đồ họa** | Bộ xử lý có hàng nghìn nhân đơn giản, làm cùng một việc trên nhiều dữ liệu cùng lúc. |
| **Luồng (thread)** | Một "công nhân" trên GPU. Mỗi luồng lo một phần tử dữ liệu. |
| **Kernel** | Hàm nhỏ mà mỗi luồng GPU chạy. Trong SynBit, đó là hàm Python bạn viết. |
| **CUDA** | Nền tảng lập trình GPU của NVIDIA. |
| **Vulkan** | Chuẩn mở để dùng GPU, chạy được trên nhiều hãng (NVIDIA, AMD, Intel). |
| **PTX** | "Hợp ngữ" của NVIDIA. SynBit sinh trực tiếp loại mã này cho card NVIDIA. |
| **SPIR-V** | Dạng mã trung gian của Vulkan. SynBit sinh trực tiếp loại mã này cho Vulkan. |
| **Driver** | Phần mềm của hãng card, dịch PTX hoặc SPIR-V thành mã máy thật của card. |
| **JIT** | Việc driver dịch mã ngay lúc chạy. Mỗi chương trình mất khoảng 8,5 ms. |
| **CRC32** | Mã kiểm tra ở cuối tệp chương trình, dùng để phát hiện tệp bị hỏng. |
| **Từng bit** | Hai kết quả giống nhau đến từng bit, không sai lệch dù một số cuối cùng. |
| **Dữ liệu "nằm sẵn trên card"** | Dữ liệu đã được chép vào bộ nhớ riêng của card, không phải chép lại mỗi lần gọi. |

## 2. Bức tranh tổng thể

Đường đi từ hàm Python đến kết quả:

```mermaid
flowchart TD
    A["Hàm Python (một tập con có khai báo kiểu)"] --> B["Python phân tích cú pháp thành cây AST"]
    B --> C["Rust: kiểm tra kiểu, chia thanh ghi, sinh lệnh"]
    C --> D["Chương trình 32 bit đã được kiểm tra"]
    D <-->|lưu / đọc| E["Dãy byte có mã kiểm tra"]
    D --> F["Chạy thử trên CPU (Rust)"]
    D --> G["Sinh PTX: card NVIDIA"]
    D --> H["Sinh SPIR-V: Vulkan"]
    D --> I["Bản Python độc lập để đối chiếu"]
```

Vai trò từng phần:

- **Python** chỉ làm một việc: dùng bộ phân tích có sẵn (`ast`) để đọc hàm của bạn thành một cái cây.
- **Rust** làm hết phần còn lại: kiểm tra kiểu dữ liệu, chia thanh ghi, sinh lệnh, kiểm tra chương trình, đóng và mở định dạng lưu, chạy thử trên CPU, sinh mã cho card (nguồn: thư mục `rust/src/`).
- **Các tệp Python gốc** (`synbit/compiler.py`, `cpu_ref.py`, `progfile.py`) vẫn được giữ làm **bản đối chiếu độc lập**. Chúng không dùng mã Rust, nên nếu Rust có lỗi thì hai bên sẽ lệch nhau và kiểm thử phát hiện ra.

## 3. Cách nghĩ song song: một hàm, nhiều luồng

Bạn viết hàm cho **một** chỉ số `i`. SynBit chạy hàm đó với `i = 0, 1, 2, … , n-1`, mỗi chỉ số một luồng trên GPU. Ví dụ vẽ Mandelbrot: mỗi luồng tính màu của đúng một điểm ảnh (xem `kernels.py`):

```python
def mandelbrot(i: index, width: i32, ...) -> i32:
    cx = x0 + f32(i % width) * step_x    # i cho biết điểm ảnh nào
    ...
```

Cách này được gọi là "một chương trình, nhiều dữ liệu" (SPMD). Có ba hệ quả bạn cần nắm:

### 3.1. Các luồng làm việc độc lập

Trong một lần chạy, các luồng **không chờ nhau, không đưa kết quả cho nhau**. Việc cần tổng hợp (cộng tất cả, sắp xếp, cộng dồn) được tạo bằng **nhiều lần chạy nối tiếp**: lần chạy sau đọc kết quả của lần trước, giống như các công đoạn của dây chuyền.

### 3.2. Rẽ nhánh khác nhau thì bị chậm

GPU xếp 32 luồng thành một nhóm gọi là *warp*, cả nhóm đi chung một đường lệnh. Nếu trong nhóm có luồng rẽ trái, có luồng rẽ phải, hoặc có luồng lặp lâu hơn, cả nhóm phải chờ luồng chậm nhất.

Số đo thật: cùng tổng số vòng lặp, nếu xếp 32 luồng liền nhau có cùng số vòng thì chạy nhanh hơn khoảng 1,5 đến 2 lần so với xen kẽ (0,32 đến 0,44 ms so với 0,58 đến 0,69 ms; xem [BENCHMARKS.md](BENCHMARKS.md#6-cách-xếp-việc-nhiều-luồng-và-gom-lô)).

### 3.3. Nhiều luồng cùng ghi vào một ô cần phép cộng "nguyên tử"

Giả sử 100.000 luồng cùng làm `a[0] += 1`. Trên CPU chạy lần lượt cho kết quả 100000. Trên card chạy thật sự cùng lúc, các luồng giẫm chân nhau và kết quả chỉ là **5**, không có báo lỗi gì cả. Đây là một kết quả xấu đã được ghi lại.

Cách xử lý: SynBit có ba lệnh `atomic_add`, `atomic_min`, `atomic_max`, bảo đảm mỗi lần cập nhật không bị lẫn với luồng khác ([ATOMIC.md](ATOMIC.md)). Ngoài ra `synbit/races.py` phát hiện chương trình có ghi đè nhau bằng cách chạy thử trên bản sao.

## 4. Bộ lệnh và các lớp bảo vệ

Chương trình SynBit là một dãy lệnh, mỗi lệnh dài 32 bit. Mỗi chương trình có tối đa 256 thanh ghi (ô nhớ tạm; một lệnh gọi thanh ghi bằng 8 bit), 8 mảng và 16 số vô hướng (nguồn: `synbit/isa.py`).

Trước khi chạy, chương trình qua nhiều lớp bảo vệ:

| Lớp | Tác dụng |
|---|---|
| **Trình kiểm tra** | Soát kiểu dữ liệu, chỉ số thanh ghi, đích nhảy có hợp lệ không. Chương trình sai bị từ chối trước khi chạy. |
| **Kiểm tra biên mảng** | Đọc hay ghi ngoài mảng không làm hỏng bộ nhớ mà dừng với mã lỗi rõ ràng. |
| **Ngân sách vòng lặp** | Vòng lặp chạy quá lâu bị dừng, tránh treo card. Phần kiểm tra này tốn khoảng 9% thời gian ở bài 15 quân hậu và được giữ lại vì là bắt buộc. |
| **Dùng lại thanh ghi** | Khi chương trình dùng quá 64 biến, bộ phân tích tự dùng lại các thanh ghi không còn cần nữa (`registers.rs`). Chương trình vừa trong 64 thanh ghi không đổi một byte; chỉ chương trình thật sự cần hơn 64 (tới 256) mới được lưu ở **phiên bản 6** của định dạng, ảnh mang nhãn phiên bản thấp hơn mà khai báo hơn 64 thanh ghi bị từ chối như ảnh hỏng. |
| **Đếm bit và nhân 8 bit** | `popcount(x)` đếm số bit 1 (lệnh 49); `dot4(a, b)` nhân từng cặp trong 4 số 8 bit có dấu của hai từ rồi cộng lại (lệnh 50), dùng cho vector nén. Chương trình có một trong hai lệnh được lưu ở **phiên bản 7**. Card NVIDIA đời từ 6.1 dùng lệnh `dp4a` của phần cứng, đời cũ hơn cộng từng byte; kết quả giống nhau (`tests/test_popc_dp4a.py`). |

**Quy tắc giữ tương thích:** định dạng phiên bản 2 và số thứ tự các lệnh (0 đến 41) không bao giờ đổi. Chỉ khi chương trình dùng lệnh nguyên tử (số 42 đến 44) thì mới được lưu thành phiên bản 3. Mọi thay đổi định dạng phải đi qua một bước chuyển phiên bản rõ ràng (đây là quy tắc trong `AGENTS.md`).

## 5. Định dạng lưu chương trình

Một chương trình được lưu thành dãy số 32 bit (byte thấp đứng trước): phần đầu ghi phiên bản và kích thước, rồi kiểu tham số, hằng số, các lệnh, và cuối cùng là mã kiểm tra CRC32 (nguồn: `synbit/progfile.py`, `rust/src/progfile.rs`).

- Tệp bị lật bit, bị cắt ngắn hoặc bị nối thêm đều bị **báo lỗi và không chạy**.
- Định dạng **không tự sửa** lỗi. CRC32 cũng không phải chữ ký chống giả mạo: người cố ý sửa tệp có thể tính lại mã, nên chương trình đọc lên luôn đi qua trình kiểm tra.
- Định dạng lưu không ảnh hưởng tốc độ chạy, vì card chỉ nhận mã đã dịch (PTX hoặc SPIR-V).

Trước ngày 13/12/2026 chương trình được lưu dạng ảnh đen trắng tự sửa lỗi. Cơ chế này đã được bỏ: nó to hơn (9 chương trình mẫu: 3432 byte so với 1816 byte), thêm nhiều mã phải bảo trì, và chưa có tình huống thật nào cần đến khả năng tự sửa. Số đo cũ còn trong [PAPER_NOTES.md](PAPER_NOTES.md).

## 6. Sinh mã cho card đồ họa

SynBit không dùng bộ công cụ lớn nào của hãng. Rust tự viết thẳng mã đích:

| Đường chạy | Rust sinh ra | Điều kiện |
|---|---|---|
| **CUDA** (NVIDIA) | Mã **PTX** (bộ lệnh nền PTX 7.0, sm_50). Driver dịch tiếp thành mã máy. | Driver NVIDIA |
| **Vulkan** (nhiều hãng) | Mã **SPIR-V 1.3** | Driver Vulkan 1.2, không cần SDK |

### Dựng lại vòng lặp có cấu trúc

Chương trình đã biên dịch chỉ có các lệnh nhảy. Nếu dịch thẳng, mỗi khối lệnh thành một nhánh của một câu `switch` lớn trong một vòng lặp, card chạy rất kém khi các luồng đi đường khác nhau. Vì vậy `rust/src/structure.rs` nhận ra các vòng lặp và nhánh `if` rồi phát ra mã có cấu trúc. Kết quả đo: bài 15 quân hậu từ 445 ms xuống 50 ms, Mandelbrot từ 5 đến 7 ms xuống 1,8 ms.

### Làm cho Vulkan đúng từng bit

Vulkan không cam kết giống hệt CPU, nên SynBit phải tự bù (nguồn: `rust/src/spirv.rs`, `rust/src/vulkan.rs`):

- Chỉ chạy trên card cam kết giữ số âm không, vô cực, NaN và làm tròn gần nhất. Card không cam kết thì **từ chối chạy**.
- Cộng, trừ, nhân số thực được đánh dấu là **không được gộp thành phép nhân-cộng (FMA)**, vì phép gộp làm kết quả khác đi.
- SynBit thử phép chia và phép so sánh riêng trên từng card. Nếu phép chia nhanh đạt, SynBit dùng thương gần đúng của card rồi tính phần dư bằng số nguyên để làm tròn chính xác. Khi cần, SynBit vẫn chia hoàn toàn bằng số nguyên.
- Nếu card so sánh sai, chẳng hạn coi số rất nhỏ là 0 trên RTX 4070, SynBit so sánh bằng mẫu bit. Kết quả thử phép chia vẫn được giữ riêng.
- Chia và lấy dư có dấu làm qua giá trị tuyệt đối, vì `OpSRem` của NVIDIA sai với số âm.
- Với driver không hứa giữ số cực nhỏ, SynBit tự thử cộng, trừ, nhân một lần với CPU lúc khởi động và từ chối chạy nếu lệch.

### Một lỗi của driver NVIDIA

Bộ tối ưu của driver (610.88) dịch **sai** một kiểu đồ thị nhảy đặc biệt (vòng lặp có hai cửa vào) khi có bộ đếm ngân sách, báo "hết ngân sách" dù chưa hết. Trình biên dịch của SynBit không bao giờ sinh ra kiểu này, nhưng chương trình ráp tay hoặc bị hỏng thì có thể. Với chương trình như vậy, SynBit nạp với tối ưu mức 0 (`CU_JIT_OPTIMIZATION_LEVEL=0`). Nguồn: `tests/test_rust_core.py`.

## 7. Làm sao để mọi nơi ra cùng một kết quả

Việc so từng bit giữa CPU, CUDA, Vulkan và Python là phần khó nhất của dự án. SynBit dựa vào các quy tắc sau:

1. **Thứ tự tính cố định.** Phép gộp số thực dùng "cây cộng cặp đôi" theo thứ tự cố định, và không dùng phép nguyên tử cho số thực. Nhờ đó tổng giống nhau từng bit trên mọi nền tảng. (Thứ tự này khác thứ tự của NumPy, và tài liệu ghi rõ điều đó.)
2. **Không gộp ngầm.** Không có FMA ẩn, không có làm tròn thiếu kiểm soát.
3. **Bản đối chiếu độc lập.** Python viết lại toàn bộ ý nghĩa của từng lệnh, gồm cả lỗi và tệp hỏng, không dùng chung mã với Rust. Kiểm thử ngẫu nhiên so cả bốn đường chạy: nhiều nhóm hạt giống ngẫu nhiên (0 đến 99, 1000 đến 2099, thêm 400 hạt riêng CUDA, 250 hạt cho chương trình nhảy rối), mỗi mã SPIR-V còn qua bộ kiểm tra chính thức `spirv-val`. Không có sai lệch, trừ những chương trình hỏng mà kết quả vốn phụ thuộc thứ tự chạy (ghi chồng), loại này được bỏ qua khi so.
4. **Bộ nhớ đệm so theo bit.** `-0.0` và `0.0` bằng nhau khi so bằng `==` nhưng khác bit. Một lần bộ nhớ đệm đã trả nhầm kết quả của `0.0` cho `-0.0`. Nay khóa đệm so theo đúng 32 bit mà kernel nhận (`synbit/agent.py`).
5. **Thử ở biên.** So ba đường với nhau vẫn có thể lọt lỗi chung. Ví dụ khoảng cách giữa hai số `i32` cần đủ 32 bit không dấu mới không tràn, lỗi này làm sai cả CPU lẫn card vì cùng một chương trình. Vì vậy phải có ca thử ở biên của miền số, và so với một nguồn bên ngoài (NumPy).

## 8. Từ một hàm đơn lẻ đến thư viện

- **Khối dựng sẵn** (`synbit/blocks.py`, [BLOCKS.md](BLOCKS.md)): biến đổi, lọc, gộp, cộng dồn. Các bước biến đổi và lọc được **gộp vào kernel của bước cuối**, nên không tạo mảng trung gian. Kết quả có thể ở lại trên card để dùng tiếp.
- **Sắp xếp, gom nhóm, ghép bảng** (`synbit/tables.py`): chỉ dùng kernel thường (không thêm lệnh mới). Sắp xếp theo cơ số 8 bit, gom nhóm bằng cộng dồn khởi động lại ở đầu nhóm, ghép bảng bằng tìm nhị phân.
- **Lớp mảng kiểu NumPy** (`synbit/array.py`, `synbit/ndarray.py`): các phép tính được ghi lại thành một đồ thị, đến khi cần giá trị thì sinh đúng một kernel. Chuyển vị, cắt lát, tự giãn hình chỉ là cách đọc chỉ số, được gộp vào kernel sau.
- **Giữ dữ liệu trên card** (`synbit/agent.py`, [TAI_NGUYEN.md](TAI_NGUYEN.md)): một phiên dùng chung một ngữ cảnh card, mảng chỉ đọc nằm lại trên card theo mã nội dung, có trần bộ nhớ và dọn dẹp. Bài tìm nhị phân 1 triệu lượt qua phiên nhanh hơn khoảng 28 lần so với gọi lẻ mỗi lần.
- **Chạy chồng nhiều việc**: mỗi lần chạy lấy một "làn" riêng (một hàng đợi của CUDA). Có một bẫy: lệnh giải phóng bộ nhớ của CUDA chờ **mọi** hàng đợi, nên mỗi làn giữ lại vùng nhớ đã dùng thay vì cấp phát mới.
- **Dữ liệu lớn hơn bộ nhớ** (`synbit/streaming.py`, `synbit/fileio.py`): đọc tệp bằng nhiều luồng vào bộ nhớ ghim, chép lên card trong lúc vẫn đang đọc, rồi gộp kết quả theo thứ tự từng khúc.
- **Tự đo ngưỡng** (`python -m synbit.calibrate`): "mảng nhỏ đến đâu thì nên tính ngay trên máy thay vì gửi lên card" phụ thuộc phần cứng, nên thư viện tự đo thay vì ghi cứng một con số.
- **Máy chủ gom lô** (`server/`): máy chủ HTTP viết bằng Rust, gom các yêu cầu đang chờ thành một lô rồi chạy một lần trên card cho cả lô.

## 9. Thiết kế cho AI viết mã

- Cú pháp là tập con của Python, vì các mô hình AI đã biết Python sẵn, không phải học cú pháp mới. TypeScript/JavaScript cũng dùng được, cho ra cùng dạng lệnh ([NODE.md](NODE.md)).
- Có phiên JSON: một lời gọi làm cả biên dịch, chạy và đối chiếu với CPU. Khi lỗi, kết quả trả về có cấu trúc (giai đoạn nào, thông báo, dòng) để AI tự sửa ([AGENT_SPEC.md](AGENT_SPEC.md)).
- Dữ liệu lớn không đi qua ngữ cảnh của AI: chỉ chuyền "tay cầm" (mã theo nội dung) và bản tóm tắt.
- Có thư viện toán sẵn (`synbit/mathlib.py`). Khi tài liệu có thư viện này, mô hình viết ít hơn 5 đến 8 lần số token đầu ra mà vẫn đúng 8/8 bài.

## 10. Giới hạn đã biết

- Mới đo trên Windows 11 với card NVIDIA RTX 4070 (driver 610.88), Linux chỉ qua WSL2. Chưa thử card AMD, Intel, macOS và máy Linux thật.
- PTX mới dùng bộ lệnh nền (PTX 7.0, sm_50). Chưa dùng tensor core hay lệnh riêng của từng đời card. Vùng nhớ dùng chung của nhóm luồng đã có ([SHARED.md](SHARED.md)).
- Hệ điều hành vẫn có bộ giám sát giờ, cắt kernel chạy quá lâu.
- Mỗi chương trình tối đa 256 thanh ghi (sau khi dùng lại; quá 64 thì lưu ở định dạng phiên bản 6, thanh ghi nhiều làm card chạy ít luồng cùng lúc hơn), 8 mảng và 16 số vô hướng.
- Việc đơn giản trên mảng nhỏ: NumPy nhanh hơn.
- Máy có ISPC tự dịch chương trình đủ điều kiện ra mã máy khi chạy trên CPU từ Python, Go, Node, C, Rust, máy chủ hoặc chế độ tự chọn. Việc dưới 1.024 luồng vẫn chạy bằng bộ thông dịch ([chi tiết](TONG_QUAN_KY_THUAT.md#chạy-nhanh-trên-cpu-bằng-ispc)).

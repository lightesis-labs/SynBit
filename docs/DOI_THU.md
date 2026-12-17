# Đối thủ của Synbit

Đối chiếu ngày 2026-12-12. Câu hỏi chính là người dùng có thể chọn công cụ nào khác để viết một phép tính song song và chạy trên CPU hoặc GPU. So sánh dựa vào tài liệu chính thức và [mô tả Synbit](../README.md). Đây là khảo sát tính năng, không có dữ liệu về thị phần. Phép đo tốc độ đối đầu với Taichi, Warp, Numba (2026-12-13) nằm ở [BENCHMARKS.md mục 14](BENCHMARKS.md#14-so-đối-đầu-với-taichi-warp-numba); Slang, Futhark và Rul chưa đo.

| Công cụ | Khi nào cạnh tranh với Synbit | Nguồn |
| --- | --- | --- |
| **Taichi** | Gần nhất với trải nghiệm viết hàm tính toán bằng Python rồi chạy trên CPU, CUDA hoặc Vulkan. Taichi cũng xuất gói biên dịch sẵn cho một đích cụ thể để chạy không cần Python. | [Cách chọn đích chạy](https://docs.taichi-lang.org/docs/hello_world), [Gói biên dịch sẵn](https://docs.taichi-lang.org/api/master/taichi/aot/) |
| **NVIDIA Warp** | Lựa chọn trực tiếp khi viết phép tính bằng Python cho CPU hoặc GPU NVIDIA, nhất là mô phỏng, robot và học máy. | [Tài liệu Warp](https://nvidia.github.io/warp/latest/index.html) |
| **Slang** | Cạnh tranh khi cần một ngôn ngữ cho đồ họa và tính toán với các đích CPU, CUDA và Vulkan. Có cú pháp riêng. | [Các đích biên dịch của Slang](https://shader-slang.org/slang/user-guide/targets) |
| **Futhark** | Cạnh tranh ở các phép toán trên mảng như biến đổi, tính tổng và tính tổng tích lũy. Có ngôn ngữ riêng và các đích GPU gồm OpenCL, CUDA, HIP. | [Bài báo của nhóm Futhark](https://futhark-lang.org/publications/fproper24.pdf#page=2) |

Trong nhóm khảo sát, chưa thấy công cụ nào mô tả đúng cách đóng gói của Synbit. Synbit lưu mã lệnh đã kiểm tra thành dãy byte kèm mã CRC32 (phát hiện hỏng, không tự sửa; cơ chế ảnh tự sửa lỗi đã bỏ ngày 13/12/2026). Bộ chạy Rust có thể đọc cùng chương trình để chạy trên CPU hoặc sinh mã CUDA và Vulkan. Lợi ích tiềm năng là phân phối một gói chương trình dùng chung cho nhiều đích chạy và phát hiện dữ liệu hỏng trước khi chạy. Giá trị thực tế phụ thuộc vào việc người dùng có gặp nhu cầu đó hay không. Mã kiểm tra này cũng khác với xác thực nguồn gốc chương trình.

## So với Rul (.rl)

Đối chiếu ngày 2026-12-12 bằng cách đọc [kho mã Rul](https://github.com/rul-lang/rul), [đặc tả](https://github.com/rul-lang/rul/blob/main/docs/rul_spec_v1.md), [trang phát hành](https://github.com/rul-lang/rul/releases) và [trang chủ](https://rul-lang.org/) (trang chủ còn ghi bản 0.4.0, kho mã đã ở 1.2.0). Chỉ đọc tài liệu, chưa tải về, chưa chạy, chưa đo đối đầu. Chưa đọc hết mã nguồn và tài liệu đo của Rul.

| Mặt | Synbit | Rul |
| --- | --- | --- |
| Mục đích | Viết phép tính song song, chạy trên CPU hoặc GPU | Ngôn ngữ để AI agent viết cả chương trình: tệp, mạng, tác vụ, thư viện C |
| Cách viết | Hàm Python (tập con) | Lệnh nhị phân 16 byte, hoặc dạng chữ `.rls` |
| Kiểu số | i32, u32, f32 | f64, i64, u8, mặt nạ đúng/sai |
| Nơi chạy | CPU, CUDA, Vulkan | CPU (trình thông dịch và bản biên dịch sẵn). Đặc tả có khai báo quyền gọi GPU nhưng không thấy phần chạy trên GPU |
| Đóng gói | Dãy byte kèm CRC32 để phát hiện hỏng, không sửa lỗi, không xác thực nguồn | Tệp `.rl` có mã băm FNV-1a để phát hiện hỏng, không sửa lỗi, không xác thực nguồn |
| Kiểm trước khi chạy | Kiểm mã lệnh; lúc chạy báo lỗi vượt mảng và hết lượt lặp | Kiểm một lượt: thứ tự toán hạng, quyền được cấp, vòng lặp có giới hạn |
| Độ chín | Mới thử trên Windows với RTX 4070 | Theo trang phát hành, từ 26-11 đến 09-12 ra từ bản 0.6.0 đến 1.2.0; thấy một người phát hành |

Kết luận: không phải đối thủ trực tiếp. Hai bên trùng ở ý tưởng "chương trình nhị phân, được kiểm trước khi chạy", nên Rul đáng nhắc trong phần công trình liên quan.

Lưu ý khi trích số của Rul: các số đo do chính dự án công bố, phần đã đọc không ghi phần cứng hay lệnh chạy. Ví dụ "4,72 lần so với C" dùng bản C một lõi làm mốc, còn Rul chạy nhiều lõi và bỏ qua khối dữ liệu nhờ dữ liệu mẫu tăng dần.

### Rul đạt tốc độ CPU bằng cách nào (xem thêm ngày 17/12/2026, bản 1.3.1)

Đọc README, [trang phát hành](https://github.com/rul-lang/rul/releases) (bản mới nhất 1.3.1, ngày 15/12/2026) và [đặc tả](https://github.com/rul-lang/rul/blob/main/docs/rul_spec_v1.md) qua công cụ đọc trang (một phần là bản tóm tắt), **chưa đọc mã nguồn, chưa chạy**.

- Dịch sẵn chương trình ra mã máy bằng bộ dịch tự viết một lượt (không LLVM, không dịch lúc chạy).
- Nhân viết sẵn bằng lệnh AVX2 / NEON, gộp nhiều phép trên từng khối 1024 phần tử cho vừa bộ đệm L1; chia khối cho nhiều lõi.
- README nói có bỏ qua khối dữ liệu theo giá trị nhỏ nhất/lớn nhất (đặc tả phần đã đọc không nhắc). Đặc tả dùng cả phép nhân-cộng gộp (FMA).
- `rul autotune` thử ba cách chạy rồi chọn cách nhanh nhất.
- Số công bố (10 triệu số f64, bản C một lõi 7,32 ms): một lõi 1,24 lần, nhiều lõi 2,29 lần, thêm bỏ khối 4,72 lần. Không ghi phần cứng, cờ dịch hay lệnh chạy.

Điều rút ra cho SynBit

1. Đã mở đường dịch ra mã máy bằng ISPC cho Go, Node, máy chủ và phía CPU của chế độ tự chọn. [Số đo](../results/ispc_vs_rust.md) tách riêng lần dịch đầu và các lần chạy lại.
2. Ý xử lý theo khối của Rul có thể áp cho bộ thông dịch (cho máy không có ISPC và chương trình ISPC không nhận).
3. Tự viết assembly ít đáng: ISPC đã tự dùng lệnh đảo byte; chỗ chậm còn lại so với viết tay nằm ở cách xử lý làn đã dừng (`experiments/cpu_native/README.md`).

## Tính năng sửa lỗi bit có ích ở đâu (lịch sử, cơ chế đã bỏ)

Đo ngày 2026-12-13, trước khi bỏ cơ chế ảnh. Khi lật bit giả lập, Synbit phục hồi phần lớn lỗi nhẹ và không lần nào chạy chương trình sai ([số liệu](../results/bitflip_notes.md)). RAM, ổ đĩa và mạng đã có cơ chế sửa lỗi riêng, nên ở đó tính năng này ít giá trị. Nơi đáng thử là kênh hình ảnh: in ra giấy rồi chụp lại. Trên ảnh chụp giả lập, Synbit đọc được ở cỡ ô nhỏ ngang hoặc hơn mã QR khi đọc bằng OpenCV, nhưng chưa có ảnh chụp thật ([kết quả](../results/photo_test.md)).

## Cách kiểm chứng

Nếu cần kiểm chứng lợi thế để viết bài báo, Taichi là mốc so sánh đầu tiên. Dùng cùng thuật toán, kiểu dữ liệu và thiết bị. Tách thời gian mở gói và chuẩn bị lần đầu, thời gian chạy khi dữ liệu đã nằm trên GPU, và tổng thời gian có chuyển dữ liệu. Báo cáo kích thước gói và số gói cần phát hành cho từng đích. Thử khả năng phát hiện hỏng bằng lỗi lật bit có kiểm soát, đối chiếu đầu ra và lỗi thực thi với bản Python độc lập. Ghi phiên bản công cụ, hệ điều hành, phần cứng, trình điều khiển, lệnh chạy và hạt giống tạo lỗi nếu dùng ngẫu nhiên.

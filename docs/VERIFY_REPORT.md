# Báo cáo kiểm chứng SynBit · D1

**O · task_id**  `SYNBIT-VERIFY-001`
**O · observation_vs_inference**  O là quan sát ở mã, tài liệu, công cụ hoặc kết quả chạy. I là suy luận, mức độ ảnh hưởng, giả định hoặc đề nghị. Nhãn ở đầu hàng hoặc tên cột áp dụng cho toàn bộ nội dung tương ứng.

**I · Kết luận.** Mệnh đề mọi backend luôn khớp từng bit đã bị bác bỏ trên các cấu hình đã đo. Trường hợp ngắn nhất ở đây chỉ cần hai hằng, một phép cộng và một lệnh trả về. Chưa có quyết định mẫu NaN nào phải là chuẩn của SynBit. Không dùng sự đồng thuận giữa Python và Rust để chọn đáp án.

## execution_status và deliverables

| Phần | O · Trạng thái tại điểm dừng |
|---|---|
| D1_spec | Hoàn thành bản phản biện. Có sai khác. Dừng chờ con người phê duyệt. |
| D2_vectors | `not run`. Chưa tạo bộ sinh hoặc bộ vector. |
| D3_lavapipe_ci | `not run`. Không đổi workflow, không chạy Lavapipe. |
| D4_fuzz | `not run`. Không có lượt fuzz, số lần chạy mỗi giây hay tổng lượt để báo. |

- **O ·** Nhánh `verify/isa-foundation`, nền `3976074f45b6c528d1c7706dbf6eedcb6dd60478` từ `origin/main`. Một commit D1, tiêu đề `Document ISA behavior and reproduce cross-backend discrepancies`. Định danh Git của chính commit chứa báo cáo lấy bằng `git log -1 --format=%H --diff-filter=A -- docs/ISA_SPEC.md`. SHA thực và xác nhận đẩy nhánh được báo cùng lúc bàn giao, sau khi tạo commit.
- **O ·** [Đặc tả](ISA_SPEC.md), [ghi chú nghiên cứu](PAPER_NOTES.md), `docs/VERIFY_REPORT.md`, [ca thiết bị](../tests/d1_device_findings.py) và [ca dịch SPIR-V](../tests/test_isa_switch_width.py). Các dòng dẫn tới mã có sẵn tính theo commit nền. Dòng trong hai tệp kiểm thử mới tính tại D1.
- **O ·** Bắt đầu kiểm tra lúc `17:17:19` ngày 15/12/2026, giờ Việt Nam. Chốt nội dung lúc 21:40:26. Thời gian theo đồng hồ 04:23:07 gồm cả khoảng gián đoạn giữa hai lượt làm việc. Hai mốc ghi nhận quanh khoảng gián đoạn là `17:22:30` (tệp kiểm thử thiết bị) và `21:34:12` (lần kiểm tra khi tiếp tục). Không có số đo thời gian xử lý thuần. Chi phí thực tế chưa xác định do phiên không cung cấp dữ liệu tính phí. Không ghi 0 hay dùng đơn giá ước lượng. Cấu hình reasoning thực tế chưa xác minh được.

## environment_observed

| O · Lệnh hoặc nguồn | O · Kết quả |
|---|---|
| `[System.Environment]::OSVersion.VersionString`, `OSArchitecture` | Windows NT 10.0.26300.0, X64 |
| `rustc -V`, `cargo -V`, `rustup toolchain list`, `cargo fuzz --version` | rustc 1.92.0 (ded5c06cf), cargo 1.92.0 (344c4567c). Windows ban đầu chỉ có stable x86_64 MSVC, không thấy nightly. Cargo báo `no such command: fuzz`. |
| `python -c "import sys,numpy;print(sys.version, numpy.__version__)"` | Python 3.12.10, NumPy 2.5.5 |
| `wsl -l -v`, `command -v apt`, `/etc/os-release` | WSL2 Ubuntu 24.04.3 LTS có `/usr/bin/apt`. Thử đầu bị `Wsl/E_ACCESSDENIED`, đọc được khi chạy với quyền cho phép. Chưa cài gói apt. |
| HTTPS tới `archive.ubuntu.com/ubuntu/dists/noble/InRelease` và `index.crates.io/config.json` | HTTP 200 cả hai, kho Ubuntu cũng trả 200 từ WSL. Cargo đã tải các crate cho bản dựng. Lần đọc GitHub đầu bị lỗi `getaddrinfo`, tải thành công sau khi cấp quyền mạng. |
| `nvidia-smi --query-gpu=name,driver_version --format=csv`, `vulkaninfo --summary`, `rust_core.vulkan_resident("devices")` | RTX 3050 Laptop GPU 610.78 và Intel UHD Graphics 101.6078. Vulkan instance 1.4.341, thiết bị 0 có API 1.4.341, thiết bị 1 có API 1.3.293. Loader cảnh báo `Registry lookup failed to get layer manifest files`. Hai thiết bị đều trả kết quả qua binding. |
| `python -m synbit.rust_core build` | Lần đầu trình dựng tìm cách cài toolchain GNU và bị từ chối tạo tệp tạm. Lần sau dùng Developer PowerShell của VS 2022 với MSVC x64 14.44.35207 có sẵn và CARGO_HOME trong workspace. `Finished release profile [optimized] target(s) in 33.35s`. |

**I ·** Thiếu nightly và cargo-fuzz trên Windows liên quan bước D4. D1 có đủ công cụ đọc mã, tra chuẩn, dựng và chạy các ca lỗi. Không suy ra mức sẵn sàng của môi trường Linux hoặc GPU khác từ các kết quả trên.

## findings và supporting_evidence

**O ·** Xem [bảng đo toàn bộ](ISA_SPEC.md#observations). Các ca cố định, tắt tùy chọn làm giảm độ chính xác, không sinh số ngẫu nhiên. `cpu_ref.run` và `rust_core.run` được gọi riêng. Số luồng 1–2 thấp hơn ngưỡng ISPC tại `synbit/ispc_cpu.py:39-40,253-267`.

| Mã · I mức | O · Điều quan sát và nơi đối chiếu | I · Ý nghĩa và giải thích khác |
|---|---|---|
| F-NAN · Cao | `7fc12345` với `3f800000` qua FADD, FSUB, FMUL cho `7fc12345` trên Vulkan Intel và `7fffffff` trên Python, Rust CPU, CUDA và Vulkan NVIDIA. FDIV cùng `7fffffff`. `tests/d1_device_findings.py:69-96`, `rust/src/spirv.rs:323-329,583-585,815-818` | Đủ bác bỏ đồng nhất bit. Việc giữ dữ liệu NaN có thể do tối ưu hằng hoặc phép toán của driver. Chưa xác định tầng nào tạo ra khác biệt. IEEE 754-2019 §§6.2–6.3 không ấn định mẫu riêng của dự án. |
| M1 · Cao | Hai luồng, ngân sách 0. `index out of bounds at pc 3` trên Python và CPU Rust, `loop budget exhausted` trên CUDA và hai Vulkan. `tests/d1_device_findings.py:34-61`, `rust/src/ptx.rs:170`, `rust/src/spirv.rs:708-714`, `rust/src/cpu.rs:36-46` | Có thể giải thích bằng dừng ngay so với lấy mã lớn nhất. Đã khác cả loại lỗi sau khi tách vị trí. |
| M2 · Trung bình | Ghi rồi đọc vượt biên trên một luồng. Hai CPU để mảng `[1]`, ba đường GPU để `[0]` ở phía gọi. `tests/d1_device_findings.py:40-66`, `rust/src/gpu.rs:333-339`, `rust/src/lib.rs:319-336`, `synbit/rust_core.py:163-185` | Thời điểm chép dữ liệu có thể giải thích kết quả. Chưa suy ra nội dung ở bộ nhớ GPU hoặc cam kết hoàn tác. |
| M6 · Cao | Hai chương trình đều qua verify. 32765 rào rồi RET cho từ `ffff00fb`, 32766 rào rồi RET cho `000100fb`. `tests/test_isa_switch_width.py:9-36`, `rust/src/spirv.rs:163-165,1024-1054` | Độ dài 1 không đủ cho OpSwitch theo [SPIR-V §§3.3, 3.3.17](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpSwitch). Vượt mức hỗ trợ tối thiểu §2.17 khác với việc phát sai độ dài. Không đưa module này lên thiết bị. |

**I · Rủi ro phân tích tĩnh, chưa đo riêng.** F-CHECK (cao) về kiểm tra NaN ở `rust/src/vulkan.rs:665-683` và `synbit/agent.py:938-945`. F-DEN (trung bình) về môi trường số thực ở `rust/src/cpu.rs:68-78`, `rust/src/vulkan.rs:700-702`. I-REM (trung bình) về phần dư âm ở `rust/src/ptx.rs:86` và [PTX 7.0 §9.7.1.9](https://docs.nvidia.com/cuda/archive/11.0/parallel-thread-execution/index.html). M3 (cao) về thứ tự nguyên tử hỗn hợp ở `synbit/races.py:32-37`. M4 (chưa rõ mức) về rào trên GPU cũ ở `rust/src/ptx.rs:157-168`. M5 (trung bình) về giới hạn bộ nhớ chung ở `rust/src/spirv.rs:20-22`, `rust/src/vulkan.rs:329-342`. Chưa quy các rủi ro này thành lỗi đã chạy thấy.

## verification_results

**O ·** Rà bảng bằng cách đọc tĩnh `NAMES`, `KINDS` trong `rust/src/lib.rs:18-35` và danh sách `_OPS` trong `synbit/isa.py:26-85`, thêm byte t ở hai lệnh nhảy. Kiểm tra số lệnh duy nhất, dạng, phiên bản tối thiểu, bốn cột nguồn, giới hạn số dòng tệp và chiều rộng bảng Markdown. Công cụ kiểm tài liệu dùng tạm ngoài kho cho kết quả sau.

```text
51/51 opcode IDs, names, kinds, versions, 204/204 backend cells, Markdown table widths OK
file:line ranges within files: 595
```

**I ·** Phép kiểm này phát hiện thiếu dòng hoặc sai cấu trúc. Nó không chứng minh ý nghĩa của dòng trích, tính đúng đắn của mọi ví dụ hoặc tác động thực tế của trình dịch. Nguồn độc lập theo từng nhóm nằm trong đặc tả, gồm [IEEE 754-2019](https://standards.ieee.org/ieee/754/6210/), PTX 7.0, SPIR-V và [môi trường Vulkan](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html).

**O ·** Các lệnh đã chạy từ thư mục gốc sau khi dựng lõi. Chỉ số thiết bị dưới đây dành cho máy đã đo. `FaultAgreement` cần chọn đích thực sự. `VulkanPayload` cần cả CUDA 0 và Vulkan Intel. `tests/d1_device_findings.py` được gọi rõ tên do phụ thuộc cấu hình phần cứng này, không thuộc mẫu tự tìm `test*.py`. Không thêm skip. Những lỗi hạ tầng trong bước chuẩn bị sẽ làm kiểm thử báo lỗi.

```powershell
python -m unittest -v tests.test_isa_switch_width
$env:D1_BACKEND='gpu'
$env:D1_DEVICE='0'
python -m unittest -v tests.d1_device_findings.FaultAgreement
$env:D1_BACKEND='vulkan'
python -m unittest -v tests.d1_device_findings.FaultAgreement
$env:D1_DEVICE='1'
python -m unittest -v tests.d1_device_findings.FaultAgreement tests.d1_device_findings.VulkanPayload
```

| O · Lượt | Đạt | expectedFailure | Bỏ qua | Lỗi khác hoặc bất ngờ đạt |
|---|---:|---:|---:|---:|
| M6 ngoại tuyến | 1 | 1 | 0 | 0 |
| M1, M2 CUDA 0 | 0 | 2 | 0 | 0 |
| M1, M2 Vulkan 0 | 0 | 2 | 0 | 0 |
| M1, M2 Vulkan 1 và bốn phép số thực | 1 | 5 | 0 | 0 |
| Tổng 12 lượt | 2 | 10 | 0 | 0 |

**O ·** Hai lượt đạt là FDIV và độ dài cuối còn biểu diễn được. Mười lần so sánh thất bại đã được ghi nhận bằng `expectedFailure`. Toàn bộ `python -m unittest discover -s tests -v`, CUDA C++ native/interp, ISPC, Linux, CI, fuzz và bộ vector độc lập đều `not run`. **I ·** Trạng thái OK của unittest ở đây vẫn bao gồm các khác biệt thực. Các ca D1 so bằng nhau giữa các đường hoặc kiểm tra cấu trúc nhị phân. Chúng không tạo kỳ vọng D2.

## assumptions, alternative_explanations và counterevidence

- **I ·** Giả định cùng từ lệnh, hằng, mảng liên tục tách rời và cấu hình mặc định. Đầu vào NaN lấy qua CONST để tránh biến đổi khi truyền số thực. Chính việc dùng hằng cũng có thể cho phép trình dịch rút gọn phép tính.
- **O ·** `docs/PAPER_NOTES.md:750-752,779` có hai ghi nhận lịch sử về NaN. Kết quả NVIDIA ở đây phù hợp với dòng 779, Intel khác ở ba phép. `rust/src/spirv.rs:583-585` chọn hằng riêng cho FDIV. **I ·** FDIV khớp trong một ca không đủ khái quát cho các phép khác. Hai bản CPU có thể cùng dùng một giả định sai.
- **O ·** M2 chỉ có một luồng và cả năm đường đều báo vượt biên. **I ·** Tranh chấp giữa nhiều luồng không giải thích được khác biệt mảng ở ca này. M1 có hai luồng và hai lỗi nên không thể lấy M1 để kết luận cách xử lý một lỗi đơn.
- **I ·** Các kết quả có phạm vi đúng thiết bị, driver và chương trình nêu trên. Không ngoại suy cho mọi GPU cùng hãng. Không kết luận nguyên nhân thuộc phần cứng khi chưa tách tối ưu của driver.

## uncertainty, unresolved_questions và recommended_next_action

**I ·** Cần quyết định mẫu NaN bắt buộc, cách chọn lỗi khi có nhiều lỗi, giá trị mảng sau lỗi, điều kiện thứ tự cập nhật nguyên tử và giới hạn bộ dịch. Chưa định nghĩa được đáp án duy nhất từ chuẩn ngoài cho các quy tắc riêng này. Giữ mọi lựa chọn trong các bảng Discrepancies, không tự chốt backend đúng.

**I ·** Gửi bản D1 tại đúng commit cho Opus 5.5 đối chiếu lại từng ca với nguồn và chuẩn, ưu tiên bốn nhóm đã tái hiện. Chờ con người quyết định trước khi làm D2. Không sửa lõi trong nhiệm vụ này.

## self_check

| Chế độ | I · Tự đánh giá | O · Bằng chứng |
|---|---|---|
| scope expansion | Chưa thấy. Hai tệp tái hiện thuộc quy tắc ghi nhận lỗi D1. | Danh sách năm tệp ở trên. Không đổi đường chạy, định dạng, opcode hay workflow. |
| confirmation bias | Chưa thấy việc loại phản chứng. Không loại trừ còn thiên kiến khi diễn giải. | Bảng F-NAN giữ cả ba ca lệch và FDIV khớp. M1 và M2 ghi cả hai phía. |
| premature convergence | Chưa chốt đúng sai giữa các backend. Còn cần phản biện độc lập. | Ghi rõ ca chưa chạy, tách M3–M5 khỏi M1, M2, M6. Mỗi nhóm sai khác có phương án và hệ quả trong đặc tả. |

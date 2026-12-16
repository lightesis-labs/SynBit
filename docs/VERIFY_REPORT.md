# SYNBIT-VERIFY-001 · Báo cáo D1–D4

**O · task_id** SYNBIT-VERIFY-001 trên verify/isa-foundation từ 3976074. **O · observation_vs_inference** O là quan sát, I là suy luận hoặc đề nghị. Nhãn cột áp dụng cho mọi hàng.

## execution_status · deliverables · verification_results

| O · Phần | O · Commit và bằng chứng | O · Kết quả |
|---|---|---|
| D1 đã duyệt | 9454d93 và d070e10 [đặc tả](ISA_SPEC.md) | 51 lệnh, 204 ô backend. 12 lượt, 2 đạt, 10 expectedFailure. |
| D2 hoàn thành | ebf487b [bộ sinh](../tests/gen_isa_vectors.py), [70 ca](../tests/isa_vectors.json), [so sánh](../tests/test_isa_conformance.py) | 8 đường chạy, 554 lượt, 480 đạt, 74 expectedFailure. |
| D3 đỏ đã ghi nhận | 822f5d2 [workflow](../.github/workflows/isa-lavapipe.yml), run 49703815507 | 222 lượt, 183 đạt, 33 expectedFailure, 6 thất bại. D4 bổ sung dấu expectedFailure có kiểm tra từng từ sai cho 6 ca này. |
| D4 hoàn thành có sai khác | [Cargo](../rust/fuzz/Cargo.toml), [target](../rust/fuzz/fuzz_targets), [replay](../rust/fuzz/examples/replay.rs). Xác định commit bằng `git log -1 --diff-filter=A --format=%H -- rust/fuzz/Cargo.toml` | 4 target đủ thời lượng. Không có tệp crash. |

**O ·** D1–D3 không bỏ qua kiểm thử trong các lượt trên. Toàn bộ unittest discover, ISPC và Lavapipe cục bộ đều `not run`. [Ghi chú](PAPER_NOTES.md) lưu lệnh, seed, từng sai khác D3 và mẫu D4.

## environment_observed

**O ·** Windows x64 Rust 1.92.0 Python 3.12.10 NumPy 2.5.5, RTX 3050 Laptop 610.78 và Intel UHD 101.6078. Actions Ubuntu 24.04 Mesa 25.2.8-0ubuntu0.24.04.5 LLVM 20.1.2. WSL Ubuntu 24.04.3 x86_64 Python 3.12.3 NumPy 2.5.5 Rust nightly 1.102.0 995a63205 cargo-fuzz 0.13.2.

## D4

| O · Target | Seed | Giây | Tổng lượt | Lượt/s theo libFuzzer | O · Đầu vào có sai khác |
|---|---:|---:|---:|---:|---|
| decode | 151201 | 1201 | 14950986 | 12448 | Không ghi nhận lỗi vòng giải mã và mã hóa lại |
| verify | 151202 | 1201 | 144791 | 120 | Không ghi nhận lỗi kiểm tra và đọc lại |
| differential | 151203 | 1201 | 2913086 | 2425 | 519693 |
| fault_semantics | 151204 | 1201 | 2132279 | 1775 | 2132279 |

**O ·** Tổng inputs của worker khớp number_of_executed_units ở cả hai target so sánh. Theo thứ tự differential và fault_semantics, Rust thiếu tid 519693 và 2132279 lần, thiếu pc 231768 và 748060 lần. Mỗi CPU không hoàn tác 49377 và 1585708 lần. Trong fault_semantics mỗi CPU sai ưu tiên 1351885 lần. Các bộ đếm chồng lấn. Không thấy lệch đầu ra hoặc mảng giữa hai CPU. **I ·** Mã thoát 0 ở chế độ thu thập chỉ xác nhận chạy hết, cả hai target so sánh đều vi phạm hợp đồng.

## findings · supporting_evidence

| I · Mức | O · Sai khác và căn cứ |
|---|---|
| Cao F-NAN | Intel và Lavapipe mỗi bên sai 27 từ. FADD, FSUB, FMUL thiếu bước chọn NaN của FDIV, lỗi sinh mã đã duyệt. `rust/src/spirv.rs:323-329,583-585`. |
| Cao I-DIV | Intel Vulkan sai 11/32 thương, IMOD khớp. [Vị trí trong D2](ISA_SPEC.md), `rust/src/spirv.rs:775-807`. |
| Cao M1 | Sai loại khi có nhiều lỗi, sai ưu tiên sau rào, thiếu tid hoặc pc. D3 mixed_bounds_first, deferred_low_tid và D4 mẫu 0a. `rust/src/cpu.rs:355-359,377-382`. |
| Cao M2 | Hai CPU giữ thay đổi mảng sau lỗi. D3 write_bounds, write_budget, atomic_bounds và D4 rollback. `rust/src/cpu.rs:36-46`. |
| Cao M6 | inst đóng gói độ dài 16 bit thiếu kiểm tra, 65537 thành 1. `rust/src/spirv.rs:163-165`, [ca ngoại tuyến](../tests/test_isa_switch_width.py). |

## assumptions · alternative_explanations · counterevidence · uncertainty · unresolved_questions

**I ·** Giả định hợp đồng đã duyệt và chế độ mặc định. Hai CPU có thể cùng sai như M2. Thiếu trường trả về khác với bằng chứng chọn sai luồng nội bộ. Nguyên nhân I-DIV còn mở. Lavapipe là một trình điều khiển Vulkan ngoài NVIDIA chạy trên CPU. Kết quả không xác lập hành vi trên GPU AMD, Intel hay di động.

**I · recommended_next_action** Chuyển các sai khác sang SYNBIT-FIX-002. Chưa thể xác nhận đồng nhất bit.

## self_check

| I · Đánh giá | O · Căn cứ |
|---|---|
| scope expansion · Không thấy | Chỉ tài liệu, kiểm thử, CI và rust/fuzz. |
| confirmation bias · Không thấy loại phản chứng | Ghi cả FDIV khớp và F-NAN lệch, cả lỗi chung của hai CPU. |
| premature convergence · Không thấy kết luận đạt toàn bộ | Giữ nguyên kết quả đỏ D3 và số vi phạm D4, chưa quy nguyên nhân I-DIV. |

**O ·** Giờ Việt Nam. D1 chốt sau 04:23:07. Từ 15/12/2026 23:20:04 đến lúc ghi báo cáo 2026-12-16 14:28:00 là 15:07:56 gồm các khoảng gián đoạn. D4 chạy song song 09:58:10–10:18:12 ngày 16/12. Không có dữ liệu tính phí, chi phí chưa xác định.

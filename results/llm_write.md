# Model có sẵn viết mã Synbit đúng tới đâu (đo ngày 2026-12-13)

## Kết quả

16 bài, mỗi bài một kernel. "Lần đầu" là đúng ngay; "sau sửa" là được đưa thông báo lỗi lại, tối đa 2 lần.

| Model | Tài liệu | Lần đầu | Sau sửa | Số lần gọi | Token vào | Token ra |
|---|---|---|---|---|---|---|
| claude-sonnet-5-5 | có | 16/16 | 16/16 | 16 | 50.827 | 2.761 |
| claude-haiku-5-5 | có | 15/16 | 16/16 | 17 | 54.491 | 7.537 |
| claude-sonnet-5-5 | không | 11/16 | 16/16 | 21 | 15.705 | 4.656 |
| claude-haiku-5-5 | không | 10/16 | 15/16 | 24 | 18.886 | 9.014 |

Chấm lại các đáp án đã lưu trên GPU CUDA và Vulkan (RTX 4070, driver 610.88): tỉ lệ giống hệt CPU.

## Rút ra

- Đưa tài liệu ngắn vào là đủ cho loại bài này, **chưa cần train**.
- Không có tài liệu, phần lớn lỗi là lỗi biên dịch, và model sửa được nhờ thông báo lỗi.
- Lỗi duy nhất của Haiku khi có tài liệu: `x >> s` với `x` kiểu u32 và biến vòng lặp `s` kiểu i32 (Synbit không tự đổi kiểu).
- Tài liệu đưa vào (`docs/AGENT_SPEC.md`) tốn khoảng 2.500 token mỗi lần gọi; phần lớn nói về giao thức phiên, không cần cho việc viết kernel. Tách ra có thể giảm token vào (chưa đo).

## Giới hạn

- Mỗi cấu hình chỉ chạy một lượt, không cố định được seed; lệch 1 bài có thể do may rủi.
- Bài nhỏ, một kernel. Chưa đo bài nhiều bước (sắp xếp, gom nhóm, `pipe`) hay bài tối ưu tốc độ.
- Sonnet đạt 100% nên bộ bài đã chạm trần với model này.
- "Không tài liệu" vẫn có một câu mô tả: hàm Python chạy mỗi luồng một lần, giá trị trả về ghi vào `out[t]`.

## Cách chạy lại

Claude Code CLI 2.1.346, mỗi bài một lần gọi không công cụ, trong thư mục trống.

```
python bench/agent_tasks.py selfcheck
python bench/agent_tasks.py ask --model claude-haiku-5-5 --out results/llm_write/claude-haiku-5-5-spec.answers.json [--no-spec]
python bench/agent_tasks.py grade <answers.json> gpu
```

Đáp án và bảng chấm từng bài: `results/llm_write/`.

## Đo lại sau khi có hàm phụ và thư viện hàm toán (bộ bài `library`, 8 bài)

Bộ bài mới: `hypot`, `sigmoid`, `softplus`, `rotate_x` (cos/sin), `cube_root`, `ceil_div` (đúng từng bit),
và hai bài dùng hàm phụ do model tự viết (`prime_count`, `scale_clamp`). Kết quả số thực chấm có dung sai
(`rtol`/`atol` ghi trong `bench/agent_tasks.py`) vì thư viện hàm toán chỉ chính xác tới vài ulp.
Hai điều kiện, **cùng một văn bản mô tả**, chỉ khác câu nói về hàm toán và hàm phụ:
`results/llm_write/spec_with_library.md` và `results/llm_write/spec_no_library.md` (cả hai là bản rút gọn,
không có phần giao thức phiên). Mỗi cấu hình một lượt, tối đa 2 lần sửa.

| model | mô tả | đạt lần đầu | đạt sau sửa | token ra | ký tự đáp án |
|---|---|---|---|---|---|
| claude-sonnet-5-5 | có hàm toán và hàm phụ | 8/8 | 8/8 | 754 | 1.133 |
| claude-sonnet-5-5 | không | 8/8 | 8/8 | 5.804 | 3.080 |
| claude-haiku-5-5 | có hàm toán và hàm phụ | 7/8 | 8/8 | 2.627 | 1.324 |
| claude-haiku-5-5 | không | 8/8 | 8/8 | 12.437 | 2.640 |

(Token vào: 11.100–14.100 mỗi cấu hình; `*.summary.json` trong `results/llm_write/` có số đầy đủ.)

Rút ra:
- Có hàm toán thì model **không đạt cao hơn nhưng viết ít hơn nhiều**: token ra giảm 7,7 lần (Sonnet) và 4,7 lần
  (Haiku); đáp án ngắn hơn 1,9–2,7 lần. Không có hàm toán, model tự viết căn bậc hai bằng lặp Newton, sin bằng
  chuỗi lũy thừa (đúng, nhưng dài, và mỗi bài mỗi kiểu nên độ chính xác khác nhau).
- Lỗi duy nhất: Haiku viết `c: f32 = cos(angle)` (gán có chú thích kiểu), Synbit báo "unsupported statement:
  AnnAssign" rồi tự sửa ở lần sau. Chưa hỗ trợ cú pháp này.
- Giới hạn: 8 bài, một lượt mỗi cấu hình, không cố định seed của model; hai model đều chạm trần ở số bài đạt, nên
  chỉ so được độ dài đáp án, không so được độ đúng.

Chạy lại:
```
python bench/agent_tasks.py selfcheck --suite all
python bench/agent_tasks.py ask --model claude-sonnet-5-5 --suite library \
    --spec-file results/llm_write/spec_with_library.md --out out.json
```

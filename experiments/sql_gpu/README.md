# Đã chuyển sang thư mục riêng

Phần CSDL vector cho bộ nhớ AI (thí nghiệm SQLite + SynBit, ghi và tìm đồng thời, nhiều agent, sửa/xoá, dọn chỉ mục)
đã chuyển sang **`H:\SynVec`** ngày 2026-12-13.

Các tài liệu cũ (ví dụ `docs/PAPER_NOTES.md`) còn ghi đường dẫn `experiments/sql_gpu/<tên tệp>`: đọc là `H:\SynVec\<tên tệp>`.
SynVec dùng thư viện `synbit` và mã nén 1 triệu vector trong `experiments/quant_1m` của SynBit (đặt biến môi trường
`SYNBIT_ROOT` nếu SynBit không nằm ở `H:/SynBit`).

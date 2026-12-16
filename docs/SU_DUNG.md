# Cài đặt và dùng SynBit (lập trình viên và AI)

## Cài một bước

```powershell
pip install synbit            # tệp cài đã có sẵn lõi Rust, không cần cài Rust
pip install "synbit[mcp]"     # thêm nếu muốn cắm cho trợ lý AI
synbit doctor                 # xem máy này chạy được bằng CPU, card NVIDIA hay Vulkan
synbit setup-cpu              # (không bắt buộc) tải trước trình biên dịch giúp CPU chạy nhanh hơn
```

Không gõ `setup-cpu` thì SynBit tự tải trình biên dịch đó (ISPC, khoảng 160 MB) ở lần đầu cần đến.
Muốn cấm tự tải: đặt `SYNBIT_ISPC_DOWNLOAD=0`. Chi tiết:
[TONG_QUAN_KY_THUAT.md](TONG_QUAN_KY_THUAT.md#chạy-nhanh-trên-cpu-bằng-ispc).

Tệp cài (wheel) có một bản cho mỗi hệ điều hành, dùng được với mọi Python 3.10 trở lên. Lõi Rust nằm sẵn trong gói; chỉ khi cài từ mã nguồn (`pip install .`) mới cần Rust để dựng lõi. Chưa có gì được đưa lên PyPI: hiện cài từ thư mục dự án hoặc từ tệp wheel tự dựng (`python -m pip wheel . -w dist`).

Lệnh `synbit` cũng chạy được dưới dạng `python -m synbit`.

## Chạy một tệp bằng một lệnh

Viết hàm kernel (kiểu từng tham số phải ghi rõ) rồi chạy:

```powershell
synbit run examples/scale_and_offset.py 1.5,2,-3.25 2 0.5
synbit run examples/squares.py -n 8
```

- Các đối số đi theo đúng thứ tự tham số của hàm sau chỉ số luồng `t`. Số thường là số; mảng là `tệp.npy`, `zeros:N` hoặc dãy số như `1,2,3`. Số âm đứng một mình cần thêm `--` phía trước.
- Số luồng mặc định bằng độ dài mảng đầu tiên; kernel không có mảng thì phải cho `-n`.
- `--backend auto|gpu|vulkan|cpu`: `auto` thử card NVIDIA, rồi Vulkan, rồi CPU, và **luôn in ra nơi đã chạy**.
- `--verify sample|full|off`: so kết quả với bản CPU đối chiếu (mặc định lấy mẫu).
- `--save tên=tệp.npy`: ghi `out` hoặc một mảng ra tệp mới (không ghi đè tệp có sẵn).
- `--json`: một đối tượng JSON thay cho chữ, tiện cho chương trình khác đọc.
- Lỗi được báo kèm giai đoạn (`parse`, `compile`, `run`, `verify`, `request`), dòng hoặc luồng bị lỗi, và lệnh thoát với mã 1.
- `synbit guide` in luật của ngôn ngữ kernel; `synbit doctor` kiểm tra từng nơi chạy.

## Cắm cho trợ lý AI (MCP)

`synbit mcp` chạy một máy chủ MCP qua stdin/stdout. Khai báo trong trợ lý AI (tên tệp cấu hình tùy từng trợ lý):

```json
{"mcpServers": {"synbit": {"command": "synbit", "args": ["mcp"]}}}
```

AI thấy 10 công cụ: `run`, `batch`, `pipe`, `put`, `load`, `save`, `get`, `reduce`, `scan`, `free`. Mô tả của `run` chính là luật ngôn ngữ kernel (lấy từ `docs/AGENT_SPEC.md`), nên AI không cần đọc thêm tài liệu. Dữ liệu lớn ở lại trên máy: mỗi lệnh trả về một mã tham chiếu (handle), thống kê và vài giá trị đầu. Lỗi trả về giai đoạn và dòng/luồng để AI tự sửa rồi gọi lại. Mỗi kết quả nói rõ đã chạy ở nơi nào.

## Cách kiểm tra

```powershell
python -m unittest tests.test_cli tests.test_mcp     # nhanh, vài giây
python -m unittest tests.test_install                # dựng wheel từ đầu, gần 2 phút
```

`tests.test_install` đóng gói mã nguồn, dựng wheel trong thư mục tạm, giải nén ra chỗ không có mã nguồn rồi chạy `synbit run` và `synbit guide` từ đó. Máy kiểm thử (Windows 11, RTX 4070, Python 3.14 dựng và 3.12 cài thử): `doctor` báo cpu, gpu, vulkan đều chạy được; MCP qua stdio gọi `run` đúng.

## Thiết kế và các tình huống khó

Ba việc dùng chung một lớp nhỏ `synbit/toolkit.py`; CLI và MCP đều gọi lại đúng `Session` sẵn có, không có đường tính toán thứ hai.

- Kiểu tham số lấy từ chữ ký hàm, không đoán. Số ngoài khoảng kiểu, mảng nhiều chiều, tệp `.npy` chứa pickle, mảng float đưa vào chỗ cần số nguyên đều bị từ chối rõ ràng, không cắt bớt âm thầm.
- Kiểm tên `--save` và tệp đã có **trước** khi chạy kernel.
- Mảng rỗng, `-n 0`, `-n` âm, thiếu/thừa đối số, tệp mã UTF-8 có BOM (Windows hay gặp), đầu ra không phải UTF-8 đều có kiểm thử.
- 16 lời gọi MCP cùng lúc trên một máy chủ cho kết quả đúng từng lời gọi.
- Không đổi định dạng chương trình (v2) hay số hiệu mã lệnh.
- Giới hạn đã biết: MCP bản 2.3 (`mcp>=2.3,<3`); mô tả công cụ và hướng dẫn giữ dưới 2048 ký tự vì một số trợ lý cắt ở mức đó (có kiểm thử); wheel mới dựng và thử trên Windows, Linux/macOS chưa kiểm chứng.

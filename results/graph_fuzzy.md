# Đồ thị mờ trên Synbit: lan truyền 3 bước (đo thử)

Sinh bởi `bench/graph_bench.py` (số liệu thô: `results/graph_fuzzy.json`). Chạy: `.venv\Scripts\python bench\graph_bench.py`.

## Đo cái gì

Một "bước" lan truyền độ mờ theo phép max-nhân (nửa vòng của logic mờ):

`y[nút] = max( x[nút], max trên các cạnh vào nút: trọng_số * x[nguồn] )`

Bắt đầu từ 10 nút hạt giống có độ thuộc 1,0, chạy 3 bước. Đồ thị lưu dạng CSR (bảng thưa) theo nút đích; mỗi luồng GPU lo một nút, nên không cần phép cộng nguyên tử trên số thực. Kết quả CUDA **trùng từng bit** với NumPy (max và nhân f32 đều chính xác như nhau); lệch là chương trình dừng.

Môi trường: RTX 4070 12 GB, Python + NumPy 2.5.4 (không có SciPy, cuGraph, Milvus trên máy này), Windows 11. Trung vị 5 lần (NumPy 3 lần) sau 1 lần chạy nóng. GPU **dùng chung** với các phiên khác nên có nhiễu (xem bên dưới).

## Kết quả (ms, 3 bước)

| Đồ thị | NumPy | Synbit CUDA, 1 luồng/nút | Synbit CUDA, cân tải | Qua API Session |
|---|---:|---:|---:|---:|
| 100K nút / 2M cạnh, đều | 33-38 | 0,55-0,59 | 0,67-0,71 | 69-88 |
| 1M nút / 20M cạnh, đều | 530-650 | 5,2 đến 31 (không ổn định) | **4,8-5,1** | 800-880 |
| 1M nút / 20M cạnh, lệch (1 hub có 631 nghìn cạnh vào) | 500-585 | **450-460** | **10-11** | 1270-1370 |

Các số "Qua API Session" gồm tải kết quả về và băm nội dung mỗi bước (để tạo handle), nên chỉ phản ánh chi phí của API cho AI, không phải sức tính của card.

## Điều rút ra

1. **Đồ thị đều: GPU nhanh hơn NumPy ~100 lần** (5 ms so với 530 ms cho 20 triệu cạnh x 3 bước), khi đồ thị đã nằm sẵn trên card (nạp một lần 40-80 ms, 156 MB).
2. **Kết quả âm: đồ thị có hub làm cách "một luồng một nút" sụp đổ.** Nút có 631 nghìn cạnh vào bị một luồng đi tuần tự, cả card chờ nó: 450 ms, ngang NumPy. Đồ thị tri thức thật hầu như luôn có hub, nên cách ngây thơ không dùng được.
3. **Cách sửa đã kiểm chứng:** cắt mỗi hàng thành các mảnh tối đa 32 cạnh, bước 1 mỗi luồng lo một mảnh, bước 2 mỗi luồng gộp các mảnh của một nút. Đồ thị lệch từ 450 xuống 10 ms (**~42 lần**, ~50 lần so với NumPy). Đồ thị đều không thiệt (4,8-5,1 ms). Cách này chỉ dùng 2 kernel và không cần nguyên tử nào, nên giữ đúng tính tái lập từng bit.
4. **Nhiễu:** cột "1 luồng/nút, đều 1M" dao động 5 đến 31 ms giữa các lần chạy (1 bước 1,4 đến 6 ms) khi GPU bị phiên khác dùng chung; bản cân tải ổn định ~5 ms. Cần chạy lại trên máy GPU rảnh trước khi đưa vào bài báo.
5. **Qua API Session chậm (0,8 s):** mỗi bước tải 4 MB về CPU và băm. Muốn dùng cho đồ thị phải có thao tác "nhiều bước, giữ kết quả trên card" (kiểu `pipe` nhưng handle nằm trên device), không thì mất hết lợi thế.

## Chưa đo / hạn chế

- Chưa so với Milvus, cuGraph, PostgreSQL, Kùzu (không cài trên máy này). Con số "nhanh hơn NumPy" chưa phải "nhanh hơn Milvus"; Milvus không làm lan truyền đồ thị nên so sánh công bằng cần một baseline đồ thị thật.
- Mới đo một phép (max-nhân, kéo toàn đồ thị mỗi bước, 10 hạt giống). Chưa đo duyệt theo biên (frontier), cộng-nhân (xác suất), truy vấn kết hợp với tìm vector, cập nhật cạnh động.
- Đồ thị cỡ 20M cạnh chỉ chiếm 156 MB; chưa thử vượt 12 GB VRAM (rủi ro chính đã nêu).
- Đồ thị nhân tạo (nguồn đều, đích lệch theo luỹ thừa); chưa dùng dữ liệu thật.
- Chỉ CUDA; Vulkan chưa chạy bài này.

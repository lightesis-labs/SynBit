# Gom nhóm, tra cứu và lọc trùng so với cách truyền thống

## Kết quả chính

- **Ở 16,8 triệu dòng, CUDA nhanh hơn DuckDB 2,4–5,1 lần** ở cả bốn phép, tính cả chép lên card và đọc kết quả về máy. Gom nhóm mất 201 so với 482 ms, tra cứu 101 so với 408 ms, lọc trùng ít giá trị 123 so với 439 ms và lọc trùng nhiều giá trị 240 so với 1 224 ms. Mốc tra cứu 408 ms cho phép DuckDB trả theo bất kỳ thứ tự nào. Giữ đúng thứ tự hỏi thì DuckDB mất 993 ms.
- **Ở 4,2 triệu dòng**, CUDA tính cả hai chiều nhanh hơn DuckDB ở tra cứu và lọc trùng nhiều giá trị. Gom nhóm gần ngang (132 so với 134 ms). DuckDB thắng khi lọc trùng ít giá trị (68 so với 81 ms). Ở 16–65 nghìn dòng, NumPy nhanh hơn CUDA ở cả bốn phép.
- **Python thuần.** Từ 1 triệu dòng, CUDA tính cả hai chiều nhanh hơn bản dict/set trả mảng cùng thứ tự ở cả bốn phép. Với các việc nhỏ, chi phí gọi card có thể lớn hơn thời gian làm việc trên máy.
- **Khóa tra là chỉ số hàng liên tiếp.** Bài đo thêm cho NumPy đọc thẳng theo chỉ số mất 66–68 ms ở 16,8 triệu lượt hỏi. CUDA tính cả chép dữ liệu mất 101 ms trong bài đo chính. Đường tắt này dùng được khi dữ liệu đầu vào đã có thứ tự đúng theo chỉ số.
- **Mảng một chiều.** Theo bài đo riêng, NumPy vẫn nhanh hơn ở 65 nghìn phần tử. Lợi thế của card rõ nhất ở mảng lớn chạy nhiều phép liên tiếp rồi trả một kết quả nhỏ. [Số đo mảng một chiều](array.md)

## Chi phí chuyển dữ liệu

Đo riêng cho 16,8 triệu lượt tra cứu, chép ba cột đầu vào 72 MiB lên CUDA mất **16,6–18,9 ms**. Đọc mảng kết quả 64 MiB về mất **4,4–5,6 ms**. Hai khoảng là trung vị của hai lượt đo, mỗi lượt bảy vòng xen kẽ sau khi làm nóng. Phép chép lên tính cả cấp và trả vùng nhớ. Phép đọc về dùng kết quả đã nằm sẵn trên card. Có thể tiết kiệm khoản này khi nối nhiều bước. Gửi đầu vào một lần, đưa thẳng kết quả trên card vào bước sau, rồi chỉ đọc phần cuối cần dùng ở máy.

Các cột trong bảng là thời gian của các lời gọi độc lập. Trừ hai trung vị có thể cho chênh lệch ngược chiều ở máy dùng chung. Dùng phép đo riêng ở trên để xem chi phí chép dữ liệu.

## Cách đo

- RTX 4070, trình điều khiển 610.88, i5-13600K (20 luồng), Windows 11 bản 26300, Python 3.14.5, NumPy 2.5.4, DuckDB 2.0.1 dùng 20 luồng. Mảng số nguyên 32 bit, seed 2026. Gom nhóm và lọc trùng ít dùng khoảng một giá trị khác nhau cho mỗi 100 hàng. Tra cứu dùng bảng khóa duy nhất bằng 1/16 số lượt hỏi, mọi lượt hỏi đều có kết quả. Lọc trùng nhiều dùng gần hết dải số nguyên 32 bit.
- Mọi bên bắt đầu từ mảng đầu vào và dựng bảng trong thời gian đo. Lượt làm nóng của mỗi cỡ đã đối chiếu với NumPy. Bản DuckDB tra cứu có thứ tự tính cả thời gian tạo số thứ tự và sắp kết quả. Bản bỏ yêu cầu thứ tự chỉ so khớp các giá trị sau khi sắp lại ngoài vòng đo.
- Bảng dưới là trung vị theo mili giây. Mỗi bên chạy một lần mỗi vòng, đảo thứ tự sau mỗi vòng, tổng cộng năm vòng. Riêng dict/set ở 4,2 triệu dòng đo ba vòng. Số nhỏ nhất, bản set bỏ yêu cầu thứ tự và đủ ba cách chép của Vulkan có trong [số liệu gốc](hashmap_bench.json).
- Hai cột đọc về và giữ trên card dùng đầu vào đã đưa lên trước vòng đo. Cột giữ trên card vẫn chờ xử lý xong. Bài đo buộc chạy trên card để nhìn được chi phí khởi động ở cỡ nhỏ. Ứng dụng thông thường có ngưỡng chuyển dữ liệu nhỏ sang NumPy.

## Số đo chi tiết

### Gom nhóm và cộng theo khóa

| Số dòng | Dict | NumPy | NumPy khóa nguyên nhỏ | DuckDB | CUDA cả hai chiều | CUDA chỉ đọc về | CUDA giữ trên card | Vulkan cả hai chiều |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 384 | 1,01 | 0,63 | 0,05 | 2,17 | 4,5 | 3,89 | 3,34 | 3,38 |
| 65 536 | 5,68 | 2,96 | 0,19 | 2,86 | 5,31 | 2,78 | 2,77 | 3,18 |
| 262 144 | 24,51 | 15,62 | 1,96 | 3,7 | 7,39 | 5,48 | 6,08 | 4,61 |
| 1 048 576 | 417,48 | 212,37 | 24,14 | 19,87 | 91,87 | 72,7 | 75,35 | 116,7 |
| 4 194 304 | 3 028,03 | 1 353,39 | 157,62 | 134,41 | 132,23 | 77,88 | 55,52 | 164,42 |
| 16 777 216 | – | 7 000,58 | 669,2 | 481,63 | 200,92 | 161,93 | 132,68 | 664,67 |

### Tra cứu

| Số dòng | Dict | NumPy | DuckDB giữ thứ tự hỏi | DuckDB bỏ yêu cầu thứ tự | CUDA cả hai chiều | CUDA chỉ đọc về | CUDA giữ trên card | Vulkan cả hai chiều |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 384 | 0,87 | 0,15 | 2,33 | 1,93 | 1,5 | 1,06 | 1,12 | 2,01 |
| 65 536 | 3,47 | 0,54 | 4,5 | 2,56 | 2,93 | 2,77 | 2,45 | 2,57 |
| 262 144 | 19,96 | 3,72 | 10,09 | 4,69 | 3,4 | 2,89 | 3,37 | 3,25 |
| 1 048 576 | 691,9 | 101,78 | 58,86 | 28,63 | 12,74 | 12,81 | 15,7 | 22,94 |
| 4 194 304 | 5 245,77 | 479,58 | 154,75 | 85,5 | 69,2 | 39,56 | 37,61 | 100,08 |
| 16 777 216 | – | 3 330,06 | 992,73 | 407,54 | 101,12 | 44,75 | 72,94 | 305,55 |

### Lọc trùng khi ít giá trị khác nhau

| Số dòng | Set có sắp xếp | NumPy | DuckDB | CUDA cả hai chiều | CUDA chỉ đọc về | CUDA giữ trên card | Vulkan cả hai chiều |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 384 | 0,14 | 0,1 | 1,84 | 3,81 | 3,8 | 3,66 | 2,95 |
| 65 536 | 1,66 | 0,37 | 1,88 | 4,25 | 4,34 | 4,27 | 2,94 |
| 262 144 | 58,6 | 16,54 | 13,76 | 63,53 | 33,43 | 27,19 | 23,78 |
| 1 048 576 | 189,21 | 54,85 | 10,38 | 103,69 | 60,8 | 49,33 | 59,36 |
| 4 194 304 | 1 073,81 | 221,17 | 68,15 | 81,19 | 71,4 | 71,96 | 138,39 |
| 16 777 216 | – | 3 022,5 | 438,62 | 122,94 | 91,07 | 105,37 | 478,45 |

### Lọc trùng khi gần như mọi giá trị đều khác nhau

| Số dòng | Set có sắp xếp | NumPy | DuckDB | CUDA cả hai chiều | CUDA chỉ đọc về | CUDA giữ trên card | Vulkan cả hai chiều |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 384 | 3,05 | 1 | 2,76 | 4,26 | 4,49 | 4,51 | 3,78 |
| 65 536 | 14,64 | 5,11 | 6,84 | 6,03 | 6,02 | 5,91 | 4,97 |
| 262 144 | 403,08 | 203,69 | 38,17 | 48,22 | 43,04 | 57,74 | 37,56 |
| 1 048 576 | 2 083,55 | 1 448,29 | 99,96 | 122,09 | 130,25 | 123,33 | 161,94 |
| 4 194 304 | 7 643,73 | 5 587,94 | 287,89 | 89,51 | 75,1 | 112,72 | 271,28 |
| 16 777 216 | – | 27 847,02 | 1 224,18 | 240,19 | 201,98 | 209,9 | 890,85 |

## Kiểm tra và chạy lại

Đã sửa lỗi khi các khóa khác nhau cùng nhắm một ô. Trước đây một khóa có thể xuất hiện thành nhiều nhóm. Giờ tách lượt dò ô, tranh ô và chốt kết quả. Bài kiểm tra chủ động tạo va chạm trên 262 144 hàng. Cả CUDA và Vulkan đều cho đúng khóa và số đếm. Bảng tra có khóa trùng vẫn trả đủ kết quả bằng đường sắp xếp. [Mã kiểm tra](../tests/test_tables.py)

Trong PowerShell, đặt đường dẫn import rồi chạy lượt đầy đủ hoặc lượt đo chép riêng.

```powershell
$env:PYTHONPATH = '.'
python bench/hashmap_bench.py 5
python bench/hashmap_bench.py 7 --lookup-io
```

Số liệu lấy từ một RTX 4070 trên máy dùng chung, với một seed và một bộ dữ liệu mô phỏng. Thời gian dao động nên chênh lệch nhỏ cần đo lại nếu dùng làm ngưỡng chọn nơi chạy.

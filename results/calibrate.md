# Tự đo ngưỡng chạy trên máy hay trên card (2026-12-13)

## Vấn đề

Sắp xếp, gom nhóm, ghép bảng và chọn k lớn nhất tính bằng NumPy khi đầu vào nhỏ,
vì mỗi lần chạy kernel trên card tốn một khoản cố định (gửi lệnh, chờ, đọc về)
mà đầu vào nhỏ không bù nổi. Ngưỡng "nhỏ" (`tables.HOST_ROWS`) trước đây là hai
hằng số lấy từ một máy: 32.768 dòng cho CUDA, 65.536 cho Vulkan, dùng chung cho
cả bốn phép. Card, trình điều khiển và CPU khác thì ngưỡng khác.

## Cách dùng

```powershell
python -m synbit.calibrate            # đo, in, lưu cho máy này
python -m synbit.calibrate --show     # xem số đã lưu
python -m synbit.calibrate --no-save  # chỉ đo
```

Số đã lưu nằm ở `~/.synbit/host_rows.json` (đổi bằng biến `SYNBIT_CALIBRATION`).
Thứ tự ưu tiên khi nạp thư viện: biến `SYNBIT_HOST_ROWS` (một số cho mọi ngưỡng,
0 là mọi việc chạy trên card) > tệp đã lưu cho máy này > số có sẵn. Tệp gắn với
**tên máy**, không gắn với card hay trình điều khiển: đổi card hoặc driver thì
đo lại. Tệp hỏng thì thư viện báo cảnh báo và dùng số có sẵn.

## Cách đo

- Mỗi phép được gọi qua chính thư viện, đầu vào là mảng NumPy, kết quả đọc về máy,
  ở hai chế độ: mọi lần gọi chạy trên card (`HOST_ROWS = 0`) và mọi lần tính ở
  máy. Trung vị 5 lần sau 1 lần chạy nóng, dữ liệu sinh với seed 2026.
- Cỡ thử: 4.096 tới 1.048.576 dòng (sắp xếp, gom nhóm, ghép bảng), tới 16.777.216
  (chọn k lớn nhất, k = 100). Việc: `argsort` khoá i32; `group_by` ~n/100 nhóm
  có cộng; `join` n dòng với n/16 khoá; `top_k`.
- **Điểm giao** của một phép = cỡ lớn nhất mà máy còn nhanh hơn, sát dưới cỡ đầu
  tiên mà từ đó trở lên card nhanh hơn ở mọi cỡ đã đo (một lần card thắng nhờ
  nhiễu rồi thua lại không tính). Card không bao giờ thắng thì lấy cỡ lớn nhất đã đo
  (nghĩa là "ít nhất bằng đó").
- Ngưỡng chung của một card = trung vị thấp của điểm giao ba phép bảng. Chọn k lớn
  nhất có ngưỡng riêng (khoá `top_k:gpu`, `top_k:vulkan`).

## Kết quả trên máy đo

Windows 11, i5-13600K, RTX 4070 (driver 610.88), Python 3.14. Số thô, từng cỡ:
`results/calibrate.json`. Máy lúc đó còn phiên khác dùng card, nên Vulkan nhiễu.

| Card | Sắp xếp | Gom nhóm | Ghép bảng | Ngưỡng chung | Chọn k lớn nhất |
|---|---|---|---|---|---|
| CUDA | 32.768 | 65.536 | 32.768 | **32.768** | **4.194.304** |
| Vulkan | 65.536 | 131.072 | 65.536 | **65.536** | **16.777.216** (ít nhất) |

- Ngưỡng chung đo được **trùng đúng** hai hằng số cũ: số cũ vẫn đúng ở máy này.
- **Phát hiện:** chọn k lớn nhất không nên dùng ngưỡng chung. Ở 65.536 dòng, NumPy
  làm trong 0,06 ms còn card 6,7 ms (CUDA, đầu vào ở máy); ở 1 triệu dòng 10 ms so
  18 ms. Card chỉ thắng từ khoảng 8 triệu dòng trở lên. Trước khi sửa, mảng
  65 nghìn tới 4 triệu dòng bị gửi sang card dù chậm hơn tới khoảng 115 lần (65.536 dòng), và còn chậm hơn ~1,5 lần ở 4 triệu dòng.
- Ở 1 triệu dòng, card thắng rõ ba phép bảng: CUDA 97 -> 9 ms (sắp xếp), 507 -> 50 ms
  (ghép bảng); Vulkan 325 -> 27 ms, 512 -> 56 ms.

## Khi mảng đã nằm sẵn trên card

Lệnh: `python -m synbit.calibrate --resident --no-save --out results/calibrate_resident.json`
(chỉ đo, không lưu). Đầu vào được đưa lên card trước khi bấm giờ; chế độ "ở máy" phải
đọc mảng về rồi mới tính, chế độ "card" không phải gửi lên. Kết quả vẫn được đọc về ở
cả hai chế độ, để biết chắc phép tính đã xong. Số thô: `results/calibrate_resident.json`.

| Card | Sắp xếp | Gom nhóm | Ghép bảng | Chọn k lớn nhất |
|---|---|---|---|---|
| CUDA, đầu vào ở máy | 32.768 | 65.536 | 32.768 | 4.194.304 |
| CUDA, sẵn trên card | 32.768 | 32.768 | 65.536 | **2.097.152** |
| Vulkan, đầu vào ở máy | 65.536 | 131.072 | 65.536 | ≥ 16.777.216 |
| Vulkan, sẵn trên card | 65.536 | 131.072 | 131.072 | **2.097.152** |

- Chỉ **chọn k lớn nhất** đổi rõ: ngưỡng giảm một nửa ở CUDA, và ở Vulkan từ "không
  bao giờ thắng trong khoảng đã đo" xuống 2 triệu dòng (sẵn trên card, 16,8 triệu dòng:
  CUDA 131 ms ở máy so 28,7 ms trên card).
- Ba phép bảng gần như không đổi (lệch nhau một nấc, trong mức nhiễu): chi phí
  chính của chúng là mỗi lần chạy kernel, không phải chuyển dữ liệu.
- Thư viện **chưa** tách ngưỡng theo "mảng ở máy / mảng sẵn trên card". Một ngưỡng cho
  mỗi card, đo với đầu vào ở máy, nên hơi thiên về máy khi mảng đã nằm trên card
  (chọn k lớn nhất trong khoảng 2 - 4 triệu dòng). Chưa thấy cần tách vì chênh lệch chỉ ở
  một phép và một khoảng hẹp.
- Nhiễu thấy rõ: số "ở máy" cùng một cỡ chênh nhau giữa hai lần đo (Vulkan, 16,8 triệu
  dòng, chọn k: 156 ms lần trước, 417 ms lần này); chỉ nên tin hàng chục phần trăm,
  không tin vài phần trăm. Mỗi lần chỉ chạy 5 lượt, một lần đo.

## Giới hạn

- Bảng trên đo với đầu vào nằm ở máy (phải gửi lên card rồi đọc về). Trường hợp mảng đã nằm sẵn trên card: xem mục dưới.
- Chỉ đo với k = 100 và khoá i32/u32 ngẫu nhiên; dữ liệu nhiều giá trị trùng hay
  nhiều nhóm hơn có thể đổi điểm giao.
- Một ngưỡng chung cho ba phép bảng, dù điểm giao lệch nhau tới 2 lần (số từng
  phép được lưu trong tệp để sau này tách riêng).
- Vulkan nhiễu theo tải của card; nên đo lúc máy rảnh. Chưa đo card AMD/Intel.
- Thời gian chạy lệnh đo chưa được ghi lại; cỡ 16 triệu của chọn k là phần nặng nhất.
- Chỉ áp cho các phép có sẵn. Đoạn tính tự viết vẫn chạy ở card hay bản
  tham chiếu CPU do người gọi chọn, vì bản CPU chỉ để kiểm đúng sai, rất chậm.

## Kiểm

`tests/test_calibrate.py` (13 bài): quy tắc điểm giao (nhiễu, luôn thắng, không
bao giờ thắng, bằng nhau), tệp lưu (vòng đi về, máy khác, tệp hỏng, không có tệp),
thứ tự ưu tiên, backend không chạy được thì ghi rõ lý do chứ không đặt ngưỡng,
`HOST_ROWS` được trả lại như cũ sau khi đo, và `top_k` dùng ngưỡng riêng. Cùng
`tests.test_selection`, `test_tables`, `test_blocks`, `test_embedding`: 63 bài đạt.

# Băng thông thật của máy (đo 2026-12-12)

Máy: i5-13600K, 48 GB DDR4-3200 (3 thanh, 2 loại), RTX 4070 12 GB (driver 610.88, PCIe 4.0 x16 khi có tải), Windows 11.

**Lưu ý quan trọng:** máy đang bận khi đo (CPU 40–90%, có phiên khác chạy đo và biên dịch, có phần mềm diệt virus). Các số liên quan RAM, đường nối CPU–card và card dao động mạnh, là **mức đạt được lúc máy bận**, không phải trần phần cứng. Cần đo lại khi máy rảnh.

| Chặng | Đo được (GB/s) |
| --- | --- |
| Mạng có dây | 0,125 (cổng 2,5 Gbit nhưng đang nối ở 1 Gbit; chỉ đọc thông số, không đo) |
| Ổ cứng quay (D:) | đọc 0,13–0,15, ghi 0,10 |
| SSD WD SN570 (H:) | đọc 2,4 (1 luồng) / 3,5 (4 luồng), ghi 2,2 |
| SSD Samsung (C:) | đọc 3,5 (1 luồng) / 6,0 (4 luồng), ghi 2,3–3,1 |
| Chép trong RAM | 3–9 (tùy độ bận) |
| RAM → card, bộ nhớ thường | 1,4–1,7 (khối 256 MB) |
| RAM → card, bộ nhớ ghim | 7,5–11,5 (khối 256 MB) |
| Card → RAM, bộ nhớ ghim | 10–11 |
| Card đọc bộ nhớ của nó | 182–362 (hai lần đo) |
| Card chép nội bộ (đọc + ghi) | 370–400 |

## Từ ổ đĩa lên card (tệp 2 GB, khối 8 MB, 4 luồng, trung vị 3 lần)

| Ổ | Đọc hết rồi mới chép | Đọc và chép chồng nhau, bộ nhớ ghim |
| --- | --- | --- |
| C: | 1,1 | 4,1 |
| H: | 0,93 | 3,3 |
| D: | 0,14 | 0,14 |

## Độ trễ (một lần)

- Gửi 4 byte lên card: 10–17 µs; lấy về: 20–23 µs.
- Chạy một lệnh rỗng trên card và chờ xong: 21–30 µs.
- Gói 4 KB chỉ đạt 0,2–0,5 GB/s; từ 1 MB trở lên mới đạt 5–13 GB/s.

## Rút ra

1. Ổ đĩa và mạng là nút thắt, chậm hơn bộ nhớ card khoảng 30–3000 lần. Dữ liệu dùng lại nên để sẵn trên card.
2. Đọc chồng nhau với bộ nhớ ghim nhanh hơn cách đơn giản 3,5–4 lần trên SSD. Trên ổ quay không giúp gì.
3. Phải gom lô: gửi từng mẩu vài KB mất 95% băng thông.
4. Đường CPU–card thấp hơn lý thuyết PCIe 4.0 x16 (31,5). Đo lại lúc card rảnh (mục dưới): bộ nhớ ghim đạt ~20–22 GB/s, nên số thấp ở các bảng trên chủ yếu do card bận và bộ nhớ thường.

## Đo lại đường RAM → card (2026-12-15)

Lần đo đầu lúc card bận (phiên khác dùng 5–97%) cho trần ~10–11 GB/s và được ghi là "chưa rõ nguyên nhân". Đo lại lúc card gần rảnh thì **trần thật là ~20–22 GB/s với bộ nhớ ghim**: con số thấp trước đó phần lớn do card đang bị dùng chung. Điều này sửa mục 4 ở trên.

Chép một lần (GB/s, card gần rảnh, 64 MB; lượt trước đo lúc bận ở ngoặc):

| Cách | GB/s |
| --- | --- |
| Mảng thường | 3,6–7 (3,7) |
| Bộ nhớ ghim sẵn | 16–22 (7,9) |
| Mảng thường, ghim tại chỗ (`cuMemHostRegister`) | cùng tốc độ với ghim sẵn; phí ghim ≈ 45% thời gian chép |

**Ghim, chép, bỏ ghim** một lần so với chép thường (ms, thường / ghim tại chỗ; `experiments/ram_to_card/register_oneshot.py`, hai lần chạy giống nhau): 1 MB 0,12 / 0,28–0,34; 4 MB 0,48 / 0,54–0,59; 16 MB 2,3–2,95 / 1,8–2,0; 64 MB 9,6–9,9 / 6,0–6,2; 256 MB 38–39 / 24,4–25,1; 1024 MB 203–206 / 95–98. Tóm lại: dưới ~4 MB chép thường nhanh hơn, từ 16 MB ghim tại chỗ nhanh hơn 1,3–2,1 lần (đo qua đường mặc định ở 16 MB chỉ nhỉnh 1,09 lần, xem dưới).

**Đã nối vào đường mặc định** (`Buffer.upload` trong `synbit/cuda.py` và `Driver::upload` trong `rust/src/gpu.rs`): mảng từ 16 MB trở lên được ghim tại chỗ, chép, rồi bỏ ghim; nhỏ hơn thì chép thường. Chạy đồng thời hai lần gửi thì lần sau chép thường (không chờ). Ghim bị từ chối (mảng đã ghim, tệp ánh xạ, chỉ-đọc ...) thì chép thường, kết quả y hệt. `SYNBIT_PIN_UPLOAD_MB=0` tắt, đặt số khác đổi ngưỡng. Gửi một lần (ms, tắt → bật, `experiments/ram_to_card/upload_default.py`, trung vị 3 lượt xen kẽ): 4 MB 0,37 → 0,42; 16 MB 1,86 → 1,71; 64 MB 9,92 → 7,02; 256 MB 41,05 → 25,27; 1024 MB 160,15 → 95,67 (nhanh hơn 1,4–1,7 lần từ 64 MB).

**Kết quả âm: để card tự đọc thẳng RAM** (zero-copy, `experiments/ram_to_card/zero_copy.py`): chỉ ~10–11 GB/s, chậm hơn một nửa so với "chép bằng bộ máy DMA rồi đọc trên card" (20–21 GB/s). Ví dụ 256 MB: chép thường + đọc 42,8 ms; chép ghim + đọc 12,4 ms; card đọc thẳng RAM ghim 25,2 ms; thêm phí ghim mỗi lần 39,1 ms. Không dùng. Bộ máy chép chuyên dụng của card qua PCIe tốt hơn nhiều so với để các lõi tính đọc từng cụm.

- Lượt chép đầu luôn chậm hơn (1,1–6 GB/s): vùng nhớ mới chạm lần đầu và đường nối vừa thức dậy; `nvidia-smi` báo đường nối ở PCIe 1.0 khi card nghỉ, 4.0 khi có tải. Một phép đo chỉ chạy một lần luôn thấp hơn số lặp.
- Giới hạn: card vẫn dùng chung với ứng dụng khác nên số dao động 5–7 GB/s (thường) và 16–22 GB/s (ghim); đường gửi bất đồng bộ (`upload_in_order`) chưa đổi vì không biết lúc nào bỏ ghim an toàn.

## Một lần gọi "đưa mảng vào, lấy mảng về" tốn ở đâu (2026-12-16)

Bài a·x+y, 16 triệu số thực (`experiments/ram_to_card/call_breakdown.py`, 3 lần đo, máy dùng chung: card 3–63%, CPU ~30%). Cả lần gọi 31–36 ms (một lần bị tải lên 54 ms): gửi 2 mảng ≈ 13–17 ms, chép kết quả về mảng mới ≈ 17–23 ms (các phần đo riêng nên cộng lại lớn hơn cả lần gọi một chút), phần tính chỉ ≈ 0,5 ms.

- Chép 64 MB về **mảng mới cấp** 17–23 ms; về **mảng dùng lại** 10–18 ms (thường), 6–10 ms (ghim). Phần chênh là hệ điều hành cấp trang nhớ mới khi chạm lần đầu.
- **Kết quả âm:** ghim mảng mới cấp trước khi chép về gần như không giúp (64 MB 17–22 so với 17–23 ms), nên không làm chiều về giống chiều gửi. Muốn nhanh phải dùng lại vùng nhớ kết quả.
- **Đã làm (2026-12-16):** đường gọi một lần nay giữ lại vùng kết quả đã bỏ (`SYNBIT_RESULT_MB`, mặc định 128) và chỉ ghim lúc chép về khi vùng đó đã dùng rồi. Bài a·x+y 16M khi bỏ kết quả sau mỗi lần: 26,5–28,1 → 19,1–19,7 ms; khi giữ kết quả: không đổi (~25 ms). Đo bằng `experiments/ram_to_card/oneshot_after.py`, 3 lượt, không lần nào sai. (Vùng card thì lõi Rust đã dùng lại từ trước.)

## Cách đo và giới hạn

```
python bench/bandwidth.py --dirs <thư mục trên ổ 1> <thư mục trên ổ 2> ...
```

- Ổ đĩa: đọc/ghi bỏ qua bộ đệm của Windows (`FILE_FLAG_NO_BUFFERING`), khối 8 MB, tuần tự; đọc lấy trung vị 3 lần, ghi 1 lần. Dữ liệu ngẫu nhiên lặp lại theo khối.
- `cached_read_GBs` trong [bandwidth.json](bandwidth.json) (đọc lại tệp qua bộ đệm Windows) chỉ đạt 0,8–1,1 GB/s, thấp khó hiểu; chưa giải thích được, không dùng để kết luận.
- `ctypes.memmove` chép RAM chậm khoảng một nửa so với `np.copyto`; bài đo dùng `np.copyto`.
- Card đọc bộ nhớ: kernel PTX nhỏ, XOR 1 GB theo từng cụm 16 byte.
- GPUDirect Storage / RDMA chưa thử.
- Số trong bảng gộp 2 lần chạy cả bài; [bandwidth.json](bandwidth.json) giữ lần chạy sau.

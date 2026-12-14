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
4. Đường CPU–card thấp hơn nhiều so với lý thuyết PCIe 4.0 x16 (31,5). **Chưa rõ nguyên nhân** (máy bận, RAM lắp lệch, ...); chưa kiểm chứng.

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

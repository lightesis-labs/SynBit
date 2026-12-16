# Nhiều nơi gọi máy chủ cùng lúc (2026-12-14)

Lệnh: `python bench/net_load.py local --linux-load <load dựng trong rust:alpine>`; số thô: `results/net_load.json`.

- Máy: i5-13600K, RTX 4070 (driver 610.88), Windows 11, Docker Desktop 29.8.0 (WSL2). Máy chủ đường `gpu`, có khoá `SYNBIT_TOKEN`, mỗi yêu cầu là một `GET /?q=`, mọi đáp án so với NumPy.
- Mỗi mức: 3 lần, mỗi lần 3 giây (bỏ 1 giây đầu), lấy trung vị. Hạt giống dữ liệu 2024. CPU toàn máy bận 21% trước khi đo, 52% lúc đo xong, có việc khác chạy xen nên chỉ nên đọc theo bậc.
- "Cùng máy": bộ gọi chạy trên Windows. "Container": bộ gọi trong Linux, đi qua mạng ảo của Docker. **Chưa đo qua mạng thật với máy thứ hai.**

| Việc | Nơi gọi | Kết nối | Yêu cầu/giây | p50 ms | p99 ms |
|---|---|---|---|---|---|
| tìm nhị phân 1 triệu số | cùng máy | 1 | 2.854 | 0,32 | 0,62 |
| | cùng máy | 64 | 130.493 | 0,46 | 0,94 |
| | cùng máy | 1.024 | 121.158 | 8,1 | 15,8 |
| | container | 1 | 1.130 | 0,71 | 3,7 |
| | container | 64 | 24.446 | 2,4 | 6,5 |
| | container | 1.024 | 26.746 | 34 | 71 |
| quét 16.384 số tìm số gần nhất | cùng máy | 1 | 771 | 1,25 | 1,6 |
| | cùng máy | 64 | 22.094 | 2,8 | 3,4 |
| | cùng máy | 1.024 | 112.322 | 8,7 | 17,1 |
| | container | 1 | 559 | 1,7 | 3,2 |
| | container | 64 | 18.096 | 3,3 | 6,8 |
| | container | 1.024 | **không đo được** | | |

## Đọc số thế nào

- Gom lô có tác dụng: việc quét, từ 1 lên 1.024 kết nối, số yêu cầu mỗi giây tăng khoảng 145 lần mà p99 chỉ tăng khoảng 11 lần.
- Qua mạng ảo, trần khoảng 25–30 nghìn yêu cầu/giây, thấp hơn cùng máy 4–5 lần. Đây là giới hạn của lớp mạng ảo và bộ gọi trong đó, không nói lên mạng thật.
- Một số lượt chạy lẻ tụt còn khoảng 2/3 (xem `requests_per_s_runs`), do máy có việc khác.

## Lỗi ở mức 1.024 kết nối từ container

Khi 1.024 kết nối mở cùng một lúc từ container, thỉnh thoảng một kết nối bị từ chối (`Connection refused`; gọi bằng tên `host.docker.internal` thì báo `Network unreachable` vì thử tiếp địa chỉ IPv6). Cùng máy không gặp, có thể do Windows tự thử lại khi bị từ chối.

Đã thử: tăng hàng chờ kết nối của máy chủ lên 4.096 (mặc định thư viện thấp hơn). Vẫn bị từ chối (5/10 lượt), nên **đã trả mã về cũ**. Nghi do lớp chuyển tiếp của Docker nhưng chưa chứng minh; đo trên mạng thật bằng máy thứ hai sẽ trả lời được. Các lượt thử chạy được ở mức này đạt khoảng 28–30 nghìn yêu cầu/giây (p99 50–57 ms).

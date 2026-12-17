# Phí cố định mỗi lần gọi nhỏ của thư viện Go và Node (2026-12-17)

Kiểm tra `go/client.go` và `node/server_client.ts` xem có phí thừa tương tự `http.client` ở Python trước đây không.

## Kết quả đo (trung vị mỗi lượt, µs)

Tìm nhị phân 1 triệu số, `--backend gpu --max-wait-us 0 --pipeline-depth 1`, RTX 4070, i5-13600K, Windows 11, Go 1.27.5, Node v24.12.0.

| Số hàng | Go (`synbit.Client`) | Node (`SynbitServerClient`) |
|---:|---:|---:|
| 1 | 147,9 | 195,9 |
| 8 | 145,2 | 181,8 |
| 64 | 152,4 | 161,4 |
| 1.024 | 164,8 | 176,0 |
| 16.384 | 313,2 | 340,2 |

## Nhận xét và đã sửa
- **Go**: `net/http` đã nhanh ngang ngửa máy khách socket viết tay (~145–152 µs cho 1–64 hàng), không có phí thừa đáng kể; giữ nguyên.
- **Node**: chậm hơn Go khoảng 15–45 µs ở việc nhỏ (tương đương Python sau khi tối ưu), chủ yếu do bộ `http.request` của Node.js. Đã sửa `encode` và `decode` trong `node/server_client.ts` để dùng thẳng vùng nhớ khi mảng đầu vào đã đúng kiểu hoặc đáp án đã căn lề 4 byte, bỏ hai lần chép mảng thừa.
- **Kiểm thử**: `node --test tests/test_server_client.ts` (4/4) và `go test .` đều qua.

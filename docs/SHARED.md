# Vùng nhớ dùng chung và đợi nhau trong nhóm luồng

Luồng được chia thành **nhóm 256 luồng** (luồng `t` thuộc nhóm `t // 256`). Mỗi nhóm có một vùng nhớ nhỏ, nằm ngay trên card và nhanh hơn bộ nhớ chính. Các luồng trong nhóm cùng đọc ghi vùng này. Dùng khi nhiều luồng đọc lại cùng dữ liệu (nhân ma trận chia ô, cộng dồn theo nhóm, đảo mảng trong nhóm).

## Cách viết

```python
def reverse(t: index, a: u32s) -> u32:
    tile: u32s = shared(256)      # khai báo 256 ô, kiểu i32s / u32s / f32s
    tile[t % 256] = a[t]          # ghi ô của nhóm mình
    barrier()                     # đợi cả nhóm ghi xong
    return tile[255 - t % 256]    # giờ đọc ô của luồng khác
```

- `shared(N)`: N là số nguyên viết thẳng. Tối đa 8 mảng và tổng 4096 ô (16 KiB) mỗi nhóm.
- Vùng nhớ **luôn bắt đầu bằng 0** ở mỗi nhóm. Nhóm này không thấy dữ liệu nhóm khác.
- `len(tile)` là kích thước. Đọc/ghi ngoài kích thước là lỗi (bị chặn như mọi mảng).
- `barrier()`: mọi luồng **còn chạy** trong nhóm phải tới đây rồi mới cùng đi tiếp. Luồng đã `return` sớm không làm nhóm bị kẹt. Nhóm cuối thiếu luồng (ví dụ n = 1000) vẫn đúng.
- Chương trình có dùng vùng này luôn chạy theo nhóm 256, nên mỗi lần chạy bắt đầu ở ranh giới nhóm (kể cả khi tách thành nhiều đợt).

## Đặt `barrier()` thế nào

Đặt ở chỗ **mọi luồng cùng đi qua**, ví dụ ngoài `if`, trong vòng lặp có số lần giống nhau. Nếu chỉ một số luồng của nhóm gặp `barrier()` trong khi luồng khác đã qua chỗ khác, kết quả vẫn xác định nhưng thường không phải điều bạn muốn. `synbit.races.check` hiểu `barrier()`, nên dùng nó để bắt chỗ hai luồng ghi đè hoặc đọc khi chưa có rào chắn.

## Tương thích

- Chương trình không dùng vùng nhớ dùng chung vẫn là ảnh **phiên bản 2/3** như cũ. Chỉ chương trình có `shared`/`barrier` mới thành **phiên bản 5**; đọc ảnh bị hỏng vẫn sửa được như cũ.
- Ba lệnh mới `SLOAD`, `SSTORE`, `BARRIER` nằm cuối bảng mã lệnh, không đổi số của lệnh cũ.
- Mọi đường chạy cho kết quả giống hệt từng bit (kể cả lỗi): Python đối chiếu, CPU Rust, CUDA PTX, Vulkan, CUDA C dịch thẳng, bộ thông dịch trên card.

## Đã đo (RTX 4070, 2026-12-13)

Nhân ma trận f32 1024×1024, chỉ tính thời gian kernel, dữ liệu nằm sẵn trên card:

| Bản | ms | TFLOP/s | Ô khác bản cũ |
|---|---:|---:|---:|
| SynBit, mỗi luồng một ô | 2,70 | 0,79 | — |
| SynBit, chia ô 16×16 qua vùng nhớ dùng chung | 1,84 | 1,17 | 0 |
| CUDA viết tay, chia ô 16×16 (giữ thứ tự cộng) | 0,93 | 2,31 | 0 |

Bản SynBit nhanh hơn 1,47 lần mà vẫn giống hệt từng bit. Còn chậm hơn bản viết tay khoảng 2 lần, vì mỗi lần đọc/ghi vùng chung phải kiểm tra chỉ số và rào chắn đi qua đoạn điều phối; đây là cái giá của "an toàn mặc định". Máy dùng chung với phiên khác nên số có thể dao động. Số đo bản viết tay và cách chạy lại: [results/matmul_gap.md](../results/matmul_gap.md). Kernel dùng để đo là `MATMUL` trong `tests/test_shared.py`.

## Chạy kiểm tra

```powershell
python -m unittest tests.test_shared
```

Bài kiểm tra chạy từng chương trình trên cả bảy đường chạy, so với bản Python, thêm lỗi ngoài mảng, hết ngân sách vòng lặp, ảnh hỏng và ảnh giả mạo.

## Lưu ý đã gặp

- Với đường CUDA C dịch thẳng (`native`), các lệnh nhảy tới sau `barrier()` làm vòng lặp có nhiều cửa vào. Trình tối ưu ptxas của NVIDIA (610.88) treo máy khi nhóm cuối thiếu luồng. Vì vậy các kernel có `barrier()` được nạp không tối ưu (`synbit/backends.py`, `Runner`). Đường PTX trực tiếp không bị.

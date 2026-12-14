# Mức hỗ trợ phần cứng và cách thêm một loại máy

SynBit là mã nguồn mở nên không thể tự tay thử trên mọi loại máy. Vì vậy dự án ghi **rõ loại máy nào đã được kiểm chứng đến đâu**, và có cách để bất kỳ ai thêm loại máy của mình vào bảng, kèm bằng chứng.

## Bốn mức hỗ trợ

| Mức | Ý nghĩa | Bằng chứng cần có |
|---|---|---|
| **A. Đã kiểm thử đủ** | Chạy cả bộ kiểm thử, kết quả trùng từng bit với bản Python chuẩn; đã đo tốc độ | Lệnh chạy, số đo trong `results/`, máy và phiên bản |
| **B. Kiểm thử một phần** | Bộ kiểm thử chạy đạt nhưng thiếu một phần (ví dụ chưa có card thật) | Ghi rõ phần nào đã chạy, phần nào chưa |
| **C. Biên dịch được** | Dựng được nhưng chưa chạy bộ kiểm thử | Lệnh dựng |
| **D. Chưa thử** | Không có thông tin | (không) |

Luôn nhớ: mức A chỉ đúng cho **đúng máy và phiên bản đã ghi**, không tự suy ra cho máy cùng hãng.

## Bảng hiện tại (cập nhật 2026-12-14)

| Loại máy | Đường chạy | Mức | Ghi chú |
|---|---|---|---|
| x86-64, Windows, NVIDIA RTX 4070 | CUDA, Vulkan, CPU, CPU nhanh (ISPC, cần AVX2) | **A** | Máy phát triển, mọi số đo trong `results/` và `docs/BENCHMARKS.md` lấy ở đây |
| x86-64, Linux trong Docker (WSL2), NVIDIA | CUDA, CPU | **B** | Kiểm thử Docker đạt; chưa thử Linux cài thẳng vào máy |
| x86-64, không có card | CPU | **A** | Kết quả giống hệt các đường khác |
| ARM 64 bit (aarch64), Linux, chỉ CPU | CPU thường (không có ISPC) | **C** | Chỉ mới chạy giả lập, chưa sạch lỗi; xem mục "ARM" |
| NVIDIA Jetson | CUDA | **D** | Chưa có máy |
| Card AMD, Intel (Linux thật) | Vulkan | **D** | Vulkan mới thử bằng bản giả lập Mesa trong Docker |
| macOS, Apple Silicon | không có đường card | **D** | Không có Metal, chưa thử Vulkan qua lớp chuyển |
| Điện thoại, máy nhúng cỡ nhỏ | | **D** | |

Bảng này chỉ ghi điều đã làm. Chưa đo điện năng, bộ nhớ thấp hay thời gian khởi động trên máy nhỏ: **chưa thể nói SynBit đã tối ưu cho máy biên**, chỉ nói đã chạy đúng trên các máy ghi ở trên.

## ARM

**Mức hiện tại: C (biên dịch được), chưa lên B.**

- Lõi và máy chủ biên dịch được cho `aarch64-unknown-linux-gnu` ([DOCKER.md](DOCKER.md)).
- Lượt chạy bộ kiểm thử đầu tiên trên ARM **giả lập** (qemu-user, không có card, 2026-12-14): 401 bài chạy, 36 bỏ qua, 13 lỗi kiểm tra, 164 lỗi chạy. Phần lớn là các bài đòi CUDA hoặc Vulkan mà không tự bỏ qua khi máy không có card, nên **chưa phải bằng chứng ARM chạy sai**; cũng chưa đủ để nói ARM chạy đúng. Đang sửa, số cuối sẽ cập nhật ở đây.
- Giả lập chỉ cho biết kết quả đúng hay sai, không cho biết tốc độ. Muốn nói về tốc độ cần máy ARM thật.
- Đường CPU nhanh (ISPC) chỉ có trên x86-64 có AVX2; trên ARM chạy bằng đường thường.

## Thêm một loại máy của bạn

Cần 4 bước, mất khoảng một giờ nếu máy đã có Rust và Python.

1. **Dựng lõi.**
   ```
   python -m synbit.rust_core build
   ```
   Trên Linux/ARM nếu không có Python của hệ thống, xem cách dựng bằng Docker trong [DOCKER.md](DOCKER.md).
2. **Chạy bộ kiểm thử.**
   ```
   python -m unittest discover -s tests -v
   ```
   Kiểm thử cần card (CUDA, Vulkan) tự bỏ qua khi máy không có. Bộ kiểm thử so từng bit với bản Python chuẩn, nên **máy bạn không cần máy nào khác để đối chiếu**.
3. **Đo tốc độ (không bắt buộc).** Chạy các bài trong `bench/` như hướng dẫn ở [BENCHMARKS.md](BENCHMARKS.md), ghi theo quy tắc 3 của [CONTRIBUTING.md](../CONTRIBUTING.md): lệnh, hạt giống, máy, phiên bản driver và phần mềm. Kết quả xấu cũng ghi.
4. **Gửi một bản ghi** (pull request hoặc issue) theo mẫu dưới. Người duy trì chỉ cần đọc để sửa dòng tương ứng trong bảng.

Mẫu bản ghi:

```
Máy: <hãng, CPU, card, RAM>        Hệ điều hành: <tên, phiên bản>
Phiên bản: SynBit <mã commit>, Rust <phiên bản>, Python <phiên bản>, driver <phiên bản>
Đường chạy đã thử: CPU / CUDA / Vulkan
Kết quả kiểm thử: <số đạt / số bỏ qua / số lỗi>   (dán phần cuối của lệnh ở bước 2)
Lỗi gặp phải: <nếu có>
Số đo: <đường dẫn tệp hoặc dán bảng>
```

Một dòng trong bảng chỉ được nâng mức khi có bản ghi đầy đủ. Nếu bộ kiểm thử **lỗi** trên máy của bạn, đó là phát hiện quý: hãy gửi nguyên văn lỗi, dù chưa sửa được.

## Thêm một đường tính mới (ví dụ card hoặc chip mới)

Đường tính mới (như một loại card khác) phải cùng đứng sau quy tắc của dự án:

- Kết quả **trùng từng bit** với bản Python chuẩn, kể cả khi có lỗi (tràn mảng, hết ngân sách vòng lặp) và khi tệp chương trình hỏng.
- Kiểm tra an toàn (giới hạn mảng, ngân sách vòng lặp) không bao giờ bị tắt.
- Cách tăng tốc làm **đổi kết quả** (nhân-cộng gộp, xấp xỉ, đổi thứ tự cộng) chỉ là tuỳ chọn lúc chạy, không đưa vào mặc định và không lưu trong chương trình.

Đường mới cần thêm kiểm thử vào `tests/`, dùng cùng các chương trình mẫu mà các đường khác đang dùng, để so trực tiếp.

## Chạy tự động trên GitHub

Tệp `.github/workflows/cpu-arm.yml` dựng lõi và chạy bộ kiểm thử trên hai máy của GitHub: x86-64 và **ARM 64 bit thật** (`ubuntu-24.04-arm`; kho công khai dùng miễn phí, xem [thông báo của GitHub](https://github.blog/changelog/2025-08-07-arm64-hosted-runners-for-public-repositories-are-now-generally-available/)). Hai máy này **không có card đồ hoạ**, nên chỉ kiểm đường CPU.

- Máy x86-64 bắt buộc đạt.
- Máy ARM tạm đặt ở chế độ chỉ báo (không chặn việc gộp mã) cho đến khi bộ kiểm thử xanh; lúc đó đổi cờ trong tệp và nâng mức ARM trong bảng.
- Tệp này mới được viết, **chưa chạy lần nào trên GitHub**: lượt chạy đầu có thể phải chỉnh.
- Nếu bạn thêm máy tự dựng có card (self-hosted runner), thêm một mục vào danh sách `matrix` là đủ.

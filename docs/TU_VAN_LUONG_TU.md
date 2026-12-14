# Tư vấn: Synbit và tính toán lượng tử (2026-12-12)

> **Bản tư vấn ngày 12/12, giữ làm lịch sử.** Phần mô phỏng lượng tử đã có trong `synbit/quantum.py`; số đo ở [results/quantum_sim.md](../results/quantum_sim.md).

## Kết luận ngắn

Nên làm, nhưng đặt đúng khung: **một ngôn ngữ, hai tầng**. Không biến bộ lệnh GPU hiện tại thành lệnh lượng tử.

```mermaid
flowchart TD
  A["Chương trình Synbit"] --> B["Phần thường: bộ lệnh hiện tại"]
  A --> C["Phần lượng tử: danh sách cổng"]
  B --> D["GPU"]
  C --> E["Mô phỏng trên GPU"]
  C --> F["Máy lượng tử thật (qua OpenQASM)"]
```

## Vì sao không thể "chạy chung một bộ lệnh"

| Chương trình GPU hiện tại | Máy lượng tử |
|---|---|
| Đọc, ghi, chép giá trị thoải mái | Không sao chép được trạng thái lượng tử |
| Phép tính xóa được giá trị cũ | Cổng phải đảo ngược được |
| Đọc kết quả bất cứ lúc nào | Đo là làm sụp trạng thái, chỉ nhận một mẫu |
| Vòng lặp, rẽ nhánh theo dữ liệu | Rất hạn chế; chủ yếu là dãy cổng cố định |

Vì vậy "tương thích ngược" chỉ đúng một chiều:

- Chương trình GPU cũ vẫn chạy y nguyên trên GPU: **được**.
- Chương trình lượng tử chạy trên GPU bằng mô phỏng: **được**, tới giới hạn bộ nhớ.
- Chương trình GPU bất kỳ (tra bảng, sắp xếp...) chạy trên máy lượng tử: **không**.

## "Chồng chập" khác "xác suất"

- Xác suất thường: chạy ngẫu nhiên nhiều lần rồi đếm. GPU làm rất dễ.
- Lượng tử: mỗi trạng thái mang một "biên độ" là số phức. Biên độ có thể âm nên **triệt tiêu** nhau (giao thoa). Đây là chỗ thuật toán lượng tử có lợi thế, và mô phỏng phải giữ đủ mọi biên độ.

## Giới hạn mô phỏng

Mỗi qubit thêm vào làm bộ nhớ gấp đôi (8 byte × 2^n, số phức f32):

| Qubit | Bộ nhớ |
|---|---|
| 24 | 128 MB |
| 27 | 1 GB |
| 29 | 4 GB (sát mức dùng thoải mái của card 12 GB) |
| 34 | 128 GB |
| 40 | 8 TB |

Synbit chưa có f64. Mạch nông thì f32 thường đủ; mạch sâu cần đo sai số trước khi tin.

## Đã thử được

Bước 1 của lộ trình **đã xong** (2026-12-12): `synbit/quantum.py`, test ở `tests/test_quantum.py`, số đo ở `results/quantum_sim.md`.

- Có cổng 1 qubit với số qubit điều khiển tùy ý (CNOT, Toffoli...), xem xác suất, đo một qubit (trạng thái thu gọn theo kết quả đo), lấy mẫu nhiều lần đo. Các cổng có sẵn: H, X, Y, Z, S, T, RX, RY, RZ, pha.
- Không thêm lệnh nào; bitmap version 2 giữ nguyên.
- Trùng từng bit giữa NumPy, Python, CPU Rust, CUDA và Vulkan.
- Trên RTX 4070, 27 qubit (1 GB) tốn khoảng 7 ms mỗi cổng, đo 1 qubit khoảng 21 ms, 1000 mẫu khoảng 39 ms (CUDA).
- Hệ số ngẫu nhiên do người gọi đưa vào, nên chạy lại cho đúng kết quả cũ.

Ví dụ:

```python
import numpy as np
from synbit.quantum import H, X, StateVector

with StateVector(2, backend="gpu") as s:   # "numpy" | "python" | "cpu" | "gpu" | "vulkan"
    s.apply(H, 0).apply(X, 1, controls=[0])        # trạng thái Bell
    print(s.probabilities())                       # [0.5, 0, 0, 0.5]
    print(s.sample(10, np.random.default_rng(1)))  # chỉ ra 0 hoặc 3
```

Giới hạn: tối đa 30 qubit, vì chỉ số mảng của Synbit là số nguyên 32 bit có dấu. Trên thực tế, card 12 GB chứa được khoảng 29 qubit. Cổng tự kiểm tra phải là ma trận unita và qubit không được trùng nhau.

## Đã có ai làm

Qiskit, Cirq, PennyLane (thư viện); Q# (ngôn ngữ); NVIDIA CUDA-Q (lai GPU + lượng tử) và cuStateVec (mô phỏng tối ưu cao). Phần này dựa trên hiểu biết chung, chưa tra cứu lại phiên bản mới nhất.

Synbit khó thắng về tốc độ mô phỏng thô. Điểm khác biệt khả dĩ:

- Mạch do AI sinh ra được **kiểm tra chặt** trước khi chạy, báo lỗi rõ.
- Kết quả đối chiếu được giữa Python, Rust, CUDA, Vulkan.
- Mô phỏng trên card nhiều hãng (Vulkan).
- Ảnh chương trình gọn, chống lỗi.

Đây là giả thuyết, chưa được đo.

## Lộ trình đề xuất

1. ~~**Thư viện mô phỏng** viết bằng Synbit: cổng 1 qubit và cổng có điều khiển, đo, lấy mẫu. Không đổi định dạng ảnh. Có bản đối chiếu Python.~~ Đã xong. Đường Vulkan cũng đã được làm nhanh (27 qubit: từ khoảng 60 ms còn 10 ms mỗi cổng trên RTX 4070; chưa thử card AMD, Intel). Việc còn lại: gộp nhiều cổng vào một lần chạy card, cổng 2 qubit tổng quát.
2. **Định dạng mạch riêng** (danh sách cổng) với bộ kiểm tra; bộ mô phỏng gộp cổng để nhanh hơn. Bitmap version 2 và số opcode giữ nguyên; nếu muốn nhét mạch vào ảnh thì phải lên version mới có chuyển đổi.
3. **Xuất OpenQASM** để gửi lên máy lượng tử thật.

Thước đo nên đặt trước: AI viết mạch bằng Synbit có đúng nhiều hơn viết bằng Qiskit không, và tốn bao nhiêu token. Nếu không hơn, phần lượng tử chỉ là một thư viện mô phỏng, chưa phải đóng góp cho bài báo.

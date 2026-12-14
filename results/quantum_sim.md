# Đo: bộ mô phỏng lượng tử `synbit/quantum.py`

Ngày đo: 2026-12-12. Máy: RTX 4070 12 GB, driver 610.88, Windows 11. Lúc đo, card còn phục vụ màn hình và các phiên khác cũng đang chạy đo đạc, nên các số chỉ đúng ở mức "cỡ bao nhiêu", chưa đủ chính xác để đưa vào bài báo.

Chạy lại: `.venv\Scripts\python bench\quantum_sim_bench.py` (số thô ở `results/quantum_sim.json`). Kiểm tra: `.venv\Scripts\python -m unittest tests.test_quantum`.

## Bộ mô phỏng gồm gì

- Trạng thái `n` qubit = `2^n` số phức f32, chia thành hai mảng phần thực và phần ảo. Qubit 0 là bit thấp nhất của chỉ số.
- 5 kernel Synbit thường, không thêm lệnh mới, bitmap version 2 giữ nguyên:
  - cổng 1 qubit, có hoặc không có qubit điều khiển (CNOT, Toffoli... đều là cổng này kèm điều khiển);
  - xác suất từng trạng thái;
  - cộng dồn xác suất theo nhóm (dùng cho phép đo);
  - thu gọn trạng thái sau khi đo;
  - lấy xác suất của các nhóm được chọn (dùng khi lấy mẫu).
- 5 đường chạy: `numpy` (bản đối chiếu viết thẳng bằng NumPy, độc lập với Synbit), `python` (trình dịch và trình thông dịch Python), `cpu` (Rust), `gpu` (CUDA), `vulkan`. Trên card, trạng thái nằm sẵn giữa các lần gọi.
- Kiểm tra: 20 bài test, gồm kết quả biết trước bằng lý thuyết (Bell, GHZ, Toffoli, giao thoa), so sánh trùng từng bit giữa mọi đường chạy (mạch ngẫu nhiên có điều khiển, xác suất, phép đo, lấy mẫu), kiểm định phân bố mẫu, và đầu vào sai (ma trận không unita, qubit trùng hoặc ngoài phạm vi, trạng thái chưa chuẩn hóa...).
- Đã thử độ nhạy: làm lệch bản NumPy đúng 1 đơn vị ở bit cuối (1 ULP) thì bài so sánh báo sai ngay trên cả `cpu`, `gpu` và `vulkan`.

## Cách đo

Mạch mỗi lớp: cổng H lên mọi qubit, rồi CNOT nối tiếp q→q+1, tổng cộng `2n-1` cổng. Mỗi số đo là trung vị của 7 lần, đo sau 1 giây làm nóng card. Đến 20 qubit, trạng thái cuối được so từng bit với bản NumPy.

## Kết quả (ms, trung vị 3 vòng, sau khi sửa đường Vulkan)

"Vulkan cũ → mới" là thư viện Rust trước và sau khi sửa (mục 3), chạy xen kẽ trong cùng buổi.

| Qubit | Bộ nhớ | CUDA: 1 cổng | CUDA: đo 1 qubit | CUDA: 1000 mẫu | Vulkan: 1 cổng | Vulkan: đo 1 qubit | Vulkan: 1000 mẫu |
|---|---|---|---|---|---|---|---|
| 16 | 0,5 MB | 0,11 | 1,0 | 1,2 | 1,2 → 0,83 | 3,1 → 1,9 | 4,2 → 4,6 |
| 20 | 8 MB | 0,39 | 0,96 | 3,2 | 2,1 → 1,1 | 3,4 → 1,6 | 11 → 3,4 |
| 24 | 128 MB | 0,87 | 1,7 | 2,3 | 5,9 → 2,3 | 8,1 → 2,7 | 8,0 → 8,7 |
| 27 | 1 GB | 8,4 | 16 | 14 | 60 → 10 | 41 → 17 | 40 → 18 |

- Đến 20 qubit, CUDA và Vulkan đều trùng từng bit với NumPy.
- Giữa các vòng, số đo dao động tới 3 lần hoặc hơn (có vòng card bị phiên khác dùng 100%). Lần đo đầu tiên trong ngày cho Vulkan cũ 27 qubit tới 125 ms mỗi cổng.

Chép một mảng 512 MB (một nửa trạng thái 27 qubit), trước → sau: máy lên card 437 → 149–190 ms; card về máy 6,6 giây → 0,09–0,16 giây.

## Bài học và kết quả âm

1. **Lấy mẫu kiểu ngây thơ rất chậm.** Cách đầu tiên chép toàn bộ xác suất về máy rồi gọi `rng.choice`: 27 qubit mất 8,1 giây cho 1000 mẫu. Cách mới lấy mẫu theo hai bước. Card tính tổng xác suất của từng nhóm 256 phần tử. Máy chọn nhóm, rồi chỉ chép về xác suất của các nhóm trúng. Kết quả: 27 qubit mất 0,04 giây trên CUDA (nhanh khoảng 200 lần) và 0,1 giây trên Vulkan (trước đó 6,3 giây).
2. **Cách xếp dữ liệu quyết định tốc độ cộng dồn.** Lúc đầu, mỗi luồng cộng 256 phần tử liền nhau, nên các luồng cạnh nhau đọc ở những chỗ cách xa nhau. Đổi sang cách đọc xen kẽ (luồng t cộng các phần tử t, t+S, t+2S...) thì phép đo 27 qubit giảm từ 31 ms xuống 21 ms. Đây cũng là nguyên nhân đã gặp ở bài chấm điểm vector (`results/vec_score.md`). Phép đo vẫn mới đạt khoảng 100 GB/s, xa mức tối đa của card.
3. **Vulkan chậm vì việc quanh kernel, không phải vì kernel.** Đo bằng mốc giờ của card: một cổng 27 qubit chạy trên card chỉ 5,9 ms (ngang CUDA), nhưng cả lần gọi tốn 55–80 ms. Hai nguyên nhân trong `rust/src/vulkan.rs`, đã sửa:
   - Mỗi lần gọi cấp phát rồi trả lại vùng kết quả (256 MB trên card + 256 MB phía máy với cổng 27 qubit). Nay `Resident::run` dùng lại vùng cùng kích thước, vẫn xóa về 0 trước khi chạy, và bỏ vùng đó nếu chương trình báo lỗi. `quantum.py` giữ một mã vùng kết quả cố định. Đo riêng một cổng 27 qubit: 47–69 ms (cấp mới) so với 7–9 ms (dùng lại).
   - Bộ nhớ trung chuyển phía máy không được CPU lưu đệm, nên đọc về chỉ đạt khoảng 66–80 MB/s. Nay chọn loại `HOST_CACHED` nếu card có, không có thì dùng như cũ.
   - Cái giá: vùng kết quả nằm lại trên card giữa các lần gọi (tới 1/4 kích thước trạng thái khi chỉ chạy cổng, 1/2 sau khi xem toàn bộ xác suất hoặc đo), giống đường CUDA.
   - Mới thử trên RTX 4070; máy này chỉ có một thiết bị Vulkan nên **chưa đo trên card AMD hay Intel**.
4. **Phải làm nóng card trước khi đo.** Nếu không, 20 qubit cho 3,6 ms mỗi cổng, sai khoảng 20 lần, vì card hạ xung trong lúc NumPy chạy.

## Chưa làm

- Gộp nhiều cổng vào một lần chạy card (hiện mỗi cổng là một lần gọi; với mạch nhỏ, chi phí gọi chiếm gần hết thời gian).
- Cổng 2 qubit tổng quát (ma trận 4×4); hiện có cổng có điều khiển và có thể ghép SWAP từ 3 CNOT.
- So tốc độ với cuStateVec, Qiskit Aer hoặc CUDA-Q.
- Đo sai số f32 tích lũy với mạch sâu; chưa có f64.
- Đo đường Vulkan trên card AMD và Intel.

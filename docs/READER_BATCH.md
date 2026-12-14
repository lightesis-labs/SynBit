# Chạy nhiều chương trình CUDA theo lô

Phần đọc ảnh chịu lỗi từng ở tài liệu này đã được bỏ cùng cơ chế ảnh ngày 13/12/2026 (số đo cũ: [PAPER_NOTES.md](PAPER_NOTES.md)).

## Chạy theo lô

```python
from synbit.batch import BatchRunner, Job
from synbit.cuda import Gpu

with BatchRunner(Gpu(), workers=0) as runner:
    first, second = runner.run([
        Job(program1, 500, scalars=(3,), arrays=(a,)),
        Job(program2, 17, arrays=(b,)),
    ])
```

Mỗi việc mang chương trình, số luồng, tham số vô hướng và các mảng NumPy một chiều kiểu `uint32` có thể ghi. Các mảng chứa mẫu bit, kể cả khi khai báo phần tử là `i32` hay `f32`. Mỗi chương trình có bộ đếm vòng lặp và ô báo lỗi riêng. Kết quả giữ thứ tự đầu vào và chứa mảng `uint32` trong `output`. Nếu truy cập ngoài mảng hoặc hết lượt nhảy lùi, `fault` chứa lỗi, `output` là `None` và mảng của việc đó trên CPU giữ nguyên. Lỗi xác thực đối số hoặc lỗi thiết bị CUDA được báo bằng ngoại lệ. Lô rỗng hoặc việc có 0 luồng trả kết quả rỗng.

Các chương trình chưa có mã máy dùng chung đúng một lần gọi GPU. Mỗi khối luồng chỉ chạy một chương trình. Phần xử lý các lệnh lấy trực tiếp từ bộ thông dịch hiện có, kể cả cách phân biệt mảng có dấu và không dấu. Mỗi việc có bản sao dữ liệu GPU riêng. Khi chạy thành công, bộ chạy chỉ chép về các vị trí mảng mà chương trình có lệnh ghi. Nếu hai việc cùng ghi vào vùng nhớ trùng nhau trên CPU, kết quả không được hợp nhất. Tránh trường hợp này nếu cần giữ cả hai kết quả. Một lượt chạy quá dài vẫn có thể bị bộ giám sát hiển thị Windows ngắt và lỗi thiết bị khi đó có thể ảnh hưởng cả lô.

Mặc định dịch nền tắt. Đặt `workers` lớn hơn 0 để tạo tiến trình dịch khi số luồng nhân số lệnh đạt `min_work` (mặc định 4.194.304). Lần đầu vẫn thông dịch. Các tiến trình phụ dịch PTX sang mã máy bằng `cuLinkCreate`. Lần gọi sau dùng mã máy nếu đã sẵn sàng, mỗi chương trình đã dịch dùng một lần gọi GPU riêng. Với đồ thị nhảy có vòng nhiều lối vào, tiến trình phụ đặt mức tối ưu 0 để tránh lỗi đã gặp trên NVIDIA. Nếu dịch nền lỗi, kết quả chứa lỗi trong `compile_error` và việc đó tiếp tục dùng bộ thông dịch. Có thể gọi `wait_for_compilation()` để đợi các việc đã gửi đi. Dùng `with` để thu hồi tiến trình và mô-đun mã máy khi xong. Tạo và gọi bộ chạy trên luồng đang giữ ngữ cảnh CUDA. Khi bật tiến trình phụ từ một tệp Python, đặt phần gọi dưới `if __name__ == "__main__":`.

## Kiểm chứng và dữ liệu cho bài báo

```powershell
$env:PYTHONPATH = "."
./.venv/Scripts/python.exe -m unittest discover -s tests
```

- `tests/test_batch.py` kiểm tra đúng một lần gọi GPU cho lô thông dịch, nhiều kích thước và kiểu tham số, lỗi ngoài mảng và hết lượt nhảy lùi xảy ra trong cùng lô. Kết quả và mảng ghi được so từng bit với Python tham chiếu và `Runner` mặc định dùng mã máy do Rust sinh. Có ca trộn mã máy với bộ thông dịch, kiểm tra vòng nhiều lối vào, phép nguyên tử có dấu, và hai việc cùng đọc một vùng mà chỉ một việc ghi. Kiểm thử thiết bị chạy trên RTX 4070, driver 610.88, Python 3.14.5. Khi mô phỏng lỗi nạp CUDA, nhóm kiểm thử GPU được bỏ qua và nhóm kiểm tra đầu vào vẫn chạy.
- Số đo của nguyên mẫu chạy lô nằm trong `results/launch_latency_1.json`, `results/launch_latency_2.json` và `results/launch_latency_3.json`. Lệnh đo gốc là `python bench/launch_latency.py --programs 64` với bộ nhớ đệm trình dịch tắt, RTX 4070 và driver 610.88. Trung vị ba lần, thông dịch chung khoảng 0,5 ms, dịch lần đầu tuần tự khoảng 498 ms, dịch với 8 tiến trình khoảng 101 ms. Nguyên mẫu chia sẻ một mảng đầu vào và cùng số luồng. Các con số của nguyên mẫu đo các phần việc khác nhau.

### Đo bản triển khai

Trên Windows 11 Enterprise, i5-13600K, RTX 4070 12 GB, driver 610.88, Python 3.14.5, NumPy 2.5.5 và NVRTC 12.9.86, lô 64 chương trình chạy mất trung vị **3,573 ms** (3,335–6,347 ms), so với **12,049 ms** (9,348–16,886 ms) khi gọi từng chương trình qua `Runner(mode="interp")`. Đo thời gian trên CPU sau một lượt làm nóng mỗi cách, luân phiên 20 lần theo cùng thứ tự. Thời gian gồm cấp phát, truyền mảng và lấy kết quả. Cả hai cách đã dựng sẵn chương trình và ngữ cảnh CUDA. Đầu vào của từng việc riêng biệt, số luồng từ 128 đến 4.160. Kết quả hai cách trùng từng bit. Phép đo dùng chung máy với các phiên khác.

Với `PYTHONPATH=.`, truyền đoạn Python dưới đây vào `./.venv/Scripts/python.exe -` từ PowerShell hoặc chạy dưới dạng tệp Python trong thư mục dự án.

```python
import statistics
import time

import numpy as np

from bench.launch_latency import source
from synbit import compiler
from synbit.backends import Runner
from synbit.batch import BatchRunner, Job
from synbit.cuda import Gpu

gpu = Gpu()
programs = [compiler.compile_source(source(i, 2024)) for i in range(64)]
jobs = [Job(p, 128 + 64 * i, arrays=(np.arange(4096, dtype=np.uint32) + np.uint32(i),))
        for i, p in enumerate(programs)]
runners = [Runner(gpu, p, mode="interp") for p in programs]

def sequential():
    return [runner.run(job.threads, arrays=job.arrays) for runner, job in zip(runners, jobs)]

with BatchRunner(gpu) as batch:
    def batched():
        return [result.output for result in batch.run(jobs)]

    for a, b in zip(sequential(), batched()):
        np.testing.assert_array_equal(a, b)
    separate, together = [], []
    for _ in range(20):
        for run, sample in ((sequential, separate), (batched, together)):
            start = time.perf_counter()
            run()
            sample.append((time.perf_counter() - start) * 1000)
    for sample in (separate, together):
        print(statistics.median(sample), min(sample), max(sample))
```

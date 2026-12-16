# Synbit quản lý bộ nhớ và tải chờ đến đâu?

Cập nhật ngày 12/12/2026. Phiên Python ([synbit/agent.py](../synbit/agent.py)) nay đã có đủ bốn việc: đóng phiên để trả hết bộ nhớ, bỏ mảng trung gian, dùng lại vùng nhớ trên card, và đặt trần cho bộ nhớ đệm có thể co lại khi máy căng. Phần còn thiếu nằm ở hàng chờ của hai dịch vụ (xem cuối tài liệu).

## Cách phiên giữ và trả bộ nhớ

```mermaid
flowchart TD
    A["Mảng mới"] --> B{"Người gọi đã thấy mã?"}
    B -- "Có" --> C["Giữ tới khi free hoặc close"]
    B -- "Không, bước giữa của scan/reduce" --> D["Bỏ ngay khi phép tính xong"]
    C --> E{"RAM vượt ram_bytes?"}
    E -- "Có" --> F["Chuyển mảng đọc lâu nhất ra tệp tạm"]
    F --> G["Đọc lại thì nạp về RAM"]
    C --> H["Bản sao trên card"]
    H --> I{"Card gần đầy hoặc vượt resident_bytes?"}
    I -- "Có" --> J["Bỏ vùng đệm rảnh, rồi bản sao lâu chưa dùng"]
```

- **Mã người gọi đã thấy thì giữ.** Mỗi mảng có mã theo nội dung. Mã do `put`, `run`, `pipe`, `scan` trả về được giữ tới khi gọi `free` hoặc `close`. Không tự xoá chúng, vì người gọi có thể đọc lại bất cứ lúc nào.
- **Bước giữa thì bỏ.** `scan` và `reduce` chạy nhiều bước. Chỉ giữ đầu vào và kết quả cuối (với `reduce`: chỉ giữ con số). Một bước giữa có thể trùng nội dung với mảng người gọi đang giữ, nên chỉ bỏ mã chưa ai thấy. Kết quả cả phép được lưu lại, gọi y hệt lần sau trả ngay, không chạy kernel. Các phép `scan`/`reduce` chạy lần lượt từng phép một để tránh phép này bỏ mảng mà phép khác đang dùng.
- **`free`.** Bỏ mảng, bản sao trên card, tệp tạm, và mọi kết quả đã lưu có nhắc tới mã đó. Nhờ vậy không còn kết quả lưu trỏ tới mảng đã mất. Bộ nhớ đệm và sổ xác minh không phình mãi theo dữ liệu đã bỏ.
- **Trần RAM có tệp tạm (`ram_bytes`).** Mặc định không đặt trần (giữ hết trong RAM như trước). Khi đặt, mảng đọc lâu nhất được ghi ra một thư mục tạm riêng của phiên và tự nạp lại khi đọc. Nội dung không đổi nên mỗi mảng chỉ ghi ra đĩa một lần. Mảng vừa thêm không bị đẩy ra ngay, nên trần có thể vượt tạm thời đúng một mảng.
- **Trần trên card tự co (`resident_bytes`, `device_share`).** Trần gồm bản sao đầu vào trên card và vùng đệm rảnh để dùng lại. Mỗi khi cần cấp vùng mới, Synbit hỏi trình điều khiển còn trống bao nhiêu (CUDA: `cuMemGetInfo`; Vulkan: phần mở rộng `VK_EXT_memory_budget`, lệnh `budget` mới trong [rust/src/vulkan.rs](../rust/src/vulkan.rs)). Trần thực tế là số nhỏ hơn giữa `resident_bytes` và "đang giữ + `device_share` × phần trống" (mặc định một nửa). Khi card đầy do chương trình khác, phiên dùng lại hoặc bỏ bớt chứ không cấp thêm. Trình điều khiển Vulkan không có phần mở rộng này thì chỉ dùng `resident_bytes`. Chỉ hỏi khi phải cấp mới, không hỏi khi trúng bộ nhớ đệm.
- **Dùng lại vùng nhớ.** Vùng cho kết quả và cho mảng mà kernel ghi vào được trả về một ngăn chờ sau mỗi lệnh, lệnh sau cùng kích thước lấy lại. Bản sao trên card của mã bị `free` cũng vào ngăn chờ này (trước đây trả thẳng cho trình điều khiển, khiến vòng lặp "chạy rồi free" tốn khoảng 3 ms mỗi lượt chỉ để trả và xin lại 64 MiB). Ngăn chờ giữ tối đa 64 vùng và nằm trong trần `resident_bytes`; `close()` trả hết. Đánh đổi: sau `free`, bộ nhớ card có thể chưa trả ngay cho chương trình khác. Lệnh lỗi thì vùng của nó bị trả hẳn, không đưa lại vào ngăn chờ. Trên Vulkan, lệnh tải lên nay ghi đè vào vùng cùng kích thước thay vì xoá rồi cấp lại.
- **Đóng phiên.** `close()` trả bản sao trên card, vùng đệm, vùng tham số của bộ chạy CUDA, ngữ cảnh Vulkan và thư mục tạm. Gọi nhiều lần không sao. `with Session() as s:` và việc bỏ đối tượng phiên cũng gọi `close()`. Sau khi đóng, mọi yêu cầu báo "session is closed". Kernel CUDA đã nạp vẫn ở lại ngữ cảnh chính của tiến trình (vài KB mỗi chương trình) vì lớp CUDA chưa trả mã mô-đun để gỡ.
- **`usage()` / lệnh `usage`.** Trả số byte trong RAM, số tệp và byte trên đĩa, số kết quả đã lưu, và với từng card: byte đang giữ, số bản sao, số vùng chờ, số lần dùng lại, trần. Dùng để chọn trần theo tải thật.

## Số đo sau khi tích hợp

Windows 11 bản 26300, i5-13600K, RTX 4070, trình điều khiển 610.88, Python 3.14.5, NumPy 2.5.4. Dữ liệu cố định, một lần chạy.

| Phép thử | Trước | Sau |
|---|---:|---:|
| Tổng dồn 262.144 số 1, RAM mảng phiên giữ (CUDA và Vulkan) | 19 MiB, 19 mảng | 2 MiB, 2 mảng |
| Gọi lại tổng dồn y hệt | 18 lượt tra bước | 0,03 ms (CUDA), 0,07 ms (Vulkan), không chạy kernel |
| Bỏ 4 phiên rồi thu gom đối tượng, hỏi CUDA về vùng đầu vào 1 MiB | 4 vùng còn cấp phát | 4 vùng đã trả (mã 500 = không còn) |
| Kernel ghi mảng 262.144 phần tử, đầu vào mới mỗi lần, trung vị 200 lệnh, CUDA | 3,59 ms | 3,10 ms (−14%) |
| Như trên, Vulkan | 14,9 ms | 10,7 ms (−28%) |

Lần chạy đầu của tổng dồn (gồm dịch kernel) mất khoảng 0,3 giây trên cả hai card. Số đo "trước" của dòng dùng lại vùng nhớ là cùng mã nhưng tắt ngăn chờ, nên chỉ khác ở việc cấp phát. Mỗi lệnh còn gồm băm nội dung, tải lên và tải về 1 MiB, nên phần tiết kiệm tuyệt đối là 0,5 ms (CUDA) và 4,2 ms (Vulkan).

## Kiểm tra lại

22 bài trong `tests/test_agent.py` đều đạt, gồm 6 bài mới: bỏ bước giữa và gọi lại không chạy kernel (CPU, CUDA, Vulkan, có trường hợp bước giữa trùng mảng người gọi giữ), `free` bỏ cả bản sao trên card và kết quả lưu, `close` trả vùng CUDA và đóng ngữ cảnh Vulkan, trần RAM chuyển mảng ra tệp và nạp lại đúng, vùng đệm được dùng lại và lệnh lỗi không trả vùng hỏng vào ngăn chờ, trần trên card co lại khi trình điều khiển báo hết chỗ.

```powershell
python -B -m unittest tests.test_agent
```

Đo lại bảng trên:

```python
import time, numpy as np
from synbit.agent import Session
bump = "def k(t: index, a: i32s) -> None:\n    a[t] = a[t] + 1\n"
N = 1 << 18
for backend in ("gpu", "vulkan"):
    for reuse in (False, True):
        s = Session()
        hs = [s.put(np.arange(N, dtype=np.int32) + i)["h"] for i in range(201)]
        s.run(bump, N, [hs[0]], backend=backend, verify=False)
        pool = s._device if backend == "gpu" else s._vulkan
        if not reuse:
            pool.give = lambda buf, nbytes: pool.release(buf)
        t = []
        for h in hs[1:]:
            a = time.perf_counter(); s.run(bump, N, [h], backend=backend, verify=False); t.append(time.perf_counter() - a)
        print(backend, reuse, 1000 * np.median(t), pool.usage())
        s.close()
    s = Session()
    h = s.put(np.ones(N, np.int32))["h"]
    s.scan(h, backend=backend)
    a = time.perf_counter(); s.scan(h, backend=backend); again = time.perf_counter() - a
    print(backend, s.usage()["ram"] / 2**20, "MiB", again * 1e3, "ms")
    s.close()
```

## Những gì đo trước khi sửa (để đối chiếu)

- Bỏ 4 phiên CUDA trong cùng tiến trình: trình điều khiển vẫn báo 4 vùng đầu vào 1 MiB còn cấp phát. Nguyên nhân: phiên không có lệnh đóng, lớp CUDA chỉ trả vùng khi gọi `free` trực tiếp.
- `Session.scan` giữ đầu vào, 17 kết quả trung gian và đầu ra (19 MiB) suốt phiên.
- Đặt `resident_bytes` 256 KiB rồi đọc mảng 1 MiB: mảng đang dùng vẫn nằm trên card sau lệnh. Hành vi này giữ nguyên: trần không đuổi mảng đang dùng, nên có thể vượt trần trong lúc chạy một lệnh lớn.

## Chưa làm

- **Giới hạn hàng chờ.** [Dịch vụ Python](../synbit/serve.py) và [dịch vụ Rust](../server/src/batcher.rs) vẫn không đặt trần cho hàng chờ. Yêu cầu tới nhanh hơn khả năng xử lý kéo dài thì RAM có thể tăng. Nên giới hạn theo số yêu cầu và lượng dữ liệu chờ, báo bận khi đầy. Đây là dự báo từ mã, chưa thử ép quá tải.
- **Trần RAM tự động.** `ram_bytes` hiện do người gọi đặt. Chưa tự suy từ RAM trống của máy.
- **Gỡ kernel CUDA khi đóng phiên.** Cần lớp CUDA trả mã mô-đun.
- **Card AMD/Intel.** Chưa thử phần hỏi bộ nhớ trống của Vulkan trên card khác NVIDIA.

## Tự chọn bộ xử lý hay card (backend "auto", 2026-12-14)

- Dùng: `rust_core.run(..., backend="auto")`, Go `core.Auto`, Node `backend: "auto"`. Mã ở `rust/src/auto.rs`.
- Lõi nhớ thời gian đã đo theo từng chương trình và cỡ việc (số luồng, tổng cỡ mảng), chọn bên nhanh hơn; cứ 16 lần thử lại bên kia nếu dự đoán không chậm quá 4 lần. Lần chạy đầu trên card (gồm biên dịch) không tính.
- Chương trình mà thứ tự luồng ảnh hưởng kết quả (ghi ô của luồng khác, atomic, bộ nhớ dùng chung) không đổi qua lại: luôn lên card nếu có.
- Card hết bộ nhớ trước khi chạy thì tính bằng bộ xử lý.
- Giới hạn: lịch sử mất khi tiến trình tắt; `synbit-server` và các phiên giữ dữ liệu không dùng auto; chưa chia việc cho nhiều card (máy thử chỉ có một).

## Giới hạn bộ nhớ của phiên CUDA (2026-12-14)

Phiên từ chối cấp phát nếu sau đó card còn trống dưới 1/16 tổng bộ nhớ (báo `not enough card memory`), để chương trình khác còn chỗ và Windows không lặng lẽ đẩy sang bộ nhớ máy. Phiên vẫn dùng tiếp được.

## NaN giống nhau (2026-12-14)

Kết quả NaN của + − × ÷ là `7fffffff` trên CPU, `cpu_ref`, CUDA, Vulkan. SQRT vẫn `7fc00000`. Chưa đo card AMD/Intel.

## Phiên CUDA giữ lại vùng nhớ tạm của phép bảng (2026-12-14)

- **Vấn đề.** Mỗi lần sắp xếp/gom nhóm/ghép bảng trong lõi Rust cấp rồi trả vài mảng tạm trên card; riêng việc đó mất 1–8 ms (4 mảng, 1M–16M số).
- **Cách làm.** Phiên giữ lại mảng tạm (chỉ mảng nội bộ, người gọi không đặt tên tới được), dùng lại khi đúng cỡ. Giữ tối đa 128 MiB và 64 mảng mỗi phiên, mảng cũ nhất bị trả trước; thiếu chỗ thì trả hết rồi mới báo lỗi; đóng phiên là trả hết. Mảng tạm luôn được ghi trước khi đọc nên kết quả không đổi (`tests/test_native_tables.py::test_kept_scratch_memory_never_shows_in_a_result`). Mã: `rust/src/gpu/session.rs`.
- **Đánh đổi.** Sau một phép bảng lớn, phiên còn giữ tới 128 MiB trên card đến khi đóng; `usage`/trần của phiên không tính riêng phần này.
- **Số đo** (`python experiments/interop_card/sort_gap.py`, 40 lượt, hạt giống 2026, RTX 4070/610.88, CPU máy còn bận ~38%; lõi cũ chạy bằng `SYNBIT_CORE_LIBRARY`), ms, cũ → mới:

| Số hàng (u32) | sort | argsort |
|---|---|---|
| 1M | 8,0 → 5,0–6,2 | 7,8 → 4,6–5,0 |
| 4M | 18,6 → 13,3–14,4 | 22,6 → 14,1–15,2 |
| 16M | 81 → 80–100 | 84 → 76–79 |

Ở 16M các mảng tạm vượt 128 MiB nên gần như không lợi; hai lần đo sort 16M lệch nhau 20 ms, không kết luận được. Đường Vulkan và CPU không đổi.

## Gọi đơn lẻ giữ lại vùng nhớ kết quả (2026-12-16)

- Khi người gọi bỏ một mảng kết quả từ 1 MiB trở lên của lần chạy trên card CUDA, SynBit giữ vùng RAM đó cho lần sau, tối đa `SYNBIT_RESULT_MB` (mặc định 128) MiB; đặt 0 để tắt. Mảng người gọi còn giữ không bao giờ bị dùng lại.
- Đánh đổi: chương trình có thể chiếm thêm tới 128 MiB RAM sau khi dùng xong. Số đo và cách đo: `results/bandwidth.md`, `tests/test_result_pool.py`.

## Card nghỉ rồi chạy chậm (chưa làm)

Đo 2026-12-14 (RTX 4070, card đang bị việc khác chiếm 93–99% nên chỉ tham khảo): việc nặng 1M luồng trung vị 5,5 ms khi chạy liền, 10 ms sau khi nghỉ 2 s; việc nhỏ không đổi đáng kể. Chưa thêm chế độ giữ card thức: tốn điện và chưa đo được lúc card rảnh.

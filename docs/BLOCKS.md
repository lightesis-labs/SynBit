# Bộ mảnh ghép: lọc, biến đổi, gộp, cộng dồn, sắp xếp, gom nhóm, ghép bảng

Mã: `synbit/blocks.py` (lọc/biến đổi/gộp/cộng dồn), `synbit/tables.py` (sắp xếp, gom nhóm, ghép bảng). Kiểm tra: `tests/test_blocks.py`, `tests/test_tables.py`. Đo: `bench/blocks_bench.py` → `results/blocks_bench_{1,2,3}.json`; `bench/tables_bench.py` → `results/tables_bench.json`.

## Ý tưởng

Thay vì viết vòng `for`/`while` kiểu CPU, người viết (hoặc AI) nối các mảnh ghép:

```python
from synbit.blocks import Flow
Flow("f32").filter("x > 0.0").map("x * x").reduce(data, "add", backend="vulkan")
```

- `map(biểu_thức, to=kiểu)`: đổi giá trị từng phần tử. `to` ghi kiểu mới khi kiểu đổi (`"i32"`, `"u32"`, `"f32"`).
- `filter(điều_kiện)`: chỉ giữ phần tử thỏa điều kiện.
- Mảnh cuối (bắt buộc một): `reduce` (gộp thành một số: `add`, `min`, `max`), `count` (đếm phần tử còn lại), `scan` (cộng dồn / min dồn / max dồn, có hoặc không tính phần tử hiện tại), `collect` (lấy ra các giá trị còn lại, giữ nguyên thứ tự).
- Biểu thức chỉ được dùng `x` (giá trị hiện tại), `i` (vị trí trong mảng đầu vào), số, phép toán, so sánh, `and/or/not`, và `i32() u32() f32() min() max()`. Không truy cập mảng, không gọi gì khác: điều này được kiểm tra trước khi dịch, lỗi trả về lý do rõ ràng.

Các bước `map`/`filter` liền nhau được **gộp vào chính kernel của mảnh cuối**: mảng đầu vào chỉ đọc một lần, không ghi mảng trung gian. Mảnh cuối chỉ cần thêm vài lần chạy ngắn trên mảng nhỏ.

Mảnh ghép sinh ra các kernel Synbit bình thường (định dạng chương trình v2, không thêm lệnh mới), nên chạy được ở cả 4 nơi: tham chiếu Python (`"ref"`), CPU Rust (`"cpu"`), CUDA (`"gpu"`), Vulkan (`"vulkan"`). Toàn bộ kế hoạch (kernel nào, mảng nào, chạy bao nhiêu luồng) được quyết định chỉ từ độ dài dữ liệu, trước khi đọc dữ liệu.

## Tự giữ dữ liệu trên card và tự gộp các lời gọi rời

Người dùng không phải làm gì thêm. Với `"gpu"` (CUDA) và `"vulkan"`:

```python
from synbit.blocks import Flow
kept = Flow("f32").filter("x > 0.0").collect(data, backend="vulkan")   # chưa chạy, chưa chép về
squares = Flow("f32").map("x * x").collect(kept)                       # gộp vào bước trước
total = Flow("f32").reduce(squares)                                    # reduce/count trả số ngay
print(squares[:5], squares + 1)                                        # đọc giá trị thì mới chạy và chép về
```

- `scan` và `collect` trả `DeviceArray` nằm trên card. Chỉ chép về khi đọc: `np.asarray`, chỉ số, vòng lặp, phép tính, `.get()`. Đưa tiếp vào mảnh ghép thì không chép.
- `collect` được **hoãn**: khi mảnh ghép sau nhận nó làm đầu vào, hai chuỗi bước được gộp thành một kernel, nhưng **chỉ khi kết quả không lệch một bit nào**:
  - bước trước chỉ có `map`: luôn gộp được (vị trí và thứ tự gộp giữ nguyên);
  - bước trước có `filter`: gộp được với `count`, `collect`, `reduce` ra số nguyên; không gộp nếu bước sau dùng `i`, là `scan`, hoặc `reduce` ra số thực (thứ tự cộng sẽ khác). Khi đó chạy bước trước trên card rồi mới chạy bước sau.
  - gộp tối đa 8 bước `map`/`filter` (`_FUSE_STAGES`); dài hơn thì chạy thành từng đoạn, để vòng lặp gọi nhiều lần không sinh mỗi vòng một kernel mới cho driver dựng. Gộp xong mà kernel quá lớn để dựng cũng tách làm hai.
- Dữ liệu đầu vào được chép lên card **ngay lúc gọi**, nên sửa mảng NumPy sau đó không làm đổi kết quả đang hoãn. Không nhớ đệm theo đối tượng.
- Biểu thức sai báo lỗi ngay ở lời gọi viết nó; lỗi của card (ví dụ hết bộ nhớ) hiện ra lúc đọc, sau đó đọc lại vẫn được.
- Bộ nhớ card tự trả khi không còn ai giữ tham chiếu; `free()` hoặc `with` trả sớm. `put(data, backend)` để gửi một đầu vào đúng một lần khi dùng lại nhiều lần.
- Một kết quả hoãn dùng hai lần thì có thể được tính lại hai lần (gộp vào từng nơi dùng).
- `"ref"` và `"cpu"` vẫn chạy ngay và trả mảng NumPy, làm chuẩn để đối chiếu.
- Mảnh ghép đang gọi các phần nội bộ (`_Device`, `_VulkanDevice`, `_program_hash`) của `synbit/agent.py`.

## Thứ tự tính cố định và cách so số thực

- `reduce`: T = min(n, threads) "thợ" (mặc định 65536). Thợ w gộp các phần tử w, w+T, w+2T… theo thứ tự tăng, bắt đầu từ giá trị trung tính (0, +∞, −∞, số lớn/nhỏ nhất). Thợ cạnh nhau đọc ô nhớ cạnh nhau. Sau đó gộp từng nhóm `fan` (mặc định 32) kết quả từ trái sang phải, lặp tới khi còn một số.
- `scan`: chia mảng thành khúc `chunk` phần tử (mặc định 8). Tổng mỗi khúc gộp từ giá trị trung tính; các tổng này được cộng dồn "không tính chính nó" theo đúng cách này (đệ quy); phần tử i = độ lệch của khúc gộp lần lượt với các phần tử trong khúc tới i. Tổng công việc tỉ lệ n (cách cũ Hillis–Steele tốn n·log n).
- `collect` có lọc: kernel 1 ghi cờ giữ/bỏ; cộng dồn các cờ cho mỗi phần tử được giữ vị trí của nó; kernel cuối chép giá trị vào đúng chỗ. Không dùng cộng nguyên tử (atomic) nên thứ tự đầu ra giống đầu vào và kết quả lặp lại được.
- `min`/`max` dùng đúng luật của tầng agent: `if y < x: x = y` (max: `>`), nên NaN không bao giờ thay một giá trị.
- `reduce` min/max khi không còn phần tử nào trả `None`. Kết quả trùng giá trị trung tính (ví dụ +∞ thật) không bị nhầm: khi đó mới chạy thêm `count` để phân biệt.

Kết quả NaN có thể mang mẫu bit khác nhau tùy phép tính và nơi chạy. Chẳng hạn kết quả trên card có thể là `0x7fffffff`, còn CPU có thể cho `0x7fc00000` hoặc `0xffc00000`. Khi đối chiếu, kiểm tra hai kết quả đều là NaN.

Các bài kiểm tra đối chiếu bốn nơi chạy với mô hình Python thực hiện cùng thứ tự tính. Các trường hợp có số thực, số nguyên tràn số, độ dài lẻ, nhiều tầng gộp, NaN, mảng rỗng và lọc hết.

## Sắp xếp, gom nhóm, ghép bảng (`synbit/tables.py`)

```python
from synbit.tables import argsort, sort, take, group_by, join
order = argsort(keys, backend="gpu")                 # vị trí theo thứ tự tăng; take(cot, order) xếp lại hàng
groups = group_by(keys, values, ("add", "max"), backend="gpu")   # {"key", "count", "add", "max"}
left_rows, right_rows = join(orders_customer, customer_id, "left", backend="gpu")
names = take(customer_score, right_rows, fill=-1.0)  # hàng không khớp nhận giá trị fill
```

- Đầu vào là mảng một chiều `i32`, `u32`, `f32` (NumPy hoặc mảng đã nằm trên card). Trên card, kết quả ở lại trên card và đưa thẳng vào mảnh ghép khác được.
- Thứ tự khóa theo giá trị số. Với số thực: `-0.0` bằng `0.0`; NaN đứng cuối (cả khi xếp giảm) và gom thành một nhóm; khi ghép bảng NaN không khớp với gì (giống phép so sánh).
- Sắp xếp **ổn định**: khóa bằng nhau giữ thứ tự đầu vào (kể cả khi `descending=True`). Xếp theo nhiều cột: xếp theo cột phụ trước, rồi `take` cột chính theo thứ tự đó và `argsort` tiếp.
- `group_by`: mỗi khóa một hàng, theo thứ tự khóa; cột `key` là giá trị của hàng đầu tiên trong nhóm. Tổng số thực được cộng theo một thứ tự cố định nên giống từng bit ở mọi nơi.
- `join`: trả hai cột số hàng, theo thứ tự bảng trái; nhiều hàng phải khớp một hàng trái thì theo thứ tự bảng phải. `how="left"` giữ hàng trái không khớp, số hàng phải là `-1`. Kết quả từ 2^30 hàng trở lên bị từ chối (số hàng phải vừa số nguyên 32 bit).
- `take` với số hàng ngoài mảng là lỗi chạy của kernel.

Cách làm trên bốn nơi chạy:
- Sắp xếp kiểu "đếm theo chữ số" (radix): khóa được đổi thành số không dấu có cùng thứ tự; 4 lượt, mỗi lượt 8 bit: mỗi luồng đếm khúc của mình, cộng dồn bảng đếm, rồi ghi từng phần tử vào chỗ mới theo đúng thứ tự. Mỗi luồng xử lý 256–4096 phần tử (khoảng 4096 luồng khi mảng lớn).
- Bảng băm: mỗi vòng dò ô trên một trạng thái cố định của bảng. Sau đó các hàng tranh ô trống để chọn số dòng nhỏ nhất rồi mới chốt. Khóa trùng vì vậy vào cùng một nhóm dù nhiều hàng chạy đồng thời.
- Gom nhóm: dùng bảng băm để lấy khóa khác nhau, đếm và gộp số nguyên, rồi chỉ sắp xếp các khóa kết quả. Khi gộp số thực hoặc dữ liệu vượt cỡ bảng băm, sắp xếp và cộng dồn từ đầu từng nhóm để giữ thứ tự tính.
- Ghép bảng: dùng bảng băm với bảng phải có khóa duy nhất. Khi bảng phải có khóa trùng hoặc quá lớn, sắp xếp bảng phải rồi tìm đoạn khớp cho từng hàng trái để trả đủ kết quả theo thứ tự.

### Số đo trước khi dùng bảng băm

Xem [đối chiếu hiện tại với Python, NumPy và DuckDB](../results/hashmap.md) để biết chi phí chép dữ liệu và ngưỡng có lợi. Số lịch sử dưới đây đo trên RTX 4070, driver 610.88, trung vị 7 lời gọi, khóa `i32` ngẫu nhiên seed 2026.

Dữ liệu đã nằm trên card; thời gian không gồm chép kết quả về. NumPy là `argsort(kind="stable")` và bản gom nhóm/ghép bảng viết bằng NumPy trong `bench/tables_bench.py` (một luồng). Gom nhóm: khoảng n/100 nhóm. Ghép: n hàng với bảng n/16 khóa không trùng.

| Số phần tử | Việc | NumPy | CUDA | Vulkan |
|---|---|---|---|---|
| 65.536 | sắp xếp / gom nhóm / ghép | 3,4 / 3,4–4,0 / 2,7–2,9 | 3,9–4,9 / 5,0–8,8 / 5,2–6,2 | 30–40 / 65–90 / 44–61 |
| 1.048.576 | sắp xếp / gom nhóm / ghép | 82–85 / 80–96 / 200–290 | 16–45 / 19–134 / 22–82 | 120–1090 / 290–1050 / 195–400 |
| 16.777.216 | sắp xếp / gom nhóm / ghép | 4950–5460 / 5500–8000 / 5570–6160 | 82–105 / 100–117 / 55–98 | 220–410 / 660–720 / 450–600 |

**Thử chữ số 11 bit (3 lượt thay vì 4), 2026-12-13, trung vị, RTX 4070:** không đáng đổi. Ở 65.536 phần tử Vulkan chỉ nhỉnh ~10% (4,5 -> 3,9 ms); ở 1 triệu trở lên thua rõ (CUDA 4,7 -> 6,5-9 ms ở 1 triệu; 16,7 triệu 79 -> 115 ms; Vulkan 173 -> 304 ms) vì bảng đếm to gấp 8 lần. 16 bit còn tệ hơn (16,7 triệu: 303 ms). Giữ 8 bit.

**Gộp lệnh gửi card Vulkan (2026-12-13).** Trước đó mỗi kernel Vulkan tự gửi và chờ xong (~0,15 ms; một lần sắp xếp 65 nghìn phần tử gửi 29 lệnh). Nay `run` có cờ `defer`: Rust ghi các lệnh vào một command buffer, gửi và chờ một lần ở lệnh `flush` (Python gọi ở `check()`), hoặc khi đọc/ghi/xóa buffer bằng `download`, `upload`, giải phóng bộ nhớ thật, đủ 128 lệnh. Bộ tham số của từng lệnh nằm ở một vòng đệm (mỗi ô 256 byte, bind bằng offset) thay vì một buffer dùng chung; trạng thái lỗi xóa một lần đầu lô và giữ nguyên khi có lệnh lỗi, nên lỗi ra ở `check()`/đọc kết quả chứ không ở đúng lời gọi. Python không gửi lại chương trình khi thiết bị đã dựng kernel (khóa đã gặp; nếu thiết bị quên, nó báo `unknown kernel` và Python gửi lại).
Kết quả (trung vị 7, `python bench/tables_bench.py 7`, ms; trước -> sau): Vulkan 65.536 sắp xếp 4,5 -> 1,7, gom nhóm 9,6 -> 3,0, ghép 5,5 -> 2,6; 1.048.576: 85 -> 8,0, 122 -> 22, 95 -> 23; 16.777.216 sắp xếp 203 -> 171. Vulkan nay nhanh hơn CUDA ở 4 nghìn - 1 triệu phần tử (CUDA vẫn gửi từng kernel, ~0,08 ms/lệnh), CUDA thắng ở 16,7 triệu (83 ms so 171 ms). Không đổi hành vi: bộ kiểm tra đầy đủ ra cùng 12 lỗi NVRTC như trước, 36/36 test bảng và mảnh ghép đạt.
Chỉ `blocks`/`tables` dùng `defer`; `agent.py`/lượng tử vẫn gọi `run` đồng bộ (không đổi).

Khoảng ghi ba lượt đo; card và máy có lúc bị phiên khác dùng (khoảng rộng ở cỡ 1 triệu là do vậy).

**Sau khi gộp lệnh gửi card (2026-12-13, trung vị 5, `python bench/tables_bench.py 5`, cùng máy; kết quả `results/tables_bench.json`).** Vulkan nhanh hơn nhiều ở cỡ nhỏ vì không còn xin/trả vùng nhớ mỗi lệnh: 65.536 phần tử sắp xếp / gom nhóm / ghép = 4,5 / 9,6 / 5,5 ms (trước 30–40 / 65–90 / 44–61). CUDA 65.536: 2,7 / 3,4 / 3,0 ms. Ở 4.096–16.384 phần tử NumPy vẫn nhanh nhất (0,1–0,8 ms) nên dữ liệu nhỏ được tính ngay trên máy (`HOST_ROWS`); card chỉ thắng từ khoảng 65 nghìn (sắp xếp) đến 262 nghìn (gom/ghép). Cỡ 1 triệu dao động mạnh vì máy bị phiên khác dùng.

Rút ra:
- Mảng lớn: CUDA nhanh hơn NumPy khoảng 50–100 lần. Mảng nhỏ (65.536 trở xuống) thì NumPy bằng hoặc nhanh hơn.
- Vulkan chậm hơn CUDA 3–15 lần ở các phép này vì mỗi lần chạy kernel tốn cố định khoảng 0,6–0,8 ms (gửi lệnh rồi chờ; đo với kernel 1 luồng ở cỡ 1 triệu), và một lần sắp xếp chạy vài chục kernel. Hướng sửa: gửi nhiều lần chạy trong một lệnh ở `rust/src/vulkan.rs`. Chưa làm.
- Đã thử: chữ số 4 bit (8 lượt) thua 8 bit ở mảng lớn (CUDA 16M: 106–180 ms so 77–190 ms tùy số phần tử mỗi luồng); 256 phần tử mỗi luồng ở 16M chậm gấp 2 so với 4096; 8192–16384 lại chậm dần trên CUDA. Cấp lại bộ đệm cho mỗi lượt cộng dồn làm Vulkan tốn thời gian cấp/trả bộ nhớ, nên bộ đệm được giữ suốt một lời gọi.

## Đo trên RTX 4070 (16.777.216 số thực, 3 lần chạy, mỗi lần trung vị 20 lần lặp)

Lệnh: `PYTHONPATH=. python bench/blocks_bench.py 16777216 20 <số lần>`. Số Vulkan là thời gian GPU tự đo (ổn định); số CUDA đo từ phía máy chủ nên gồm cả chi phí mỗi lần gọi và bị nhiễu khi phiên khác dùng card (lúc đo có phiên khác chạy kiểm tra GPU).

| Việc | Số lần chạy kernel | Vulkan (ms) | CUDA (ms) |
|---|---|---|---|
| lọc + bình phương + cộng, **gộp bước** | 5 | 0,16–0,20 | 0,43–2,4 |
| cùng việc, **không gộp** (lấy ra rồi cộng) | 11 + 5 | 2,50–3,12 | 4,0–6,1 |
| cộng 16M số, 65536 thợ | 5 | 0,16–0,20 | 1,1–1,5 |
| cộng 16M số, 262144 thợ | 5 | 0,15–0,18 | 0,95–1,3 |
| cộng 16M số, 16384 thợ | 4 | 0,31–0,34 | 1,0–1,4 |
| cộng kiểu cây từng đôi (tầng agent cũ) | 24 | 0,38–0,39 | 5,3–24 |
| cộng dồn, khúc 4 | 23 | 0,74–0,78 | 5,3–6,5 |
| cộng dồn, khúc 8 (mặc định) | 15 | 0,95 (một lần 2,2) | 4,5–4,9 |
| cộng dồn, khúc 16 | 11 | 1,01–1,18 | 4,1–15,5 |
| cộng dồn, khúc 32 | 9 | 1,71–1,73 | 4,9–17 |
| cộng dồn, khúc 128 | 7 | 1,63–1,82 | 4,6–10 |
| cộng dồn Hillis–Steele (tầng agent cũ) | 24 | 8,4–16,1 | 16,0–16,8 |
| NumPy trên CPU: cộng dồn / lọc+bình phương+cộng | – | 119–161 / 259–392 | |

Rút ra:
- Gộp bước nhanh hơn ~13–16 lần (Vulkan) vì không ghi rồi đọc lại mảng trung gian.
- Cộng dồn mới nhanh hơn cách cũ ~9–17 lần (Vulkan). Khúc nhỏ (4–8) tốt hơn khúc lớn: mỗi luồng đọc liền nhau một đoạn dài làm các luồng cạnh nhau đọc cách xa nhau.
- Với CUDA, mỗi lần chạy kernel qua `Runner` tốn thêm ~0,1–0,2 ms phía máy chủ (gửi bảng mảng, độ dài, tham số mỗi lần). Chuỗi nhiều kernel nên dùng Vulkan, hoặc sau này giữ sẵn bảng tham số cho từng bước. Chưa làm.

## Thời gian cả lời gọi (tính cả chuẩn bị và chép dữ liệu)

Bảng trên chỉ tính kernel chạy. Đo cả lời gọi cho lọc + bình phương + cộng (`bench/blocks_e2e.py`, `results/blocks_e2e.json`, RTX 4070, ms). "Giữ sẵn" = mảng đã `put()` lên card. Hai lượt đo (trung vị 3 và 7 lần) trên máy đang có phiên khác dùng, nên ghi cả khoảng:

| Số phần tử | NumPy | CUDA | CUDA giữ sẵn | Vulkan | Vulkan giữ sẵn | CPU Rust |
|---|---|---|---|---|---|---|
| 4.096 | 0,01–0,02 | 0,55–0,87 | 0,34–0,41 | 5–6 | 4–9 | 2,5–2,7 |
| 1.048.576 | 7,4–7,5 | 2,6–2,7 | 1,4–1,9 | 7–12 | 13–49 | 450–590 |
| 16.777.216 | 225–240 | 37–47 | 1,0–1,5 | 47–88 | 7–31 | (không đo) |

Chuỗi hai bước (nhân đôi → cộng dồn → lấy lớn nhất), 16.777.216 phần tử:

| | Mảng thường | Giữ sẵn |
|---|---|---|
| CUDA | 83–140 | 9–22 |
| Vulkan | 1.300–1.480 | 65–160 |

Trước khi có phần này (mỗi lời gọi chép dữ liệu lên rồi bỏ, Vulkan mở lại thiết bị mỗi lần): CUDA 0,79 / 3,6 / 58 ms, Vulkan 43 / 69 / 435 ms cho ba cỡ trên.

Đo lại 2026-12-12 sau khi Vulkan được sửa (tái dùng mảng ra, đọc về bằng bộ nhớ có đệm; trung vị 7, card bận khoảng 30% do phiên khác; đây là lượt có trong `results/blocks_e2e.json`):

| Số phần tử | NumPy | CUDA | CUDA giữ sẵn | Vulkan | Vulkan giữ sẵn | Chuỗi hai bước Vulkan (thường / giữ sẵn) |
|---|---|---|---|---|---|---|
| 4.096 | 0,01 | 0,72 | 0,32 | 4,2 | 4,2 | 17,6 / 13,3 |
| 1.048.576 | 6,0 | 2,1 | 1,6 | 8,1 | 16 | 80 / 74 |
| 16.777.216 | 214 | 49 | 4,2 | 60 | 24 | 199 / 115 |

So với bảng cũ, chuỗi hai bước Vulkan ở 16M giảm từ 1.300–1.480 còn khoảng 200 ms; lọc+bình phương+cộng gần như không đổi.

Rút ra:
- Dữ liệu lớn dùng lại nhiều lần: giữ sẵn trên CUDA nhanh hơn chép mỗi lần khoảng 10–30 lần.
- Dữ liệu nhỏ (4.096) vẫn thua NumPy: chi phí gọi card (~0,3 ms CUDA, vài ms Vulkan) lớn hơn việc tính.
- Vulkan còn chậm hơn CUDA chủ yếu vì chi phí cố định mỗi lần chạy kernel (xem phần sắp xếp ở trên).
- Cấp mảng kết quả trung gian không chép dữ liệu (op `alloc` của `vulkan_resident`).
- CPU Rust: chạy một luồng và truyền mảng dạng JSON, nên chậm; chỉ dùng để đối chiếu.

### Hai lời gọi rời: chép về giữa chừng so với để trên card

Cột "chép về" là cách cũ (kết quả bước đầu về máy rồi gửi lại). Đo ngày 2026-12-12, RTX 4070, ms (trung vị, lúc máy tương đối rảnh):

| Đường | Số phần tử | Bước đầu | Chép về | Để trên card |
|---|---|---|---|---|
| CUDA | 1.048.576 | `map` (gộp được) | 5,3–7,1 | 1,7–2,0 |
| CUDA | 1.048.576 | `filter` rồi cộng số thực | 5,5–6,2 | 4,4–4,8 |
| CUDA | 16.777.216 | `map` | 63–109 | 18–20 |
| CUDA | 16.777.216 | `filter` rồi cộng số thực | 50 | 30 |
| Vulkan | 16.777.216 | `map` | 94 | 30 |

Trường hợp gộp được nhanh bằng viết liền một chuỗi. Số Vulkan dao động rất mạnh khi phiên khác đang dùng card (cùng một phép đo có lúc gấp 10 lần), nên chỉ ghi dòng ổn định. `bench/blocks_e2e.py` in các cột `*_split` / `*_copied` tương ứng; `results/blocks_e2e.json` là lượt chạy gần nhất (nhiễu).

## Đọc dữ liệu lớn theo khối

Khi dữ liệu dùng lại nhiều lần và vừa bộ nhớ card, dùng `put` một lần như trên. Khi dữ liệu quá lớn, `synbit.streaming` có thể đọc từng phần của mảng một chiều hoặc tệp `.npy`. Mỗi khối mặc định chứa 4.194.304 số, tức 16 MiB.

```mermaid
flowchart TD
    A["Tệp hoặc mảng"] --> B{"Cách đọc"}
    B -->|"Tệp nhiều khối, CUDA"| C["Đọc vào RAM được ghim, luân phiên hai vùng trên card"]
    B -->|"Mảng hoặc nơi chạy khác"| D["Dùng mảng sẵn có hoặc đọc trước vào RAM"]
    C --> E["Lọc và biến đổi từng khối"]
    D --> E
    E --> F["Gộp số hoặc đếm theo thứ tự"]
    E --> G["Ghi lần lượt các giá trị được giữ"]
```

```python
import numpy as np
from synbit import streaming
from synbit.blocks import Flow

flow = Flow("i32").filter("x > 0").map("x * x")
total = streaming.reduce(flow, "data.npy", backend="gpu")

# Để kết quả lớn trên đĩa. Chỉ phần out[:kept] chứa dữ liệu trả về.
n = np.load("data.npy", mmap_mode="r").size
out = np.lib.format.open_memmap("kept.npy", "w+", np.int32, (n,))
kept = streaming.collect(flow, "data.npy", backend="gpu", out=out)
out.flush()
```

- Truyền đường dẫn tệp nhiều khối với `backend="gpu"` để đọc vào vùng RAM mà hệ điều hành giữ cố định cho card. `FileReader` chép khối kế tiếp lên card trong lúc khối hiện tại được xử lý. Với `backend="vulkan"`, tệp `.npy` nhiều khối (hoặc cột) được đọc thẳng vào vùng gửi lên card; trong lúc card chép khối hiện tại, các luồng đọc trước `ahead` khối kế tiếp vào các vùng gửi khác (tối đa 128 MB đang đọc dở, ít nhất một khối). Tùy chọn `direct=True` yêu cầu bỏ qua bộ đệm của hệ điều hành (CUDA khi `ahead` > 0; Vulkan chỉ trên Windows, nơi khác đọc thường). Mặc định tận dụng bộ đệm vì nhiều tệp được đọc lại: đọc thẳng nhanh hơn khi tệp nguội nhưng chậm hơn khi tệp đã nằm trong bộ đệm (số đo ở `results/chunk_sweep.md`).
- Với mảng trong RAM, CUDA dùng lại vùng chứa đầu vào. Với mảng ánh xạ tệp (`memmap`), chương trình giữ đúng lát cắt và các thay đổi riêng của người gọi. Với tệp trên CPU hoặc bản Python, luồng đọc chép trước tối đa `ahead` khối vào RAM. `ahead=0` tắt đọc trước trên mọi nơi chạy. Trên đường đọc tệp CUDA, mọi giá trị dương đều cho đọc trước một khối.
- `streaming.count` cho số phần tử qua lọc. `reduce` hỗ trợ `add`, `min`, `max`. Tổng số nguyên vẫn tràn theo 32 bit. Khi đối chiếu tổng số thực, giữ cùng `rows` để thứ tự cộng giống nhau và kiểm tra NaN như trên. Chưa hỗ trợ biểu thức dùng vị trí `i` vì mỗi khối sẽ đếm lại từ đầu.
- Nếu không có `out`, `collect` ghép toàn bộ kết quả trong RAM. Nếu có, dùng mảng ghi được, đúng kiểu đầu ra, tách khỏi đầu vào. Nếu hết chỗ giữa chừng thì báo lỗi và phần đã ghi vẫn còn.

### Chi phí lấy dữ liệu trên RTX 4070

Ngày 13/12/2026, chạy hai lượt `.venv\Scripts\python -m bench.flow_stream` trên 67.108.881 số nguyên, lọc số dương rồi cộng bình phương. Mỗi lượt lấy trung vị 7 lần sau một lần làm nóng, đổi thứ tự đo mỗi vòng. Số thô ở [kết quả đo](../results/flow_stream.json).

| Dữ liệu đầu vào | Lượt 1 (ms) | Lượt 2 (ms) |
|---|---:|---:|
| Đã trên card, không tính lần chép đầu | 1,51 | 2,33 |
| Có sẵn trong RAM, gửi từng khối | 166,61 | 210,57 |
| Tệp, đọc rồi mới tính từng khối | 315,33 | 295,44 |
| Tệp ánh xạ, đọc trước vào RAM | 242,91 | 235,32 |
| Tệp, hai vùng trên card, dùng bộ đệm hệ điều hành | 250,49 | 155,77 |
| Tệp, hai vùng trên card, yêu cầu bỏ qua bộ đệm | 168,71 | 157,80 |

Máy đang chạy nhiều việc. Riêng cách đọc tuần tự dao động từ 104 đến 990 ms. Hai lượt đều cho thời gian đọc tệp thấp hơn với hai vùng trên card. Thứ tự giữa cách dùng và cách bỏ qua bộ đệm thay đổi giữa hai lượt. Tệp vừa ghi nên phép đo phản ánh cả tác động của bộ đệm hệ điều hành. Kiểm tra bằng `.venv\Scripts\python -m unittest tests.test_streaming tests.test_flow_stream tests.test_fileio`.

## Nhiều luồng cùng chạy trên một card CUDA

Mỗi lần chạy `Flow` (`reduce`, `scan`, `collect`, đọc kết quả hoãn) lấy một làn riêng trên card: một hàng đợi CUDA, khối đối số và vùng nhớ dự trữ của làn đó. Hai luồng Python gọi cùng lúc không còn chờ nhau xong hẳn mới chạy; card trộn việc của hai làn. Kết quả vẫn đúng từng bit như tham chiếu (`tests/test_overlap.py`, kể cả khi một luồng gặp lỗi chạy).

- Chạy lồng nhau trong cùng một luồng dùng lại làn đang có.
- Mỗi làn giữ lại vùng nhớ đã dùng (tối đa 64 MiB), vì giải phóng vùng nhớ làm card chờ mọi làn.
- `put`, `get` và các phép bảng (`synbit/tables.py`) vẫn dùng hàng đợi mặc định dưới khóa thiết bị.
- Vulkan không chạy chồng: vẫn lần lượt, mỗi lần một luồng. Đã đo thử cho mỗi luồng một phiên riêng: phần lớn chỉ lợi 0–25% (số đo dao động mạnh) mà mảng giữ sẵn (`put`) không dùng chung được giữa các phiên, nên không làm (số đo ở `docs/PAPER_NOTES.md`).
- Đo: 4 luồng nhanh hơn một khóa khoảng 30–70% ở 10 nghìn đến 4 triệu số; một luồng không đổi. Chi tiết, kể cả phần không có lợi, nằm trong `docs/PAPER_NOTES.md`.

### Gọi không chờ (`synbit/aio.py`)

```python
from synbit import aio
total = await aio.run(flow.reduce, data, "add", backend="gpu")           # chờ mà vòng lặp vẫn chạy
a, b = await aio.gather((f1.reduce, data, "add", "gpu"), (f2.reduce, data, "max", "gpu"))
future = aio.submit(flow.reduce, data, "add", "gpu")                      # Future của thư viện chuẩn
```

Việc chạy trên một nhóm luồng dùng chung (đổi cỡ bằng `aio.pool(số)` trước lần gọi đầu), nên máy chủ `asyncio` không đứng chờ card. Dùng được với mọi hàm (mảnh ghép, `Session`, phép bảng). Việc đang xếp hàng huỷ được; việc đã chạy thì chạy hết rồi bỏ kết quả. Lỗi được ném ở chỗ `await`. Gộp nhiều việc nhỏ không làm tổng thời gian ngắn đi (số đo trong `docs/PAPER_NOTES.md`).

## Giới hạn hiện tại

- Kết quả còn hoãn giữ cả mảng đầu vào trên card cho tới khi được đọc hoặc bị bỏ.
- `Flow` có một mảng đầu vào; biểu thức không đọc mảng khác (chưa có zip hai mảng trong một kernel).
- `tables` nhận khóa một cột 32 bit; khóa nhiều cột phải xếp nối tiếp (xem trên), gom/ghép theo nhiều cột chưa có sẵn.
- `tables` chạy ngay (không hoãn, không gộp với bước `map`/`filter`); `"cpu"` và `"ref"` chỉ để đối chiếu vì rất chậm.
- `scan` sau `filter` bị từ chối (chưa định nghĩa): hãy `collect` trước.
- Mảnh ghép không tự sinh lỗi chạy (không truy cập mảng trong biểu thức; vòng lặp mỗi luồng ≤ n/T vòng), nên kiểm tra lỗi chạy/ảnh hỏng vẫn thuộc các bộ kiểm tra chung của trình dịch và các nơi chạy.
- `count` chạy lại các bước tới bộ lọc cuối cùng (vì bộ lọc sau có thể xét giá trị đã biến đổi).

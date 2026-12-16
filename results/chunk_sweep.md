# Cỡ khúc khi đọc cột từ tệp

Ngày đo: 2026-12-15, RTX 4070, Windows 11, đọc thẳng đĩa (tệp nằm trong bộ đệm hệ điều hành), 7 lần đo lấy số giữa, kết quả luôn bằng kết quả chuẩn.
Lệnh: `PYTHONIOENCODING=utf-8 .venv-duel\Scripts\python bench\chunk_sweep.py` (mã: `bench/chunk_sweep.py`; in cả bảng quét 64K–16M dòng mỗi khúc).
Bài nhẹ = lọc + bình phương; bài nặng = lọc + 24 phép nhân-cộng.

## Quét cỡ khúc (ms, cột 67 triệu dòng)
| Khúc (nghìn dòng) | 64 | 256 | 1024 | 4096 | 16384 |
|---|---|---|---|---|---|
| bài nhẹ | 1357 | 307 | 119 | 80 | 71 |
| bài nặng | 3212 | 887 | 322 | 120 | 78 |

Khúc nhỏ trả phí gọi card cố định cho từng khúc; bài nặng (nhiều phép nối) trả phí này nhiều hơn nên đòi khúc lớn hơn. Lớn hơn thì tốt hơn đến khi chạm bằng cả cột hoặc khoảng 16 triệu dòng (64 MiB).

## `rows="auto"` so với mặc định 4M dòng
| Cột | Bài nhẹ | Bài nặng |
|---|---|---|
| 1 triệu dòng | 1,09× | 1,22× |
| 4 triệu | 1,01× | 1,16× |
| 16 triệu | 0,98× | 1,18× |
| 67 triệu | 1,06× | 1,41× |

(nhanh hơn bao nhiêu lần; 0,98 là nằm trong nhiễu). Chênh lệch giữa các lần chạy có thể vài chục phần trăm.

## Cách chọn và vì sao
- `rows="auto"`: cả cột là một khúc nếu ≤ 16 triệu dòng (`AUTO_ROWS`), nếu lớn hơn thì khúc 16 triệu dòng. Chỉ phụ thuộc độ dài cột.
- **Cố ý không chọn theo thời gian đo lúc chạy**: tổng số thực (f32 `add`) phụ thuộc cỡ khúc, nên đổi cỡ khúc theo tải sẽ làm bit kết quả khác nhau giữa các lần chạy. Cỡ khúc phải là hàm xác định của dữ liệu.
- Mặc định vẫn 4M dòng vì đổi mặc định sẽ đổi bit của f32 `add` đang có; `"auto"` là lựa chọn của người dùng.
- Giới hạn: 16 triệu dòng là hằng đo trên card này (cần card chứa vài khúc 64 MiB); chưa đo trên card nhỏ hơn hay Vulkan; chưa chọn theo bộ nhớ trống của card.

## Vulkan so với CUDA (2026-12-16)

Lệnh: `.venv-duel/Scripts/python bench/chunk_vulkan.py` (đọc cột từ tệp, số giữa 7 lần, cùng máy RTX 4070; bài nhẹ `x + 1`, bài nặng có lọc và nhân).

| Cỡ | Bài | Vulkan: auto / mặc định 4M | CUDA: auto / mặc định 4M |
|---|---|---|---|
| 16M dòng | nhẹ | 44 / 56 ms (1,26×) | 30 / 28 ms (0,94×) |
| 16M dòng | nặng | 41 / 52 ms (1,26×) | 26 / 30 ms (1,12×) |
| 64M dòng | nhẹ | 261 / 226 ms (0,87×) | 92 / 109 ms (1,19×) |
| 64M dòng | nặng | 261 / 257 ms (0,98×) | 93 / 134 ms (1,44×) |

- Kết quả hai cách luôn bằng nhau (đã kiểm).

### Vì sao Vulkan không hưởng lợi ở 64M dòng (2026-12-16)

- **Nguyên nhân chính: trên Vulkan gần như toàn bộ thời gian là CPU chép byte, tỉ lệ với số byte, không với số khúc.** Đo từng lệnh (`bench/vulkan_steps.py`): với 64M dòng, lệnh gửi lên card (`upload`) chiếm 50–117 ms; chạy kernel, chờ, đọc kết quả cộng lại chỉ 2–5 ms. Gửi trên Vulkan là CPU chép vào bộ đệm trung gian rồi card chép sang, chờ xong mới về (~5 GB/s, `bench/vulkan_upload.py`). Phần còn lại là đọc tệp ánh xạ bộ nhớ vào RAM. Khúc to chỉ bớt được phí cố định mỗi khúc (~1 ms), nên không có gì để lợi. Trên CUDA, tệp được đọc bằng bộ đọc riêng thẳng vào bộ nhớ ghim, đọc đĩa chồng với chép lên card, nên khúc to giảm được số lượt chờ.
- **Phụ: khúc 16M dòng (64 MB) vượt hạn mức giữ lại bộ đệm của Vulkan** (`SPARE_BYTES = 64 MiB` trong `rust/src/vulkan.rs`; cặp 64 MB cộng các bộ đệm nhỏ đã giữ là vượt), nên mỗi khúc phải trả và xin lại vùng nhớ. Gửi 64 MB vào bộ đệm cũ 12–14 ms, xin mới 16–37 ms (càng chậm khi máy thiếu RAM trống). Khúc 4M (16 MB) luôn được dùng lại.
- **Đã thử và bỏ:** cho luồng chia khúc dùng lại một bộ đệm card cho mọi khúc (như nhánh CUDA). Thời gian gửi giảm (124 → 89 ms, khúc 16M, đọc trước 2) nhưng tổng thời gian không đổi (220 so với 218 ms, số giữa 9 lần xen kẽ) vì khi đó phải chờ luồng đọc tệp. Không giữ thay đổi.
- **Đọc trước (ahead) trên Vulkan:** cột 16M dòng, không đọc trước nhanh hơn chút (30–40 ms so với 39–48 ms), vì đọc trước thêm một lần chép nữa trong khi gửi cũng là CPU chép. Ở 64M dòng hai cách ngang nhau trong nhiễu (`bench/vulkan_ahead.py`). Chưa đổi mặc định vì chưa đo tệp nguội (chưa nằm trong bộ nhớ đệm của hệ điều hành), lúc đó đọc trước có thể có lợi.
- **Nhiễu đo:** cùng một bài 64M dòng dao động 120–310 ms giữa các lần chạy trong ngày (máy còn ~5,6 GB RAM trống, phiên khác đang chạy so sánh dùng docker). Cột 16M dòng ổn định (30–45 ms). Các tỉ lệ 0,87–0,98× ở bảng trên nằm trong vùng nhiễu.
- **Hướng sửa:** đọc tệp thẳng vào bộ đệm trung gian của Vulkan. Đã làm, xem mục dưới.
- Bộ đệm cột và `rows="auto"` đã được kiểm thử trên cả CUDA lẫn Vulkan (`tests/test_column_cache.py` nay chạy một lớp kiểm thử cho mỗi card; `test_streaming` đã chạy mọi backend).

### Vulkan đọc tệp thẳng vào vùng gửi lên card (2026-12-16)

- **Làm gì:** khi chia khúc một tệp `.npy` hay một cột (`ColumnRef`) trên Vulkan, phần Rust tự đọc từng khúc từ tệp thẳng vào bộ đệm trung gian (vùng RAM mà card chép lên được), rồi cho card chép lên. Trước đây phải qua hai lần chép bằng CPU: tệp → mảng numpy (luồng đọc trước), rồi mảng → bộ đệm trung gian. Một mã số bộ đệm được dùng lại cho mọi khúc. Mã: thao tác `upload_file` trong `rust/src/vulkan.rs`, hàm `_vulkan_file` trong `synbit/streaming.py`. Mảng memmap truyền vào (không phải đường dẫn) vẫn đi đường cũ.
- **Đọc song song:** mỗi khúc chia cho tối đa 4 luồng đọc cùng lúc (phần nhỏ nhất 8 MB). Đo riêng việc đọc 256 MB từ bộ nhớ đệm tệp của hệ điều hành vào RAM: 1 luồng 77–95 ms, 2 luồng 49–65 ms, 4 luồng 41–46 ms. Lý do giống bộ đọc CUDA: một nhân CPU chỉ chép được ~3 GB/s.
- **Giữ vùng trung gian luôn được map:** trước đây mỗi lần chép đều map rồi bỏ map vùng nhớ trung gian. Nay map một lần khi tạo và để nguyên đến khi giải phóng (giải phóng tự bỏ map). Áp dụng cho mọi lần gửi lên/đọc về của Vulkan. Đo xen kẽ 4 cặp: đọc 64M dòng vào vùng trung gian 60–74 ms so với 62–80 ms khi map mỗi lần, chỉ nhanh hơn ~7%. Giả thuyết "map mỗi lần gây lỗi trang" chỉ đúng một phần.
- **Kết quả (64M dòng i32, khúc 4M, lọc rồi cộng, tệp đã nằm trong bộ nhớ đệm của hệ điều hành, 9 lần xen kẽ, máy tương đối yên):** đường mới 83–84 ms, đường cũ 98–99 ms (số giữa), tức nhanh hơn ~15%. Thời gian CPU của cả tiến trình: 47–62 ms so với 141–156 ms, ít hơn 2,5–3 lần. Kết quả cộng giống nhau từng bit (`bench/vulkan_file.py` có kiểm tra). Lệnh đo nhanh: script tạm theo mẫu `bench/vulkan_file.py`, đo `time.perf_counter` và `time.process_time`.
- **Lúc máy bận** (CPU 30–65%, phiên khác dùng card tới 79%), `bench/vulkan_file.py` cho số giữa 150–155 ms so với 158–159 ms (64M nhẹ) và 155–207 so với 159–199 ms (64M nặng), tức ngang nhau trong nhiễu. CUDA đọc tệp 112–116 ms. Chỉ tin được phần "ít tốn CPU hơn", còn phần "nhanh hơn" chỉ thấy rõ lúc máy yên.
- **Chỗ nghẽn còn lại:** đo bên trong Rust, một lượt 64M dòng có ~60–75 ms đọc tệp vào vùng trung gian và ~18–25 ms card chép lên, còn kernel chỉ 2–5 ms. Hai bước chạy nối tiếp. *(Đã xử lý ở mục "Hai vùng gửi luân phiên" bên dưới. Con số "đọc vào vùng trung gian chậm hơn RAM thường" hóa ra là do so hai phép đo khác nhau, xem mục đó.)*
- **Chưa kiểm:** tệp nguội (đã đo sau, xem mục "Tệp nguội"), Linux (đọc bằng `read_at`), card AMD/Intel. Tệp `.npy` byte lớn (big-endian) vẫn đi đường cũ.
- **Kiểm thử:** `tests/test_streaming.py::test_a_path_gives_the_bits_of_the_same_array_in_memory` so đường dẫn với cùng mảng trong RAM trên mọi backend, với khúc 1500, 4096 và 20 000 dòng (có khúc cuối ngắn), cho phép cộng/min/max của số nguyên, bit của tổng số thực và `collect`.

### Vì sao đọc vào vùng gửi trông chậm hơn RAM thường (2026-12-16)

- **Cách đo:** bản thử (không giữ lại) đọc cùng một khúc 64 MB hai lần trong Rust, một lần vào vùng gửi và một lần vào một mảng RAM thường được dùng lại. Bản thử cũng đo thời gian chép bằng bộ nhớ (memcpy) vào hai chỗ đó, và in loại vùng nhớ Vulkan đã chọn.
- **Kết quả (máy yên, CPU 9–13%):**
  - Đọc vào vùng gửi mất 15–18 ms, vào RAM thường 15–18 ms.
  - Chép bằng bộ nhớ mất 6–9 ms ở cả hai chỗ.
  - Loại vùng nhớ được chọn có cờ `0xe` (CPU thấy, tự đồng bộ, có bộ nhớ đệm CPU), đúng như ý.
  - **Vậy vùng gửi không chậm hơn.** Con số cũ (60–75 so với 41–46 ms) so một lượt Rust 4 khúc lúc máy bận với một phép đọc Python riêng lẻ, nên không so được với nhau.
- **Phát hiện phụ:** loại vùng nhớ không có bộ nhớ đệm CPU (cờ `0x6`) lại nhanh hơn khi chỉ ghi. 4 cặp đo xen kẽ, 64M dòng, khúc 16M: tổng 76–82 ms so với 85–92 ms (bỏ một lần đo lạc 158 ms), nhanh hơn ~10%.
  - Vùng gửi dùng chung (`Pair`) vẫn giữ loại có bộ nhớ đệm, vì CPU còn phải đọc kết quả về qua nó; không có bộ nhớ đệm thì đọc chậm hàng chục lần.
  - Vùng gửi riêng cho tệp (mục dưới) dùng loại không có bộ nhớ đệm.

### Hai vùng gửi luân phiên (2026-12-16)

(Sau đó đã mở rộng thành nhiều vùng, đọc trước nhiều khúc: xem mục "Đọc trước nhiều khúc" bên dưới. Cách báo trước đổi thành danh sách `next`.)

- **Làm gì:** `upload_file` nay dùng hai vùng gửi riêng (`Staging` trong `rust/src/vulkan.rs`), chỉ để gửi lên. Python báo trước vị trí khúc kế tiếp (`next_offset`, `next_words`). Rust mở một luồng đọc khúc đó vào vùng còn lại trong lúc card chép khúc hiện tại, rồi Python chạy kernel và lấy kết quả.
  - Lần gọi sau, nếu đúng khúc đã đọc trước thì chỉ chờ luồng xong. Nếu khác khúc thì chờ luồng xong, bỏ phần đã đọc và đọc lại.
  - Khi luồng đọc trước gặp lỗi, lỗi chỉ báo ra nếu khúc đó thực sự được dùng.
  - Hết luồng dữ liệu, Python gọi `upload_end`: chờ luồng đọc xong rồi trả hai vùng gửi. Khi bộ ngữ cảnh bị huỷ, `Staging` được huỷ trước bộ nhớ (thứ tự trường) để luồng không ghi vào vùng đã giải phóng.
- **Kết quả (64M dòng i32, lọc rồi cộng, tệp đã nằm trong bộ nhớ đệm của hệ điều hành, số giữa của 6 lần, xen kẽ 3 vòng):**

| Cỡ khúc | Bản trước (một vùng, có bộ nhớ đệm) | Một vùng không bộ nhớ đệm | Hai vùng luân phiên |
|---|---|---|---|
| 4M dòng | 86–93 ms | 78–92 ms | 63–72 ms |
| 16M dòng | 92–111 ms | 80–93 ms | 74–88 ms |

  Kết quả giống nhau từng bit ở cả ba cách.
- **`bench/vulkan_file.py` sau khi đổi** (7 lần, cỡ khúc mặc định), so đường cũ qua memmap và CUDA đọc tệp:

| Trường hợp | Vulkan đọc tệp | Vulkan memmap | CUDA đọc tệp |
|---|---|---|---|
| 16M, nhẹ | 20 ms | 28 ms | 22 ms |
| 16M, nặng | 19 ms | 26 ms | 22 ms |
| 64M, nhẹ | 79 ms | 138 ms | 95 ms |
| 64M, nặng | 98 ms | 157 ms | 111 ms |

  Vulkan đọc tệp nay nhanh hơn cả CUDA đọc tệp khi tệp đã nằm trong bộ nhớ đệm của hệ điều hành. Trước đó Vulkan chậm hơn CUDA 30–40 ms.
- **Giá phải trả:** cần thêm hai vùng gửi cỡ một khúc, mỗi vùng 16–64 MB, giữ đến khi luồng dữ liệu kết thúc. Vùng gửi của bộ đệm trên card (theo mã số) vẫn được cấp dù đường này không dùng đến.
- **Thử không giữ:** tăng từ 4 luồng (phần nhỏ nhất 8 MB) lên 8 luồng (phần nhỏ nhất 2 MB) không thay đổi gì với tệp nguội 1 GB. Đo 3 cặp: 833–883 ms so với 816–867 ms, nằm trong nhiễu.
- **Kiểm thử:** bài kiểm thử ở mục trên chạy qua đường đọc trước. Kiểm bằng cách sửa sai có chủ ý: cho luồng đọc trước đọc lệch 4 byte thì bài kiểm thử báo lỗi, tức đường này thật sự được dùng. Thêm `test_stopping_a_vulkan_file_stream_early_ends_the_read_started_ahead`: dừng giữa chừng, xoá được tệp, rồi luồng dữ liệu mới vẫn đúng bit. Bài này yếu, vì khúc thử nhỏ nên luồng đọc thường đã xong trước khi dừng. Bộ kiểm thử liên quan Vulkan: 359 bài đạt, 5 bỏ qua.

### Tệp nguội (2026-12-16)

- **Cách làm nguội tệp mà không cần quyền quản trị (`bench/vulkan_cold.py`):** đọc từng khối căn lề của tệp rồi ghi lại y nguyên qua một handle mở không qua bộ nhớ đệm (`FILE_FLAG_NO_BUFFERING`). Windows bỏ vùng được ghi kiểu đó khỏi bộ nhớ đệm tệp, nên lần đọc sau phải lấy từ đĩa.
  - Nội dung tệp không đổi. Riêng phần lẻ cuối (dưới 4 KB) có thể vẫn nằm trong bộ nhớ đệm.
  - Kiểm rằng tệp thật sự nguội: đọc thường một luồng sau khi làm nguội chậm hơn rõ so với lúc nóng (bảng dưới).
- **Máy:** H: là WD Blue SN570 1 TB (NVMe). C: là Samsung PM9A1 512 GB (`MZVL2512HCJQ`, NVMe). Trong lúc đo, CPU tải 13–57% do các phiên khác. Lệnh: `python bench/vulkan_cold.py <thư mục> 3`. Mỗi đường đo 3 lần, làm nguội trước mỗi lần, ghi số giữa.

| Ổ, cỡ | Đọc thường 1 luồng | Vulkan đọc tệp | Vulkan memmap | CUDA đọc tệp |
|---|---|---|---|---|
| H:, 256 MB, nguội | 222–227 ms | 194–203 ms | 330 ms | 175–181 ms |
| H:, 1 GB, nguội | 949–1180 ms | 851–914 ms | 1358–1448 ms | 729–843 ms |
| C:, 256 MB, nguội | 152 ms | 147 ms | 297 ms | 144 ms |
| C:, 1 GB, nguội | 778 ms | 638 ms | 1275 ms | 619 ms |
| C:, 1 GB, nóng (1 lần) | 579 ms | 449 ms | 981 ms | 629 ms |

- **Đọc kết quả:**
  - Khi tệp nguội, đĩa là chỗ nghẽn: H: đạt ~1,1–1,3 GB/s, C: ~1,6 GB/s.
  - Vulkan đọc tệp nhanh hơn đường memmap cũ 1,6–2 lần. Đường memmap phải chạm từng trang nên đĩa phải trả nhiều lần đọc nhỏ.
  - Vulkan đọc tệp chậm hơn CUDA 3–15%. CUDA đọc trước nhiều khối hơn, nên đĩa ít lúc rảnh.
  - Tất cả các đường cho cùng kết quả.
- **Sau đó đã làm** (mục dưới): đọc trước nhiều khúc, và đọc thẳng từ đĩa không qua bộ nhớ đệm tệp.
- **Chưa kiểm:** Linux (cách làm nguội ở đây chỉ chạy trên Windows; trên Linux dùng `posix_fadvise(DONTNEED)`), ổ HDD, card AMD/Intel.

### Đọc trước nhiều khúc, đọc thẳng từ đĩa, bỏ vùng nhớ thừa (2026-12-16)

**1. Đọc trước nhiều khúc.**
- **Làm gì:** Python báo trước danh sách các khúc kế tiếp (`next=[[vị trí, số từ], ...]`). Rust đọc trước tối đa ngần ấy khúc (trần `MAX_AHEAD` = 8), mỗi khúc một luồng, vào các vùng gửi riêng.
  - Số khúc đọc trước lấy theo tham số `ahead` sẵn có (mặc định 2, giống các đường khác), giới hạn bởi `AHEAD_BYTES` = 128 MB nhưng ít nhất 1 khúc.
  - `ahead=0` nay đọc đồng bộ, không đọc trước. Trước đây đường Vulkan bỏ qua `ahead`.
  - Nếu lần gọi sau không theo đúng thứ tự đã báo, mọi lần đọc trước được chờ xong rồi bỏ, khúc được đọc lại như yêu cầu.
- **Kết quả** (`python bench/vulkan_cold.py <thư mục> 4 0,1,2,4`, khúc 4M dòng = 16 MB, số giữa của 4 lần, các cách chạy xen kẽ nhau). Lúc đo máy bận (CPU 33%, card 59% do phiên khác), nên so giữa các cột, đừng so với bảng trên:

| Ổ, cỡ | ahead=0 | ahead=1 (như bản trước) | ahead=2 | ahead=4 |
|---|---|---|---|---|
| H:, 256 MB, nguội | 334 ms | 270 ms | 194 ms | 192 ms |
| H:, 1 GB, nguội | 1387 ms | 1120 ms | 818 ms | 801 ms |
| H:, 1 GB, nóng | 1068 ms | 661 ms | 469 ms | 441 ms |
| C:, 1 GB, nguội | 1288 ms | 1040 ms | 749 ms | 653 ms |
| C:, 1 GB, nóng | 1027 ms | 727 ms | 503 ms | 473 ms |

- **Khúc to (64 MB):** 1 GB trên H:, nguội, đi từ 867 ms (ahead=1) xuống 587 ms (ahead=2). ahead=3 không hơn (595 ms). Vì thế trần `AHEAD_BYTES` để 128 MB: với khúc 64 MB (cỡ của `rows="auto"`) vẫn đọc trước được 2 khúc. Trần 64 MB lúc đầu sẽ chặn ở 1 khúc.
- **Vì sao:** có thể do hai lần đọc chạy cùng lúc. Đĩa nhận nhiều yêu cầu một lúc hơn, và khi tệp nóng thì có nhiều lõi cùng chép ra khỏi bộ nhớ đệm hơn. Điều này chưa được kiểm riêng. Một lần đọc tách thành 8 luồng × 2 MB thì không hơn 4 × 8 MB (mục trên), nên lợi không nằm ở số luồng trong một lần đọc.
- **Bộ nhớ:** mỗi khúc đọc trước giữ một vùng gửi cỡ một khúc. Mặc định là 3 vùng × 16 MB, hoặc 3 vùng × 64 MB với khúc 64 MB.

**2. Đọc thẳng từ đĩa (`direct=True`, chỉ trên Windows).**
- **Làm gì:** mở tệp với `FILE_FLAG_NO_BUFFERING` và đọc thẳng vào vùng gửi, không qua bộ nhớ đệm tệp của hệ điều hành.
  - Đọc kiểu này buộc vị trí, cỡ đọc và địa chỉ nhận đều chia hết cho cỡ sector. Rust lấy 4096 byte.
  - Vì thế Rust đọc cả các sector bao quanh khúc. Phần dữ liệu `.npy` bắt đầu ở byte 128, nên khúc thường nằm lệch. Rust đọc từ sector chứa đầu khúc, rồi bảo card chép từ chỗ lệch (`src_offset`). Mỗi vùng gửi vì thế rộng thêm 8 KB.
  - Ở cuối tệp, lần đọc ngắn hơn yêu cầu được coi là hết tệp. Chỉ báo lỗi nếu phần thật sự cần chưa đủ.
  - Nếu địa chỉ vùng gửi không chia hết cho 4096, Rust đọc thường như cũ. Trên card NVIDIA đo được, mỗi vùng là một lần cấp phát riêng nên luôn chia hết.
  - Trên Linux và macOS, `direct=True` hiện đọc thường (chưa làm `O_DIRECT`).
  - Trước đây, `direct=True` chỉ nhận ở CUDA (`backend='gpu'`); nay nhận cả ở Vulkan. Với Vulkan, kể cả khi cả tệp vừa một khúc, nó vẫn đi đường đọc tệp.
- **Kết quả** (`python bench/vulkan_cold.py <thư mục> 4`, máy rảnh: card 3%, số giữa của 4 lần):

| Ổ, cỡ | Đọc thường 1 luồng | Vulkan đọc tệp (đọc trước 2) | Vulkan `direct=True` | Vulkan memmap | CUDA đọc tệp |
|---|---|---|---|---|---|
| H:, 256 MB, nguội | 206 ms | 137 ms | 105 ms | 350 ms | 175 ms |
| H:, 1 GB, nguội | 851 ms | 552 ms | **381 ms** | 1310 ms | 707 ms |
| H:, 1 GB, nóng | 518 ms | 344 ms | 375 ms | 856 ms | 490 ms |
| C:, 256 MB, nguội | 188 ms | 124 ms | 90 ms | 331 ms | 159 ms |
| C:, 1 GB, nguội | 694 ms | 488 ms | **261 ms** | 1176 ms | 604 ms |
| C:, 1 GB, nóng | 524 ms | 300 ms | 309 ms | 838 ms | 450 ms |

- **Đọc kết quả:**
  - Tệp nguội: `direct=True` nhanh hơn đọc thường qua bộ nhớ đệm 1,4–1,9 lần. 1 GB trên H: đạt ~2,7 GB/s, trên C: ~3,9 GB/s, gần tốc độ đĩa.
  - Tệp nóng: `direct=True` vẫn đọc từ đĩa (nóng ≈ nguội: đây là bằng chứng nó thật sự bỏ qua bộ nhớ đệm). Vì thế nó chậm hơn đọc thường: 256 MB trên H: là 97 so với 56 ms.
  - `direct=True` cũng không nạp tệp vào bộ nhớ đệm, nên không đẩy dữ liệu khác ra.
  - Với đọc thẳng, cỡ khúc và số khúc đọc trước ít quan trọng: 1 GB trên H: mất 357–462 ms (khúc 4M hoặc 16M dòng, ahead 1/2/4). ahead=1 với khúc 4M dòng chậm nhất (462 ms).
- **Vì sao vẫn để tuỳ chọn, không bật mặc định:** kết quả giống hệt nhau, nhưng khi tệp đã nóng thì chậm hơn. Windows cũng không có cách rẻ để biết tệp có đang trong bộ nhớ đệm hay không. Nên dùng `direct=True` cho tệp lớn hơn RAM, hoặc tệp chỉ đọc một lần.
- **Tệp vừa ghi xong** (còn nằm trong bộ nhớ đệm, chưa ghi xuống đĩa): đọc thẳng vẫn thấy đúng nội dung mới. Kiểm thử `test_vulkan_direct_reads_see_a_file_just_written` kiểm điều này, cùng các trường hợp khúc lệch sector, cuối tệp nằm giữa sector, và tệp 1 hoặc 3 phần tử.

**3. Bỏ vùng nhớ thừa.**
- **Làm gì:** mỗi mảng giữ trên card trước đây luôn có một "vùng sinh đôi" trong RAM cùng cỡ, để gửi lên và lấy về.
  - Mảng được nạp từ tệp (`upload_file`), hoặc do kernel ghi rồi không đọc về, thì không bao giờ dùng vùng đó.
  - Nay vùng sinh đôi chỉ được tạo lần đầu CPU cần ghi hay đọc mảng (`with_host` trong `rust/src/vulkan.rs`). Vùng để dành (spare) giữ nguyên vùng sinh đôi nếu đã có.
- **Kết quả:** bộ nhớ đã cấp (commit) của tiến trình lúc chạy 256 MB theo khúc giảm từ +83 xuống +66 MB với khúc 16 MB, và từ +322 xuống +258 MB với khúc 64 MB. Mức giảm đúng bằng một khúc. Thời gian không đổi rõ: 54–72 ms, nhiễu. Cách đo: so `PeakPagefileUsage` trong một tiến trình mới, sau khi đã mở card.

**Kiểm:**
- Kết quả từng bit giống mảng trong RAM ở mọi `ahead`, ở `direct=True`, và khi đổi thứ tự khúc giữa chừng (`tests/test_streaming.py`).
- Cài lỗi thử, và kiểm thử bắt được cả ba:
  - Chép từ chỗ lệch 0 thay vì đúng chỗ lệch: hỏng 7 trường hợp có `direct`.
  - Đọc tiếp sau lần đọc ngắn ở cuối tệp: báo lỗi.
  - Cho hai lần đọc trước dùng chung một vùng gửi: hỏng 10 trường hợp.
- **Chưa kiểm:** Linux (`O_DIRECT`), ổ HDD, ổ có sector lớn hơn 4 KB, card AMD/Intel.

# Chạy SynBit bằng Docker trên Linux

Ảnh Docker đã dựng sẵn lõi SynBit, máy chủ `synbit-server` và lệnh `synbit`.
Máy dùng ảnh không cần cài Rust hay Python.

## Chuẩn bị

- Docker. Muốn dùng card NVIDIA thì máy cần driver NVIDIA; trên Linux cài thêm
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
  (Docker Desktop trên Windows đã có sẵn phần này).
- Dựng ảnh một lần, ở thư mục gốc dự án (khoảng 553 MB; 256 MB nếu thêm `--build-arg VULKAN=0`):

```sh
docker build -t synbit .
```

## Chạy máy chủ

```sh
docker run --rm --gpus all -p 127.0.0.1:8080:8080 -e SYNBIT_TOKEN=khoa-cua-ban synbit
```

Máy không có card: bỏ `--gpus all`, thêm `-e SYNBIT_BACKEND=cpu`.

Card AMD hoặc Intel (Linux thật, chưa thử trên phần cứng): dùng đường Vulkan.

```sh
docker run --rm --device /dev/dri --group-add "$(stat -c %g /dev/dri/renderD128)" \
    -e SYNBIT_BACKEND=vulkan -e SYNBIT_TOKEN=khoa-cua-ban -p 127.0.0.1:8080:8080 synbit
```

`synbit doctor` báo `vulkan: ok` chưa chắc là có card thật: không thấy card thì
Vulkan vẫn chạy bằng bản giả lập trên chip thường (chậm). Ảnh có trình điều khiển
Vulkan nặng khoảng 553 MB; bỏ đi bằng `docker build --build-arg VULKAN=0`.

Ảnh kèm một ví dụ (tra bảng bình phương của 0..1023):

```sh
curl -H "Authorization: Bearer khoa-cua-ban" -H "Content-Type: application/json" \
     -d "[0,3,1023]" http://127.0.0.1:8080/batch        # [0,9,1046529]
```

Cách gọi và các đường dẫn khác giống [WEB.md](WEB.md).

- `SYNBIT_TOKEN` là bắt buộc: thiếu thì máy chủ không chạy.
  `SYNBIT_ADMIN_TOKEN` (không bắt buộc) cho phép đổi bảng lúc đang chạy.
- `-p 127.0.0.1:8080:8080` chỉ mở cho chính máy đó. Đổi thành `-p 8080:8080` để
  mở ra mạng. Máy chủ chưa mã hoá đường truyền (HTTP), nên ra ngoài mạng tin cậy
  thì đặt sau một cổng HTTPS.
- Thêm tuỳ chọn của máy chủ sau tên lệnh, ví dụ `synbit synbit-serve --max-batch 4096`.

## Dùng hàm tính và dữ liệu của bạn

Tạo một thư mục có `kernel.py` và `table.bin` (các số 32 bit, little-endian), rồi:

```sh
# Biên dịch kernel.py thành program.json ngay trong thư mục đó
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/du-lieu:/data" synbit \
    synbit-compile kernel.py program.json

# Chạy máy chủ trên thư mục đó
docker run --rm --gpus all -p 127.0.0.1:8080:8080 -e SYNBIT_TOKEN=khoa-cua-ban \
    -v "$PWD/du-lieu:/data:ro" synbit
```

Trong PowerShell trên Windows: bỏ `--user ...`, thay `$PWD` bằng `${PWD}`, viết mỗi
lệnh trên một dòng.

## Dùng Docker Compose

```sh
SYNBIT_TOKEN=khoa-cua-ban docker compose up -d --build
```

`compose.yaml` yêu cầu card NVIDIA, tự khởi động lại, chỉ mở cổng cho máy đó.
Đặt thêm khi cần: `SYNBIT_DATA` (đường dẫn thư mục dữ liệu, bắt đầu bằng `./`
hoặc `/`), `SYNBIT_PORT`, `SYNBIT_BIND=0.0.0.0`, `SYNBIT_ADMIN_TOKEN`.

## CPU chạy nhanh trong ảnh (không bắt buộc)

Máy chủ và Python đều tự dùng ISPC khi chạy trên CPU với ít nhất 1.024 luồng
độc lập và chương trình đủ điều kiện. Muốn dùng tính năng này, dựng ảnh kèm ISPC
(nặng thêm khoảng 300 MB: 554 → 848 MB):

```sh
docker build --build-arg ISPC=1 -t synbit .
```

ISPC được tải lúc dựng ảnh và kiểm mã SHA-256; ảnh không tải gì lúc chạy. Mã đã
dịch nằm ở `/tmp/synbit-cpu` trong container, nên container mới dịch lại từ đầu
(đổi bằng `SYNBIT_CACHE_DIR`). Kiểm tra: `docker run --rm synbit synbit doctor`.

## Lệnh khác trong ảnh

```sh
docker run --rm --gpus all synbit synbit doctor    # máy này chạy được bằng gì
```

## Đã kiểm chứng (2026-12-13)

Docker 29.8.0, Docker Desktop (WSL2), Windows 11, RTX 4070 driver 610.88.

- CUDA và CPU trong ảnh trả cùng đáp án qua HTTP; thiếu khoá bị từ chối (401).
- Thiếu `--gpus all` hoặc thiếu `SYNBIT_TOKEN`: dừng ngay, nêu lý do.
- Biên dịch và phục vụ thư mục dữ liệu riêng, cả bằng Compose.
- `docker stop` dừng êm (mã thoát 0).
- Gói Go (`go/core`) trong container Linux chạy đạt trên CPU và CUDA, kể cả
  phiên giữ dữ liệu trên card và bộ dò tranh chấp `-race`.

```sh
SYNBIT_DOCKER_IMAGE=synbit python -m unittest tests.test_docker
```

**Chip ARM (2026-12-15):** lõi và máy chủ biên dịch được cho
`aarch64-unknown-linux-gnu` (biên dịch chéo trong ảnh `rust:1-bookworm` với
`gcc-aarch64-linux-gnu`). Đường CPU nhanh đã chạy thử **bằng giả lập** (QEMU,
`--platform linux/arm64`), chưa thử dựng và chạy cả ảnh này trên ARM.

**Chưa kiểm chứng:** máy Linux thật (không qua WSL2), chạy trên máy tại biên ARM
(kể cả Jetson), card AMD/Intel. Đường Vulkan trong ảnh mới
thử bằng bản giả lập của Mesa. Ảnh chưa được
đưa lên kho ảnh công khai nào.

## Kế hoạch (ghi trước khi viết mã, 2026-12-13)

### 1. CPU chạy đa nhân

Chỉ chia việc khi các luồng chắc chắn độc lập: với mọi mảng bị ghi, mọi lệnh đọc,
ghi, cộng dồn vào mảng đó đều dùng đúng số thứ tự luồng làm chỉ số. Còn lại chạy
tuần tự như cũ, để kết quả không đổi.

| Tình huống biên | Cách xử lý | Kiểm thử |
|---|---|---|
| 0 luồng, mảng rỗng | Không tạo nhân phụ | `test_cpu_parallel.py` |
| Chương trình ghi vào chỉ số tùy ý (đếm tần suất) | Chạy tuần tự | có |
| Một luồng lỗi giữa chừng | Khôi phục mảng rồi chạy lại tuần tự: thông báo lỗi và dữ liệu dở dang giống hệt | có |
| Nhiều lệnh gọi cùng lúc | Không dùng trạng thái chung | có |
| Máy 1 nhân, không tạo được nhân phụ | Chạy trên luồng hiện tại | `SYNBIT_CPU_THREADS=1` |
| `SYNBIT_CPU_THREADS` sai (chữ, số 0) | Báo lỗi, không đoán | có |

### 2. Phiên CUDA giữ dữ liệu trên card

Cùng bộ thao tác và cùng cách báo lỗi với phiên Vulkan, để Go dùng chung một kiểu.

| Tình huống biên | Cách xử lý |
|---|---|
| Mảng rỗng, 0 luồng | Cho phép; 0 luồng thì bỏ mảng kết quả |
| Sai số đối số, mảng lạ, mảng kết quả trùng đối số, phiên đã đóng | Báo lỗi |
| Lỗi trong lúc chạy (ngoài mảng, hết lượt lặp) | Báo lỗi, bỏ mảng kết quả, phiên vẫn dùng tiếp |
| Lệnh xếp hàng rồi mới lỗi | Lệnh chờ kế tiếp báo lỗi |
| Nhiều luồng gọi một phiên | Khóa từng phiên; bật/tắt ngữ cảnh mỗi lệnh |
| Dữ liệu đã lưu kiểu cũ | Định dạng chương trình không đổi (bản 2) |

### 3. Docker cho Linux

- Nền Debian; Alpine không dùng được với card NVIDIA (xem [GO.md](GO.md)).
- Ảnh đã kèm sẵn lõi và máy chủ, người dùng không cần cài Rust.
- Tình huống biên: máy không có card (vẫn chạy CPU), thiếu `--gpus all` (báo rõ),
  thư mục nguồn chứa bản dựng cũ (không đưa vào ảnh).
- Không tự đẩy ảnh lên kho công khai.

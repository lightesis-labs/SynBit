# Dùng SynBit từ Node.js và TypeScript

Python là ngôn ngữ đầu vào đầu tiên của SynBit. Thư mục `node/` mở rộng thêm bộ đọc và biên dịch cú pháp TypeScript và JavaScript, cùng cầu nối gọi thẳng lõi Rust của SynBit trong cùng tiến trình Node.js mà không cần chạy Python hay cài gói phụ thuộc ngoài.

## Kiến trúc

- **Cầu nối gốc** (`node/native/src/lib.rs` -> `node/synbit_node.node`): tự nạp ký hiệu Node-API từ tiến trình Node đang chạy và tải thư viện lõi `synbit_core`. Khi lõi có sẵn cổng truyền con trỏ trực tiếp (`synbit_run`, `synbit_vulkan_steps`, `synbit_vulkan_resident`, `synbit_cuda_resident`), mảng `Int32Array`, `Uint32Array`, `Float32Array` được đọc và ghi tại chỗ không qua trung gian văn bản.
- **Trình biên dịch TypeScript và JavaScript** (`node/parser.ts`, `node/desugar.ts`, `node/mathlib.ts`): đọc mã nguồn hàm tính toán viết bằng TypeScript hoặc JavaScript, mở rộng các hàm phụ và thư viện toán học ngay tại chỗ gọi, hạ vòng lặp `for` và toán tử ba ngôi, rồi chuyển cho lõi Rust sinh mã máy. Kết quả chạy trên CPU, card NVIDIA và Vulkan khớp nhau từng bit và khớp với bản đối chiếu Python.
- **Lớp điều khiển cấp cao** (`node/core.ts`, `node/resident.ts`, `node/server_client.ts`): cung cấp đầy đủ hàm biên dịch, đóng và mở tệp chương trình, chạy một lần trên CPU/CUDA/Vulkan, chạy chuỗi nhiều bước Vulkan, phiên giữ dữ liệu lâu dài trên card (`CudaSession`, `VulkanSession`), và trình gọi tới máy chủ nền (`SynbitServerClient`).

## Ví dụ nhanh

Chạy ví dụ có sẵn bằng Node.js bản 24 trở lên:

```powershell
node node/examples/basic.ts
```

Nội dung minh họa biên dịch hàm tính bằng TypeScript, đóng thành dãy byte rồi đọc lại, và chạy trên CPU cũng như Vulkan giữ dữ liệu trên card:

```ts
import { compileSource, encode, decode, run, VulkanSession } from "./node/index.ts";

const program = compileSource(`
function affine(i: index, input: f32s, scale: f32, bias: f32): f32 {
  let x = input[i];
  return sqrt(abs(x)) * scale + bias;
}
`);

const saved = encode(program);
const decoded = decode(saved);

const input = new Float32Array([-4, 0, 9, 16, -25]);
const cpu = run(decoded, input.length, { scalars: [2.0, 1.5], arrays: [input], backend: "cpu" });

const session = VulkanSession.open(0);
try {
  const dIn = session.upload(input);
  const dOut = session.alloc(input.length);
  session.run(decoded, input.length, { scalars: [2.0, 1.5], arrays: [dIn], out: dOut });
  const gpuOut = session.download(dOut, new Float32Array(input.length));
  console.log(cpu.out, gpuOut);
} finally {
  session.close();
}
```

## Giữ dữ liệu trên card: sắp xếp, gom nhóm, ghép bảng

`CudaSession` (card NVIDIA) và `VulkanSession` (mọi card có Vulkan) dùng giống
hệt nhau. Kết quả của bước này là đầu vào của bước sau mà không chép về máy:

```ts
import { CudaSession } from "./node/index.ts";

using s = CudaSession.open(0);
const shop = s.upload(new Int32Array([2, 1, 2, 1, 2]));
const money = s.upload(new Int32Array([10, 20, 30, 40, 50]));

const groups = s.groupBy(shop, "i32", { values: money, kind: "i32", folds: ["add"] });
const order = s.argsort(groups.add!, "i32", { descending: true });
const bestShops = s.take(groups.key, order);
console.log(s.download(bestShops, new Int32Array(bestShops.words))); // [ 2, 1 ]
```

| Lệnh | Trả về |
|---|---|
| `sort(values, kind, {descending})` | giá trị đã sắp (giữ thứ tự cũ khi bằng nhau) |
| `argsort(keys, kind, {descending})` | số thứ tự dòng |
| `take(values, rows, fill?)` | `values[rows]`; `fill = {value, kind}` thay cho dòng âm |
| `groupBy(keys, kind, {values, kind, folds})` | `key`, `count` và `add`/`min`/`max` đã yêu cầu |
| `join(left, right, kind, {how})` | số dòng bên trái và bên phải; `how: "left"` giữ dòng không khớp (bên phải là -1) |

- `kind` là `"i32"`, `"u32"` hoặc `"f32"`; mảng trên card không tự nhớ kiểu.
- Kết quả là mảng mới, gọi `free` khi không dùng nữa; `close` giải phóng tất cả.
- Lệnh bị từ chối (mảng của phiên khác, chỉ số ngoài mảng, ghép ra quá một tỷ
  dòng) ném `SynBitError` và phiên vẫn dùng tiếp được.
- Giá trị phải lưu được nguyên vẹn mới được nhận: `fill` lẻ hoặc vượt kiểu,
  `alloc` số âm hay số lẻ, tải về mảng không phải loại 32 bit đều báo lỗi.
- Nếu `run` lỗi thì mảng `out` thành rỗng (`words = 0`); chạy lại vào chính mảng
  đó hoặc `upload` dữ liệu mới rồi mới dùng tiếp.
- Cần dựng lại thư viện lõi và cầu nối (`node node/native/build.mjs`) sau khi
  cập nhật mã.

## Cú pháp TypeScript và JavaScript được hỗ trợ

- **Hàm chính**: một hàm có tham số đầu mang kiểu `index` (viết bằng `function` hoặc hàm mũi tên), các tham số sau dùng kiểu số đơn (`i32`, `u32`, `f32`) hoặc mảng (`i32s`, `u32s`, `f32s`, `Int32Array`, `Uint32Array`, `Float32Array`), trả về số đơn hoặc `void`.
- **Hàm phụ**: các hàm khác trong cùng đoạn mã được chép nội tuyến vào nơi gọi, không hỗ trợ đệ quy; hàm có giá trị trả về không được ghi vào mảng.
- **Phép toán**: `+`, `-`, `*`, `/` cho số thực, `idiv(a, b)` và `udiv(a, b)` hoặc `Math.trunc(a / b)` cho chia nguyên, `%`, `Math.imul`, dịch bit `<<`, `>>`, `>>>`, `~`, `&`, `|`, `^`, so sánh `===`, `!==`, `<`, `<=`, `>`, `>=`, logic `&&`, `||`, `!`, toán tử ba ngôi `? :`, ép kiểu `i32(x)`, `u32(x)`, `f32(x)` hoặc `x as f32`.
- **Mảng và nguyên tử**: `arr[idx]`, `arr.length`, `atomicAdd`, `atomicMin`, `atomicMax`.
- **Toán học**: `abs`, `floor`, `ceil`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, `pow`, `min`, `max` (gọi trực tiếp hoặc qua `Math.*`).
- **Vùng nhớ dùng chung và rào chắn** (ngang với bản Python, xem [SHARED.md](SHARED.md)): khai báo trong hàm chính bằng `const tile: f32s = shared(256)` (kích thước là số viết thẳng; kiểu `i32s`, `u32s`, `f32s`), đọc ghi `tile[i]`, `tile.length`, và `barrier()` để cả nhóm 256 luồng đợi nhau. Không khai báo trong hàm phụ (báo lỗi). Số nguyên chia dùng `idiv(a, b)`. Kiểm thử `node/tests/test_node.ts` (đảo trong nhóm, nhân ma trận chia ô 32×32) cho kết quả giống hệt trên CPU, CUDA, Vulkan và mã lệnh sinh ra trùng với bản Python.
- **Luồng điều khiển**: `if` / `else`, `while`, `do { … } while (…)`, `for` với bước hằng số nguyên khác không, `switch` (mỗi nhóm `case` phải kết thúc bằng `break`, `return` hoặc `continue`; không rơi xuyên nhóm, không `break` lồng trong `if`), `break`, `continue`, `return`. Toán tử `**` gọi `pow` (số thực f32).

## Dựng lại cầu nối và chạy kiểm thử

```powershell
node node/native/build.mjs
cd node; npm test
```

`node/tests/test_resident.ts` đối chiếu sắp xếp, gom nhóm, ghép bảng trên CUDA và
Vulkan với đáp án tính lại bằng TypeScript (đạt 25/25 cả bộ ngày 2026-12-14,
Windows 11, RTX 4070 driver 610.88, Node 24.12).

Nếu đặt thư viện lõi Rust ở vị trí khác, chỉ định qua biến môi trường `SYNBIT_CORE_LIBRARY`.

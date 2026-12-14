import { compileSource, encode, decode, run, VulkanSession } from "../index.ts";

// 1. Viết trực tiếp hàm tính toán bằng TypeScript/JavaScript
const program = compileSource(`
function affine(i: index, input: f32s, scale: f32, bias: f32): f32 {
  let x = input[i];
  return sqrt(abs(x)) * scale + bias;
}
`);

// 2. Lưu chương trình thành dãy byte gọn (có mã phát hiện hỏng) và đọc lại
const saved = encode(program);
const decoded = decode(saved);
console.log(`Đã lưu chương trình trong ${saved.length} byte.`);

// 3. Chạy trên CPU / CUDA / Vulkan
const input = new Float32Array([-4, 0, 9, 16, -25]);
const cpuRes = run(decoded, input.length, {
  scalars: [2.0, 1.5],
  arrays: [input],
  backend: "cpu",
});
console.log("CPU:", Array.from(cpuRes.out));

// 4. Dùng VulkanSession giữ dữ liệu trên card (không truyền mảng qua JSON)
const session = VulkanSession.open(0);
try {
  const dIn = session.upload(input);
  const dOut = session.alloc(input.length);
  session.run(decoded, input.length, {
    scalars: [2.0, 1.5],
    arrays: [dIn],
    out: dOut,
  });
  const gpuOut = session.download(dOut, new Float32Array(input.length));
  console.log("Vulkan resident:", Array.from(gpuOut));
} finally {
  session.close();
}

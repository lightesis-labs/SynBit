// Dùng ở máy chủ nghiệp vụ Node.js. Bảng đổi chữ thành số do ứng dụng cấp.
const formats = {
  i32: ["writeInt32LE", "readInt32LE", -2147483648, 2147483647],
  u32: ["writeUInt32LE", "readUInt32LE", 0, 4294967295],
  f32: ["writeFloatLE", "readFloatLE"],
};

export async function connect(url, {
  token = process.env.SYNBIT_TOKEN, codes = {}, timeoutMs = 30000,
} = {}) {
  async function send(path, body) {
    const headers = {};
    if (token) headers.Authorization = "Bearer " + token;
    if (body) headers["Content-Type"] = "application/octet-stream";
    const response = await fetch(new URL(path, url), {
      method: body ? "POST" : "GET", headers, body, redirect: "error",
      signal: AbortSignal.timeout(timeoutMs),
    });
    if (!response.ok) throw new Error("SynBit HTTP " + response.status + " " + await response.text());
    return response;
  }

  const schema = await (await send("/healthz")).json();
  const types = schema.arguments ?? [schema.argument];
  const names = schema.argument_names;
  if (![...types, schema.returns].every(t => Object.hasOwn(formats, t))) {
    throw new Error("Kiểu dữ liệu SynBit không hợp lệ");
  }

  return async function batch(rows) {
    if (!Array.isArray(rows) || !rows.length) throw new RangeError("Cần ít nhất một hàng");
    const body = Buffer.alloc(rows.length * types.length * 4);
    let pos = 0;
    for (const row of rows) {
      if (Array.isArray(row) ? row.length !== types.length :
          !names || names.length !== types.length || !names.every(k => Object.hasOwn(row, k))) {
        throw new TypeError("Sai các trường đầu vào");
      }
      for (let i = 0; i < types.length; ++i) {
        const name = names?.[i] ?? i;
        const value = row[Array.isArray(row) ? i : name];
        const x = typeof value === "string" && Object.hasOwn(codes, name)
          ? codes[name].get(value) : value;
        const [write, , min, max] = formats[types[i]];
        if (!Number.isFinite(x) || (types[i] === "f32" ? !Number.isFinite(Math.fround(x))
          : !Number.isInteger(x) || x < min || x > max)) {
          throw new RangeError("Giá trị không hợp lệ ở trường " + name);
        }
        pos = body[write](x, pos);
      }
    }
    const bytes = Buffer.from(await (await send("/batch", body)).arrayBuffer());
    if (bytes.length !== 4 * rows.length) throw new Error("Sai số kết quả trả về");
    return rows.map((_, i) => bytes[formats[schema.returns][1]](i * 4));
  };
}

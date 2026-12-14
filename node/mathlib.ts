// Built-in math helpers matching synbit/mathlib.py bit-for-bit across CPU/CUDA/Vulkan.
import { parseJsModule, type JsFunction } from "./parser.ts";

const INF = "3.0e38 * 10.0";
const NAN = "0.0 / 0.0";

function pow2Literal(k: number): string {
  const v = 2 ** k;
  const s = String(v);
  return s.includes(".") || s.includes("e") || s.includes("E") ? s : `${s}.0`;
}

function buildExp(): string {
  const scale = (sign: 1 | -1) =>
    [64, 64, 32, 16, 8, 4, 2, 1]
      .map(
        (j) =>
          `    if (k >= ${j}) { p = p * ${pow2Literal(sign * j)}; k = k - ${j}; }`
      )
      .join("\n");

  return `
function exp(x: f32): f32 {
  if (x !== x) return x;
  if (x > 88.72284) return ${INF};
  if (x < -103.97208) return 0.0;
  let n = floor(x * 1.4426950408889634 + 0.5);
  let r = x - n * 0.693359375;
  r = r - n * -2.12194440e-4;
  let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * (0.008333334 + r * (0.0013888889 + r * 0.0001984127))))));
  let k = i32(n);
  if (k >= 0) {
${scale(1)}
  } else {
    k = 0 - k;
${scale(-1)}
  }
  return p;
}
`;
}

function buildLog(): string {
  const up = [64, 32, 16, 8, 4, 2, 1]
    .map(
      (k) =>
        `  if (m >= ${pow2Literal(k)}) { m = m * ${pow2Literal(-k)}; e = e + ${k}; }`
    )
    .join("\n");
  const down = [64, 64, 32, 16, 8, 4, 2, 1]
    .map(
      (k) =>
        `  if (m * ${pow2Literal(k)} < 2.0) { m = m * ${pow2Literal(k)}; e = e - ${k}; }`
    )
    .join("\n");

  return `
function log(x: f32): f32 {
  if (x <= 0.0) {
    if (x === 0.0) return 0.0 - ${INF};
    return ${NAN};
  }
  if (x !== x) return x;
  if (x > 3.4028234e38) return x;
  let m = x;
  let e = 0;
  if (m >= 2.0) {
${up}
  }
  if (m < 1.0) {
${down}
  }
  if (m > 1.4142135) {
    m = m * 0.5;
    e = e + 1;
  }
  let f = m - 1.0;
  let s = f / (2.0 + f);
  let z = s * s;
  let r = 2.0 * s * (1.0 + z * (0.33333334 + z * (0.2 + z * (0.14285715 + z * 0.11111111))));
  let fe = f32(e);
  return fe * 0.693359375 + (fe * -2.12194440e-4 + r);
}
`;
}

const MATHLIB_SOURCE = `
function abs(x: f32): f32 {
  let r = x;
  if (x <= 0) {
    r = 0 - x;
  }
  return r;
}

function floor(x: f32): f32 {
  if (!(x * x < 70368744177664.0)) return x;
  let t = f32(i32(x));
  if (t === x) return x;
  if (t > x) t = t - 1.0;
  return t;
}

function ceil(x: f32): f32 {
  return -floor(-x);
}

${buildExp()}
${buildLog()}

function _sincos(x: f32, phase: i32): f32 {
  if (!(x * x <= 67108864.0)) return ${NAN};
  let n = floor(x * 0.6366197723675814 + 0.5);
  let r = x - n * 1.5703125;
  r = r - n * 4.837512969970703125e-4;
  r = r - n * 7.54978995489188216e-8;
  let q = (i32(n) + phase) & 3;
  let z = r * r;
  let y: f32;
  if ((q & 1) === 0) {
    y = r + r * z * (-1.6666654611e-1 + z * (8.3321608736e-3 + z * -1.9515295891e-4));
  } else {
    y = 1.0 - 0.5 * z + z * z * (4.166664568298827e-2 + z * (-1.388731625493765e-3 + z * 2.443315711809948e-5));
  }
  if ((q & 2) !== 0) {
    y = -y;
  }
  return y;
}

function sin(x: f32): f32 {
  return _sincos(x, 0);
}

function cos(x: f32): f32 {
  return _sincos(x, 1);
}

function tan(x: f32): f32 {
  return sin(x) / cos(x);
}

function pow(x: f32, y: f32): f32 {
  if (y === 0.0) return 1.0;
  if (x === 1.0) return 1.0;
  if (x === 0.0) {
    if (y > 0.0) return 0.0;
    return ${INF};
  }
  let a = x;
  let negative = 0;
  if (x < 0.0) {
    if (floor(y) !== y) return ${NAN};
    a = 0.0 - x;
    if (floor(y * 0.5) * 2.0 !== y) negative = 1;
  }
  let r = exp(y * log(a));
  if (negative !== 0) r = -r;
  return r;
}
`;

export const MATHLIB_FUNCTIONS: Map<string, JsFunction> = new Map(
  parseJsModule(MATHLIB_SOURCE).map((fn) => [fn.name, fn])
);

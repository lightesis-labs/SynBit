import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { prepareJsTree } from "./desugar.ts";
import { buildNativeAddon } from "./native/build.mjs";

export type ScalarType = "i32" | "u32" | "f32";
export type ReturnType = ScalarType | "none";
export type Backend = "gpu" | "vulkan" | "cpu" | "auto";
export type TypedArray32 = Int32Array | Uint32Array | Float32Array;

export interface Program {
  code: number[];
  consts: number[];
  n_regs: number;
  scalars: ScalarType[];
  arrays: ScalarType[];
  returns: ReturnType;
  budget: number;
  scalar_names?: string[];
  array_names?: string[];
  shared?: number[];
}

export interface Step {
  program: number;
  n: number;
  scalars?: number[];
  arrays: number[];
  out: number;
}

export interface NativeBridge {
  loadCore(path: string): boolean;
  request(json: string): string;
  hasRunDirect(): boolean;
  runDirect(json: string, buffers: TypedArray32[], out: TypedArray32): string;
  vulkanSteps(json: string, buffers: TypedArray32[]): string;
  vulkanResident(json: string, data?: TypedArray32 | null): string;
  cudaResident(json: string, data?: TypedArray32 | null): string;
}

export class SynBitError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SynBitError";
  }
}

const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "..");
let cachedBridge: NativeBridge | null = null;

function coreLibName(): string {
  if (process.platform === "win32") return "synbit_core.dll";
  if (process.platform === "darwin") return "libsynbit_core.dylib";
  return "libsynbit_core.so";
}

function findCoreLibrary(): string {
  const fromEnv = process.env.SYNBIT_CORE_LIBRARY;
  if (fromEnv && fs.existsSync(fromEnv)) return fromEnv;

  const name = coreLibName();
  const candidates = [
    path.join(here, name),
    path.join(repoRoot, "rust", "target", "release", name),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) return candidate;
  }
  throw new SynBitError(
    `Cannot find ${name}. Build Rust core first or set SYNBIT_CORE_LIBRARY.`
  );
}

export function getNativeBridge(): NativeBridge {
  if (cachedBridge) return cachedBridge;
  const addonPath = path.join(here, "synbit_node.node");
  if (!fs.existsSync(addonPath)) {
    buildNativeAddon();
  }
  const req = createRequire(import.meta.url);
  const bridge = req(addonPath) as NativeBridge;
  bridge.loadCore(findCoreLibrary());
  cachedBridge = bridge;
  return bridge;
}

export function parseCoreReply<T>(raw: string): T {
  const parsed = JSON.parse(raw) as { ok?: T; error?: string };
  if (parsed.error !== undefined) {
    throw new SynBitError(parsed.error);
  }
  return parsed.ok as T;
}

export function coreRequest<T>(op: string, args: Record<string, unknown> = {}): T {
  const bridge = getNativeBridge();
  const raw = bridge.request(JSON.stringify({ op, ...args }));
  return parseCoreReply<T>(raw);
}

export function floatToBits(value: number): number {
  const buf = new ArrayBuffer(4);
  const view = new DataView(buf);
  view.setFloat32(0, value, true);
  return view.getUint32(0, true);
}

export function bitsToTypedValue(bits: number, kind: ReturnType): number {
  const u = bits >>> 0;
  if (kind === "u32") return u;
  if (kind === "i32") return u | 0;
  if (kind === "f32") {
    const buf = new ArrayBuffer(4);
    const view = new DataView(buf);
    view.setUint32(0, u, true);
    return view.getFloat32(0, true);
  }
  return 0;
}

export function encodeScalar(value: number, kind: ScalarType): number {
  if (kind === "f32") return floatToBits(value);
  return value >>> 0;
}

export function arrayAsU32View(arr: TypedArray32): Uint32Array {
  return new Uint32Array(arr.buffer, arr.byteOffset, arr.length);
}

export function writeU32IntoTypedArray(target: TypedArray32, words: number[]): void {
  const view = arrayAsU32View(target);
  if (words.length !== view.length) {
    throw new SynBitError(`array length mismatch: expected ${view.length}, got ${words.length}`);
  }
  for (let i = 0; i < words.length; i++) {
    view[i] = words[i] >>> 0;
  }
}

/**
 * Compile a TypeScript/JavaScript SynBit kernel (and any helper functions)
 * into a verified SynBit Program using the Rust core compiler.
 */
export function compileSource(
  source: string,
  options: { budget?: number } = {}
): Program {
  const budget = options.budget ?? 1 << 24;
  const tree = prepareJsTree(source);
  return coreRequest<Program>("compile", { tree, budget });
}

export function verifyProgram(program: Program): boolean {
  return coreRequest<boolean>("verify", { program });
}

/** Encode a Program into compact bytes ending in a checksum. */
export function encode(program: Program): Uint8Array {
  return Uint8Array.from(coreRequest<number[]>("encode", { program }));
}

/** Read bytes written by `encode`; throws when they are damaged. */
export function decode(data: Uint8Array | number[]): Program {
  return coreRequest<Program>("decode", { data: Array.from(data) });
}

export function translatePtx(program: Program, arch = 75): string {
  return coreRequest<string>("ptx", { program, arch });
}

export function translateSpirv(program: Program, denormPreserve = true): number[] {
  return coreRequest<number[]>("spirv", { program, denorm_preserve: denormPreserve });
}

export interface RunOptions {
  scalars?: number[];
  arrays?: TypedArray32[];
  backend?: Backend;
  device?: number;
}

export interface RunResult {
  /** Per-thread return values converted to each thread's declared return type. */
  out: TypedArray32;
  /** Raw 32-bit unsigned bit patterns returned by the kernel. */
  rawOut: Uint32Array;
  kernelMs: number | null;
}

function makeTypedBuffer(kind: ReturnType, length: number): TypedArray32 {
  if (kind === "i32") return new Int32Array(length);
  if (kind === "f32") return new Float32Array(length);
  return new Uint32Array(length);
}

function makeTypedOutput(kind: ReturnType, raw: number[]): TypedArray32 {
  const u32 = Uint32Array.from(raw, (v) => v >>> 0);
  if (kind === "i32") return new Int32Array(u32.buffer);
  if (kind === "f32") return new Float32Array(u32.buffer);
  return u32;
}

/**
 * Execute a compiled SynBit program on CPU, CUDA (`gpu`), Vulkan, or `auto`
 * (whichever has been measured quicker).
 * Uses zero-JSON-copy `synbit_run` pointer path when available in synbit_core.
 */
export function run(
  program: Program,
  n: number,
  options: RunOptions = {}
): RunResult {
  const backend = options.backend ?? "gpu";
  const scalars = options.scalars ?? [];
  const arrays = options.arrays ?? [];
  const device = options.device ?? 0;

  if (scalars.length !== program.scalars.length || arrays.length !== program.arrays.length) {
    throw new SynBitError(
      `wrong number of arguments: expected ${program.scalars.length} scalars and ${program.arrays.length} arrays`
    );
  }
  const scalarBits = scalars.map((v, idx) => encodeScalar(v, program.scalars[idx]));
  const bridge = getNativeBridge();

  if (bridge.hasRunDirect()) {
    const out = makeTypedBuffer(program.returns, n);
    const meta = JSON.stringify({
      backend,
      program,
      scalars: scalarBits,
      device,
    });
    const res = parseCoreReply<{ kernel_ms: number | null }>(
      bridge.runDirect(meta, arrays, out)
    );
    return {
      out,
      rawOut: arrayAsU32View(out),
      kernelMs: res.kernel_ms ?? null,
    };
  }

  const jsonArrays = arrays.map((a) => Array.from(arrayAsU32View(a)));
  const res = coreRequest<{ out: number[]; arrays: number[][]; kernel_ms: number | null }>(
    backend,
    {
      program,
      n,
      scalars: scalarBits,
      arrays: jsonArrays,
      device,
    }
  );
  for (let i = 0; i < arrays.length; i++) {
    writeU32IntoTypedArray(arrays[i], res.arrays[i]);
  }
  const rawOut = Uint32Array.from(res.out, (v) => v >>> 0);
  return {
    out: makeTypedOutput(program.returns, res.out),
    rawOut,
    kernelMs: res.kernel_ms ?? null,
  };
}

/**
 * Run a sequence of Vulkan kernels directly over caller-owned TypedArrays
 * without copying bulk array data through JSON.
 */
export function vulkanSteps(
  programs: Program[],
  steps: Step[],
  buffers: TypedArray32[],
  options: { repeats?: number; device?: number } = {}
): { ms: number[]; gpu_ms: number[] } {
  const encoded = steps.map((step) => {
    const prog = programs[step.program];
    if (!prog) throw new SynBitError(`unknown program index ${step.program}`);
    const scalars = step.scalars ?? [];
    if (scalars.length !== prog.scalars.length) {
      throw new SynBitError(`step scalar count mismatch`);
    }
    return {
      program: step.program,
      n: step.n,
      scalars: scalars.map((v, idx) => encodeScalar(v, prog.scalars[idx])),
      arrays: step.arrays,
      out: step.out,
    };
  });
  const payload = JSON.stringify({
    programs,
    steps: encoded,
    repeats: options.repeats ?? 1,
    device: options.device ?? 0,
  });
  const bridge = getNativeBridge();
  return parseCoreReply<{ ms: number[]; gpu_ms: number[] }>(
    bridge.vulkanSteps(payload, buffers)
  );
}

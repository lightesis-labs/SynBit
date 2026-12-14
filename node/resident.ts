import {
  encodeScalar,
  getNativeBridge,
  parseCoreReply,
  SynBitError,
  type Program,
  type TypedArray32,
} from "./core.ts";

export interface DeviceBuffer {
  readonly id: number;
  readonly words: number;
}

/**
 * Long-lived Vulkan GPU context: keeps compiled kernels and device buffers resident
 * across multiple launches and transfers TypedArrays via raw pointers (no JSON copy).
 */
export class VulkanSession {
  readonly ctx: number;
  private nextBufferId = 1;
  private nextKernelKey = 1;
  private readonly kernelKeys = new WeakMap<Program, number>();
  private closed = false;

  private constructor(ctx: number) {
    this.ctx = ctx;
  }

  static open(device = 0): VulkanSession {
    const res = VulkanSession.call<{ ctx: number }>("open", { device });
    return new VulkanSession(res.ctx);
  }

  private static call<T>(
    op: string,
    args: Record<string, unknown> = {},
    data?: TypedArray32 | null
  ): T {
    const bridge = getNativeBridge();
    const raw = bridge.vulkanResident(JSON.stringify({ op, ...args }), data ?? null);
    return parseCoreReply<T>(raw);
  }

  private ensureOpen(): void {
    if (this.closed) throw new SynBitError("VulkanSession is already closed");
  }

  private resolveId(buf: DeviceBuffer | number): number {
    return typeof buf === "number" ? buf : buf.id;
  }

  budget(): unknown {
    this.ensureOpen();
    return VulkanSession.call("budget", { ctx: this.ctx });
  }

  alloc(words: number): DeviceBuffer {
    this.ensureOpen();
    const id = this.nextBufferId++;
    VulkanSession.call("alloc", { ctx: this.ctx, id, words });
    return { id, words };
  }

  upload(data: TypedArray32, target?: DeviceBuffer | number): DeviceBuffer {
    this.ensureOpen();
    let id: number;
    let words: number;
    if (target === undefined) {
      id = this.nextBufferId++;
      words = data.length;
      VulkanSession.call("alloc", { ctx: this.ctx, id, words });
    } else {
      id = this.resolveId(target);
      words = typeof target === "number" ? data.length : target.words;
    }
    VulkanSession.call("upload", { ctx: this.ctx, id }, data);
    return { id, words };
  }

  download<T extends TypedArray32 = Uint32Array>(
    source: DeviceBuffer,
    into?: T
  ): T {
    this.ensureOpen();
    const out = (into ?? new Uint32Array(source.words)) as T;
    if (out.length < source.words) {
      throw new SynBitError(
        `download buffer too small: ${out.length} < ${source.words}`
      );
    }
    VulkanSession.call("download", { ctx: this.ctx, id: source.id }, out);
    return out;
  }

  free(buf: DeviceBuffer | number): void {
    this.ensureOpen();
    VulkanSession.call("free", { ctx: this.ctx, id: this.resolveId(buf) });
  }

  begin(): void {
    this.ensureOpen();
    VulkanSession.call("begin", { ctx: this.ctx });
  }

  flush(): void {
    this.ensureOpen();
    VulkanSession.call("flush", { ctx: this.ctx });
  }

  run(
    program: Program,
    n: number,
    options: {
      scalars?: number[];
      arrays?: Array<DeviceBuffer | number>;
      out: DeviceBuffer | number;
      defer?: boolean;
    }
  ): void {
    this.ensureOpen();
    const scalars = options.scalars ?? [];
    const arrays = options.arrays ?? [];
    if (scalars.length !== program.scalars.length || arrays.length !== program.arrays.length) {
      throw new SynBitError("wrong number of arguments for kernel");
    }

    let key = this.kernelKeys.get(program);
    let sendProgram: Program | null = null;
    if (key === undefined) {
      key = this.nextKernelKey++;
      this.kernelKeys.set(program, key);
      sendProgram = program;
    }

    VulkanSession.call("run", {
      ctx: this.ctx,
      key,
      program: sendProgram,
      n,
      scalars: scalars.map((v, idx) => encodeScalar(v, program.scalars[idx])),
      arrays: arrays.map((a) => this.resolveId(a)),
      out: this.resolveId(options.out),
      defer: options.defer ?? false,
    });
  }

  close(): void {
    if (!this.closed) {
      this.closed = true;
      VulkanSession.call("close", { ctx: this.ctx });
    }
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

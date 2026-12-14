import {
  encodeScalar,
  getNativeBridge,
  parseCoreReply,
  SynBitError,
  type NativeBridge,
  type Program,
  type ScalarType,
  type TypedArray32,
} from "./core.ts";

/** An array kept on the card. `words` is its current length. */
export interface DeviceBuffer {
  readonly id: number;
  readonly words: number;
}

export type Fold = "add" | "min" | "max";

/** One entry per group, keys ascending; only the folds that were asked for. */
export interface Groups {
  key: DeviceBuffer;
  count: DeviceBuffer;
  add?: DeviceBuffer;
  min?: DeviceBuffer;
  max?: DeviceBuffer;
}

type Buffer = { id: number; words: number };
type Call = NativeBridge["vulkanResident"];

/** A fill value must be stored exactly: nothing is rounded or wrapped. */
function encodeFill(value: number, kind: ScalarType): number {
  if (kind === "f32") {
    if (typeof value !== "number") throw new SynBitError("fill value must be a number");
  } else if (kind === "i32" || kind === "u32") {
    const [low, high] = kind === "i32" ? [-(2 ** 31), 2 ** 31 - 1] : [0, 2 ** 32 - 1];
    if (!Number.isInteger(value) || value < low || value > high) {
      throw new SynBitError(`fill value ${value} is not a ${kind}`);
    }
  } else {
    throw new SynBitError(`unknown element type "${kind}"`);
  }
  return encodeScalar(value, kind);
}

function sortFlag(descending: boolean = false): boolean {
  if (typeof descending !== "boolean") throw new SynBitError("descending must be true or false");
  return descending;
}

/**
 * A long-lived GPU context: compiled kernels and arrays stay on the card across
 * launches and table operations, so results go from one step to the next
 * without being copied to the host.
 *
 * Element types are not stored with a buffer: table operations take them as
 * arguments.
 */
export abstract class ResidentSession {
  readonly ctx: number;
  private readonly send: Call;
  private nextBufferId = 1;
  private nextKernelKey = 1;
  private readonly kernelKeys = new WeakMap<Program, { id: number; built: boolean }>();
  private readonly buffers = new Map<number, Buffer>();
  private closed = false;

  protected constructor(send: Call, device: number) {
    this.send = send;
    this.ctx = parseCoreReply<{ ctx: number }>(send(JSON.stringify({ op: "open", device }))).ctx;
  }

  protected call<T>(op: string, args: Record<string, unknown> = {}, data?: TypedArray32 | null): T {
    if (this.closed) throw new SynBitError(`${this.constructor.name} is already closed`);
    const request = JSON.stringify({ ...args, op, ctx: this.ctx });
    return parseCoreReply<T>(this.send(request, data ?? null));
  }

  private own(buf: DeviceBuffer | number): Buffer {
    const id = typeof buf === "number" ? buf : buf?.id;
    const held = this.buffers.get(id);
    // Ids are only numbers: a buffer of another session must not name one of ours.
    if (held === undefined || (typeof buf !== "number" && buf !== held)) {
      throw new SynBitError("buffer was freed or belongs to another session");
    }
    return held;
  }

  private fresh(): Buffer {
    return { id: this.nextBufferId++, words: 0 };
  }

  private keep(buf: Buffer, words: number): Buffer {
    buf.words = words;
    this.buffers.set(buf.id, buf);
    return buf;
  }

  alloc(words: number): DeviceBuffer {
    if (!Number.isSafeInteger(words) || words < 0) {
      throw new SynBitError(`alloc needs a whole number of words, got ${words}`);
    }
    const buf = this.fresh();
    this.call("alloc", { id: buf.id, words });
    return this.keep(buf, words);
  }

  upload(data: TypedArray32, target?: DeviceBuffer | number): DeviceBuffer {
    const buf = target === undefined ? this.fresh() : this.own(target);
    this.call("upload", { id: buf.id }, data);
    return this.keep(buf, data.length);
  }

  download<T extends TypedArray32 = Uint32Array>(source: DeviceBuffer, into?: T): T {
    const buf = this.own(source);
    const out = (into ?? new Uint32Array(buf.words)) as T;
    if (!(out instanceof Int32Array || out instanceof Uint32Array || out instanceof Float32Array)) {
      throw new SynBitError("download needs an Int32Array, Uint32Array or Float32Array");
    }
    if (out.length < buf.words) {
      throw new SynBitError(`download buffer too small: ${out.length} < ${buf.words}`);
    }
    if (buf.words === 0) {
      // Nothing to copy; faults of queued launches are still reported.
      this.call("flush");
      return out;
    }
    // The core wants exactly the stored length; a longer array keeps its tail.
    const exact = new Uint32Array(out.buffer, out.byteOffset, buf.words);
    this.call("download", { id: buf.id }, exact);
    return out;
  }

  free(buf: DeviceBuffer | number): void {
    const held = this.own(buf);
    this.call("free", { id: held.id });
    this.buffers.delete(held.id);
    held.words = 0;
  }

  flush(): void {
    this.call("flush");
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
    const scalars = options.scalars ?? [];
    const arrays = (options.arrays ?? []).map((a) => this.own(a).id);
    if (scalars.length !== program.scalars.length || arrays.length !== program.arrays.length) {
      throw new SynBitError("wrong number of arguments for kernel");
    }
    const out = this.own(options.out);
    if (arrays.includes(out.id)) throw new SynBitError("output buffer is also an argument");

    let key = this.kernelKeys.get(program);
    if (key === undefined) {
      key = { id: this.nextKernelKey++, built: false };
      this.kernelKeys.set(program, key);
    }
    try {
      this.call("run", {
        key: key.id,
        // The program goes to the core until one launch has succeeded.
        program: key.built ? null : program,
        n,
        scalars: scalars.map((v, idx) => encodeScalar(v, program.scalars[idx])),
        arrays,
        out: out.id,
        defer: options.defer ?? false,
      });
    } catch (error) {
      out.words = 0;
      throw error;
    }
    out.words = n;
    if (n === 0) {
      // Nothing was launched: the core has not built the kernel and keeps no
      // output, so the empty array is stored here.
      this.call("upload", { id: out.id }, new Uint32Array(0));
    } else {
      key.built = true;
    }
  }

  /** Run one table operation whose outputs all have the same, returned, length. */
  private table(op: string, args: Record<string, unknown>, outputs: Buffer[]): void {
    const { rows } = this.call<{ rows: number }>(op, args);
    for (const buf of outputs) this.keep(buf, rows);
  }

  /** Int32 row numbers that order `keys` (stable). */
  argsort(keys: DeviceBuffer, kind: ScalarType, options: { descending?: boolean } = {}): DeviceBuffer {
    const out = this.fresh();
    const descending = sortFlag(options.descending);
    this.table("argsort", { keys: this.own(keys).id, kind, descending, out: out.id }, [out]);
    return out;
  }

  /** The values in order (stable). */
  sort(values: DeviceBuffer, kind: ScalarType, options: { descending?: boolean } = {}): DeviceBuffer {
    const out = this.fresh();
    const descending = sortFlag(options.descending);
    this.table("sort", { values: this.own(values).id, kind, descending, out: out.id }, [out]);
    return out;
  }

  /**
   * `values[rows]` for Int32 `rows`. With `fill`, a negative row (a left join
   * without a match) gives that value instead of an index error.
   */
  take(
    values: DeviceBuffer,
    rows: DeviceBuffer,
    fill?: { value: number; kind: ScalarType }
  ): DeviceBuffer {
    const out = this.fresh();
    this.table(
      "take",
      {
        values: this.own(values).id,
        rows: this.own(rows).id,
        fill: fill === undefined ? null : encodeFill(fill.value, fill.kind),
        out: out.id,
      },
      [out]
    );
    return out;
  }

  /**
   * Group `keys` and fold `aggregate.values` per group. Without `aggregate` only
   * keys and counts are returned. Float sums are folded in a fixed order.
   */
  groupBy(
    keys: DeviceBuffer,
    kind: ScalarType,
    aggregate?: { values: DeviceBuffer; kind: ScalarType; folds: Fold[] }
  ): Groups {
    const folds = [...new Set(aggregate?.folds ?? [])];
    if (aggregate !== undefined && folds.length === 0) {
      throw new SynBitError("give at least one fold, or no aggregate");
    }
    const key = this.fresh();
    const count = this.fresh();
    const groups: Groups = { key, count };
    const out: Record<string, number> = { key: key.id, count: count.id };
    const outputs = [key, count];
    for (const fold of folds) {
      if (fold !== "add" && fold !== "min" && fold !== "max") {
        throw new SynBitError(`unknown fold "${fold}"`);
      }
      const buf = this.fresh();
      groups[fold] = buf;
      out[fold] = buf.id;
      outputs.push(buf);
    }
    this.table(
      "group_by",
      {
        keys: this.own(keys).id,
        kind,
        ops: folds,
        values: aggregate === undefined ? null : this.own(aggregate.values).id,
        values_kind: aggregate?.kind ?? null,
        out,
      },
      outputs
    );
    return groups;
  }

  /**
   * Int32 row numbers of the pairs with equal keys, in left order, the matches
   * of one left row in right order. `how: "left"` also keeps left rows without
   * a match, with right row -1.
   */
  join(
    left: DeviceBuffer,
    right: DeviceBuffer,
    kind: ScalarType,
    options: { how?: "inner" | "left" } = {}
  ): { left: DeviceBuffer; right: DeviceBuffer } {
    const leftRows = this.fresh();
    const rightRows = this.fresh();
    this.table(
      "join",
      {
        left: this.own(left).id,
        right: this.own(right).id,
        kind,
        how: options.how ?? "inner",
        out: [leftRows.id, rightRows.id],
      },
      [leftRows, rightRows]
    );
    return { left: leftRows, right: rightRows };
  }

  close(): void {
    if (!this.closed) {
      this.call("close");
      this.closed = true;
      this.buffers.clear();
    }
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

/** A resident context on an NVIDIA card. */
export class CudaSession extends ResidentSession {
  static open(device = 0): CudaSession {
    const bridge = getNativeBridge();
    return new CudaSession((json, data) => bridge.cudaResident(json, data), device);
  }
}

/** A resident context on any Vulkan GPU. */
export class VulkanSession extends ResidentSession {
  static open(device = 0): VulkanSession {
    const bridge = getNativeBridge();
    return new VulkanSession((json, data) => bridge.vulkanResident(json, data), device);
  }

  budget(): unknown {
    return this.call("budget");
  }

  /** Drop launches that were queued but not yet waited for. */
  begin(): void {
    this.call("begin");
  }
}

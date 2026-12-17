import http from "node:http";

export type WireType = "i32" | "u32" | "f32";
export type WireArray = Int32Array | Uint32Array | Float32Array;

export interface ServerHealth {
  status: string;
  ready: boolean;
  shutting_down: boolean;
  backend: string;
  argument: WireType;
  returns: WireType;
  max_batch: number;
  in_flight: number;
}

export interface ClientOptions {
  /** Most requests to coalesce into one `POST /batch` when using `submit`. */
  batchMaxSize?: number;
  /** Milliseconds `submit` waits for company before sending; 0 sends at the end of the current event-loop turn. */
  batchMaxWaitMs?: number;
  /** Socket timeout in milliseconds; 0 disables it. */
  timeoutMs?: number;
}

export class SynbitServerError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(`synbit-server HTTP ${status}: ${detail}`);
    this.name = "SynbitServerError";
    this.status = status;
    this.detail = detail;
  }
}

const RETRYABLE = new Set(["ECONNRESET", "EPIPE", "ECONNABORTED"]);

function encode(values: ArrayLike<number>, type: WireType): Buffer {
  if (values.length === 0) throw new RangeError("batch must not be empty");
  // The wire is little-endian; every platform this runs on is too, and the check keeps it honest.
  if (new Uint8Array(new Uint16Array([1]).buffer)[0] !== 1) throw new Error("big-endian hosts are not supported");
  const typed =
    type === "i32"
      ? values instanceof Int32Array
        ? values
        : Int32Array.from(values)
      : type === "u32"
        ? values instanceof Uint32Array
          ? values
          : Uint32Array.from(values)
        : values instanceof Float32Array
          ? values
          : Float32Array.from(values);
  return Buffer.from(typed.buffer, typed.byteOffset, typed.byteLength);
}

function decode(raw: Buffer, type: WireType): WireArray {
  if (raw.length % 4 !== 0) throw new Error(`server returned ${raw.length} bytes, not a multiple of 4`);
  if (raw.byteOffset % 4 === 0) {
    const len = raw.byteLength / 4;
    return type === "i32"
      ? new Int32Array(raw.buffer, raw.byteOffset, len)
      : type === "u32"
        ? new Uint32Array(raw.buffer, raw.byteOffset, len)
        : new Float32Array(raw.buffer, raw.byteOffset, len);
  }
  const bytes = new Uint8Array(raw).buffer; // copy only when the slice is unaligned
  return type === "i32" ? new Int32Array(bytes) : type === "u32" ? new Uint32Array(bytes) : new Float32Array(bytes);
}

interface Pending {
  value: number;
  resolve: (answer: number) => void;
  reject: (error: Error) => void;
}

/**
 * HTTP keep-alive client for `synbit-server`.
 *
 * `query` sends one value; `batch` sends an array as one binary request (no parsing,
 * one GPU launch); `submit` queues single values and coalesces the ones issued in the
 * same turn into `batch` calls, so many concurrent callers share one round trip.
 */
export class SynbitServerClient {
  private readonly baseUrl: URL;
  private readonly agent: http.Agent;
  private readonly options: Required<ClientOptions>;
  private types: { argument: WireType; returns: WireType } | null = null;
  private typesInFlight: Promise<void> | null = null;
  private pending: Pending[] = [];
  private cancelFlush: (() => void) | null = null;
  private closed = false;

  constructor(url = "http://127.0.0.1:8080", maxSockets = 64, options: ClientOptions = {}) {
    this.baseUrl = new URL(url);
    if (this.baseUrl.protocol !== "http:") throw new TypeError(`expected an http:// URL, got ${url}`);
    this.agent = new http.Agent({ keepAlive: true, maxSockets });
    this.options = {
      batchMaxSize: options.batchMaxSize ?? 4096,
      batchMaxWaitMs: options.batchMaxWaitMs ?? 0,
      timeoutMs: options.timeoutMs ?? 30000,
    };
    if (!(this.options.batchMaxSize >= 1)) throw new RangeError("batchMaxSize must be at least 1");
  }

  private send(method: string, path: string, body?: Buffer, contentType?: string): Promise<Buffer> {
    if (this.closed) return Promise.reject(new Error("SynbitServerClient is closed"));
    const attempt = (retry: boolean): Promise<Buffer> =>
      new Promise<Buffer>((resolve, reject) => {
        const headers: http.OutgoingHttpHeaders = {};
        if (body) {
          headers["Content-Length"] = body.length;
          if (contentType) headers["Content-Type"] = contentType;
        }
        const req = http.request(
          {
            hostname: this.baseUrl.hostname,
            port: this.baseUrl.port,
            path: `${this.baseUrl.pathname.replace(/\/$/, "")}${path}`,
            method,
            agent: this.agent,
            headers,
            timeout: this.options.timeoutMs || undefined,
          },
          (res) => {
            const chunks: Buffer[] = [];
            res.on("data", (c: Buffer) => chunks.push(c));
            res.on("error", reject);
            res.on("end", () => {
              const data = Buffer.concat(chunks);
              if ((res.statusCode ?? 500) >= 400) {
                reject(new SynbitServerError(res.statusCode ?? 500, data.toString("utf8")));
              } else {
                resolve(data);
              }
            });
          },
        );
        req.on("timeout", () => req.destroy(new Error(`synbit-server request timed out after ${this.options.timeoutMs} ms`)));
        req.on("error", (error: NodeJS.ErrnoException) => {
          // a pooled socket the server already closed; the computation is pure, so asking again is safe
          if (retry && error.code && RETRYABLE.has(error.code)) attempt(false).then(resolve, reject);
          else reject(error);
        });
        req.end(body);
      });
    return attempt(true);
  }

  async health(): Promise<ServerHealth> {
    const info = JSON.parse((await this.send("GET", "/healthz")).toString("utf8")) as ServerHealth;
    this.types = { argument: info.argument, returns: info.returns };
    return info;
  }

  async stats(): Promise<Record<string, number | string | boolean>> {
    return JSON.parse((await this.send("GET", "/stats")).toString("utf8"));
  }

  async query(value: number): Promise<string> {
    return (await this.send("GET", `/?q=${encodeURIComponent(String(value))}`)).toString("utf8");
  }

  private async wireTypes(): Promise<{ argument: WireType; returns: WireType }> {
    if (!this.types) {
      this.typesInFlight ??= this.health().then(
        () => undefined,
        (error) => {
          this.typesInFlight = null;
          throw error;
        },
      );
      await this.typesInFlight;
    }
    return this.types!;
  }

  /** Send a whole array in one request; the answers come back as a typed array of the kernel's return type. */
  async batch(values: ArrayLike<number>, argument?: WireType, returns?: WireType): Promise<WireArray> {
    const types = argument && returns ? { argument, returns } : await this.wireTypes();
    const raw = await this.send(
      "POST",
      "/batch",
      encode(values, argument ?? types.argument),
      "application/octet-stream",
    );
    return decode(raw, returns ?? types.returns);
  }

  /** Queue one value; calls made in the same turn travel together in one `POST /batch`. */
  submit(value: number): Promise<number> {
    if (this.closed) return Promise.reject(new Error("SynbitServerClient is closed"));
    return new Promise<number>((resolve, reject) => {
      this.pending.push({ value, resolve, reject });
      if (this.pending.length >= this.options.batchMaxSize) this.flush();
      else this.scheduleFlush();
    });
  }

  private scheduleFlush(): void {
    if (this.cancelFlush) return;
    const run = () => {
      this.cancelFlush = null;
      this.flush();
    };
    if (this.options.batchMaxWaitMs > 0) {
      const timer = setTimeout(run, this.options.batchMaxWaitMs);
      this.cancelFlush = () => clearTimeout(timer);
    } else {
      const immediate = setImmediate(run);
      this.cancelFlush = () => clearImmediate(immediate);
    }
  }

  private flush(): void {
    this.cancelFlush?.();
    this.cancelFlush = null;
    while (this.pending.length > 0) {
      const group = this.pending.splice(0, this.options.batchMaxSize);
      this.batch(group.map((p) => p.value)).then(
        (answers) => group.forEach((p, i) => p.resolve(answers[i])),
        (error: Error) => group.forEach((p) => p.reject(error)),
      );
    }
  }

  /** Answer many values with one GET each, `concurrency` at a time (use `batch` or `submit` for speed). */
  async queryMany(values: number[], concurrency = 64): Promise<string[]> {
    const results = new Array<string>(values.length);
    let cursor = 0;
    const workers = Array.from({ length: Math.min(concurrency, values.length) }, async () => {
      while (cursor < values.length) {
        const idx = cursor++;
        results[idx] = await this.query(values[idx]);
      }
    });
    await Promise.all(workers);
    return results;
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    const error = new Error("SynbitServerClient is closed");
    for (const p of this.pending.splice(0)) p.reject(error);
    this.cancelFlush?.();
    this.cancelFlush = null;
    this.agent.destroy();
  }
}

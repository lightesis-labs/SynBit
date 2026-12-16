"""Sync and async HTTP keep-alive clients for `synbit-server`.

Supports single queries (`GET /?q=`), zero-parse binary batching (`POST /batch`),
health/stats inspection (`/healthz`, `/stats`), and client-side micro-batching
(`AsyncServerClient.submit`) so concurrent asyncio coroutines coalesce into one
binary batch request over the wire.
"""
import asyncio
from collections import deque
import http.client
import json
import queue
import threading
from urllib.parse import quote, urlsplit

import numpy as np

from .agent import DTYPES
from .toolkit import as_dtype

# Below this, the plain read is as fast or faster than filling an array.
_DIRECT_READ_BYTES = 1 << 16
_WIRE_DTYPES = {name: np.dtype(dtype).newbyteorder("<") for name, dtype in DTYPES.items()}


class ServerError(RuntimeError):
    """Raised when synbit-server rejects or fails a request."""

    def __init__(self, status: int, message: str):
        super().__init__(f"synbit-server HTTP {status}: {message}")
        self.status = status
        self.message = message


def _parse_url(url: str):
    parts = urlsplit(url)
    if parts.scheme != "http" or not parts.hostname:
        raise ValueError(f"expected an http:// URL, got {url!r}")
    port = parts.port or 80
    base_path = parts.path.rstrip("/")
    host_header = f"{parts.hostname}:{port}" if parts.port else parts.hostname
    if ":" in parts.hostname and not parts.hostname.startswith("["):
        host_header = f"[{parts.hostname}]:{port}" if parts.port else f"[{parts.hostname}]"
    return parts.hostname, port, host_header, base_path


def _encode_batch(values, dtype: str) -> memoryview:
    """The bytes to send; a view of `values` itself when it already has the wire layout."""
    if dtype not in _WIRE_DTYPES:
        raise ValueError(f"dtype must be one of {sorted(_WIRE_DTYPES)}, got {dtype!r}")
    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"need a one-dimensional array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("batch must not be empty")
    typed = arr if arr.dtype == DTYPES[dtype] else as_dtype(arr, dtype)
    return memoryview(np.ascontiguousarray(typed, dtype=_WIRE_DTYPES[dtype]).view(np.uint8))


def _decode_batch(raw, dtype: str) -> np.ndarray:
    """A writable array of the answers; `raw` is reused when it is already writable."""
    if dtype not in _WIRE_DTYPES:
        raise ValueError(f"out_dtype must be one of {sorted(_WIRE_DTYPES)}, got {dtype!r}")
    if len(raw) % 4 != 0:
        raise RuntimeError(f"server returned {len(raw)} bytes, not a multiple of 4")
    wire = np.frombuffer(raw, dtype=_WIRE_DTYPES[dtype])
    return wire.astype(DTYPES[dtype], copy=not wire.flags.writeable)


def _read_into_array(resp: http.client.HTTPResponse) -> np.ndarray:
    """A response of known length, received straight into the array it becomes."""
    data = np.empty(resp.length, np.uint8)
    view = memoryview(data)
    got = 0
    while got < len(view):
        count = resp.readinto(view[got:])
        if not count:
            raise http.client.IncompleteRead(bytes(view[:got]), len(view) - got)
        got += count
    return data


def _decode_json_error(status: int, body: bytes) -> ServerError:
    return ServerError(status, body.decode("utf-8", errors="replace"))


class ServerClient:
    """Thread-safe synchronous keep-alive client for `synbit-server`."""

    def __init__(self, url: str = "http://127.0.0.1:8080", timeout: float = 30.0, pool_size: int = 16):
        self.host, self.port, self.host_header, self.base_path = _parse_url(url)
        self.timeout = timeout
        self._pool: queue.LifoQueue[http.client.HTTPConnection] = queue.LifoQueue(maxsize=pool_size)
        self._lock = threading.Lock()
        self._closed = False
        self._argument: str | None = None
        self._returns: str | None = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _borrow(self) -> tuple[http.client.HTTPConnection, bool]:
        if self._closed:
            raise RuntimeError("ServerClient is closed")
        try:
            return self._pool.get_nowait(), True
        except queue.Empty:
            return http.client.HTTPConnection(self.host, self.port, timeout=self.timeout), False

    def _release(self, conn: http.client.HTTPConnection, healthy: bool):
        if not healthy or self._closed:
            conn.close()
            return
        try:
            self._pool.put_nowait(conn)
        except queue.Full:
            conn.close()

    def _request(self, method: str, path: str, body=None, headers: dict | None = None, as_array: bool = False):
        full_path = f"{self.base_path}{path}"
        hdrs = dict(headers or {})
        for attempt in range(2):
            conn, reused = self._borrow()
            healthy = False
            try:
                conn.request(method, full_path, body=body, headers=hdrs)
                resp = conn.getresponse()
                if as_array and resp.status < 400 and (resp.length or 0) >= _DIRECT_READ_BYTES:
                    data = _read_into_array(resp)
                else:
                    data = resp.read()
                will_close = resp.will_close
                healthy = not will_close
                if resp.status >= 400:
                    raise _decode_json_error(resp.status, data)
                return data
            except ConnectionError:  # includes RemoteDisconnected, reset, aborted, broken pipe
                conn.close()
                if reused and attempt == 0:
                    continue
                raise
            finally:
                self._release(conn, healthy)
        raise RuntimeError("unreachable")

    def health(self) -> dict:
        data = json.loads(self._request("GET", "/healthz"))
        with self._lock:
            self._argument = data.get("argument") or self._argument
            self._returns = data.get("returns") or self._returns
        return data

    def stats(self) -> dict:
        return json.loads(self._request("GET", "/stats"))

    def query(self, value) -> str:
        return self._request("GET", f"/?q={quote(str(value), safe='')}").decode("utf-8")

    def _ensure_types(self, dtype: str | None, out_dtype: str | None) -> tuple[str, str]:
        with self._lock:
            arg, ret = self._argument, self._returns
        if (dtype is None and not arg) or (out_dtype is None and not ret):
            info = self.health()
            arg = info.get("argument")
            ret = info.get("returns")
        return dtype or arg or "i32", out_dtype or ret or "i32"

    def batch(self, values, dtype: str | None = None, out_dtype: str | None = None) -> np.ndarray:
        in_type, out_type = self._ensure_types(dtype, out_dtype)
        payload = _encode_batch(values, in_type)
        raw = self._request(
            "POST",
            "/batch",
            body=payload,
            headers={"Content-Type": "application/octet-stream"},
            as_array=True,
        )
        return _decode_batch(raw, out_type)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
        while True:
            try:
                conn = self._pool.get_nowait()
            except queue.Empty:
                break
            conn.close()


class _AsyncHttpConnection:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self.reader = reader
        self.writer = writer

    def close(self):
        self.writer.close()

    async def send_and_recv(
        self, method: str, path: str, host_header: str, body: bytes | None, content_type: str | None
    ) -> tuple[int, bytes, bool]:
        lines = [f"{method} {path} HTTP/1.1", f"Host: {host_header}", "Connection: keep-alive"]
        if body is not None:
            lines.append(f"Content-Length: {len(body)}")
            if content_type:
                lines.append(f"Content-Type: {content_type}")
        head = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii")
        self.writer.write(head)
        if body:
            self.writer.write(body)
        await self.writer.drain()

        raw_head = await self.reader.readuntil(b"\r\n\r\n")
        header_text = raw_head[:-4].decode("latin1")
        header_lines = header_text.split("\r\n")
        status_parts = header_lines[0].split(" ", 2)
        if len(status_parts) < 2:
            raise RuntimeError(f"malformed HTTP status line: {header_lines[0]!r}")
        status = int(status_parts[1])

        headers: dict[str, str] = {}
        for line in header_lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        close_conn = headers.get("connection", "").lower() == "close"
        te = headers.get("transfer-encoding", "").lower()
        if "chunked" in te:
            chunks = bytearray()
            while True:
                size_line = await self.reader.readuntil(b"\r\n")
                size_hex = size_line[:-2].split(b";", 1)[0].strip()
                chunk_len = int(size_hex, 16)
                if chunk_len == 0:
                    await self.reader.readuntil(b"\r\n")
                    break
                chunks.extend(await self.reader.readexactly(chunk_len))
                await self.reader.readexactly(2)
            payload = bytes(chunks)
        elif "content-length" in headers:
            length = int(headers["content-length"])
            payload = await self.reader.readexactly(length) if length else b""
        else:
            close_conn = True
            payload = await self.reader.read()
        return status, payload, close_conn


class AsyncServerClient:
    """Asyncio HTTP keep-alive client for `synbit-server` with binary batching and micro-batching."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:8080",
        *,
        max_connections: int = 64,
        timeout: float = 30.0,
        batch_max_size: int = 4096,
        batch_max_wait: float = 0.0,
    ):
        if max_connections < 1:
            raise ValueError("max_connections must be at least 1")
        if batch_max_size < 1:
            raise ValueError("batch_max_size must be at least 1")
        self.host, self.port, self.host_header, self.base_path = _parse_url(url)
        self.timeout = timeout
        self.batch_max_size = batch_max_size
        self.batch_max_wait = batch_max_wait

        self._sema = asyncio.Semaphore(max_connections)
        self._idle: deque[_AsyncHttpConnection] = deque()
        self._closed = False
        self._type_lock: asyncio.Lock | None = None
        self._argument: str | None = None
        self._returns: str | None = None

        self._pending: deque[tuple[object, asyncio.Future]] = deque()
        self._has_pending: asyncio.Event | None = None
        self._batch_task: asyncio.Task | None = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()

    async def _acquire(self) -> tuple[_AsyncHttpConnection, bool]:
        if self._closed:
            raise RuntimeError("AsyncServerClient is closed")
        while self._idle:
            conn = self._idle.pop()
            if not conn.writer.is_closing():
                return conn, True
        reader, writer = await asyncio.open_connection(self.host, self.port)
        return _AsyncHttpConnection(reader, writer), False

    def _release(self, conn: _AsyncHttpConnection, reusable: bool):
        if reusable and not self._closed and not conn.writer.is_closing():
            self._idle.append(conn)
        else:
            conn.close()

    async def _request(
        self, method: str, path: str, body: bytes | None = None, content_type: str | None = None
    ) -> bytes:
        full_path = f"{self.base_path}{path}"
        async with self._sema:
            for attempt in range(2):
                conn, reused = await self._acquire()
                reusable = False
                try:
                    coro = conn.send_and_recv(method, full_path, self.host_header, body, content_type)
                    status, payload, close_conn = (
                        await asyncio.wait_for(coro, timeout=self.timeout) if self.timeout else await coro
                    )
                    reusable = not close_conn
                    if status >= 400:
                        raise _decode_json_error(status, payload)
                    return payload
                except (asyncio.IncompleteReadError, ConnectionError, EOFError):
                    conn.close()
                    if reused and attempt == 0:
                        continue
                    raise
                except BaseException:
                    conn.close()
                    raise
                finally:
                    self._release(conn, reusable)
        raise RuntimeError("unreachable")

    async def health(self) -> dict:
        data = json.loads(await self._request("GET", "/healthz"))
        self._argument = data.get("argument") or self._argument
        self._returns = data.get("returns") or self._returns
        return data

    async def stats(self) -> dict:
        return json.loads(await self._request("GET", "/stats"))

    async def query(self, value) -> str:
        raw = await self._request("GET", f"/?q={quote(str(value), safe='')}")
        return raw.decode("utf-8")

    async def _ensure_types(self, dtype: str | None, out_dtype: str | None) -> tuple[str, str]:
        if (dtype is None and not self._argument) or (out_dtype is None and not self._returns):
            if self._type_lock is None:
                self._type_lock = asyncio.Lock()
            async with self._type_lock:
                if (dtype is None and not self._argument) or (out_dtype is None and not self._returns):
                    await self.health()
        return dtype or self._argument or "i32", out_dtype or self._returns or "i32"

    async def batch(self, values, dtype: str | None = None, out_dtype: str | None = None) -> np.ndarray:
        in_type, out_type = await self._ensure_types(dtype, out_dtype)
        # The transport may keep a view until it has sent it, so give it its own bytes.
        payload = bytes(_encode_batch(values, in_type))
        raw = await self._request("POST", "/batch", body=payload, content_type="application/octet-stream")
        return _decode_batch(raw, out_type)

    async def submit(self, value):
        """Queue one value and await its answer; concurrent calls coalesce into one `POST /batch`."""
        if self._closed:
            raise RuntimeError("AsyncServerClient is closed")
        loop = asyncio.get_running_loop()
        if self._has_pending is None:
            self._has_pending = asyncio.Event()
        if self._batch_task is None or self._batch_task.done():
            self._batch_task = loop.create_task(self._flush_loop())
        fut = loop.create_future()
        self._pending.append((value, fut))
        self._has_pending.set()
        return await fut

    async def submit_many(self, values, dtype: str | None = None, out_dtype: str | None = None) -> list:
        return (await self.batch(values, dtype=dtype, out_dtype=out_dtype)).tolist()

    async def _flush_loop(self):
        assert self._has_pending is not None
        try:
            while not self._closed:
                while not self._pending:
                    if self._closed:
                        return
                    self._has_pending.clear()
                    if not self._pending:
                        await self._has_pending.wait()

                await asyncio.sleep(0)
                if self.batch_max_wait > 0 and len(self._pending) < self.batch_max_size:
                    await asyncio.sleep(self.batch_max_wait)

                group = []
                while self._pending and len(group) < self.batch_max_size:
                    val, fut = self._pending.popleft()
                    if not fut.done():
                        group.append((val, fut))
                if not group:
                    continue

                values = [val for val, _ in group]
                try:
                    answers = await self.batch(values)
                except Exception as exc:
                    # The traceback holds this still-running frame; Python 3.12 closes it
                    # when a caller clears the traceback (unittest's assertRaises does).
                    exc.with_traceback(None)
                    for _, fut in group:
                        if not fut.done():
                            fut.set_exception(exc)
                else:
                    for (_, fut), ans in zip(group, answers.tolist()):
                        if not fut.done():
                            fut.set_result(ans)
        except asyncio.CancelledError:
            while self._pending:
                _, fut = self._pending.popleft()
                if not fut.done():
                    fut.cancel()
            raise

    async def close(self):
        if self._closed:
            return
        self._closed = True
        if self._has_pending is not None:
            self._has_pending.set()
        if self._batch_task is not None:
            self._batch_task.cancel()
            try:
                await self._batch_task
            except asyncio.CancelledError:
                pass
            self._batch_task = None
        while self._pending:
            _, fut = self._pending.popleft()
            if not fut.done():
                fut.set_exception(RuntimeError("AsyncServerClient is closed"))
        while self._idle:
            self._idle.pop().close()

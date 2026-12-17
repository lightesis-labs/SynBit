"""Sync and async HTTP keep-alive clients for `synbit-server`.

Supports single queries (`GET /?q=`), zero-parse binary batching (`POST /batch`),
health/stats inspection (`/healthz`, `/stats`), and client-side micro-batching
(`AsyncServerClient.submit`) so concurrent asyncio coroutines coalesce into one
binary batch request over the wire.
"""
import asyncio
from collections import deque
import json
import queue
import socket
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


class _FastConnection:
    """One keep-alive HTTP/1.1 connection with only what `synbit-server` needs.

    `http.client` spends about 160 us per call on header objects and the email-style
    header parser; the server's replies are a status line, a few headers and a body,
    so this reads them directly. Same request/response bytes on the wire."""

    def __init__(self, host: str, port: int, host_header: str, timeout: float):
        self._sock = socket.create_connection((host, port), timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._host_header = host_header
        self._buf = bytearray(4096)
        self._have = 0  # bytes of _buf received but not yet consumed (body bytes after the head)
        self._start = 0

    def close(self):
        self._sock.close()

    def _recv(self, view: memoryview) -> int:
        n = self._sock.recv_into(view)
        if not n:
            raise ConnectionResetError("server closed the connection")
        return n

    def _head(self) -> tuple[int, int, bool, bool]:
        """(status, content length or -1, chunked, close) of the next response."""
        buf, got = self._buf, self._have
        while True:
            end = buf.find(b"\r\n\r\n", 0, got)
            if end >= 0:
                break
            if got == len(buf):
                buf.extend(bytes(len(buf)))
            got += self._recv(memoryview(buf)[got:])
        lines = bytes(buf[:end]).split(b"\r\n")
        status_parts = lines[0].split(b" ", 2)
        if len(status_parts) < 2 or not status_parts[0].startswith(b"HTTP/1."):
            raise RuntimeError(f"malformed HTTP status line: {lines[0]!r}")
        length, chunked = -1, False
        close = status_parts[0] == b"HTTP/1.0"
        for line in lines[1:]:
            name, _, value = line.partition(b":")
            name = name.strip().lower()
            if name == b"content-length":
                length = int(value)
            elif name == b"transfer-encoding":
                chunked = b"chunked" in value.lower()
            elif name == b"connection":
                close = value.strip().lower() == b"close"
        self._start, self._have = end + 4, got
        return int(status_parts[1]), length, chunked, close

    def _take(self, count: int, into: memoryview | None = None) -> memoryview:
        """Exactly `count` body bytes, received straight into `into` when given."""
        out = into if into is not None else memoryview(bytearray(count))
        have = min(self._have - self._start, count)
        out[:have] = memoryview(self._buf)[self._start:self._start + have]
        self._start += have
        while have < count:
            have += self._recv(out[have:])
        return out

    def _chunked(self) -> bytes:
        data = bytearray()
        while True:
            line = self._line()
            size = int(line.split(b";", 1)[0].strip(), 16)
            if size == 0:
                while self._line():  # trailers, then the blank line
                    pass
                return bytes(data)
            data += self._take(size)
            self._line()

    def _line(self) -> bytes:
        while True:
            end = self._buf.find(b"\r\n", self._start, self._have)
            if end >= 0:
                line = bytes(self._buf[self._start:end])
                self._start = end + 2
                return line
            if self._have == len(self._buf):
                if self._start:
                    self._buf[:self._have - self._start] = self._buf[self._start:self._have]
                    self._have -= self._start
                    self._start = 0
                else:
                    self._buf.extend(bytes(len(self._buf)))
            self._have += self._recv(memoryview(self._buf)[self._have:])

    def request(self, method: str, path: str, body, as_array: bool) -> tuple[int, object, bool]:
        """Send one request; (status, body, connection may be reused)."""
        head = f"{method} {path} HTTP/1.1\r\nHost: {self._host_header}\r\n"
        if body is not None:
            head += f"Content-Type: application/octet-stream\r\nContent-Length: {len(body)}\r\n"
        elif method != "GET":
            head += "Content-Length: 0\r\n"
        head = (head + "\r\n").encode("ascii")
        if body is not None and len(body) >= _DIRECT_READ_BYTES:
            self._sock.sendall(head)
            self._sock.sendall(body)
        else:
            self._sock.sendall(head + bytes(body) if body is not None else head)
        self._have = self._start = 0
        status, length, chunked, close = self._head()
        if chunked:
            data = self._chunked()
        elif length >= 0:
            if as_array and status < 400 and length >= _DIRECT_READ_BYTES:
                array = np.empty(length, np.uint8)
                self._take(length, memoryview(array))
                data = array
            else:
                data = bytes(self._take(length))
        else:  # no length: the body ends when the server closes
            close = True
            data = bytes(self._buf[self._start:self._have])
            view = memoryview(bytearray(1 << 16))
            while True:
                try:
                    n = self._recv(view)
                except ConnectionResetError:
                    break
                data += view[:n]
        return status, data, not close


def _decode_json_error(status: int, body: bytes) -> ServerError:
    return ServerError(status, body.decode("utf-8", errors="replace"))


class ServerClient:
    """Thread-safe synchronous keep-alive client for `synbit-server`."""

    def __init__(self, url: str = "http://127.0.0.1:8080", timeout: float = 30.0, pool_size: int = 16):
        self.host, self.port, self.host_header, self.base_path = _parse_url(url)
        self.timeout = timeout
        self._pool: queue.LifoQueue[_FastConnection] = queue.LifoQueue(maxsize=pool_size)
        self._lock = threading.Lock()
        self._closed = False
        self._argument: str | None = None
        self._returns: str | None = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _borrow(self) -> tuple[_FastConnection, bool]:
        if self._closed:
            raise RuntimeError("ServerClient is closed")
        try:
            return self._pool.get_nowait(), True
        except queue.Empty:
            return _FastConnection(self.host, self.port, self.host_header, self.timeout), False

    def _release(self, conn: _FastConnection, healthy: bool):
        if not healthy or self._closed:
            conn.close()
            return
        try:
            self._pool.put_nowait(conn)
        except queue.Full:
            conn.close()

    def _request(self, method: str, path: str, body=None, as_array: bool = False):
        full_path = f"{self.base_path}{path}"
        for attempt in range(2):
            conn, reused = self._borrow()
            healthy = False
            try:
                status, data, healthy = conn.request(method, full_path, body, as_array)
                if status >= 400:
                    raise _decode_json_error(status, bytes(data))
                return data
            except (ConnectionError, TimeoutError) as exc:  # reset, aborted, broken pipe, closed
                conn.close()
                if reused and attempt == 0 and not isinstance(exc, TimeoutError):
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

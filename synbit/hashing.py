"""SHA-256, ChaCha20 and AES-CTR on the card, written in the Synbit kernel language, so every
backend ("ref" and "cpu" references, "gpu" CUDA, "vulkan") runs the same words and gives the same
bytes.

From bytes on the host (the arrays are copied to the card and the result is copied back):

    sha256_many(messages, backend="gpu")                  -> uint8 array (N, 32)
    chacha20_xor(data, key, nonce, counter=0, backend)    -> bytes
    aes_ctr_xor(data, key, iv, backend)                   -> bytes   (AES-128/192/256, CTR mode)

On arrays that stay on the card (blocks.DeviceArray of u32/i32/f32 words, bytes packed little-endian
by `to_words`; the result is a DeviceArray too and is read with `.get()` / `to_bytes`):

    sha256_device(words, length, count=None, out=None)      -> (count*8) words, big-endian digest words
    sha256_u32_device(words, length=4, count=None, out=None) -> count u32 words: the first digest word
    chacha20_device(words, key, nonce, counter=0, out=None) -> words
    aes_ctr_device(words, key, iv, out=None)                -> words
    speck32_device(words, key, inverse=False, out=None)     -> words: keyed one-to-one change of each
                                                               32-bit key, to hide keys before group_by/join

To hide keys before group_by / join use speck32_device, not sha256_u32_device: 32 bits of a hash
merge distinct keys (146 pairs among 2^20 distinct u32 keys), a block cipher never does.

One launch has a fixed cost, so a few short messages are faster with hashlib. The device
functions never copy the data: that is where a card beats the processor.

Checked byte for byte against hashlib and `cryptography`. Not constant-time and not authenticated
(ChaCha20 and AES-CTR are the raw ciphers: add a MAC if the data can be tampered with); AES uses
table lookups indexed by secret data, which leaks through caches on a processor and carries no
timing promise on a card: not a replacement for a vetted library where side channels matter.
"""
import numpy as np

from .blocks import BACKENDS, DeviceArray, _program
from .tables import _Borrowed, _Work

_K = (
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
)
_H = (0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19)
_NAMES = "abcdefgh"

# Rules of the kernel language that shape this code: a literal is an i32, and a helper's
# parameters take the types of its arguments, so shift amounts are written u32(n); there is no
# `~` (xor with 4294967295); a helper returns one value, so ChaCha20's quarter rounds are
# written out by Python.
_SWAP = (
    "def bswap(x: u32) -> u32:\n"
    "    return (x << u32(24)) | ((x & u32(65280)) << u32(8)) | ((x >> u32(8)) & u32(65280)) | (x >> u32(24))\n\n"
)


def _sha256_load(j):
    """Word j of the current padded block, read from the message or made by the padding rule."""
    return (f"        idx = base + {j}\n"
            f"        w{j} = u32(0)\n"
            "        if idx < lw:\n"
            f"            w{j} = bswap(msg[first + idx])\n"
            "        elif idx == lw:\n"
            "            if rem > 0:\n"
            f"                w{j} = bswap(msg[first + idx]) & (u32(4294967295) << u32(32 - 8 * rem))\n"
            f"            w{j} = w{j} | (u32(128) << u32(24 - 8 * rem))\n"
            "        elif idx == last - 1:\n"
            f"            w{j} = u32(size >> 29)\n"
            "        elif idx == last:\n"
            f"            w{j} = u32(size) << u32(3)\n")


def _sha256_round(i):
    """Round i written out: the message schedule lives in the 16 names w0..w15 (registers on a
    card) and the round constant is a literal, so nothing is read from or written to memory."""
    w = f"w{i & 15}"
    schedule = ""
    if i >= 16:
        a, b, c = f"w{(i - 15) & 15}", f"w{(i - 7) & 15}", f"w{(i - 2) & 15}"
        schedule = (f"        {w} = {w} + (rotr({a}, u32(7)) ^ rotr({a}, u32(18)) ^ ({a} >> u32(3))) + {b}"
                    f" + (rotr({c}, u32(17)) ^ rotr({c}, u32(19)) ^ ({c} >> u32(10)))\n")
    return (schedule
            + "        t1 = h + (rotr(e, u32(6)) ^ rotr(e, u32(11)) ^ rotr(e, u32(25)))"
            f" + ((e & f) ^ ((e ^ u32(4294967295)) & g)) + u32({_K[i]}) + {w}\n"
            "        t2 = (rotr(a, u32(2)) ^ rotr(a, u32(13)) ^ rotr(a, u32(22))) + ((a & b) ^ (a & c) ^ (b & c))\n"
            "        h = g\n        g = f\n        f = e\n        e = d + t1\n"
            "        d = c\n        c = b\n        b = a\n        a = t1 + t2\n")


def _sha256_source(fixed, digest_words=8):
    """Messages are the raw little-endian words of the bytes; the kernel pads them itself.
    fixed: every message has `size` bytes and starts at word t*stride; else start[t], length[t].
    The 64 rounds are written out by Python: the kernel language has no per-thread arrays, and
    keeping the schedule in named words instead of a memory scratch buffer is what makes it fast."""
    if fixed:
        header = ("def sha256(t: index, msg: u32s, out: u32s, size: i32, stride: i32) -> None:\n"
                  "    first = t * stride\n")
    else:
        header = ("def sha256(t: index, msg: u32s, start: i32s, length: i32s, out: u32s) -> None:\n"
                  "    first = start[t]\n    size = length[t]\n")
    write = "    out[t] = h0\n" if digest_words == 1 else "".join(f"    out[t * 8 + {i}] = h{i}\n" for i in range(8))
    return (
        "def rotr(x: u32, n: u32) -> u32:\n    return (x >> n) | (x << (u32(32) - n))\n\n" + _SWAP + header
        + "    nb = (size + 8) // 64 + 1\n    last = nb * 16 - 1\n    lw = size >> 2\n    rem = size & 3\n"
        + "".join(f"    h{i} = u32({v})\n" for i, v in enumerate(_H))
        + "    block = 0\n    while block < nb:\n        base = block * 16\n"
        + "".join(_sha256_load(j) for j in range(16))
        + "".join(f"        {n} = h{i}\n" for i, n in enumerate(_NAMES))
        + "".join(_sha256_round(i) for i in range(64))
        + "".join(f"        h{i} = h{i} + {n}\n" for i, n in enumerate(_NAMES))
        + "        block += 1\n"
        + write)


SHA256_FIXED_SOURCE = _sha256_source(True)
SHA256_U32_FIXED_SOURCE = _sha256_source(True, 1)
SHA256_VARIABLE_SOURCE = _sha256_source(False)


def _quarter(a, b, c, d):
    return (f"        x{a} = x{a} + x{b}\n        x{d} = rotl(x{d} ^ x{a}, u32(16))\n"
            f"        x{c} = x{c} + x{d}\n        x{b} = rotl(x{b} ^ x{c}, u32(12))\n"
            f"        x{a} = x{a} + x{b}\n        x{d} = rotl(x{d} ^ x{a}, u32(8))\n"
            f"        x{c} = x{c} + x{d}\n        x{b} = rotl(x{b} ^ x{c}, u32(7))\n")


# Threads per 64-byte ChaCha20 block. Each thread works out the whole block and writes every
# CHACHA_SHARE-th word, so neighbouring threads touch neighbouring words: with one thread per
# block a warp writes 4 bytes every 64 bytes and the cipher runs at the speed of that scattered
# copy. Measured on an RTX 4070 (results/hash.md): 2 threads 0.45 ms for 64 MiB, 1 thread 0.80 ms,
# 4 threads 0.57 ms (the repeated arithmetic starts to cost more than the memory saves).
CHACHA_SHARE = 2


def _chacha_source(share):
    picks = ""
    for i in range(0, 16, share):
        picks += f"    v = x{i} + s{i}\n"
        picks += "".join(f"    if part == {p}:\n        v = x{i + p} + s{i + p}\n" for p in range(1, share))
        picks += f"    if base + {i} < nwords:\n        out[base + {i}] = v ^ data[base + {i}]\n"
    return (
        "def rotl(x: u32, n: u32) -> u32:\n"
        "    return (x << n) | (x >> (u32(32) - n))\n\n"
        "def chacha20(t: index, state: u32s, data: u32s, out: u32s, nwords: i32) -> None:\n"
        f"    block = t // {share}\n    part = t - block * {share}\n    base = block * 16 + part\n"
        + "".join(f"    s{i} = state[{i}]\n" for i in range(16))
        + "    s12 = s12 + u32(block)\n"
        + "".join(f"    x{i} = s{i}\n" for i in range(16))
        + "    for r in range(10):\n"
        + "".join(_quarter(*q) for q in
                  ((0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
                   (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)))
        + picks)


CHACHA20_SOURCE = _chacha_source(CHACHA_SHARE)


# AES is bound by its table lookups, not by memory traffic (results/hash.md): more threads per
# block only repeat that work (2 threads 1.9 ms, 4 threads 3.8 ms vs 1.1 ms), and one table
# turned by 8/16/24 bits instead of four tables made no difference beyond the noise.
def _aes_round(names, first_index):
    a, b, c, d = names
    return (f"tab[i32({a} >> u32(24))] ^ tab[256 + i32(({b} >> u32(16)) & u32(255))] ^ "
            f"tab[512 + i32(({c} >> u32(8)) & u32(255))] ^ tab[768 + i32({d} & u32(255))] ^ rk[{first_index}]")


def _aes_last(names, first_index):
    a, b, c, d = names
    return (f"(tab[1024 + i32({a} >> u32(24))] << u32(24)) ^ "
            f"(tab[1024 + i32(({b} >> u32(16)) & u32(255))] << u32(16)) ^ "
            f"(tab[1024 + i32(({c} >> u32(8)) & u32(255))] << u32(8)) ^ "
            f"tab[1024 + i32({d} & u32(255))] ^ rk[{first_index}]")


_ROWS = (("s0", "s1", "s2", "s3"), ("s1", "s2", "s3", "s0"), ("s2", "s3", "s0", "s1"), ("s3", "s0", "s1", "s2"))

AES_CTR_SOURCE = (
    _SWAP
    + "def aes_ctr(t: index, rk: u32s, tab: u32s, iv: u32s, data: u32s, out: u32s, rounds: i32, nwords: i32) -> None:\n"
    # the 128-bit big-endian counter block iv + t, with the carries
    "    c3 = iv[3] + u32(t)\n    k3 = u32(c3 < iv[3])\n"
    "    c2 = iv[2] + k3\n    k2 = u32(c2 < iv[2])\n"
    "    c1 = iv[1] + k2\n    k1 = u32(c1 < iv[1])\n"
    "    c0 = iv[0] + k1\n"
    "    s0 = c0 ^ rk[0]\n    s1 = c1 ^ rk[1]\n    s2 = c2 ^ rk[2]\n    s3 = c3 ^ rk[3]\n"
    "    for r in range(1, rounds):\n"
    + "".join(f"        n{i} = {_aes_round(row, f'4 * r + {i}')}\n" for i, row in enumerate(_ROWS))
    + "        s0 = n0\n        s1 = n1\n        s2 = n2\n        s3 = n3\n"
    + "".join(f"    n{i} = {_aes_last(row, f'4 * rounds + {i}')}\n" for i, row in enumerate(_ROWS))
    + "    base = t * 4\n"
    + "".join(f"    if base + {i} < nwords:\n        out[base + {i}] = bswap(n{i}) ^ data[base + {i}]\n"
              for i in range(4))
)


# ---- AES tables and key schedule (host side, tiny) -----------------------------------------
def _gf_multiply(a, b):
    result = 0
    while b:
        if b & 1:
            result ^= a
        a = ((a << 1) ^ 0x11B) & 0xFF if a & 0x80 else a << 1
        b >>= 1
    return result


def _sbox():
    inverse = [0] * 256
    for x in range(1, 256):
        inverse[x] = next(y for y in range(1, 256) if _gf_multiply(x, y) == 1)
    box = []
    for x in range(256):
        b = inverse[x]
        value = b ^ ((b << 1) | (b >> 7)) & 0xFF ^ ((b << 2) | (b >> 6)) & 0xFF \
            ^ ((b << 3) | (b >> 5)) & 0xFF ^ ((b << 4) | (b >> 4)) & 0xFF ^ 0x63
        box.append(value & 0xFF)
    return box


_SBOX = _sbox()


def _tables():
    te = []
    for x in range(256):
        s = _SBOX[x]
        te.append((_gf_multiply(s, 2) << 24) | (s << 16) | (s << 8) | _gf_multiply(s, 3))
    rotated = lambda word, bits: ((word >> bits) | (word << (32 - bits))) & 0xFFFFFFFF   # noqa: E731
    return np.array(te + [rotated(v, 8) for v in te] + [rotated(v, 16) for v in te]
                    + [rotated(v, 24) for v in te] + _SBOX, np.uint32)


_AES_TABLES = _tables()


def _round_keys(key):
    """The expanded key as big-endian u32 words, and the number of rounds (FIPS 197)."""
    if len(key) not in (16, 24, 32):
        raise ValueError("AES takes a 16, 24 or 32-byte key")
    n = len(key) // 4
    rounds = n + 6
    words = [int.from_bytes(key[4 * i:4 * i + 4], "big") for i in range(n)]
    substitute = lambda w: int.from_bytes(bytes(_SBOX[b] for b in w.to_bytes(4, "big")), "big")   # noqa: E731
    rcon = 1
    for i in range(n, 4 * (rounds + 1)):
        previous = words[i - 1]
        if i % n == 0:
            previous = substitute(((previous << 8) | (previous >> 24)) & 0xFFFFFFFF) ^ (rcon << 24)
            rcon = _gf_multiply(rcon, 2)
        elif n > 6 and i % n == 4:
            previous = substitute(previous)
        words.append(words[i - n] ^ previous)
    return np.array(words, np.uint32), rounds


# ---- running -------------------------------------------------------------------------------
_PROGRAMS = {}
_CONSTANTS = {}   # (name, id(device)) -> (buffer, size)
_DUMMY = {}       # id(device) -> (buffer, capacity_words) for unused -> None launch outputs


def _compiled(source, python):
    key = (source, python)
    program = _PROGRAMS.get(key)
    if program is None:
        program = _PROGRAMS[key] = _program(source, python)
    return program


class _Run(_Work):
    """tables._Work that compiles each source once for the life of the process (a launch of
    these long kernels would otherwise compile them again, about 90 ms each time)."""

    def compile(self, source):
        return _compiled(source, self.backend == "ref")


def _constant(work, name, host_array):
    if not work.device:
        return work.column(host_array)[1]
    key = (name, id(work.device))
    entry = _CONSTANTS.get(key)
    if entry is None:
        entry = _CONSTANTS[key] = (work.device.alloc(host_array.size, host_array), host_array.size)
    return _Borrowed(*entry)


def _pool(cache, work, words):
    if not work.device:
        return work.words(words)
    key = id(work.device)
    entry = cache.get(key)
    if entry is None or entry[1] < words:
        if entry is not None:
            work.device.free(entry[0])
        entry = cache[key] = (work.device.alloc(words), words)
    return _Borrowed(entry[0], words)


def _output(work, needed, out):
    if out is None:
        return work.words(needed), None
    if not isinstance(out, DeviceArray) or out.backend != work.backend or out.dtype != "u32":
        raise ValueError("out must be a u32 DeviceArray on the same backend")
    stored = out._materialize()
    if stored.size < needed:
        raise ValueError(f"out has {stored.size} words, needs at least {needed}")
    return _Borrowed(stored.buffer, needed), out


def _launch(work, source, threads, scalars, arrays):
    dummy = _pool(_DUMMY, work, threads) if work.device else None
    work.launch(source, threads, scalars, arrays, dummy)


def _words_of(data):
    """The bytes (or 1-D uint8 array) as little-endian u32 words, zero-padded to whole words and
    never empty."""
    raw = np.frombuffer(bytes(data), np.uint8) if not isinstance(data, np.ndarray) else data.astype(np.uint8, copy=False).ravel()
    padded = np.zeros(max((raw.size + 3) // 4, 1) * 4, np.uint8)
    padded[:raw.size] = raw
    return padded.view("<u4").astype(np.uint32, copy=False)


def to_words(data):
    """Bytes as the little-endian u32 words the device functions take (NumPy; put() it on a card)."""
    return _words_of(data)


def to_bytes(words, length):
    """The first `length` bytes of little-endian u32 words (a NumPy array or a DeviceArray)."""
    array = words.get() if isinstance(words, DeviceArray) else np.asarray(words)
    return np.ascontiguousarray(array, "<u4").tobytes()[:length]


def _backend(backend, *inputs):
    for item in inputs:
        if isinstance(item, DeviceArray):
            if backend not in (None, item.backend):
                raise ValueError(f"the array is on {item.backend}, not {backend}")
            backend = item.backend
    backend = backend or "gpu"
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    return backend


def _get(result):
    return result.get() if isinstance(result, DeviceArray) else result


def _device_words(work, data):
    """The input as the words the work object launches with: a DeviceArray stays where it is."""
    if isinstance(data, DeviceArray):
        return work.column(data)[1]
    return work.column(np.asarray(data, np.uint32))[1]


def _size(words):
    return len(words) if isinstance(words, DeviceArray) else np.asarray(words).size


# ---- SHA-256 -------------------------------------------------------------------------------
def _sha256_on_device(words, length, count, backend, out, digest_words):
    backend = _backend(backend, words)
    stride = (length + 3) // 4
    size = _size(words)
    if count is None:
        if not stride:
            raise ValueError("count is needed for empty messages")
        count = size // stride
    if count < 0 or size < count * stride:
        raise ValueError("the words are too few for that many messages")
    source = SHA256_U32_FIXED_SOURCE if digest_words == 1 else SHA256_FIXED_SOURCE
    with _Run(backend) as work:
        if count == 0:
            return work.empty("u32") if out is None else out
        message = _device_words(work, words)
        buf, reused = _output(work, digest_words * count, out)
        _launch(work, source, count, [length, stride], [message, buf])
        return reused if reused is not None else work.result(buf, "u32")


def sha256_device(words, length, count=None, backend=None, out=None):
    """SHA-256 of `count` messages of `length` bytes each, packed one after the other (each
    starting on a word boundary) in `words`: a DeviceArray, or a NumPy array that is sent first.
    Returns a DeviceArray of count*8 words, the digest words in order (big-endian numbers)."""
    return _sha256_on_device(words, length, count, backend, out, 8)


def sha256_u32_device(words, length=4, count=None, backend=None, out=None):
    """First 32-bit digest word of SHA-256 for each message (or each u32/i32/f32 element when
    length=4) already on the card. Returns a u32 DeviceArray of length `count` that stays on the
    card. 32 bits of a hash merge distinct messages (about n*n/2^33 pairs of n), so as a key for
    group_by / join it can join rows that differ: use speck32_device to hide u32 keys instead."""
    return _sha256_on_device(words, length, count, backend, out, 1)


def _messages(messages):
    """(words, start, length) of messages of any lengths, each starting on a word boundary; or
    (words, None, length) when they all have one length."""
    if isinstance(messages, np.ndarray) and messages.ndim == 2:
        count, length = messages.shape
        rows = np.zeros((count, max((length + 3) // 4, 0) * 4), np.uint8)
        rows[:, :length] = messages
        return np.append(rows.view("<u4").astype(np.uint32).ravel(), np.uint32(0)), None, length
    items = [bytes(m) for m in messages]
    lengths = np.fromiter((len(m) for m in items), np.int64, len(items))
    if lengths.size and (lengths == lengths[0]).all():
        length = int(lengths[0])
        flat = np.frombuffer(b"".join(items), np.uint8).reshape(len(items), length) if length \
            else np.zeros((len(items), 0), np.uint8)
        return _messages(flat)
    stride = (lengths + 3) // 4
    ends = np.cumsum(stride)
    starts = ends - stride
    buffer = np.zeros(int(ends[-1]) * 4 + 4, np.uint8)
    data = np.frombuffer(b"".join(items), np.uint8)
    moved = np.cumsum(lengths) - lengths
    buffer[np.repeat(starts * 4 - moved, lengths) + np.arange(data.size)] = data
    return buffer.view("<u4").astype(np.uint32), (starts.astype(np.int32), lengths.astype(np.int32)), None


def sha256_many(messages, backend="gpu"):
    """SHA-256 of every message: a list of bytes-like, or a 2-D uint8 array (one message per row).
    Returns a uint8 array of shape (N, 32)."""
    count = len(messages)
    if count == 0:
        return np.zeros((0, 32), np.uint8)
    backend = _backend(backend)
    words, variable, length = _messages(messages)
    with _Run(backend) as work:
        message = work.column(words)[1]
        out = work.words(8 * count)
        if variable is None:
            _launch(work, SHA256_FIXED_SOURCE, count, [length, (length + 3) // 4], [message, out])
        else:
            start, size = (work.column(a)[1] for a in variable)
            _launch(work, SHA256_VARIABLE_SOURCE, count, [], [message, start, size, out])
        result = work.result(out, "u32")
    digest = np.ascontiguousarray(np.asarray(_get(result), np.uint32).astype(">u4"))
    return digest.view(np.uint8).reshape(count, 32)


# ---- stream ciphers ------------------------------------------------------------------------
def _chacha_state(key, nonce, counter, blocks):
    key, nonce = bytes(key), bytes(nonce)
    if len(key) != 32 or len(nonce) != 12:
        raise ValueError("ChaCha20 takes a 32-byte key and a 12-byte nonce")
    if not 0 <= counter or counter + blocks > 1 << 32:
        raise ValueError("the 32-bit block counter would wrap around")
    return np.concatenate([np.frombuffer(b"expand 32-byte k", "<u4"), np.frombuffer(key, "<u4"),
                           np.array([counter], np.uint32), np.frombuffer(nonce, "<u4")]).astype(np.uint32)


def chacha20_device(words, key, nonce, counter=0, backend=None, out=None):
    """ChaCha20 over u32 words (a DeviceArray, or a NumPy array that is sent first); returns a
    DeviceArray of the same number of words. Encrypting twice gives the input back."""
    backend = _backend(backend, words)
    size = _size(words)
    blocks = (size + 15) // 16
    state = _chacha_state(key, nonce, counter, blocks)
    with _Run(backend) as work:
        if not size:
            return work.empty("u32") if out is None else out
        data = _device_words(work, words)
        buf, reused = _output(work, size, out)
        _launch(work, CHACHA20_SOURCE, blocks * CHACHA_SHARE, [size], [work.column(state)[1], data, buf])
        return reused if reused is not None else work.result(buf, "u32")


def chacha20_xor(data, key, nonce, counter=0, backend="gpu"):
    """Encrypt or decrypt `data` (bytes-like) with ChaCha20 (RFC 8439): a 32-byte key, a 12-byte
    nonce and the 32-bit block counter to start from. Returns bytes of the same length."""
    data = bytes(data)
    _chacha_state(key, nonce, counter, (len(data) + 63) // 64)   # refuses bad sizes even if empty
    if not data:
        return b""
    result = chacha20_device(_words_of(data), key, nonce, counter, _backend(backend))
    return to_bytes(result, len(data))


def aes_ctr_device(words, key, iv, backend=None, out=None):
    """AES-CTR over u32 words (a DeviceArray, or a NumPy array that is sent first); the counter
    block is `iv` (16 bytes, big-endian) plus the block number. Returns a DeviceArray."""
    backend = _backend(backend, words)
    iv = bytes(iv)
    if len(iv) != 16:
        raise ValueError("the AES-CTR counter block is 16 bytes")
    round_keys, rounds = _round_keys(bytes(key))
    size = _size(words)
    with _Run(backend) as work:
        if not size:
            return work.empty("u32") if out is None else out
        data = _device_words(work, words)
        buf, reused = _output(work, size, out)
        _launch(work, AES_CTR_SOURCE, (size + 3) // 4, [rounds, size],
                [work.column(round_keys)[1], _constant(work, "aes_tables", _AES_TABLES),
                 work.column(np.frombuffer(iv, ">u4").astype(np.uint32))[1], data, buf])
        return reused if reused is not None else work.result(buf, "u32")


def aes_ctr_xor(data, key, iv, backend="gpu"):
    """Encrypt or decrypt `data` (bytes-like) with AES-CTR; key of 16, 24 or 32 bytes, 16-byte
    initial counter block. Returns bytes of the same length."""
    data = bytes(data)
    _round_keys(bytes(key))
    if len(bytes(iv)) != 16:
        raise ValueError("the AES-CTR counter block is 16 bytes")
    if not data:
        return b""
    result = aes_ctr_device(_words_of(data), key, iv, _backend(backend))
    return to_bytes(result, len(data))


# ---- keyed one-to-one change of 32-bit keys ------------------------------------------------
# Speck32/64 (Beaulieu et al., 2013): a 32-bit block cipher with a 64-bit key, 22 rounds of
# add, turn and xor on 16-bit halves. As a block cipher it is a one-to-one map of the 2^32
# words, so distinct keys stay distinct (group_by / join keep exactly the groups of the original
# keys), and the owner of the key can turn the results back. A truncated hash cannot promise
# either: the first 32 bits of SHA-256 merge about n*n/2^33 pairs of n distinct keys.
_SPECK_ROUNDS = 22


def _speck_source(decrypt):
    turn = (("        y = y ^ x\n"
             "        y = ((y >> u32(2)) | (y << u32(14))) & u32(65535)\n"
             "        x = ((x ^ rk[r]) - y) & u32(65535)\n"
             "        x = ((x << u32(7)) | (x >> u32(9))) & u32(65535)\n") if decrypt else
            ("        x = ((((x >> u32(7)) | (x << u32(9))) & u32(65535)) + y) & u32(65535)\n"
             "        x = x ^ rk[r]\n"
             "        y = (((y << u32(2)) | (y >> u32(14))) & u32(65535)) ^ x\n"))
    return ("def speck32(t: index, rk: u32s, data: u32s, out: u32s) -> None:\n"
            "    v = data[t]\n    x = v >> u32(16)\n    y = v & u32(65535)\n"
            f"    for r in range({_SPECK_ROUNDS}):\n" + turn
            + "    out[t] = (x << u32(16)) | y\n")


SPECK32_SOURCE = _speck_source(False)
SPECK32_INVERSE_SOURCE = _speck_source(True)


def _speck_round_keys(key):
    """The 22 round keys of an 8-byte key read as four big-endian 16-bit words (l2, l1, l0, k0),
    the order of the published test vector."""
    key = bytes(key)
    if len(key) != 8:
        raise ValueError("Speck32/64 takes an 8-byte key")
    l2, l1, l0, k0 = (int.from_bytes(key[i:i + 2], "big") for i in range(0, 8, 2))
    turn_right = lambda v, n: ((v >> n) | (v << (16 - n))) & 0xFFFF   # noqa: E731
    turn_left = lambda v, n: ((v << n) | (v >> (16 - n))) & 0xFFFF    # noqa: E731
    ls, ks = [l0, l1, l2], [k0]
    for i in range(_SPECK_ROUNDS - 1):
        ls.append(((ks[i] + turn_right(ls[i], 7)) & 0xFFFF) ^ i)
        ks.append(turn_left(ks[i], 2) ^ ls[-1])
    return np.array(ks, np.uint32)


def speck32_device(words, key, inverse=False, backend=None, out=None):
    """Speck32/64 of each 32-bit word (a u32/i32/f32 DeviceArray, or a NumPy array that is sent
    first) under an 8-byte key; inverse=True turns the result back. Returns a u32 DeviceArray of
    the same length. Use it instead of a truncated hash to hide keys before group_by / join /
    argsort: it never merges two keys. A 32-bit block is small (whoever sees enough pairs can
    build a lookup table), so it hides identifiers in a pipeline, it does not protect secrets."""
    backend = _backend(backend, words)
    round_keys = _speck_round_keys(key)
    if inverse:
        round_keys = round_keys[::-1].copy()
    size = _size(words)
    with _Run(backend) as work:
        if not size:
            return work.empty("u32") if out is None else out
        data = _device_words(work, words)
        buf, reused = _output(work, size, out)
        _launch(work, SPECK32_INVERSE_SOURCE if inverse else SPECK32_SOURCE, size, [],
                [work.column(round_keys)[1], data, buf])
        return reused if reused is not None else work.result(buf, "u32")

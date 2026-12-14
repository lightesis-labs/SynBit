"""A program as compact bytes: little-endian 32-bit words ending in a CRC32.

The words are the header, the shared array sizes (v5), the constants and the code.
The CRC32 detects damage; nothing is repaired. This module is the independent
reference for rust/src/progfile.rs.
"""
import struct
import zlib

from .isa import CODE, LEGACY_REGS, MAX_SHARED, Program, VerifyError, verify

MAGIC = 0x54494253  # "SBIT"
VERSION = 2
ATOMIC_VERSION = 3
SQRT_VERSION = 4   # adds SQRT (opcode 45)
SHARED_VERSION = 5  # adds SLOAD/SSTORE/BARRIER (46-48); the header gains the shared array sizes
REGS_VERSION = 6    # a program may use more than LEGACY_REGS (64) registers; same header as v5
BITS_VERSION = 7    # adds POPC/DP4A (49-50); same header as v5
VERSIONS = (VERSION, ATOMIC_VERSION, SQRT_VERSION, SHARED_VERSION, REGS_VERSION, BITS_VERSION)
TYPES = ["none", "i32", "u32", "f32"]


class CorruptError(ValueError):
    pass


def _type_bits(types):
    return sum(TYPES.index(t) << (2 * i) for i, t in enumerate(types))


def _types(bits, n):
    return [TYPES[(bits >> (2 * i)) & 3] for i in range(n)]


def _version(code, shared=(), n_regs=0):
    top = max((word & 255) for word in code) if code else 0
    if top > CODE["BARRIER"]:
        return BITS_VERSION
    if n_regs > LEGACY_REGS:
        return REGS_VERSION
    if shared or top > CODE["SQRT"]:
        return SHARED_VERSION
    if top > CODE["ATOMIC_MAX"]:
        return SQRT_VERSION
    return ATOMIC_VERSION if top > CODE["RET"] else VERSION


def to_words(p: Program):
    version = _version(p.code, p.shared, p.n_regs)
    head = [MAGIC, version, len(p.code), len(p.consts), p.n_regs, p.budget,
            len(p.scalars), len(p.arrays), _type_bits(p.scalars), _type_bits(p.arrays),
            TYPES.index(p.returns)]
    if version >= SHARED_VERSION:  # v5 header: shared array count, then each size in words
        head += [len(p.shared)] + [int(n) for n in p.shared]
    body = head + list(p.consts) + list(p.code)
    crc = zlib.crc32(struct.pack(f"<{len(body)}I", *body))
    return body + [crc]


def from_words(words):
    words = [int(w) for w in words]
    if len(words) < 12 or words[0] != MAGIC or words[1] not in VERSIONS:
        raise CorruptError("not a SynBit program")
    _, version, n_code, n_const, n_regs, budget, n_sc, n_ar, sc, ar, ret = words[:11]
    head, shared = 11, []
    if version >= SHARED_VERSION:
        if words[11] > MAX_SHARED:
            raise CorruptError("bad header")
        head = 12 + words[11]
        shared = words[12:head]
    end = head + n_const + n_code
    if end + 1 != len(words):
        raise CorruptError("sizes do not match the data")
    if zlib.crc32(struct.pack(f"<{end}I", *words[:end])) != words[end]:
        raise CorruptError("checksum mismatch")
    if ret >= len(TYPES) or n_sc > 16 or n_ar > 8:
        raise CorruptError("bad header")
    code = words[head + n_const:end]
    needed = _version(code, shared, n_regs)
    if version < needed:
        raise CorruptError(f"program requires format v{needed}")
    return Program(code, words[head:head + n_const], n_regs,
                   _types(sc, n_sc), _types(ar, n_ar), TYPES[ret], budget, shared=shared)


def encode(p: Program) -> bytes:
    words = to_words(verify(p))
    return struct.pack(f"<{len(words)}I", *words)


def decode(data) -> Program:
    """bytes -> program. Raises CorruptError / VerifyError."""
    data = bytes(data)
    if len(data) % 4:
        raise CorruptError("not a SynBit program")
    return verify(from_words(struct.unpack(f"<{len(data) // 4}I", data)))


__all__ = ["encode", "decode", "to_words", "from_words", "CorruptError", "VerifyError"]

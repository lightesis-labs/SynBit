"""Tạo dữ liệu D2 độc lập từ struct, NumPy và các quy tắc đã duyệt.

Chạy bằng python -I tests/gen_isa_vectors.py. Không đọc mã nguồn, tệp chương
trình hoặc kết quả chạy. Mỗi hàng dữ liệu thử có một đáp án nguyên 32 bit.
Các mã và cách xếp byte được chép từ bảng ISA, không tra bảng lúc chạy.
"""
import json
from pathlib import Path
import struct

import numpy as np


# Mốc viện dẫn cụ thể của từng nhóm phép tính ở docs/ISA_SPEC.md.
SOURCES = {
    "word": "ISA_SPEC.md §Từ lệnh, tệp và kiểm tra trước khi chạy. PTX 7.0 §9.7.8.2.",
    "integer": "SPIR-V 1.6 rev.8 §3.3.13, §3.3.15. Phép tính lấy 32 bit thấp.",
    "division": "Python Language Reference §6.7. ISA_SPEC.md hàng 6–9 quy định mẫu 0 và tràn.",
    "bits": "SPIR-V 1.6 rev.8 §3.3.14–15. ISA_SPEC.md hàng 27–29 giới hạn số bit dịch.",
    "dot": "PTX 7.0 §9.7.1.21, dp4a.s32.s32, số cộng bằng 0.",
    "binary32": "IEEE 754-2019 §§3.4,4.3.1,5.4.1,6.1–6.3,7.2–7.5. ISA_SPEC.md F-NAN.",
    "comparison": "IEEE 754-2019 §5.11. So sánh khác bao gồm trường hợp không có thứ tự.",
    "negate": "IEEE 754-2019 §§5.5.1,6.3. Đảo bit dấu.",
    "conversion": "IEEE 754-2019 §§4.3.1,5.4.1,5.8,7.2. ISA_SPEC.md hàng 32–35 quy định ngoài miền.",
    "memory": "SPIR-V 1.6 rev.8 §§3.3.8,3.3.17,3.3.20. ISA_SPEC.md M-RW, M-J, M-B.",
    "atomic": "PTX 7.0 §9.7.12.5. SPIR-V 1.6 rev.8 §3.3.18. ISA_SPEC.md M-A.",
    "fault": "ISA_SPEC.md E1, E2, M1, M2. Chọn tid nhỏ nhất và giữ nguyên mọi mảng.",
    "spirv_limit": "SPIR-V 1.6 rev.8 §§3.3,3.3.17. ISA_SPEC.md M6.",
}

NAMES = (
    "NOP CONST MOV ADD SUB MUL IDIV IMOD UDIV UMOD FADD FSUB FMUL FDIV "
    "EQ NE ILT ILE ULT ULE FEQ FNE FLT FLE AND OR XOR SHL SHR SAR NOT "
    "FNEG I2F U2F F2I F2U LEN LOAD STORE JMP JZ RET ATOMIC_ADD ATOMIC_MIN "
    "ATOMIC_MAX SQRT SLOAD SSTORE BARRIER POPC DP4A"
).split()


def word(name, d=0, a=0, b=0):
    return struct.unpack("<I", struct.pack("<4B", NAMES.index(name), d, a, b))[0]


def raw(values):
    return np.asarray(values).astype(np.uint32).tolist()


def vector(name, source, code, *, arrays=(), out=(), after=None, types=None,
           consts=(), regs=3, shared=(), budget=4, version=2, fault=None, n=None, returns="u32"):
    original = [raw(a) for a in arrays]
    return {
        "id": name, "source": source,
        "program": {
            "code": code, "consts": raw(consts), "n_regs": regs, "scalars": [],
            "arrays": types if types is not None else ["u32"] * len(arrays),
            "returns": returns, "budget": budget, "shared": list(shared),
        },
        "version": version, "n": len(out) if n is None else n,
        "arrays": original, "out": raw(out),
        "after": original if after is None else [raw(a) for a in after],
        "fault": fault,
    }


def lanes(op, source, inputs, answer, version=2):
    # Các nguồn là từ thô. Ghi đè r1 để kiểm tra trường hợp đích trùng nguồn.
    code = [word("LOAD", i + 1, i, 0) for i in range(len(inputs))]
    code += [word(op, 1, 1, 2 if len(inputs) == 2 else 0), word("RET", 1)]
    assert all(len(x) == len(answer) for x in inputs)
    return vector(op.lower(), source, code, arrays=inputs, out=answer, version=version)


def integers():
    pairs = [
        (0, 0), (1, 0), (-1, 0), (-2147483648, 0), (2147483647, 1),
        (-2147483648, 1), (-2147483648, -1), (-2147483648, 2), (-1, -1),
        (-1, 2), (1, -2147483648), (-7, 3), (7, -3), (-7, -3), (7, 3), (-6, 3),
        (-2147483648, 2147483647), (0x7fc12345, 0x7fc12345),
        (0xaaaaaaaa, 0x55555555), (0xaaaaaaaa, -1), (0xaaaaaaaa, 0),
        (0x80808080, 0x80808080), (0x80808080, 0x7f7f7f7f), (0x01807fff, 0x7fff02fe),
        *((0x80000001, s) for s in (0, 1, 31, 32, 33, 63, 64, -1)),
    ]
    x, y = np.array(pairs, dtype=np.int64).astype(np.uint32).T.copy()
    sx, sy = x.view(np.int32), y.view(np.int32)
    for op, answer in (
        ("ADD", np.add(x, y)), ("SUB", np.subtract(x, y)), ("MUL", np.multiply(x, y)),
        ("EQ", np.equal(x, y)), ("NE", np.not_equal(x, y)),
        ("ILT", np.less(sx, sy)), ("ILE", np.less_equal(sx, sy)),
        ("ULT", np.less(x, y)), ("ULE", np.less_equal(x, y)),
    ):
        yield lanes(op, "integer", [x, y], answer)

    # Mở rộng trước khi chia để tránh tràn ở biên i32.
    for prefix, left, right in (("I", sx, sy), ("U", x, y)):
        for suffix, fn in (("DIV", np.floor_divide), ("MOD", np.remainder)):
            result = np.zeros(len(left), np.int64)
            fn(left.astype(np.int64), right.astype(np.int64), out=result, where=right != 0)
            yield lanes(prefix + suffix, "division", [x, y], result)

    count = np.remainder(y, np.uint32(32))
    for op, answer in (
        ("AND", np.bitwise_and(x, y)), ("OR", np.bitwise_or(x, y)),
        ("XOR", np.bitwise_xor(x, y)), ("SHL", np.left_shift(x, count)),
        ("SHR", np.right_shift(x, count)),
        ("SAR", np.right_shift(sx, count.astype(np.int32))),
    ):
        yield lanes(op, "bits", [x, y], answer)
    yield lanes("NOT", "bits", [x], np.logical_not(x))
    octets = x.astype("<u4").view(np.uint8).reshape(-1, 4)
    yield lanes("POPC", "bits", [x], np.unpackbits(octets, axis=1).sum(axis=1), 7)
    left = octets.view(np.int8).astype(np.int32)
    right = y.astype("<u4").view(np.int8).reshape(-1, 4).astype(np.int32)
    yield lanes("DP4A", "dot", [x, y], np.einsum("ij,ij->i", left, right), 7)


def floating():
    # Hai thứ tự của 0 có dấu, vô cực, số dưới chuẩn, NaN yên lặng và báo hiệu.
    one, neg, inf, ninf = 0x3f800000, 0x80000000, 0x7f800000, 0xff800000
    tiny, large, half, two = 0x00800000, 0x7f7fffff, 0x3f000000, 0x40000000
    nan, snan = 0x7fc12345, 0xff800001
    pairs = [
        (nan, one), (snan, one), (one, nan), (one, snan), (nan, nan), (snan, nan),
        (0, 0), (neg, neg), (neg, 0), (0, neg), (one, neg), (neg, one),
        (inf, ninf), (ninf, inf), (inf, inf), (ninf, ninf), (inf, 0), (0, inf),
        (ninf, one), (ninf, two), (ninf, neg | two), (one, ninf), (neg, neg | one),
        (1, 0), (neg | 1, 0), (1, 1), (1, two), (neg | 1, half),
        (tiny, half), (tiny, two), (tiny, 0x007fffff),
        (large, large), (neg | large, large), (large, two), (large, half),
        (one, 0x33800000), (one, 0x40400000), (one + 1, 0x33800000),
    ]
    a, b = np.array(pairs, np.uint32).T.copy()
    x, y = a.view(np.float32), b.view(np.float32)
    with np.errstate(all="ignore"):
        for op, fn in (("FADD", np.add), ("FSUB", np.subtract),
                       ("FMUL", np.multiply), ("FDIV", np.divide)):
            f = fn(x, y, dtype=np.float32)
            bits = np.where(np.isnan(f), np.uint32(0x7fffffff), f.view(np.uint32))
            yield lanes(op, "binary32", [a, b], bits)
            # Con đường nạp hằng, giữ nguyên dạng chương trình của F-NAN.
            yield vector("nan_const_" + op.lower(), "binary32",
                         [word("CONST", 1), word("CONST", 2, 1),
                          word(op, 1, 1, 2), word("RET", 1)],
                         consts=[nan, one], out=[0x7fffffff], returns="f32")
        for op, fn in (("FEQ", np.equal), ("FNE", np.not_equal),
                       ("FLT", np.less), ("FLE", np.less_equal)):
            yield lanes(op, "comparison", [a, b], fn(x, y))

        words = np.array([0, neg, one, neg | one, tiny, 1, neg | 1, 0x007fffff,
                          large, neg | large, inf, ninf, nan, snan, 0x3fe00000, 0xbfe00000,
                          0xcf000000, 0xcf000001, 0x4effffff, 0x4f000000, 0x4f7fffff,
                          0x4f800000, 0x01000001, 0x01000003, 0x7fffffff, 0xffffffff],
                         dtype=np.uint32)
        values = words.view(np.float32)
        yield lanes("FNEG", "negate", [words], np.negative(values).view(np.uint32))
        roots = np.sqrt(values, dtype=np.float32)
        answer = np.where(np.isnan(roots), np.uint32(0x7fc00000), roots.view(np.uint32))
        yield lanes("SQRT", "binary32", [words], answer, 4)
        for letter, kind in (("I", np.int32), ("U", np.uint32)):
            converted = words.view(kind).astype(np.float32)
            yield lanes(letter + "2F", "conversion", [words], converted.view(np.uint32))
            # Bản sao f64 giữ chính xác từng giá trị f32 và các biên nguyên.
            wide = values.astype(np.float64)
            limits = np.iinfo(kind)
            valid = np.logical_and(wide >= limits.min, wide <= limits.max)
            answer = np.trunc(np.where(valid, wide, 0)).astype(kind)
            yield lanes("F2" + letter, "conversion", [words], answer)


def memory():
    # Đích 255, hằng 255 và một trường hợp tự sao chép không làm đổi NaN.
    values = np.zeros(256, np.uint32)
    values[255] = 0xff800001
    yield vector("highest_register_and_constant", "word",
                 [word("CONST", 255, 255), word("NOP"), word("MOV", 255, 255),
                  word("MOV", 0, 255), word("RET")], regs=256, consts=values,
                 out=[values[255]], version=6)
    yield vector("zero_length", "memory", [word("LEN", 1), word("RET", 1)],
                 arrays=[[]], out=[0])
    yield vector("zero_registers", "word", [word("RET", 2)], out=np.zeros(3, np.uint32))
    bits = np.array([0x80000000, 0x7fc12345, 0xff800001, 0], np.uint32)
    yield vector("copy_bits", "memory",
                 [word("LOAD", 1), word("STORE", 1, 1), word("RET", 1)],
                 arrays=[bits, np.zeros_like(bits)], types=["f32", "f32"],
                 after=[bits, bits], out=bits)
    # Chạy một vòng lặp, nhảy lùi đúng một lần, hết ngân sách nhưng được nhảy tiến.
    yield vector("loop_exact_budget", "memory",
                 [word("CONST", 1), word("CONST", 2, 1), word("SUB", 1, 1, 2),
                  word("JZ", 1, 5), word("JMP", 0, 2), word("RET", 1)],
                 consts=[2, 1], budget=1, out=[0])
    yield vector("jz_negative_zero", "memory",
                 [word("CONST", 1), word("JZ", 1, 1), word("RET", 1)],
                 consts=[0x80000000], out=[0x80000000], budget=0)
    # Các luồng ghi chỉ số của mình rồi đọc theo thứ tự đảo ngược.
    yield vector("shared_exchange", "memory",
                 [word("CONST", 1), word("SUB", 1, 1, 0), word("SSTORE", 0, 1, 0),
                  word("BARRIER"), word("SLOAD", 1, 1, 1), word("RET", 1)],
                 consts=[2], shared=[1, 3], out=np.arange(3, dtype=np.uint32)[::-1], version=5)
    yield vector("shared_zero_last_group", "memory",
                 [word("SLOAD", 2, 0, 1), word("BARRIER"), word("RET", 2)],
                 shared=[1], out=np.zeros(257, np.uint32), version=5)

    # Chỉ cập nhật cùng loại lên một ô, không đọc đồng thời.
    for op, fn in (("ATOMIC_ADD", np.add), ("ATOMIC_MIN", np.minimum), ("ATOMIC_MAX", np.maximum)):
        for kind, dtype in (("u32", np.uint32), ("i32", np.int32)):
            data = np.array([1, 0, 0x80000000, 0xffffffff], np.uint32)
            seed = np.array([0x80000000, 0x7fc12345], np.uint32)
            expected = seed.copy()
            fn.at(expected.view(dtype), np.zeros(len(data), np.intp), data.view(dtype))
            yield vector(op.lower() + "_" + kind, "atomic",
                         [word("LOAD", 1), word(op, 1, 1, 2), word("RET", 1)],
                         arrays=[data, seed], types=["u32", kind], out=data,
                         after=[data, expected], version=3)
    seed = np.array([0xffffffff, 0x7fffffff], np.uint32)
    yield vector("atomic_add_wrap", "atomic",
                 [word("CONST", 1), word("ATOMIC_ADD", 1), word("RET", 1)],
                 consts=[1], arrays=[seed], out=[1, 1], version=3,
                 after=[np.add(seed, np.uint32(1))])


def faults():
    bounds, budget = "index out of bounds", "loop budget exhausted"

    def case(name, code, kind, pc, *, tid=0, n=1, **kw):
        return vector("fault_" + name, "fault", code, n=n,
                      fault={"kind": kind, "pc": pc, "tid": tid}, **kw)

    yield case("budget", [word("JMP")], budget, 0, budget=2)
    yield case("bounds_nonzero_tid", [word("LOAD", 1), word("RET", 1)],
               bounds, 0, tid=2, n=4, arrays=[[9, 8]])
    yield case("budget_nonzero_tid",
               [word("JZ", 0, 2), word("JMP", 0, 1), word("RET")],
               budget, 1, tid=1, n=3, budget=0)
    yield case("mixed_bounds_first",
               [word("JZ", 0, 2), word("JMP", 0, 1), word("LEN", 1),
                word("LOAD", 1, 0, 1), word("RET", 1)],
               bounds, 3, n=2, arrays=[[0]], budget=0)
    yield case("mixed_budget_first",
               [word("JZ", 0, 3), word("LOAD", 1), word("RET", 1), word("JMP", 0, 3)],
               budget, 3, n=2, arrays=[[0]], budget=0)
    # Luồng 0 gặp lỗi sau rào, luồng 1 hết ngân sách trước rào.
    yield case("deferred_low_tid",
               [word("JZ", 0, 2), word("JMP", 0, 1), word("BARRIER"), word("LEN", 1),
                word("LOAD", 1, 0, 1), word("RET", 1)],
               bounds, 4, n=2, arrays=[[0]], budget=0, version=5)
    yield case("write_bounds",
               [word("CONST", 1), word("STORE", 1), word("LOAD", 1, 0, 1), word("RET", 1)],
               bounds, 2, consts=[1], arrays=[[0]])
    yield case("write_budget",
               [word("CONST", 1), word("STORE", 1), word("STORE", 1, 1), word("JMP", 0, 3)],
               budget, 3, consts=[1], arrays=[[0x80000000], [0x7fc12345]],
               types=["u32", "f32"], budget=0)
    yield case("atomic_bounds",
               [word("CONST", 1), word("ATOMIC_ADD", 1), word("ATOMIC_MAX", 1, 0, 1),
                word("RET", 1)], bounds, 2, consts=[1], arrays=[[0xffffffff]], version=3)
    for op in ("STORE", "ATOMIC_ADD", "ATOMIC_MIN", "SLOAD", "SSTORE"):
        shared = op in ("SLOAD", "SSTORE")
        yield case(op.lower() + "_oob",
                   [word("CONST", 1), word(op, 2, 0, 1), word("RET", 2)],
                   bounds, 1, consts=[0xffffffff], arrays=[] if shared else [[9]],
                   shared=[1] if shared else [], version=5 if shared else 2 if op == "STORE" else 3)


def generate():
    cases = [*integers(), *floating(), *memory(), *faults()]
    assert len({case["id"] for case in cases}) == len(cases)
    assert {case["version"] for case in cases} == set(range(2, 8))
    assert {w & 255 for c in cases for w in c["program"]["code"]} == set(range(51))
    assert all(0 < c["n"] < 2**30 and c["source"] in SOURCES for c in cases)
    # Chỉ dịch ngoại tuyến. 3 + 2 * (32766 + 1) = 65537 từ.
    cases.append({"id": "spirv_limit", "barriers": 32766, "expect_error": True})
    return {"sources": SOURCES, "vectors": cases}


if __name__ == "__main__":
    payload = generate()
    target = Path(__file__).with_name("isa_vectors.json")
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    target.write_bytes((text + "\n").encode("utf-8"))

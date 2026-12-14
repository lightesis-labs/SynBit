"""The "stats" and "head" of a result that stays on a CUDA card.

The numbers are bit for bit what agent._summary computes from the downloaded array. A float sum
depends on the order of its additions, so the card follows NumPy's pairwise summation: the values
are cut into the same leaves, each leaf is added in the same order on the card, and the host adds
the leaf sums up the same tree. Only the leaf results are downloaded (about 0.2 byte per value).

The kernels are written in PTX (no CUDA compiler is needed) because SynBit has no 64-bit floats.
"""
import ctypes as C
import functools

import numpy as np

HEAD = 8        # values the reply shows
LEAF = 128      # NumPy's pairwise block
LANES = 8       # NumPy adds a block in eight partial sums
# Smaller results are downloaded and summarised on the host: there is too little to save.
# Measured in results/card_summary.md.
MIN_VALUES = 1 << 17


@functools.lru_cache(maxsize=16)
def _tree(n):
    """NumPy's pairwise summation tree over n values: (start of each leaf followed by n,
    per level from the root which segments split in two)."""
    sizes = np.array([n], np.int64)
    splits = []
    while (sizes > LEAF).any():
        split = sizes > LEAF
        left = sizes // 2
        left -= left % LANES
        counts = 1 + split
        first = np.cumsum(counts) - counts        # where each segment's first child lands
        children = np.repeat(sizes, counts)
        children[first[split]] = left[split]
        children[first[split] + 1] = sizes[split] - left[split]
        splits.append(split)
        sizes = children
    starts = np.concatenate(([0], np.cumsum(sizes))).astype(np.uint32)
    return starts, splits


def _add_up(sums, splits):
    for split in reversed(splits):
        counts = 1 + split
        first = np.cumsum(counts) - counts
        parents = sums[first]
        parents[split] += sums[first[split] + 1]
        sums = parents
    return sums[0]


# thread t folds leaf t; out holds sums (64-bit), then minima, maxima and flags (32-bit), one each
_HEADER = """
.version 6.0
.target sm_50
.address_size 64
.visible .entry summary(.param .u64 data, .param .u64 starts, .param .u32 leaves, .param .u64 out)
{
  .reg .u64 %rd<8>;
  .reg .u32 %r<16>;
  .reg .s32 %s<4>;
  .reg .s64 %sd<4>;
  .reg .f32 %f<4>;
  .reg .f64 %fd<16>;
  .reg .pred %p<4>;
  ld.param.u64 %rd0, [data];
  ld.param.u64 %rd1, [starts];
  ld.param.u32 %r0, [leaves];
  ld.param.u64 %rd2, [out];
  mov.u32 %r1, %ctaid.x;
  mov.u32 %r2, %ntid.x;
  mov.u32 %r3, %tid.x;
  mad.lo.u32 %r4, %r1, %r2, %r3;
  setp.ge.u32 %p0, %r4, %r0;
  @%p0 bra END;
  mul.wide.u32 %rd3, %r4, 4;
  add.u64 %rd3, %rd1, %rd3;
  ld.global.u32 %r5, [%rd3];
  ld.global.u32 %r6, [%rd3+4];
  mul.wide.u32 %rd4, %r5, 4;
  add.u64 %rd4, %rd0, %rd4;
  sub.u32 %r7, %r6, %r5;
"""

# then stores minimum (%r12), maximum (%r13) and flags (%r11) after the sums
_FOOTER = """
  mul.wide.u32 %rd5, %r0, 8;
  add.u64 %rd5, %rd2, %rd5;
  mul.wide.u32 %rd6, %r4, 4;
  add.u64 %rd5, %rd5, %rd6;
  st.global.u32 [%rd5], %r12;
  mul.wide.u32 %rd7, %r0, 4;
  add.u64 %rd5, %rd5, %rd7;
  st.global.u32 [%rd5], %r13;
  add.u64 %rd5, %rd5, %rd7;
  st.global.u32 [%rd5], %r11;
END:
  ret;
}
"""

NONFINITE, PLUS_ZERO, MINUS_ZERO = 1, 2, 4     # float flags of a leaf


def _float_value(offset, into):
    """Read one value: flags, running minimum/maximum, and add it (as f64) to register `into`."""
    return f"""
  ld.global.u32 %r9, [%rd4+{offset}];
  and.b32 %r10, %r9, 0x7f800000;
  setp.eq.u32 %p1, %r10, 0x7f800000;
  @%p1 or.b32 %r11, %r11, {NONFINITE};
  setp.eq.u32 %p1, %r9, 0;
  @%p1 or.b32 %r11, %r11, {PLUS_ZERO};
  setp.eq.u32 %p1, %r9, 0x80000000;
  @%p1 or.b32 %r11, %r11, {MINUS_ZERO};
  mov.b32 %f0, %r9;
  min.f32 %f1, %f1, %f0;
  max.f32 %f2, %f2, %f0;
  cvt.f64.f32 %fd8, %f0;
  {into}
"""


def _float_body():
    """NumPy's block sum for 8 <= length <= 128: eight partial sums, combined in pairs, then the
    values left over one by one."""
    first = "".join(_float_value(4 * j, f"mov.f64 %fd{j}, %fd8;") for j in range(LANES))
    group = "".join(_float_value(4 * j, f"add.rn.f64 %fd{j}, %fd{j}, %fd8;") for j in range(LANES))
    rest = _float_value(0, "add.rn.f64 %fd9, %fd9, %fd8;")
    return f"""
  mov.u32 %r11, 0;
  mov.f32 %f1, 0f7f800000;
  mov.f32 %f2, 0fff800000;
{first}
  shr.u32 %r8, %r7, 3;
  and.b32 %r7, %r7, 7;
  sub.u32 %r8, %r8, 1;
  add.u64 %rd4, %rd4, {4 * LANES};
GROUPS:
  setp.eq.u32 %p0, %r8, 0;
  @%p0 bra COMBINE;
{group}
  add.u64 %rd4, %rd4, {4 * LANES};
  sub.u32 %r8, %r8, 1;
  bra GROUPS;
COMBINE:
  add.rn.f64 %fd0, %fd0, %fd1;
  add.rn.f64 %fd2, %fd2, %fd3;
  add.rn.f64 %fd4, %fd4, %fd5;
  add.rn.f64 %fd6, %fd6, %fd7;
  add.rn.f64 %fd0, %fd0, %fd2;
  add.rn.f64 %fd4, %fd4, %fd6;
  add.rn.f64 %fd9, %fd0, %fd4;
REST:
  setp.eq.u32 %p0, %r7, 0;
  @%p0 bra STORE;
{rest}
  add.u64 %rd4, %rd4, 4;
  sub.u32 %r7, %r7, 1;
  bra REST;
STORE:
  mov.b32 %r12, %f1;
  mov.b32 %r13, %f2;
  mul.wide.u32 %rd5, %r4, 8;
  add.u64 %rd5, %rd2, %rd5;
  st.global.f64 [%rd5], %fd9;
"""


def _int_body(dtype):
    """Exact 64-bit sum, minimum and maximum; every order gives the same numbers."""
    signed = dtype == "i32"
    kind = "s32" if signed else "u32"
    widen = "cvt.s64.s32 %sd1, %s0;" if signed else "cvt.s64.u32 %sd1, %r9;"
    low, high = ("0x7fffffff", "0x80000000") if signed else ("0xffffffff", "0")
    return f"""
  mov.u32 %r11, 0;
  mov.u32 %r12, {low};
  mov.u32 %r13, {high};
  mov.s64 %sd0, 0;
VALUES:
  setp.eq.u32 %p0, %r7, 0;
  @%p0 bra STORE;
  ld.global.u32 %r9, [%rd4];
  mov.b32 %s0, %r9;
  min.{kind} %r12, %r12, %r9;
  max.{kind} %r13, %r13, %r9;
  {widen}
  add.s64 %sd0, %sd0, %sd1;
  add.u64 %rd4, %rd4, 4;
  sub.u32 %r7, %r7, 1;
  bra VALUES;
STORE:
  mul.wide.u32 %rd5, %r4, 8;
  add.u64 %rd5, %rd2, %rd5;
  st.global.s64 [%rd5], %sd0;
"""


def _ptx(dtype):
    return _HEADER + (_float_body() if dtype == "f32" else _int_body(dtype)) + _FOOTER


_kernels = {}   # (card, dtype) -> function in the card's primary context, which is never released


def _kernel(gpu, dtype):
    """Loaded once per card and type. Holding `gpu` itself would keep its pinned memory alive."""
    fn = _kernels.get((gpu.label, dtype))
    if fn is None:
        fn = _kernels[gpu.label, dtype] = gpu.load_ptx(_ptx(dtype), "summary")
    return fn


@functools.lru_cache(maxsize=1)
def _numpy_sums_as_assumed():
    """The card follows the addition order of NumPy's sum, which NumPy does not promise. Check the
    installed one once on values where another order would show, so a change of NumPy sends float
    summaries back to the host instead of changing their bits."""
    rng = np.random.default_rng(2026)
    values = (rng.standard_normal(5000) * 10.0 ** rng.integers(-12, 12, 5000)).astype(np.float64)
    starts, splits = _tree(values.size)
    sums = np.empty(starts.size - 1)
    for i, (lo, hi) in enumerate(zip(starts[:-1], starts[1:])):
        block = values[lo:hi]
        whole = block.size - block.size % LANES
        lanes = [float(v) for v in block[:LANES]]
        for j in range(LANES, whole):
            lanes[j % LANES] += float(block[j])
        total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
        for v in block[whole:]:
            total += float(v)
        sums[i] = total
    return (0.0 + _add_up(sums, splits)).tobytes() == values.sum().tobytes()


def summarise(dev, buf, n, dtype, in_use):
    """(stats, first HEAD words) of the n >= LANES values in `buf`, or None when only the host
    path gives NumPy's exact result: a float result holding infinities or NaN (NumPy sums what is
    left, along another tree), or zero as minimum or maximum with both signs of zero present.

    Called with the card bound and dev.lock held."""
    if dtype == "f32" and not _numpy_sums_as_assumed():
        return None
    starts, splits = _tree(n)
    leaves = starts.size - 1
    where = dev.take(starts.nbytes, in_use)
    out = dev.take(20 * leaves, in_use)
    done = False
    try:
        dev.upload(where, starts)
        fn = _kernel(dev.gpu, dtype)
        dev.gpu.launch(fn, leaves, [buf, where, C.c_uint32(leaves), out], stream=dev.stream)
        words = dev.download(out, 5 * leaves)
        head = dev.download(buf, min(n, HEAD))
        done = True
    finally:
        for used, nbytes in ((where, starts.nbytes), (out, 20 * leaves)):
            if done:
                dev.give(used, nbytes)
            else:
                dev.release(used)

    low, high, flags = words[2 * leaves:].reshape(3, leaves)
    sums = words[:2 * leaves].view(np.float64 if dtype == "f32" else np.int64)
    if dtype != "f32":
        view = np.int32 if dtype == "i32" else np.uint32
        return {"n": n, "min": low.view(view).min(), "max": high.view(view).max(), "sum": sums.sum()}, head
    seen = np.bitwise_or.reduce(flags)
    smallest, largest = low.view(np.float32).min(), high.view(np.float32).max()
    both_zeros = seen & PLUS_ZERO and seen & MINUS_ZERO
    if seen & NONFINITE or (both_zeros and 0.0 in (smallest, largest)):
        return None
    # NumPy starts a sum from +0.0, so a sum of only -0.0 reads +0.0
    return {"n": n, "min": smallest, "max": largest, "sum": 0.0 + _add_up(sums, splits)}, head

"""Mo phong trang thai luong tu (state vector) bang chuong trinh Synbit.

Trang thai n qubit = 2^n bien do phuc f32, giu trong hai mang phan thuc / phan ao.
Moi phep la mot kernel Synbit thuong (khong them opcode, bitmap version 2 giu nguyen),
nen chay duoc tren moi backend:

  "numpy"  : ban doi chieu doc lap, viet thang bang NumPy, khong dung Synbit
  "python" : trinh dich Python + trinh thong dich Python cua Synbit (rat cham, chi de doi chieu)
  "cpu"    : trinh dich Rust + CPU Rust
  "gpu"    : CUDA, trang thai nam san tren card giua cac lan goi
  "vulkan" : Vulkan, trang thai nam san tren card giua cac lan goi

Moi backend phai cho ket qua trung tung bit voi "numpy" (cung thu tu phep tinh f32, khong FMA).
"""
import numpy as np

MAX_QUBITS = 30   # chi so phan tu la i32 cua Synbit: 2^30 phan tu la lon nhat con an toan
GROUP = 256       # moi luong cong don xac suat cua GROUP phan tu, cach nhau `stride` (doc bo nho gop)
UNITARY_TOLERANCE = 1e-5
NORM_TOLERANCE = 1e-4
BACKENDS = ("numpy", "python", "cpu", "gpu", "vulkan")

# Cong 1 qubit [[a, b], [c, d]] len qubit q, chi khi moi qubit dieu khien (mask) bang 1.
_GATE = '''def gate(t: index, re: f32s, im: f32s, q: i32, controls: i32,
         ar: f32, ai: f32, br: f32, bi: f32, cr: f32, ci: f32, dr: f32, di: f32) -> None:
    low = t & ((1 << q) - 1)
    i0 = ((t >> q) << (q + 1)) | low
    if (i0 & controls) == controls:
        i1 = i0 | (1 << q)
        xr = re[i0]
        xi = im[i0]
        yr = re[i1]
        yi = im[i1]
        re[i0] = (ar * xr - ai * xi) + (br * yr - bi * yi)
        im[i0] = (ar * xi + ai * xr) + (br * yi + bi * yr)
        re[i1] = (cr * xr - ci * xi) + (dr * yr - di * yi)
        im[i1] = (cr * xi + ci * xr) + (dr * yi + di * yr)
'''
_PROBABILITY = '''def probability(t: index, re: f32s, im: f32s) -> f32:
    return re[t] * re[t] + im[t] * im[t]
'''
# Nhom t = cac phan tu t, t + stride, t + 2*stride, ...: luong canh nhau doc o canh nhau.
# Tra tong xac suat cua cac phan tu i trong nhom co (i & mask) == want.
_MASKED_SUM = '''def masked_sum(t: index, re: f32s, im: f32s, mask: i32, want: i32, stride: i32) -> f32:
    s = 0.0
    i = t
    n = len(re)
    while i < n:
        if (i & mask) == want:
            s += re[i] * re[i] + im[i] * im[i]
        i += stride
    return s
'''
# Sau phep do: giu (va nhan scale) cac phan tu co (t & mask) == want, xoa phan con lai.
_COLLAPSE = '''def collapse(t: index, re: f32s, im: f32s, mask: i32, want: i32, scale: f32) -> None:
    if (t & mask) == want:
        re[t] = re[t] * scale
        im[t] = im[t] * scale
    else:
        re[t] = 0.0
        im[t] = 0.0
'''
# Xac suat cua moi phan tu trong cac nhom da chon (groups[k] = so thu tu nhom), de lay mau.
_GROUP_PROBABILITY = '''def group_probability(t: index, re: f32s, im: f32s, groups: i32s, size: i32, stride: i32) -> f32:
    i = groups[t // size] + (t % size) * stride
    return re[i] * re[i] + im[i] * im[i]
'''
_SOURCES = {"gate": _GATE, "probability": _PROBABILITY, "masked_sum": _MASKED_SUM,
            "collapse": _COLLAPSE, "group_probability": _GROUP_PROBABILITY}


# ---- cong co san (dinh nghia vat ly chuan) --------------------------------
_R = 1 / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], np.complex128)
Y = np.array([[0, -1j], [1j, 0]], np.complex128)
Z = np.array([[1, 0], [0, -1]], np.complex128)
H = np.array([[_R, _R], [_R, -_R]], np.complex128)
S = np.array([[1, 0], [0, 1j]], np.complex128)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], np.complex128)


def rx(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], np.complex128)


def ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], np.complex128)


def rz(theta):
    return np.array([[np.exp(-0.5j * theta), 0], [0, np.exp(0.5j * theta)]], np.complex128)


def phase(theta):
    return np.array([[1, 0], [0, np.exp(1j * theta)]], np.complex128)


# ---- ban doi chieu NumPy: cung cong thuc, cung thu tu phep tinh f32 ---------
def _f32(bits):
    return bits.view(np.float32)


def _numpy_gate(n, re, im, q, controls, *m):
    re, im = _f32(re), _f32(im)
    t = np.arange(n, dtype=np.int64)
    i0 = ((t >> q) << (q + 1)) | (t & ((1 << q) - 1))
    i0 = i0[(i0 & controls) == controls]
    i1 = i0 | (1 << q)
    ar, ai, br, bi, cr, ci, dr, di = (np.float32(v) for v in m)
    xr, xi, yr, yi = re[i0], im[i0], re[i1], im[i1]
    re[i0] = (ar * xr - ai * xi) + (br * yr - bi * yi)
    im[i0] = (ar * xi + ai * xr) + (br * yi + bi * yr)
    re[i1] = (cr * xr - ci * xi) + (dr * yr - di * yi)
    im[i1] = (cr * xi + ci * xr) + (dr * yi + di * yr)


def _numpy_probability(n, re, im):
    re, im = _f32(re)[:n], _f32(im)[:n]
    return (re * re + im * im).view(np.uint32)


def _numpy_masked_sum(n, re, im, mask, want, stride):
    p = _f32(_numpy_probability(re.size, re, im)).copy()
    p[(np.arange(re.size) & mask) != want] = 0  # cong 0 vao tong duong khong doi gia tri
    p = p.reshape(-1, stride)
    s = np.zeros(n, np.float32)
    for row in p:
        s += row
    return s.view(np.uint32)


def _numpy_collapse(n, re, im, mask, want, scale):
    re, im = _f32(re), _f32(im)
    keep = (np.arange(n) & mask) == want
    scale = np.float32(scale)
    re[keep] *= scale
    im[keep] *= scale
    re[~keep] = 0
    im[~keep] = 0


def _numpy_group_probability(n, re, im, groups, size, stride):
    t = np.arange(n, dtype=np.int64)
    i = groups.view(np.int32)[t // size].astype(np.int64) + (t % size) * stride
    re, im = _f32(re)[i], _f32(im)[i]
    return (re * re + im * im).view(np.uint32)


_NUMPY = {"gate": _numpy_gate, "probability": _numpy_probability, "masked_sum": _numpy_masked_sum,
          "collapse": _numpy_collapse, "group_probability": _numpy_group_probability}


def _draw(cumulative, start, width, u, last):
    """Chi so dau tien co tong don > start + u * width, khong vuot qua `last`
    (phong lam tron dua diem roi ra ngoai khoang)."""
    return np.minimum(np.searchsorted(cumulative, start + u * width, side="right"), last)


# ---- thiet bi: noi giu hai mang trang thai va chay kernel ---------------------
class _HostDevice:
    """Trang thai la mang NumPy tren may; kernel chay bang NumPy, Python hoac CPU Rust."""

    def __init__(self, backend):
        self.backend = backend
        self.arrays = {}
        if backend == "python":
            from .compiler import compile_source
            self.programs = {k: compile_source(src) for k, src in _SOURCES.items()}
        elif backend == "cpu":
            from . import rust_core
            self.programs = {k: rust_core.compile_source(src) for k, src in _SOURCES.items()}

    def upload(self, name, bits):
        self.arrays[name] = bits.copy()

    def download(self, name):
        return self.arrays[name].copy()

    def run(self, kernel, n, scalars, names):
        arrays = [self.arrays[a] for a in names]
        if self.backend == "numpy":
            return _NUMPY[kernel](n, *arrays, *scalars)
        if self.backend == "python":
            from .cpu_ref import run
            out = run(self.programs[kernel], n, scalars, arrays)
        else:
            from . import rust_core
            out = rust_core.run(self.programs[kernel], n, scalars, arrays, backend="cpu")
        return out if self.programs[kernel].returns != "none" else None

    def finish(self):
        """Kernel tren may chay xong ngay khi goi, khong co gi de cho."""

    def close(self):
        self.arrays.clear()


class _CudaDevice:
    """Trang thai nam tren card; loi kernel (neu co) duoc kiem khi doc du lieu ve."""

    def __init__(self, device):
        from . import rust_core
        from .backends import Runner
        from .cuda import Gpu
        self.gpu = Gpu(device)
        self.runners = {k: Runner(self.gpu, rust_core.compile_source(src)) for k, src in _SOURCES.items()}
        for runner in self.runners.values():
            runner.reset_status()
        self.buffers, self.out = {}, None

    def upload(self, name, bits):
        self._check()
        if name in self.buffers and self.buffers[name][1] != bits.size:
            self.buffers.pop(name)[0].free()
        if name not in self.buffers:
            self.buffers[name] = (self.gpu.alloc(bits.nbytes), bits.size)
        self.buffers[name][0].upload(bits)

    def download(self, name):
        self._check()
        buffer, size = self.buffers[name]
        return buffer.download(size)

    def run(self, kernel, n, scalars, names):
        if self.out is None or self.out.nbytes < 4 * n:
            if self.out is not None:
                self.out.free()
            self.out = self.gpu.alloc(4 * n)
        runner = self.runners[kernel]
        runner.launch(n, self.out, scalars, [self.buffers[a] for a in names])
        if runner.p.returns == "none":
            return None
        self._check()
        return self.out.download(n)

    def _check(self):
        for runner in self.runners.values():
            runner.check()

    finish = _check

    def close(self):
        for buffer, _ in self.buffers.values():
            buffer.free()
        if self.out is not None:
            self.out.free()
        self.buffers, self.out = {}, None


class _VulkanDevice:
    """Trang thai nam tren card qua ngu canh Vulkan song lau trong Rust."""

    def __init__(self, device):
        from . import rust_core
        self.rust = rust_core
        self.programs = {k: rust_core.compile_source(src) for k, src in _SOURCES.items()}
        self.ctx = rust_core.vulkan_resident("open", device=device)["ctx"]
        self.ids, self.next_id = {}, 0
        # Mot vung ket qua dung chung: Rust chi cap phat lai khi so luong thay doi.
        self.out = self._new_id()

    def _call(self, op, data=None, **args):
        return self.rust.vulkan_resident(op, data, ctx=self.ctx, **args)

    def _new_id(self):
        self.next_id += 1
        return self.next_id

    def upload(self, name, bits):
        if name in self.ids:
            self._call("free", id=self.ids[name][0])
        self.ids[name] = (self._new_id(), bits.size)
        self._call("upload", np.ascontiguousarray(bits), id=self.ids[name][0])

    def download(self, name):
        i, size = self.ids[name]
        result = np.empty(size, np.uint32)
        self._call("download", result, id=i)
        return result

    def run(self, kernel, n, scalars, names):
        from dataclasses import asdict
        program = self.programs[kernel]
        bits = [int(np.float32(v).view(np.uint32)) if t == "f32" else int(v) & 0xFFFFFFFF
                for t, v in zip(program.scalars, scalars)]
        self._call("run", key=list(_SOURCES).index(kernel) + 1, program=asdict(program), n=n,
                   scalars=bits, arrays=[self.ids[a][0] for a in names], out=self.out)
        if program.returns == "none":
            return None
        result = np.empty(n, np.uint32)
        self._call("download", result, id=self.out)
        return result

    def finish(self):
        """Moi lenh "run" cua Vulkan cho kernel chay xong roi moi tra ve."""

    def close(self):
        if self.ctx is not None:
            self.rust.vulkan_resident("close", ctx=self.ctx)
            self.ctx = None


# ---- giao dien cho nguoi dung -----------------------------------------------
class StateVector:
    """Trang thai `qubits` qubit, bat dau o |0...0>. Qubit 0 la bit thap nhat cua chi so."""

    def __init__(self, qubits, backend="gpu", device=0):
        if isinstance(qubits, bool) or not isinstance(qubits, int) or not 1 <= qubits <= MAX_QUBITS:
            raise ValueError(f"qubits must be an integer from 1 to {MAX_QUBITS}")
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.qubits, self.size, self.backend = qubits, 1 << qubits, backend
        if backend == "gpu":
            self.device = _CudaDevice(device)
        elif backend == "vulkan":
            self.device = _VulkanDevice(device)
        else:
            self.device = _HostDevice(backend)
        self.reset()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.device.close()

    def finish(self):
        """Cho moi phep da gui chay xong (GPU chay bat dong bo) va bao loi neu co."""
        self.device.finish()

    def reset(self):
        """Dua ve |0...0>."""
        re = np.zeros(self.size, np.float32)
        re[0] = 1
        self._load(re, np.zeros(self.size, np.float32))

    def set_amplitudes(self, values):
        """Nap trang thai tuy y (do dai 2^qubits, tong |bien do|^2 = 1)."""
        values = np.asarray(values)
        if values.shape != (self.size,):
            raise ValueError(f"expected {self.size} amplitudes")
        if not np.all(np.isfinite(values)):
            raise ValueError("amplitudes must be finite")
        values = values.astype(np.complex64)
        norm = float(np.sum(np.abs(values.astype(np.complex128)) ** 2))
        if abs(norm - 1) > NORM_TOLERANCE:
            raise ValueError(f"amplitudes must have total probability 1, got {norm}")
        self._load(np.ascontiguousarray(values.real), np.ascontiguousarray(values.imag))

    def _load(self, re, im):
        self.device.upload("re", re.view(np.uint32))
        self.device.upload("im", im.view(np.uint32))

    def amplitudes(self):
        re = self.device.download("re").view(np.float32)
        im = self.device.download("im").view(np.float32)
        return (re + 1j * im).astype(np.complex64)

    def apply(self, matrix, target, controls=()):
        """Ap ma tran unita 2x2 len `target`, chi khi moi qubit trong `controls` bang 1."""
        m = np.asarray(matrix)
        if m.shape != (2, 2) or not np.all(np.isfinite(m)):
            raise ValueError("gate must be a finite 2x2 matrix")
        m = m.astype(np.complex64)
        if not np.allclose(m.astype(np.complex128) @ m.conj().T.astype(np.complex128), np.eye(2),
                           atol=UNITARY_TOLERANCE, rtol=0):
            raise ValueError("gate must be unitary")
        self._qubit(target)
        controls = list(controls)
        for c in controls:
            self._qubit(c)
        if target in controls or len(set(controls)) != len(controls):
            raise ValueError("target and controls must be different qubits")
        mask = sum(1 << c for c in controls)
        scalars = [target, mask] + [float(v) for z in m.ravel() for v in (z.real, z.imag)]
        self.device.run("gate", self.size // 2, scalars, ["re", "im"])
        return self

    def _qubit(self, q):
        if isinstance(q, bool) or not isinstance(q, (int, np.integer)) or not 0 <= q < self.qubits:
            raise ValueError(f"qubit index must be an integer from 0 to {self.qubits - 1}")

    def probabilities(self):
        """Xac suat cua tung trang thai co so (f32, tinh tren thiet bi)."""
        return self.device.run("probability", self.size, [], ["re", "im"]).view(np.float32)

    def _stride(self):
        """So nhom (= so luong cong don); moi nhom co min(size, GROUP) phan tu."""
        return self.size // min(self.size, GROUP)

    def _group_sums(self, mask, want):
        """Tong xac suat (co dieu kien mask/want) cua tung nhom, tinh tren thiet bi."""
        stride = self._stride()
        partial = self.device.run("masked_sum", stride, [mask, want, stride], ["re", "im"])
        return partial.view(np.float32).astype(np.float64)

    def _masked_probability(self, mask, want):
        return float(np.sum(self._group_sums(mask, want)))

    def probability_one(self, qubit):
        """Xac suat do `qubit` ra 1 (chia cho tong xac suat de bu sai so lam tron)."""
        self._qubit(qubit)
        return self._masked_probability(1 << qubit, 1 << qubit) / self._masked_probability(0, 0)

    def measure(self, qubit, rng):
        """Do `qubit`: tra 0/1 theo xac suat, roi thu gon trang thai ve ket qua do."""
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be a numpy.random.Generator (pass a seeded one to reproduce)")
        self._qubit(qubit)
        total = self._masked_probability(0, 0)
        one = self._masked_probability(1 << qubit, 1 << qubit)
        outcome = int(rng.random() * total < one)
        kept = one if outcome else total - one
        self.device.run("collapse", self.size, [1 << qubit, outcome << qubit, float(1 / np.sqrt(kept))],
                        ["re", "im"])
        return outcome

    def sample(self, shots, rng):
        """Lay `shots` mau ket qua do toan bo qubit (khong lam thay doi trang thai)."""
        if not isinstance(rng, np.random.Generator):
            raise ValueError("rng must be a numpy.random.Generator (pass a seeded one to reproduce)")
        if isinstance(shots, bool) or not isinstance(shots, (int, np.integer)) or shots < 0:
            raise ValueError("shots must be a non-negative integer")
        shots = int(shots)
        if shots == 0:
            return np.zeros(0, np.int64)
        # Hai buoc, chi chep ve tong tung nhom va cac nhom trung mau, khong chep ca trang thai:
        # 1) chon nhom theo tong xac suat cua nhom; 2) chon phan tu trong nhom.
        stride = self._stride()
        size = self.size // stride
        totals = self._group_sums(0, 0)
        cumulative = np.cumsum(totals)
        picked = _draw(cumulative, 0.0, cumulative[-1], rng.random(shots), np.flatnonzero(totals)[-1])
        groups, slot = np.unique(picked, return_inverse=True)
        self.device.upload("groups", groups.astype(np.int32).view(np.uint32))
        p = self.device.run("group_probability", groups.size * size, [size, stride], ["re", "im", "groups"])
        p = p.view(np.float32).astype(np.float64).reshape(groups.size, size)
        cumulative = np.cumsum(p.ravel())
        ends = cumulative[size - 1::size]
        starts = np.concatenate([[0.0], ends[:-1]])
        last = np.arange(groups.size) * size + size - 1 - np.argmax(p[:, ::-1] > 0, axis=1)
        flat = _draw(cumulative, starts[slot], (ends - starts)[slot], rng.random(shots), last[slot])
        return groups[slot] + (flat - slot * size) * stride

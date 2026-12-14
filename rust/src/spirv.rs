//! Direct SPIR-V generation for Vulkan compute, for SynBit v2-v5 programs.
//!
//! Control flow: ifs and loops recovered from the jumps become SPIR-V structured
//! constructs. Jump patterns that do not nest fall back to one `switch (pc)`
//! case per basic block inside a loop, so any verified program stays legal.
//! Exact f32 semantics: the module requests denormal, signed-zero/Inf/NaN
//! preservation and round-to-nearest-even, marks float results NoContraction
//! (no implicit FMA). OpFDiv is only an estimate, corrected with exact integers.
use crate::structure::{structure, Node};
use crate::{grouped, shared_offsets, unpack, verify, Program, Result, GROUP};
use std::collections::HashMap;

/// Threads per workgroup; the Vulkan runner sizes dispatches with it.
pub const WORKGROUP: u32 = 64;

fn has_barrier(p: &Program) -> bool {
    p.code.iter().any(|w| w & 255 == 48)
}

pub fn workgroup_words(p: &Program) -> u32 {
    p.shared.iter().sum::<u32>() + u32::from(has_barrier(p))
}
/// Whether a translated module contains a loop of any kind.
pub fn has_loop(module: &[u32]) -> bool {
    let mut at = HEADER_WORDS;
    while at < module.len() {
        if module[at] & 0xffff == LOOP_MERGE {
            return true;
        }
        at += (module[at] >> 16) as usize;
    }
    false
}

/// Threads per workgroup of `p`: programs with shared memory or barriers (bitmap v5)
/// run one group of GROUP threads per workgroup.
pub fn local_size(p: &Program) -> u32 {
    if grouped(p) {
        GROUP
    } else {
        WORKGROUP
    }
}
/// Fixed descriptor bindings; program arrays follow from FIRST_ARRAY.
pub const OUT: u32 = 0;
pub const STATUS: u32 = 1;
/// Scalars, then array lengths, as u32 words.
pub const INFO: u32 = 2;
pub const FIRST_ARRAY: u32 = 3;

// SPIR-V opcodes, enumerants and the GLSL.std.450 instruction used.
const HEADER_WORDS: usize = 5;
const CAPABILITY: u32 = 17;
const EXTENSION: u32 = 10;
const EXT_INST_IMPORT: u32 = 11;
const EXT_INST: u32 = 12;
const MEMORY_MODEL: u32 = 14;
const ENTRY_POINT: u32 = 15;
const EXECUTION_MODE: u32 = 16;
const TYPE_VOID: u32 = 19;
const TYPE_BOOL: u32 = 20;
const TYPE_INT: u32 = 21;
const TYPE_FLOAT: u32 = 22;
const TYPE_VECTOR: u32 = 23;
const TYPE_ARRAY: u32 = 28;
const TYPE_RUNTIME_ARRAY: u32 = 29;
const TYPE_STRUCT: u32 = 30;
const TYPE_POINTER: u32 = 32;
const TYPE_FUNCTION: u32 = 33;
const CONSTANT: u32 = 43;
const FUNCTION: u32 = 54;
const FUNCTION_PARAMETER: u32 = 55;
const FUNCTION_END: u32 = 56;
const FUNCTION_CALL: u32 = 57;
const VARIABLE: u32 = 59;
const LOAD: u32 = 61;
const STORE: u32 = 62;
const ACCESS_CHAIN: u32 = 65;
const DECORATE: u32 = 71;
const MEMBER_DECORATE: u32 = 72;
const COMPOSITE_EXTRACT: u32 = 81;
const CONVERT_F_TO_U: u32 = 109;
const CONVERT_F_TO_S: u32 = 110;
const CONVERT_S_TO_F: u32 = 111;
const CONVERT_U_TO_F: u32 = 112;
const BITCAST: u32 = 124;
const IADD: u32 = 128;
const FADD: u32 = 129;
const ISUB: u32 = 130;
const FSUB: u32 = 131;
const IMUL: u32 = 132;
const FMUL: u32 = 133;
const UDIV: u32 = 134;
const FDIV: u32 = 136;
const UMOD: u32 = 137;
const LOGICAL_NOT_EQUAL: u32 = 165;
const LOGICAL_OR: u32 = 166;
const LOGICAL_AND: u32 = 167;
const LOGICAL_NOT: u32 = 168;
const SELECT: u32 = 169;
const IEQUAL: u32 = 170;
const INOT_EQUAL: u32 = 171;
const UGREATER_THAN: u32 = 172;
const UGREATER_THAN_EQUAL: u32 = 174;
const SGREATER_THAN: u32 = 173;
const ULESS_THAN: u32 = 176;
const SLESS_THAN: u32 = 177;
const ULESS_THAN_EQUAL: u32 = 178;
const SLESS_THAN_EQUAL: u32 = 179;
const FORD_EQUAL: u32 = 180;
const FUNORD_NOT_EQUAL: u32 = 183;
const FORD_LESS_THAN: u32 = 184;
const FORD_LESS_THAN_EQUAL: u32 = 188;
const FORD_GREATER_THAN_EQUAL: u32 = 190;
const SHIFT_RIGHT_LOGICAL: u32 = 194;
const SHIFT_RIGHT_ARITHMETIC: u32 = 195;
const SHIFT_LEFT_LOGICAL: u32 = 196;
const BITWISE_OR: u32 = 197;
const BITWISE_XOR: u32 = 198;
const BITWISE_AND: u32 = 199;
const NOT: u32 = 200;
const BIT_FIELD_S_EXTRACT: u32 = 202;
const BIT_COUNT: u32 = 205;
const CONTROL_BARRIER: u32 = 224;
const ATOMIC_IADD: u32 = 234;
const ATOMIC_SMIN: u32 = 236;
const ATOMIC_UMIN: u32 = 237;
const ATOMIC_SMAX: u32 = 238;
const ATOMIC_UMAX: u32 = 239;
const LOOP_MERGE: u32 = 246;
const SELECTION_MERGE: u32 = 247;
const LABEL: u32 = 248;
const BRANCH: u32 = 249;
const BRANCH_CONDITIONAL: u32 = 250;
const SWITCH: u32 = 251;
const RETURN: u32 = 253;
const RETURN_VALUE: u32 = 254;

const STORAGE_INPUT: u32 = 1;
const STORAGE_WORKGROUP: u32 = 4;
const STORAGE_PUSH_CONSTANT: u32 = 9;
const STORAGE_FUNCTION: u32 = 7;
const STORAGE_BUFFER: u32 = 12;
const DECORATION_BLOCK: u32 = 2;
const DECORATION_ARRAY_STRIDE: u32 = 6;
const DECORATION_BUILTIN: u32 = 11;
const DECORATION_COHERENT: u32 = 23;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_OFFSET: u32 = 35;
const DECORATION_NO_CONTRACTION: u32 = 42;
const BUILTIN_GLOBAL_INVOCATION_ID: u32 = 28;
const SCOPE_DEVICE: u32 = 1;
const SCOPE_WORKGROUP: u32 = 2;
/// AcquireRelease | UniformMemory | WorkgroupMemory: a barrier orders shared and buffer accesses.
const SEMANTICS_BARRIER: u32 = 0x8 | 0x40 | 0x100;
const GLSL_FIND_UMSB: u32 = 75;

/// Fault codes written to the status buffer, shared with the PTX backend.
pub const FAULT_BOUNDS: u32 = 1;
pub const FAULT_BUDGET: u32 = 2;

fn inst(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | opcode);
    out.extend_from_slice(operands);
}

fn string(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.resize(bytes.len() / 4 * 4 + 4, 0);
    bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

struct Types {
    void: u32,
    boolean: u32,
    uint: u32,
    sint: u32,
    float: u32,
    v3: u32,
    fn_uint: u32,
    sb_uint: u32,
    pc_uint: u32,
}

#[derive(Clone, Copy, Default, serde::Serialize)]
pub struct Features {
    pub native_compare: bool,
    pub fast_div: bool,
}

struct Gen {
    features: Features,
    preamble: Vec<u32>,
    annotations: Vec<u32>,
    globals: Vec<u32>,
    code: Vec<u32>,
    bound: u32,
    t: Types,
    uints: HashMap<u32, u32>,
    floats: HashMap<u32, u32>,
    glsl: u32,
}

impl Gen {
    fn new(features: Features) -> Self {
        let mut g = Gen {
            features,
            preamble: vec![],
            annotations: vec![],
            globals: vec![],
            code: vec![],
            bound: 1,
            t: Types {
                void: 0,
                boolean: 0,
                uint: 0,
                sint: 0,
                float: 0,
                v3: 0,
                fn_uint: 0,
                sb_uint: 0,
                pc_uint: 0,
            },
            uints: HashMap::new(),
            floats: HashMap::new(),
            glsl: 0,
        };
        let void = g.global(TYPE_VOID, &[]);
        let boolean = g.global(TYPE_BOOL, &[]);
        let uint = g.global(TYPE_INT, &[32, 0]);
        let sint = g.global(TYPE_INT, &[32, 1]);
        let float = g.global(TYPE_FLOAT, &[32]);
        let v3 = g.global(TYPE_VECTOR, &[uint, 3]);
        let fn_uint = g.global(TYPE_POINTER, &[STORAGE_FUNCTION, uint]);
        let sb_uint = g.global(TYPE_POINTER, &[STORAGE_BUFFER, uint]);
        let pc_uint = g.global(TYPE_POINTER, &[STORAGE_PUSH_CONSTANT, uint]);
        g.t = Types { void, boolean, uint, sint, float, v3, fn_uint, sb_uint, pc_uint };
        g
    }
    fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }
    /// Declares a type, constant or variable: `opcode result operands...`.
    fn global(&mut self, opcode: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut words = vec![id];
        words.extend_from_slice(operands);
        inst(&mut self.globals, opcode, &words);
        id
    }
    fn typed_global(&mut self, opcode: u32, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut words = vec![ty, id];
        words.extend_from_slice(operands);
        inst(&mut self.globals, opcode, &words);
        id
    }
    fn decorate(&mut self, target: u32, decoration: &[u32]) {
        let mut words = vec![target];
        words.extend_from_slice(decoration);
        inst(&mut self.annotations, DECORATE, &words);
    }
    fn c(&mut self, value: u32) -> u32 {
        if let Some(&id) = self.uints.get(&value) {
            return id;
        }
        let id = self.typed_global(CONSTANT, self.t.uint, &[value]);
        self.uints.insert(value, id);
        id
    }
    fn cf(&mut self, bits: u32) -> u32 {
        if let Some(&id) = self.floats.get(&bits) {
            return id;
        }
        let id = self.typed_global(CONSTANT, self.t.float, &[bits]);
        self.floats.insert(bits, id);
        id
    }
    /// Emits `opcode ty result args...` into the current function.
    fn val(&mut self, opcode: u32, ty: u32, args: &[u32]) -> u32 {
        let id = self.id();
        let mut words = vec![ty, id];
        words.extend_from_slice(args);
        inst(&mut self.code, opcode, &words);
        id
    }
    fn stmt(&mut self, opcode: u32, args: &[u32]) {
        inst(&mut self.code, opcode, args);
    }
    fn place(&mut self, label: u32) {
        self.stmt(LABEL, &[label]);
    }
    fn u(&mut self, opcode: u32, a: u32, b: u32) -> u32 {
        let ty = self.t.uint;
        self.val(opcode, ty, &[a, b])
    }
    fn cmp(&mut self, opcode: u32, a: u32, b: u32) -> u32 {
        let ty = self.t.boolean;
        self.val(opcode, ty, &[a, b])
    }
    fn sel(&mut self, cond: u32, a: u32, b: u32) -> u32 {
        let ty = self.t.uint;
        self.val(SELECT, ty, &[cond, a, b])
    }
    fn b2u(&mut self, cond: u32) -> u32 {
        let (one, zero) = (self.c(1), self.c(0));
        self.sel(cond, one, zero)
    }
    fn to_float(&mut self, x: u32) -> u32 {
        let ty = self.t.float;
        self.val(BITCAST, ty, &[x])
    }
    /// Reinterprets a 32-bit float or signed value as a uint register word.
    fn to_uint(&mut self, x: u32) -> u32 {
        let ty = self.t.uint;
        self.val(BITCAST, ty, &[x])
    }
    fn float_op(&mut self, opcode: u32, x: u32, y: u32) -> u32 {
        let (fx, fy) = (self.to_float(x), self.to_float(y));
        let ty = self.t.float;
        let r = self.val(opcode, ty, &[fx, fy]);
        self.decorate(r, &[DECORATION_NO_CONTRACTION]);
        self.to_uint(r)
    }
    /// IEEE f32 comparison (FEQ, FNE, FLT, FLE) in integer arithmetic: some
    /// drivers flush denormal operands of float compares even when float
    /// arithmetic keeps them.
    fn float_cmp(&mut self, op: usize, x: u32, y: u32) -> u32 {
        if self.features.native_compare {
            let opcode = [FORD_EQUAL, FUNORD_NOT_EQUAL, FORD_LESS_THAN, FORD_LESS_THAN_EQUAL][op - 20];
            let (fx, fy) = (self.to_float(x), self.to_float(y));
            let result = self.cmp(opcode, fx, fy);
            return self.b2u(result);
        }
        let bool_ty = self.t.boolean;
        let (abs_mask, inf, sign, zero) =
            (self.c(0x7FFF_FFFF), self.c(0x7F80_0000), self.c(0x8000_0000), self.c(0));
        let ax = self.u(BITWISE_AND, x, abs_mask);
        let ay = self.u(BITWISE_AND, y, abs_mask);
        let x_nan = self.cmp(UGREATER_THAN, ax, inf);
        let y_nan = self.cmp(UGREATER_THAN, ay, inf);
        let nan = self.val(LOGICAL_OR, bool_ty, &[x_nan, y_nan]);
        let ordered = self.val(LOGICAL_NOT, bool_ty, &[nan]);
        let both = self.u(BITWISE_OR, ax, ay);
        let both_zero = self.cmp(IEQUAL, both, zero); // +0 == -0
        let relation = if op <= 21 {
            let same = self.cmp(IEQUAL, x, y);
            self.val(LOGICAL_OR, bool_ty, &[same, both_zero])
        } else {
            // Map floats to unsigned keys in numeric order: negative values
            // are inverted, positive values get the sign bit set.
            let key = |g: &mut Gen, v: u32, abs: u32| {
                let negative = g.cmp(INOT_EQUAL, abs, v);
                let uint = g.t.uint;
                let inverted = g.val(NOT, uint, &[v]);
                let raised = g.u(BITWISE_OR, v, sign);
                g.sel(negative, inverted, raised)
            };
            let (kx, ky) = (key(self, x, ax), key(self, y, ay));
            if op == 22 {
                let less = self.cmp(ULESS_THAN, kx, ky);
                let not_zero = self.val(LOGICAL_NOT, bool_ty, &[both_zero]);
                self.val(LOGICAL_AND, bool_ty, &[less, not_zero])
            } else {
                let less_eq = self.cmp(ULESS_THAN_EQUAL, kx, ky);
                self.val(LOGICAL_OR, bool_ty, &[less_eq, both_zero])
            }
        };
        let ordered_relation = self.val(LOGICAL_AND, bool_ty, &[ordered, relation]);
        let result = if op == 21 {
            // FNE is unordered: true for NaN operands.
            self.val(LOGICAL_NOT, bool_ty, &[ordered_relation])
        } else {
            ordered_relation
        };
        self.b2u(result)
    }
    fn load(&mut self, ptr: u32) -> u32 {
        let ty = self.t.uint;
        self.val(LOAD, ty, &[ptr])
    }
    fn store(&mut self, ptr: u32, value: u32) {
        self.stmt(STORE, &[ptr, value]);
    }
    /// Pointer to word `index` of a `struct { uint data[]; }` storage buffer.
    fn element(&mut self, buffer: u32, index: u32) -> u32 {
        let (ty, zero) = (self.t.sb_uint, self.c(0));
        self.val(ACCESS_CHAIN, ty, &[buffer, zero, index])
    }

    /// Đường nhanh chỉ nhận hai số chuẩn hữu hạn và thương chuẩn.
    /// Các trường hợp còn lại đi tiếp vào phép chia hoàn toàn bằng số nguyên.
    fn normal_div(&mut self, a: u32, b: u32, sign: u32) {
        let (zero, one, c23) = (self.c(0), self.c(1), self.c(23));
        let (hidden, mask) = (self.c(0x0080_0000), self.c(0x007f_ffff));
        let (ea, eb) = (self.u(SHIFT_RIGHT_LOGICAL, a, c23), self.u(SHIFT_RIGHT_LOGICAL, b, c23));
        let (x, y) = (self.u(BITWISE_AND, a, mask), self.u(BITWISE_AND, b, mask));
        let lt = self.cmp(ULESS_THAN, x, y);
        let shift = self.b2u(lt);
        let delta = self.u(ISUB, ea, eb);
        let bias = self.c(127);
        let exp = self.u(IADD, delta, bias);
        let exp = self.u(ISUB, exp, shift);
        let limit = self.c(254);
        let normal = |g: &mut Gen, e| {
            let em1 = g.u(ISUB, e, one);
            g.cmp(ULESS_THAN, em1, limit)
        };
        let (na, nb, ne) = (normal(self, ea), normal(self, eb), normal(self, exp));
        let both = self.cmp(LOGICAL_AND, na, nb);
        let safe = self.cmp(LOGICAL_AND, both, ne);
        let (fast, slow) = (self.id(), self.id());
        self.stmt(SELECTION_MERGE, &[slow, 0]);
        self.stmt(BRANCH_CONDITIONAL, &[safe, fast, slow]);
        self.place(fast);

        // Chuẩn hoá sao cho 1 <= A/B < 2. A có thể dài 25 bit nhưng
        // khi đó luôn chẵn, nên cả hai đổi sang f32 chính xác.
        let ma = self.u(BITWISE_OR, x, hidden);
        let ma = self.u(SHIFT_LEFT_LOGICAL, ma, shift);
        let mb = self.u(BITWISE_OR, y, hidden);
        let fa = self.val(CONVERT_U_TO_F, self.t.float, &[ma]);
        let fb = self.val(CONVERT_U_TO_F, self.t.float, &[mb]);
        let estimate = self.val(FDIV, self.t.float, &[fa, fb]);
        self.decorate(estimate, &[DECORATION_NO_CONTRACTION]);
        let bits = self.to_uint(estimate);
        let (lo, hi) = (self.c(1f32.to_bits()), self.c(2f32.to_bits()));
        let below = self.cmp(ULESS_THAN, bits, lo);
        let bits = self.sel(below, lo, bits);
        let above = self.cmp(UGREATER_THAN, bits, hi);
        let bits = self.sel(above, hi, bits);
        let offset = self.c(0x3f00_0000);
        let q = self.u(ISUB, bits, offset);

        // |A*2^23/B - q| <= 2,5. Hiệu tính modulo 2^32 là chính xác
        // vì |2r| <= 5B < 2^27. Không thể hoà ở nửa đơn vị vì khi đó
        // A*2^24 = (2k+1)*B, trái với 0 < B < 2^24.
        let num = self.u(SHIFT_LEFT_LOGICAL, ma, c23);
        let prod = self.u(IMUL, q, mb);
        let r = self.u(ISUB, num, prod);
        let twice = self.u(IADD, r, r);
        let neg = self.cmp(SLESS_THAN, twice, zero);
        let flipped = self.u(ISUB, zero, twice);
        let abs = self.sel(neg, flipped, twice);
        let three = self.c(3);
        let triple = self.u(IMUL, three, mb);
        let adjust = self.cmp(UGREATER_THAN, abs, mb);
        let adjust_two = self.cmp(UGREATER_THAN, abs, triple);
        let (d1, d2) = (self.b2u(adjust), self.b2u(adjust_two));
        let d = self.u(IADD, d1, d2);
        let (minus, plus) = (self.u(ISUB, q, d), self.u(IADD, q, d));
        let rounded = self.sel(neg, minus, plus);
        let em1 = self.u(ISUB, exp, one);
        let field = self.u(SHIFT_LEFT_LOGICAL, em1, c23);
        let magnitude = self.u(IADD, field, rounded);
        let result = self.u(BITWISE_OR, sign, magnitude);
        self.stmt(RETURN_VALUE, &[result]);
        self.place(slow);
    }

    /// Correctly rounded IEEE f32 division (round to nearest even).
    /// NaN results are 0x7FFFFFFF.
    fn fdiv_function(&mut self) -> u32 {
        let t_uint = self.t.uint;
        let fn_type = self.global(TYPE_FUNCTION, &[t_uint, t_uint, t_uint]);
        let f = self.id();
        self.stmt(FUNCTION, &[t_uint, f, 0, fn_type]);
        let a = self.val(FUNCTION_PARAMETER, t_uint, &[]);
        let b = self.val(FUNCTION_PARAMETER, t_uint, &[]);
        let entry = self.id();
        self.place(entry);

        let (abs_mask, inf, mant_mask, hidden) =
            (self.c(0x7FFF_FFFF), self.c(0x7F80_0000), self.c(0x007F_FFFF), self.c(0x0080_0000));
        let (zero, one, c23, c31) = (self.c(0), self.c(1), self.c(23), self.c(31));
        let sign_bit = self.c(0x8000_0000);
        let x = self.u(BITWISE_XOR, a, b);
        let sign = self.u(BITWISE_AND, x, sign_bit);
        let aa = self.u(BITWISE_AND, a, abs_mask);
        let ab = self.u(BITWISE_AND, b, abs_mask);
        if self.features.fast_div {
            self.normal_div(aa, ab, sign);
        }
        let a_nan = self.cmp(UGREATER_THAN, aa, inf);
        let b_nan = self.cmp(UGREATER_THAN, ab, inf);
        let a_inf = self.cmp(IEQUAL, aa, inf);
        let b_inf = self.cmp(IEQUAL, ab, inf);
        let a_zero = self.cmp(IEQUAL, aa, zero);
        let b_zero = self.cmp(IEQUAL, ab, zero);
        let bool_ty = self.t.boolean;
        let any_nan = self.val(LOGICAL_OR, bool_ty, &[a_nan, b_nan]);
        let inf_inf = self.val(LOGICAL_AND, bool_ty, &[a_inf, b_inf]);
        let zero_zero = self.val(LOGICAL_AND, bool_ty, &[a_zero, b_zero]);
        let nan = self.val(LOGICAL_OR, bool_ty, &[any_nan, inf_inf]);
        let nan = self.val(LOGICAL_OR, bool_ty, &[nan, zero_zero]);
        let to_inf = self.val(LOGICAL_OR, bool_ty, &[a_inf, b_zero]);
        let to_zero = self.val(LOGICAL_OR, bool_ty, &[a_zero, b_inf]);

        // Significands with the hidden bit at 23 and unbiased-by-127 exponents;
        // subnormals are normalised. Signed values live in uint words.
        let parts = |g: &mut Gen, v: u32| -> (u32, u32) {
            let e = g.u(SHIFT_RIGHT_LOGICAL, v, c23);
            let m = g.u(BITWISE_AND, v, mant_mask);
            let sub = g.cmp(IEQUAL, e, zero);
            let glsl = g.glsl;
            let sint = g.t.sint;
            let msb = g.val(EXT_INST, sint, &[glsl, GLSL_FIND_UMSB, m]);
            let msb = g.to_uint(msb);
            let shift = g.u(ISUB, c23, msb);
            let m_sub = g.u(SHIFT_LEFT_LOGICAL, m, shift);
            let m_norm = g.u(BITWISE_OR, m, hidden);
            let e_sub = g.u(ISUB, one, shift);
            (g.sel(sub, m_sub, m_norm), g.sel(sub, e_sub, e))
        };
        let (ma, ea) = parts(self, aa);
        let (mb, eb) = parts(self, ab);
        let bias = self.c(127);
        let exp = self.u(ISUB, ea, eb);
        let exp = self.u(IADD, exp, bias);
        let lt = self.cmp(ULESS_THAN, ma, mb);
        let ma_shift = self.u(SHIFT_LEFT_LOGICAL, ma, one);
        let ma = self.sel(lt, ma_shift, ma);
        let exp_dec = self.u(ISUB, exp, one);
        let exp = self.sel(lt, exp_dec, exp);
        // Restoring division: 26 quotient bits (24 significand + 2 rounding).
        let (mut r, mut q) = (ma, zero);
        for _ in 0..26 {
            let ge = self.cmp(UGREATER_THAN_EQUAL, r, mb);
            let diff = self.u(ISUB, r, mb);
            r = self.sel(ge, diff, r);
            let bit = self.b2u(ge);
            let shifted = self.u(SHIFT_LEFT_LOGICAL, q, one);
            q = self.u(BITWISE_OR, shifted, bit);
            r = self.u(SHIFT_LEFT_LOGICAL, r, one);
        }
        let sticky = self.cmp(INOT_EQUAL, r, zero);
        // Subnormal results shift right by 1 - exp (at most 31) before rounding.
        let subnormal = self.cmp(SLESS_THAN_EQUAL, exp, zero);
        let s_raw = self.u(ISUB, one, exp);
        let too_far = self.cmp(SGREATER_THAN, s_raw, c31);
        let s_clamped = self.sel(too_far, c31, s_raw);
        let s = self.sel(subnormal, s_clamped, zero);
        let bit_s = self.u(SHIFT_LEFT_LOGICAL, one, s);
        let mask = self.u(ISUB, bit_s, one);
        let lost = self.u(BITWISE_AND, q, mask);
        let lost = self.cmp(INOT_EQUAL, lost, zero);
        let sticky = self.val(LOGICAL_OR, bool_ty, &[sticky, lost]);
        let qs = self.u(SHIFT_RIGHT_LOGICAL, q, s);
        let two = self.c(2);
        let mant = self.u(SHIFT_RIGHT_LOGICAL, qs, two);
        let guard = self.u(SHIFT_RIGHT_LOGICAL, qs, one);
        let guard = self.u(BITWISE_AND, guard, one);
        let guard = self.cmp(INOT_EQUAL, guard, zero);
        let low = self.u(BITWISE_AND, qs, one);
        let low = self.cmp(INOT_EQUAL, low, zero);
        let odd = self.u(BITWISE_AND, mant, one);
        let odd = self.cmp(INOT_EQUAL, odd, zero);
        let rest = self.val(LOGICAL_OR, bool_ty, &[low, sticky]);
        let rest = self.val(LOGICAL_OR, bool_ty, &[rest, odd]);
        let up = self.val(LOGICAL_AND, bool_ty, &[guard, rest]);
        let up = self.b2u(up);
        let mant = self.u(IADD, mant, up);
        // The hidden bit carries into the exponent field, and rounding up out
        // of the largest finite value yields infinity.
        let e_normal = self.u(ISUB, exp, one);
        let e_field = self.sel(subnormal, zero, e_normal);
        let e_field = self.u(SHIFT_LEFT_LOGICAL, e_field, c23);
        let bits = self.u(IADD, e_field, mant);
        let finite = self.u(BITWISE_OR, sign, bits);
        let signed_inf = self.u(BITWISE_OR, sign, inf);
        let c255 = self.c(255);
        let overflow = self.cmp(SGREATER_THAN, exp, c255);
        let at_limit = self.cmp(IEQUAL, exp, c255);
        let overflow = self.val(LOGICAL_OR, bool_ty, &[overflow, at_limit]);
        let mut result = self.sel(overflow, signed_inf, finite);
        result = self.sel(to_zero, sign, result);
        result = self.sel(to_inf, signed_inf, result);
        // The NaN of the other arithmetic on NVIDIA cards (see cpu.rs).
        let quiet_nan = self.c(0x7FFF_FFFF);
        result = self.sel(nan, quiet_nan, result);
        self.stmt(RETURN_VALUE, &[result]);
        self.stmt(FUNCTION_END, &[]);
        f
    }

    /// Correctly rounded IEEE f32 square root in integer arithmetic (bit-by-bit,
    /// as fdlibm): GLSL Sqrt on Vulkan may be off by several ulp. Negative or
    /// NaN input gives the canonical quiet NaN; +-0 and +inf pass through.
    fn sqrt_function(&mut self) -> u32 {
        let t_uint = self.t.uint;
        let fn_type = self.global(TYPE_FUNCTION, &[t_uint, t_uint]);
        let f = self.id();
        self.stmt(FUNCTION, &[t_uint, f, 0, fn_type]);
        let a = self.val(FUNCTION_PARAMETER, t_uint, &[]);
        let entry = self.id();
        self.place(entry);

        let (abs_mask, inf, mant_mask, hidden) =
            (self.c(0x7FFF_FFFF), self.c(0x7F80_0000), self.c(0x007F_FFFF), self.c(0x0080_0000));
        let (zero, one, c23) = (self.c(0), self.c(1), self.c(23));
        let sign_bit = self.c(0x8000_0000);
        let bool_ty = self.t.boolean;
        let ax = self.u(BITWISE_AND, a, abs_mask);
        // NaN, -inf and negative non-zero values are all above +inf as uint,
        // except -0.0 which passes through.
        let above = self.cmp(UGREATER_THAN, a, inf);
        let not_neg_zero = self.cmp(INOT_EQUAL, a, sign_bit);
        let nan = self.val(LOGICAL_AND, bool_ty, &[above, not_neg_zero]);
        let is_zero = self.cmp(IEQUAL, ax, zero);
        let is_inf = self.cmp(IEQUAL, a, inf);
        let keep = self.val(LOGICAL_OR, bool_ty, &[is_zero, is_inf]);

        let e = self.u(SHIFT_RIGHT_LOGICAL, ax, c23);
        let m = self.u(BITWISE_AND, ax, mant_mask);
        let sub = self.cmp(IEQUAL, e, zero);
        let glsl = self.glsl;
        let sint = self.t.sint;
        let msb = self.val(EXT_INST, sint, &[glsl, GLSL_FIND_UMSB, m]);
        let msb = self.to_uint(msb);
        let shift = self.u(ISUB, c23, msb);
        let m_sub = self.u(SHIFT_LEFT_LOGICAL, m, shift);
        let m_norm = self.u(BITWISE_OR, m, hidden);
        let e_sub = self.u(ISUB, one, shift);
        let m = self.sel(sub, m_sub, m_norm);
        let e = self.sel(sub, e_sub, e);
        // Unbiased exponent; an odd one moves one bit into the significand.
        let bias = self.c(127);
        let exp = self.u(ISUB, e, bias);
        let odd = self.u(BITWISE_AND, exp, one);
        let odd = self.cmp(INOT_EQUAL, odd, zero);
        let m2 = self.u(SHIFT_LEFT_LOGICAL, m, one);
        let ix = self.sel(odd, m2, m);
        let mut ix = self.u(SHIFT_LEFT_LOGICAL, ix, one);
        let half = self.u(SHIFT_RIGHT_ARITHMETIC, exp, one);
        // 25 result bits (24 significand + 1 rounding), one per step.
        let (mut s, mut q) = (zero, zero);
        for i in 0..25 {
            let r = self.c(0x0100_0000 >> i);
            let t = self.u(IADD, s, r);
            let le = self.cmp(ULESS_THAN_EQUAL, t, ix);
            let s_next = self.u(IADD, t, r);
            s = self.sel(le, s_next, s);
            let ix_next = self.u(ISUB, ix, t);
            ix = self.sel(le, ix_next, ix);
            let q_next = self.u(IADD, q, r);
            q = self.sel(le, q_next, q);
            ix = self.u(SHIFT_LEFT_LOGICAL, ix, one);
        }
        // Round half up on the extra bit (an exact tie cannot occur for sqrt).
        let low = self.u(BITWISE_AND, q, one);
        let q = self.u(IADD, q, low);
        let q = self.u(SHIFT_RIGHT_LOGICAL, q, one);
        let base = self.c(0x3F00_0000);
        let q = self.u(IADD, q, base);
        let e_bits = self.u(SHIFT_LEFT_LOGICAL, half, c23);
        let bits = self.u(IADD, q, e_bits);
        let result = self.sel(keep, a, bits);
        let quiet_nan = self.c(0x7FC0_0000);
        let result = self.sel(nan, quiet_nan, result);
        self.stmt(RETURN_VALUE, &[result]);
        self.stmt(FUNCTION_END, &[]);
        f
    }
}

/// The registers and buffers of `main`, shared by both control flow lowerings.
struct Kernel<'a> {
    g: Gen,
    p: &'a Program,
    regs: Vec<u32>,
    arrays: Vec<u32>,
    /// Array lengths, loaded once on entry.
    lengths: Vec<u32>,
    out_buf: u32,
    status_buf: u32,
    budget_var: u32,
    tid: u32,
    fdiv: Option<u32>,
    fsqrt: Option<u32>,
    /// The Workgroup variable holding every shared array, its word pointer type and the
    /// word offset of each array in it.
    shared_var: u32,
    wg_uint: u32,
    offsets: Vec<u32>,
    // Khi có điểm chờ, luồng đã xong vẫn phải dự mọi OpControlBarrier của nhóm.
    phase: Option<(u32, u32, u32)>, // biến pc, nhãn cuối lượt, số luồng còn chạy
}

impl Kernel<'_> {
    fn finish(&mut self) {
        let g = &mut self.g;
        if let Some((pc_var, end, remaining)) = self.phase {
            let (minus_one, scope, zero) = (g.c(u32::MAX), g.c(SCOPE_WORKGROUP), g.c(0));
            g.val(ATOMIC_IADD, g.t.uint, &[remaining, scope, zero, minus_one]);
            g.store(pc_var, minus_one);
            g.stmt(BRANCH, &[end]);
        } else {
            g.stmt(RETURN, &[]);
        }
    }

    /// Records `code` in the status buffer and stops this thread.
    fn fault(&mut self, code: u32) {
        let g = &mut self.g;
        let (zero, scope, value) = (g.c(0), g.c(SCOPE_DEVICE), g.c(code));
        let ptr = g.element(self.status_buf, zero);
        let ty = g.t.uint;
        g.val(ATOMIC_UMAX, ty, &[ptr, scope, zero, value]);
        self.finish();
    }

    /// Faults with `code` when `bad`.
    fn guard(&mut self, bad: u32, code: u32) {
        let (fail, ok) = (self.g.id(), self.g.id());
        self.g.stmt(SELECTION_MERGE, &[ok, 0]);
        self.g.stmt(BRANCH_CONDITIONAL, &[bad, fail, ok]);
        self.g.place(fail);
        self.fault(code);
        self.g.place(ok);
    }

    /// Pays one unit of the backward jump budget.
    fn charge(&mut self) {
        let (zero, one) = (self.g.c(0), self.g.c(1));
        let left = self.g.load(self.budget_var);
        let spent = self.g.cmp(IEQUAL, left, zero);
        self.guard(spent, FAULT_BUDGET);
        let left = self.g.u(ISUB, left, one);
        self.g.store(self.budget_var, left);
    }

    /// Whether register `r` holds zero (`opcode` IEQUAL) or not (INOT_EQUAL).
    fn test(&mut self, r: usize, opcode: u32) -> u32 {
        let zero = self.g.c(0);
        let value = self.g.load(self.regs[r]);
        self.g.cmp(opcode, value, zero)
    }

    fn ret(&mut self, pc: usize) {
        let d = unpack(self.p.code[pc]).1;
        let value = self.g.load(self.regs[d]);
        let ptr = self.g.element(self.out_buf, self.tid);
        self.g.store(ptr, value);
        self.finish();
    }

    /// One instruction without control flow.
    fn instruction(&mut self, pc: usize) {
        let (op, d, a, b) = unpack(self.p.code[pc]);
        let (p, regs, fdiv) = (self.p, &self.regs, self.fdiv);
        let rd = regs[d];
        let g = &mut self.g;
        let t_uint = g.t.uint;
        let (c0, c1) = (g.c(0), g.c(1));
        // Operands are read before rd is written, so aliases are legal.
        let (x, y) = if (2..=35).contains(&op) {
            let x = g.load(regs[a]);
            let y = if (3..=29).contains(&op) { g.load(regs[b]) } else { x };
            (x, y)
        } else {
            (0, 0)
        };
        let result = match op {
            0 => None,
            1 => Some(g.c(p.consts[a])),
            2 => Some(x),
            3 => Some(g.u(IADD, x, y)),
            4 => Some(g.u(ISUB, x, y)),
            5 => Some(g.u(IMUL, x, y)),
            6 | 7 => {
                // Floor division; y == 0 gives 0 and INT_MIN / -1 wraps.
                let minus_one = g.c(u32::MAX);
                let by_zero = g.cmp(IEQUAL, y, c0);
                let by_minus_one = g.cmp(IEQUAL, y, minus_one);
                let bool_ty = g.t.boolean;
                let special = g.val(LOGICAL_OR, bool_ty, &[by_zero, by_minus_one]);
                let safe = g.sel(special, c1, y);
                // Divide magnitudes without sign: OpSRem/OpSDiv on negative
                // operands is unreliable on some drivers (NVIDIA SRem is wrong).
                let x_neg = g.cmp(SLESS_THAN, x, c0);
                let y_neg = g.cmp(SLESS_THAN, safe, c0);
                let (nx, ny) = (g.u(ISUB, c0, x), g.u(ISUB, c0, safe));
                let (ax, ay) = (g.sel(x_neg, nx, x), g.sel(y_neg, ny, safe));
                let qm = g.u(UDIV, ax, ay);
                let prod = g.u(IMUL, qm, ay);
                let rm = g.u(ISUB, ax, prod);
                let differ_t = g.val(LOGICAL_NOT_EQUAL, bool_ty, &[x_neg, y_neg]);
                let (nq, nr) = (g.u(ISUB, c0, qm), g.u(ISUB, c0, rm));
                let (q, r) = (g.sel(differ_t, nq, qm), g.sel(x_neg, nr, rm));
                let signs = g.u(BITWISE_XOR, x, y);
                let differ = g.cmp(SLESS_THAN, signs, c0);
                let inexact = g.cmp(INOT_EQUAL, r, c0);
                let adjust = g.val(LOGICAL_AND, bool_ty, &[differ, inexact]);
                let (q_adj, r_adj) = (g.u(ISUB, q, c1), g.u(IADD, r, y));
                let (q, r) = (g.sel(adjust, q_adj, q), g.sel(adjust, r_adj, r));
                let value = if op == 6 {
                    let negated = g.u(ISUB, c0, x);
                    g.sel(by_minus_one, negated, q)
                } else {
                    g.sel(by_minus_one, c0, r)
                };
                Some(g.sel(by_zero, c0, value))
            }
            8 | 9 => {
                let by_zero = g.cmp(IEQUAL, y, c0);
                let safe = g.sel(by_zero, c1, y);
                let value = g.u(if op == 8 { UDIV } else { UMOD }, x, safe);
                Some(g.sel(by_zero, c0, value))
            }
            10 => Some(g.float_op(FADD, x, y)),
            11 => Some(g.float_op(FSUB, x, y)),
            12 => Some(g.float_op(FMUL, x, y)),
            13 => Some(g.val(FUNCTION_CALL, t_uint, &[fdiv.expect("FDIV present"), x, y])),
            45 => {
                let x = g.load(regs[a]);
                Some(g.val(FUNCTION_CALL, t_uint, &[self.fsqrt.expect("SQRT present"), x]))
            }
            49 => {
                let x = g.load(regs[a]);
                Some(g.val(BIT_COUNT, t_uint, &[x]))
            }
            50 => {
                let (x, y) = (g.load(regs[a]), g.load(regs[b]));
                let width = g.c(8);
                let mut sum = c0;
                for bit in [0, 8, 16, 24] {
                    let at = g.c(bit);
                    let left = g.val(BIT_FIELD_S_EXTRACT, t_uint, &[x, at, width]);
                    let right = g.val(BIT_FIELD_S_EXTRACT, t_uint, &[y, at, width]);
                    let product = g.u(IMUL, left, right);
                    sum = g.u(IADD, sum, product);
                }
                Some(sum)
            }
            14 | 15 => {
                let c = g.cmp(if op == 14 { IEQUAL } else { INOT_EQUAL }, x, y);
                Some(g.b2u(c))
            }
            16..=19 => {
                let opcode = [SLESS_THAN, SLESS_THAN_EQUAL, ULESS_THAN, ULESS_THAN_EQUAL][op - 16];
                let c = g.cmp(opcode, x, y);
                Some(g.b2u(c))
            }
            20..=23 => Some(g.float_cmp(op, x, y)),
            24 => Some(g.u(BITWISE_AND, x, y)),
            25 => Some(g.u(BITWISE_OR, x, y)),
            26 => Some(g.u(BITWISE_XOR, x, y)),
            27..=29 => {
                let c31 = g.c(31);
                let amount = g.u(BITWISE_AND, y, c31);
                let opcode = [SHIFT_LEFT_LOGICAL, SHIFT_RIGHT_LOGICAL, SHIFT_RIGHT_ARITHMETIC][op - 27];
                Some(g.u(opcode, x, amount))
            }
            30 => {
                let c = g.cmp(IEQUAL, x, c0);
                Some(g.b2u(c))
            }
            31 => {
                let sign = g.c(0x8000_0000);
                Some(g.u(BITWISE_XOR, x, sign))
            }
            32 | 33 => {
                let float = g.t.float;
                let f = if op == 32 {
                    let sint = g.t.sint;
                    let sx = g.val(BITCAST, sint, &[x]);
                    g.val(CONVERT_S_TO_F, float, &[sx])
                } else {
                    g.val(CONVERT_U_TO_F, float, &[x])
                };
                Some(g.to_uint(f))
            }
            34 | 35 => {
                // Out-of-range values and NaN convert to 0, as in the CPU reference.
                let (lo, hi) = if op == 34 { (0xCF00_0000, 0x4F00_0000) } else { (0, 0x4F80_0000) };
                let f = g.to_float(x);
                let (lo, hi) = (g.cf(lo), g.cf(hi));
                let above = g.cmp(FORD_GREATER_THAN_EQUAL, f, lo);
                let below = g.cmp(FORD_LESS_THAN, f, hi);
                let bool_ty = g.t.boolean;
                let ok = g.val(LOGICAL_AND, bool_ty, &[above, below]);
                let zero_f = g.cf(0);
                let src = {
                    let float = g.t.float;
                    g.val(SELECT, float, &[ok, f, zero_f])
                };
                let converted = if op == 34 {
                    let sint = g.t.sint;
                    let v = g.val(CONVERT_F_TO_S, sint, &[src]);
                    g.to_uint(v)
                } else {
                    g.val(CONVERT_F_TO_U, t_uint, &[src])
                };
                Some(g.sel(ok, converted, c0))
            }
            36 => Some(self.lengths[a]),
            37 | 38 | 42..=44 => {
                let index = g.load(regs[b]);
                let outside = g.cmp(UGREATER_THAN_EQUAL, index, self.lengths[a]);
                let (array, rd) = (self.arrays[a], regs[d]);
                self.guard(outside, FAULT_BOUNDS);
                let g = &mut self.g;
                let ptr = g.element(array, index);
                if op == 37 {
                    let value = g.load(ptr);
                    g.store(rd, value);
                } else {
                    let value = g.load(rd);
                    if op == 38 {
                        g.store(ptr, value);
                    } else {
                        let atomic = match op {
                            42 => ATOMIC_IADD,
                            43 if p.arrays[a] == "i32" => ATOMIC_SMIN,
                            44 if p.arrays[a] == "i32" => ATOMIC_SMAX,
                            43 => ATOMIC_UMIN,
                            44 => ATOMIC_UMAX,
                            _ => unreachable!(),
                        };
                        let scope = g.c(SCOPE_DEVICE);
                        g.val(atomic, t_uint, &[ptr, scope, c0, value]);
                    }
                }
                None
            }
            46 | 47 => {
                let index = g.load(regs[b]);
                let size = g.c(p.shared[a]);
                let outside = g.cmp(UGREATER_THAN_EQUAL, index, size);
                let (var, wg, offset, rd) = (self.shared_var, self.wg_uint, self.offsets[a], regs[d]);
                self.guard(outside, FAULT_BOUNDS);
                let g = &mut self.g;
                let at = g.c(offset);
                let word = g.u(IADD, at, index);
                let ptr = g.val(ACCESS_CHAIN, wg, &[var, word]);
                if op == 46 {
                    let value = g.load(ptr);
                    g.store(rd, value);
                } else {
                    let value = g.load(rd);
                    g.store(ptr, value);
                }
                None
            }
            _ => unreachable!("verified opcode"),
        };
        if let Some(value) = result {
            self.g.store(rd, value);
        }
    }

    /// Emits recovered ifs and loops, then branches to `after` unless the
    /// nodes end in a return or jump. `enclosing` holds the continue and merge
    /// labels of the innermost loop.
    fn structured(&mut self, nodes: &[Node], after: u32, enclosing: Option<(u32, u32)>) {
        for node in nodes {
            match *node {
                Node::Op(pc) => self.instruction(pc),
                Node::Ret(pc) => return self.ret(pc),
                Node::Break(pc) | Node::Continue(pc) => {
                    let (cont, merge) = enclosing.expect("jump inside a loop");
                    let back = matches!(node, Node::Continue(_));
                    let target = if back { cont } else { merge };
                    let (op, d, _, _) = unpack(self.p.code[pc]);
                    let next = (op == 40).then(|| {
                        let zero = self.test(d, IEQUAL);
                        let (taken, next) = (self.g.id(), self.g.id());
                        self.g.stmt(SELECTION_MERGE, &[next, 0]);
                        self.g.stmt(BRANCH_CONDITIONAL, &[zero, taken, next]);
                        self.g.place(taken);
                        next
                    });
                    if back {
                        self.charge();
                    }
                    self.g.stmt(BRANCH, &[target]);
                    match next {
                        Some(next) => self.g.place(next),
                        None => return,
                    }
                }
                Node::If { pc, ref then, ref other } => {
                    let nonzero = self.test(unpack(self.p.code[pc]).1, INOT_EQUAL);
                    let (merge, yes) = (self.g.id(), self.g.id());
                    let no = if other.is_empty() { merge } else { self.g.id() };
                    self.g.stmt(SELECTION_MERGE, &[merge, 0]);
                    self.g.stmt(BRANCH_CONDITIONAL, &[nonzero, yes, no]);
                    self.g.place(yes);
                    self.structured(then, merge, enclosing);
                    if !other.is_empty() {
                        self.g.place(no);
                        self.structured(other, merge, enclosing);
                    }
                    self.g.place(merge);
                }
                Node::Loop(ref body) => {
                    let g = &mut self.g;
                    let (header, first, cont, merge) = (g.id(), g.id(), g.id(), g.id());
                    g.stmt(BRANCH, &[header]);
                    g.place(header);
                    g.stmt(LOOP_MERGE, &[merge, cont, 0]);
                    g.stmt(BRANCH, &[first]);
                    g.place(first);
                    self.structured(body, merge, Some((cont, merge)));
                    self.g.place(cont);
                    self.g.stmt(BRANCH, &[header]);
                    self.g.place(merge);
                }
            }
        }
        self.g.stmt(BRANCH, &[after]);
    }

    /// Any jump pattern: each basic block is one case of a `switch (pc)` inside
    /// a loop.
    fn dispatch(&mut self, pc_var: u32, remaining: Option<u32>) {
        let code = &self.p.code;
        // Basic blocks start at 0, at jump targets and after jumps and returns.
        let mut leaders = vec![false; code.len()];
        leaders[0] = true;
        for (pc, &w) in code.iter().enumerate() {
            let (op, _, a, b) = unpack(w);
            if matches!(op, 39 | 40) {
                leaders[a | (b << 8)] = true;
            }
            if matches!(op, 39..=41 | 48) && pc + 1 < code.len() {
                leaders[pc + 1] = true;
            }
        }
        let g = &mut self.g;
        let labels: Vec<u32> = leaders.iter().map(|&l| if l { g.id() } else { 0 }).collect();
        let (header, select, sw_merge, cont, merge) = (g.id(), g.id(), g.id(), g.id(), g.id());
        self.phase = remaining.map(|count| (pc_var, merge, count));
        g.stmt(BRANCH, &[header]);
        g.place(header);
        g.stmt(LOOP_MERGE, &[merge, cont, 0]);
        g.stmt(BRANCH, &[select]);
        g.place(select);
        let pc_now = g.load(pc_var);
        g.stmt(SELECTION_MERGE, &[sw_merge, 0]);
        // Luồng đã xong hoặc nằm ngoài nhóm cuối có pc = UINT_MAX.
        let idle = remaining.map(|_| g.id());
        let mut switch = vec![pc_now, idle.unwrap_or(sw_merge)];
        for (pc, &label) in labels.iter().enumerate() {
            if leaders[pc] {
                switch.extend([pc as u32, label]);
            }
        }
        g.stmt(SWITCH, &switch);
        if let Some(label) = idle {
            g.place(label);
            g.stmt(BRANCH, &[merge]);
        }
        for pc in 0..code.len() {
            if leaders[pc] {
                self.g.place(labels[pc]);
            }
            let (op, d, a, b) = unpack(code[pc]);
            match op {
                39 | 40 => {
                    let target = a | (b << 8);
                    let zero = (op == 40).then(|| self.test(d, IEQUAL));
                    if target <= pc {
                        match zero {
                            // Only a taken jump is paid for.
                            Some(zero) => {
                                let (taken, next) = (self.g.id(), self.g.id());
                                self.g.stmt(SELECTION_MERGE, &[next, 0]);
                                self.g.stmt(BRANCH_CONDITIONAL, &[zero, taken, next]);
                                self.g.place(taken);
                                self.charge();
                                self.g.stmt(BRANCH, &[next]);
                                self.g.place(next);
                            }
                            None => self.charge(),
                        }
                    }
                    let g = &mut self.g;
                    let target = g.c(target as u32);
                    let next = match zero {
                        Some(zero) => {
                            let fall = g.c(pc as u32 + 1);
                            g.sel(zero, target, fall)
                        }
                        None => target,
                    };
                    g.store(pc_var, next);
                    g.stmt(BRANCH, &[sw_merge]);
                }
                41 => self.ret(pc),
                48 => {
                    let next = self.g.c(pc as u32 + 1);
                    self.g.store(pc_var, next);
                    self.g.stmt(BRANCH, &[merge]);
                }
                _ => {
                    self.instruction(pc);
                    if leaders.get(pc + 1) == Some(&true) {
                        let next = self.g.c(pc as u32 + 1);
                        self.g.store(pc_var, next);
                        self.g.stmt(BRANCH, &[sw_merge]);
                    }
                }
            }
        }
        let g = &mut self.g;
        g.place(sw_merge);
        g.stmt(BRANCH, &[cont]);
        g.place(cont);
        g.stmt(BRANCH, &[header]);
        g.place(merge);
    }

    // Chạy tới điểm chờ kế tiếp của từng luồng. Đồng bộ ở cùng một vị trí,
    // kể cả khi các luồng rẽ nhánh, kết thúc sớm hoặc gặp lỗi.
    fn phases(&mut self, pc_var: u32, remaining: u32) {
        let g = &mut self.g;
        let (header, body, cont, end) = (g.id(), g.id(), g.id(), g.id());
        g.stmt(BRANCH, &[header]);
        g.place(header);
        g.stmt(LOOP_MERGE, &[end, cont, 0]);
        g.stmt(BRANCH, &[body]);
        g.place(body);
        self.dispatch(pc_var, Some(remaining));
        let g = &mut self.g;
        let (scope, semantics, zero) = (g.c(SCOPE_WORKGROUP), g.c(SEMANTICS_BARRIER), g.c(0));
        g.stmt(CONTROL_BARRIER, &[scope, scope, semantics]);
        let count = g.load(remaining);
        let done = g.cmp(IEQUAL, count, zero);
        // Mọi luồng phải đọc xong trước khi lượt sau giảm bộ đếm.
        g.stmt(CONTROL_BARRIER, &[scope, scope, semantics]);
        g.stmt(BRANCH_CONDITIONAL, &[done, end, cont]);
        g.place(cont);
        g.stmt(BRANCH, &[header]);
        g.place(end);
        g.stmt(RETURN, &[]);
    }
}

/// Translates a verified program into a SPIR-V 1.3 compute module.
/// `denorm_preserve` requests denormal preservation; only devices that
/// advertise it may receive such a module (others are probed instead).
pub fn translate(p: &Program, denorm_preserve: bool) -> Result<Vec<u32>> {
    translate_with(p, denorm_preserve, Features::default())
}

pub fn translate_with(p: &Program, denorm_preserve: bool, features: Features) -> Result<Vec<u32>> {
    verify(p)?;
    let mut g = Gen::new(features);
    let t_uint = g.t.uint;
    // SignedZeroInfNanPreserve and RoundingModeRTE, optionally DenormPreserve.
    let (capabilities, modes_32): (&[u32], &[u32]) = if denorm_preserve {
        (&[4464, 4466, 4467], &[4459, 4461, 4462])
    } else {
        (&[4466, 4467], &[4461, 4462])
    };
    inst(&mut g.preamble, CAPABILITY, &[1]); // Shader
    for &capability in capabilities {
        inst(&mut g.preamble, CAPABILITY, &[capability]);
    }
    inst(&mut g.preamble, EXTENSION, &string("SPV_KHR_float_controls"));
    g.glsl = g.id();
    let mut import = vec![g.glsl];
    import.extend(string("GLSL.std.450"));
    inst(&mut g.preamble, EXT_INST_IMPORT, &import);
    inst(&mut g.preamble, MEMORY_MODEL, &[0, 1]); // Logical GLSL450

    // Storage buffers share `struct { uint data[]; }`.
    let words = g.global(TYPE_RUNTIME_ARRAY, &[t_uint]);
    g.decorate(words, &[DECORATION_ARRAY_STRIDE, 4]);
    let block = g.global(TYPE_STRUCT, &[words]);
    g.decorate(block, &[DECORATION_BLOCK]);
    inst(&mut g.annotations, MEMBER_DECORATE, &[block, 0, DECORATION_OFFSET, 0]);
    let sb_block = g.global(TYPE_POINTER, &[STORAGE_BUFFER, block]);
    let buffer = |g: &mut Gen, binding: u32| {
        let v = g.typed_global(VARIABLE, sb_block, &[STORAGE_BUFFER]);
        g.decorate(v, &[DECORATION_DESCRIPTOR_SET, 0]);
        g.decorate(v, &[DECORATION_BINDING, binding]);
        v
    };
    let out_buf = buffer(&mut g, OUT);
    let status_buf = buffer(&mut g, STATUS);
    let info_buf = buffer(&mut g, INFO);
    let arrays: Vec<u32> = (0..p.arrays.len() as u32)
        .map(|k| buffer(&mut g, FIRST_ARRAY + k))
        .collect();
    // Shared memory: one Workgroup array of all shared words (bitmap v5).
    let shared_words: u32 = p.shared.iter().sum();
    let wg_uint = g.global(TYPE_POINTER, &[STORAGE_WORKGROUP, t_uint]);
    let remaining = has_barrier(p).then(|| g.typed_global(VARIABLE, wg_uint, &[STORAGE_WORKGROUP]));
    let shared_var = if shared_words > 0 {
        let size = g.c(shared_words);
        let array = g.global(TYPE_ARRAY, &[t_uint, size]);
        let ptr = g.global(TYPE_POINTER, &[STORAGE_WORKGROUP, array]);
        g.typed_global(VARIABLE, ptr, &[STORAGE_WORKGROUP])
    } else {
        0
    };
    if grouped(p) {
        // The group communicates through memory: keep the compiler from caching it.
        inst(&mut g.annotations, MEMBER_DECORATE, &[block, 0, DECORATION_COHERENT]);
    }
    // Push constants: { uint base; uint count; } for chunked dispatches.
    let push = g.global(TYPE_STRUCT, &[t_uint, t_uint]);
    g.decorate(push, &[DECORATION_BLOCK]);
    inst(&mut g.annotations, MEMBER_DECORATE, &[push, 0, DECORATION_OFFSET, 0]);
    inst(&mut g.annotations, MEMBER_DECORATE, &[push, 1, DECORATION_OFFSET, 4]);
    let pc_push = g.global(TYPE_POINTER, &[STORAGE_PUSH_CONSTANT, push]);
    let push_var = g.typed_global(VARIABLE, pc_push, &[STORAGE_PUSH_CONSTANT]);
    let v3 = g.t.v3;
    let in_v3 = g.global(TYPE_POINTER, &[STORAGE_INPUT, v3]);
    let gid_var = g.typed_global(VARIABLE, in_v3, &[STORAGE_INPUT]);
    g.decorate(gid_var, &[DECORATION_BUILTIN, BUILTIN_GLOBAL_INVOCATION_ID]);

    let fdiv = if p.code.iter().any(|&w| w & 255 == 13) {
        Some(g.fdiv_function())
    } else {
        None
    };
    let fsqrt = if p.code.iter().any(|&w| w & 255 == 45) {
        Some(g.sqrt_function())
    } else {
        None
    };

    // main
    let void = g.t.void;
    let main_type = g.global(TYPE_FUNCTION, &[void]);
    let main = g.id();
    g.stmt(FUNCTION, &[void, main, 0, main_type]);
    let entry = g.id();
    g.place(entry);
    let fn_uint = g.t.fn_uint;
    let regs: Vec<u32> = (0..p.n_regs)
        .map(|_| g.val(VARIABLE, fn_uint, &[STORAGE_FUNCTION]))
        .collect();
    let pc_var = g.val(VARIABLE, fn_uint, &[STORAGE_FUNCTION]);
    let budget_var = g.val(VARIABLE, fn_uint, &[STORAGE_FUNCTION]);
    let gid = g.val(LOAD, v3, &[gid_var]);
    let x = g.val(COMPOSITE_EXTRACT, t_uint, &[gid, 0]);
    let (c0, c1) = (g.c(0), g.c(1));
    let pc_uint = g.t.pc_uint;
    let base_ptr = g.val(ACCESS_CHAIN, pc_uint, &[push_var, c0]);
    let count_ptr = g.val(ACCESS_CHAIN, pc_uint, &[push_var, c1]);
    let base = g.load(base_ptr);
    let count = g.load(count_ptr);
    if grouped(p) {
        // Every thread of the workgroup clears its share of the shared words and waits for the
        // others before any may leave: shared memory starts at zero, as in the reference.
        let c255 = g.c(GROUP - 1);
        let lane = g.u(BITWISE_AND, x, c255);
        if let Some(counter) = remaining {
            let (init, after) = (g.id(), g.id());
            let first = g.cmp(IEQUAL, lane, c0);
            g.stmt(SELECTION_MERGE, &[after, 0]);
            g.stmt(BRANCH_CONDITIONAL, &[first, init, after]);
            g.place(init);
            let size = g.c(GROUP);
            let left = g.u(ISUB, count, x);
            let partial = g.cmp(ULESS_THAN, left, size);
            let members = g.sel(partial, left, size);
            g.store(counter, members);
            g.stmt(BRANCH, &[after]);
            g.place(after);
        }
        for k in 0..shared_words.div_ceil(GROUP) {
            let first = g.c(k * GROUP);
            let at = g.u(IADD, lane, first);
            let whole = (k + 1) * GROUP <= shared_words;
            let limit = g.c(shared_words);
            let (write, after) = (g.id(), g.id());
            if whole {
                g.stmt(BRANCH, &[write]);
            } else {
                let inside = g.cmp(ULESS_THAN, at, limit);
                g.stmt(SELECTION_MERGE, &[after, 0]);
                g.stmt(BRANCH_CONDITIONAL, &[inside, write, after]);
            }
            g.place(write);
            let ptr = g.val(ACCESS_CHAIN, wg_uint, &[shared_var, at]);
            g.store(ptr, c0);
            g.stmt(BRANCH, &[after]);
            g.place(after);
        }
        let (scope, semantics) = (g.c(SCOPE_WORKGROUP), g.c(SEMANTICS_BARRIER));
        g.stmt(CONTROL_BARRIER, &[scope, scope, semantics]);
    }
    let active = g.cmp(ULESS_THAN, x, count);
    if remaining.is_some() {
        let inactive = g.c(u32::MAX);
        let pc = g.sel(active, c0, inactive);
        g.store(pc_var, pc);
    } else {
        let (start, exit) = (g.id(), g.id());
        g.stmt(SELECTION_MERGE, &[start, 0]);
        g.stmt(BRANCH_CONDITIONAL, &[active, start, exit]);
        g.place(exit);
        g.stmt(RETURN, &[]);
        g.place(start);
    }
    let tid = g.u(IADD, x, base);
    g.store(regs[0], tid);
    for (r, &reg) in regs.iter().enumerate().skip(1) {
        let value = if r <= p.scalars.len() {
            let index = g.c(r as u32 - 1);
            let ptr = g.element(info_buf, index);
            g.load(ptr)
        } else {
            c0
        };
        g.store(reg, value);
    }
    let lengths = (0..p.arrays.len())
        .map(|k| {
            let index = g.c((p.scalars.len() + k) as u32);
            let ptr = g.element(info_buf, index);
            g.load(ptr)
        })
        .collect();
    let budget = g.c(p.budget);
    g.store(budget_var, budget);

    let offsets = shared_offsets(p);
    let mut kernel = Kernel {
        g, p, regs, arrays, lengths, out_buf, status_buf, budget_var, tid, fdiv, fsqrt, shared_var, wg_uint, offsets,
        phase: None,
    };
    if let Some(counter) = remaining {
        kernel.phases(pc_var, counter);
    } else if let Some(nodes) = structure(p) {
        let end = kernel.g.id();
        kernel.structured(&nodes, end, None);
        kernel.g.place(end);
        kernel.g.stmt(RETURN, &[]);
    } else {
        kernel.g.store(pc_var, c0);
        kernel.dispatch(pc_var, None);
        kernel.g.stmt(RETURN, &[]);
    }
    let mut g = kernel.g;
    g.stmt(FUNCTION_END, &[]);

    let mut entry_point = vec![5, main]; // GLCompute
    entry_point.extend(string("main"));
    entry_point.push(gid_var);
    let mut modes = vec![];
    inst(&mut modes, EXECUTION_MODE, &[main, 17, local_size(p), 1, 1]); // LocalSize
    for &mode in modes_32 {
        inst(&mut modes, EXECUTION_MODE, &[main, mode, 32]);
    }
    let mut module = vec![0x0723_0203, 0x0001_0300, 0, g.bound, 0];
    module.extend(&g.preamble);
    inst(&mut module, ENTRY_POINT, &entry_point);
    module.extend(modes);
    module.extend(&g.annotations);
    module.extend(&g.globals);
    module.extend(&g.code);
    Ok(module)
}

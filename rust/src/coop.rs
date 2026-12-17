//! Int8 x int8 -> int32 matrix product on Vulkan cooperative matrices (`VK_KHR_cooperative_matrix`).
//!
//! The same silicon as CUDA's tensor cores, reached through the vendor-neutral API. The sum is
//! integer, so the order of additions does not matter: the result equals NumPy's int32 product
//! value for value, including int32 wrap-around, on every device that offers the shape.
//!
//! This is a host-level operation, not an instruction of the program format: a cooperative matrix
//! is shared by a whole subgroup, while the SynBit model is one thread per element. The device
//! and shader here are separate from the program backend in `vulkan.rs` (own device with the
//! extra extension and features switched on), so the program path is untouched.
//!
//! Kernel: one workgroup = one subgroup computes a (16·tm) x (16·tn) block of C as tm x tn tiles
//! of 16 x 16, stepping K by 32 (the shape `16x16x32 s8*s8+s32`). Each step loads tm A tiles and
//! tn B tiles and issues tm·tn multiply-adds. Tiles are loaded straight from storage buffers; the
//! caches do the reuse. The best tile differs per device (RTX 4070: 4 x 4); `synbit_coop_set_tile`
//! chooses it and the Python side measures and remembers it per device. Every tile gives the same
//! integers, so the choice never changes a result.
//!
//! Data movement: only the real rows travel (the zero padding is written on the card), the
//! staging and device buffers stay allocated between calls (grown when too small, freed by
//! `synbit_coop_release`), and a right-hand matrix can stay on the card (`synbit_coop_weights`) so
//! repeated products with the same weights upload only A. GPU timestamps split the last call into
//! upload / kernel / download (`synbit_coop_last_times`).
//!
//! 2:4 weights (`synbit_coop_weights_2_4`): Vulkan has no sparse multiply-add (unlike CUDA's
//! `mma.sp`), so they stay packed on the card (5/8 of the bytes) and a second kernel unpacks each
//! K step into workgroup memory before the dense multiply-adds. Same integers as the dense path.
use crate::Result;
use ash::vk;
use std::{
    ffi::{c_char, CString},
    sync::Mutex,
    time::Instant,
};

/// Rows of A and columns of B are padded to this (a multiple of every block edge 16·{1,2,4}).
const PAD: usize = 64;
/// K per multiply-add step; K is padded to it.
const KSTEP: usize = 32;
/// Every buffer stays below 2 GiB so that 32-bit element indices in the shader are enough.
const MAX_BYTES: usize = 1 << 31;
/// Block edges, in 16 x 16 tiles, the kernel can be built with.
const TILE_EDGES: [u32; 3] = [1, 2, 4];
const DEFAULT_TILE: (u32, u32) = (4, 4);

fn check<T>(result: std::result::Result<T, vk::Result>, what: &str) -> Result<T> {
    result.map_err(|e| format!("Vulkan {what} failed: {e:?}"))
}

// ---------- SPIR-V assembly ----------

mod op {
    pub const EXTENSION: u32 = 10;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_ARRAY: u32 = 28;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_NULL: u32 = 46;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const STORE: u32 = 62;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const IADD: u32 = 128;
    pub const IMUL: u32 = 132;
    pub const ULESS_THAN: u32 = 176;
    pub const SHIFT_RIGHT_LOGICAL: u32 = 194;
    pub const SHIFT_LEFT_LOGICAL: u32 = 196;
    pub const BITWISE_OR: u32 = 197;
    pub const BITWISE_AND: u32 = 199;
    pub const CONTROL_BARRIER: u32 = 224;
    pub const PHI: u32 = 245;
    pub const LOOP_MERGE: u32 = 246;
    pub const SELECTION_MERGE: u32 = 247;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const RETURN: u32 = 253;
    pub const TYPE_COOP_MAT: u32 = 4456;
    pub const COOP_LOAD: u32 = 4457;
    pub const COOP_STORE: u32 = 4458;
    pub const COOP_MUL_ADD: u32 = 4459;
}

#[derive(Default)]
struct Module {
    next: u32,
    caps: Vec<u32>,
    exts: Vec<u32>,
    mem: Vec<u32>,
    entry: Vec<u32>,
    mode: Vec<u32>,
    dec: Vec<u32>,
    decl: Vec<u32>,
    code: Vec<u32>,
}

fn ins(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | opcode);
    out.extend_from_slice(operands);
}

fn text(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Module {
    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next
    }

    fn ids<const N: usize>(&mut self) -> [u32; N] {
        std::array::from_fn(|_| self.id())
    }
}

/// The product kernel for `subgroup` threads per workgroup, each workgroup computing `tm x tn`
/// tiles of 16 x 16. Buffers (set 0): 0 = A (int8, M x K, row-major), 1 = B (int8, K x N,
/// row-major), 2 = C (int32, M x N), 3 = [M, N, K, 0] (u32). M must be a multiple of 16·tm,
/// N of 16·tn and K of 32.
///
/// `sparse`: B is 2:4 weights packed by `pack_2_4` (u32 words). Each K step, the threads unpack
/// the block's 32 x 16·tn slice of B into workgroup memory (column-major, one word = 4 rows of a
/// column; two halves used in turn, so one barrier per step is enough) and the B tiles are loaded
/// from there. There are no sparse multiply-adds in Vulkan, so this saves card memory and reads of
/// B, not multiplications; the unpacked values are exactly B, so the result is the same.
fn kernel(subgroup: u32, tm: usize, tn: usize, sparse: bool) -> Vec<u32> {
    let mut m = Module { next: 0, ..Default::default() };
    for cap in [1, 39, 4448, 5345, 6022] {
        // Shader, Int8, StorageBuffer8BitAccess, VulkanMemoryModel, CooperativeMatrixKHR
        ins(&mut m.caps, op::CAPABILITY, &[cap]);
    }
    for name in ["SPV_KHR_8bit_storage", "SPV_KHR_vulkan_memory_model", "SPV_KHR_cooperative_matrix"] {
        ins(&mut m.exts, op::EXTENSION, &text(name));
    }
    ins(&mut m.mem, op::MEMORY_MODEL, &[0, 3]); // Logical, Vulkan

    let (void, fnv, u32t, i32t, i8t, v3) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    ins(&mut m.decl, op::TYPE_VOID, &[void]);
    ins(&mut m.decl, op::TYPE_FUNCTION, &[fnv, void]);
    ins(&mut m.decl, op::TYPE_INT, &[u32t, 32, 0]);
    ins(&mut m.decl, op::TYPE_INT, &[i32t, 32, 1]);
    ins(&mut m.decl, op::TYPE_INT, &[i8t, 8, 1]);
    ins(&mut m.decl, op::TYPE_VECTOR, &[v3, u32t, 3]);

    let mut consts: Vec<(u32, u32)> = vec![];
    let mut konst = |m: &mut Module, value: u32| -> u32 {
        if let Some(&(_, id)) = consts.iter().find(|(v, _)| *v == value) {
            return id;
        }
        let id = m.id();
        ins(&mut m.decl, op::CONSTANT, &[u32t, id, value]);
        consts.push((value, id));
        id
    };
    let (c0, c1, c2, c3, c16, c32) = (
        konst(&mut m, 0),
        konst(&mut m, 1),
        konst(&mut m, 2),
        konst(&mut m, 3),
        konst(&mut m, 16),
        konst(&mut m, 32),
    );
    let (cm_a, cm_b, cm_c) = (m.id(), m.id(), m.id());
    // Use: 0 = MatrixAKHR, 1 = MatrixBKHR, 2 = MatrixAccumulatorKHR. Scope 3 = Subgroup.
    ins(&mut m.decl, op::TYPE_COOP_MAT, &[cm_a, i8t, c3, c16, c32, c0]);
    ins(&mut m.decl, op::TYPE_COOP_MAT, &[cm_b, i8t, c3, c32, c16, c1]);
    ins(&mut m.decl, op::TYPE_COOP_MAT, &[cm_c, i32t, c3, c16, c16, c2]);

    // A storage buffer holding one runtime array; returns (pointer to the struct, pointer to an element).
    let buffer = |m: &mut Module, elem: u32, stride: u32| -> (u32, u32) {
        let (rt, st, ptr_st, ptr_el) = (m.id(), m.id(), m.id(), m.id());
        ins(&mut m.decl, op::TYPE_RUNTIME_ARRAY, &[rt, elem]);
        ins(&mut m.dec, op::DECORATE, &[rt, 6, stride]); // ArrayStride
        ins(&mut m.decl, op::TYPE_STRUCT, &[st, rt]);
        ins(&mut m.dec, op::DECORATE, &[st, 2]); // Block
        ins(&mut m.dec, op::MEMBER_DECORATE, &[st, 0, 35, 0]); // Offset 0
        ins(&mut m.decl, op::TYPE_POINTER, &[ptr_st, 12, st]); // StorageBuffer
        ins(&mut m.decl, op::TYPE_POINTER, &[ptr_el, 12, elem]);
        (ptr_st, ptr_el)
    };
    let (p_a, e_a) = buffer(&mut m, i8t, 1);
    let (p_b, e_b) = if sparse { buffer(&mut m, u32t, 4) } else { buffer(&mut m, i8t, 1) };
    let (p_c, e_c) = buffer(&mut m, i32t, 4);
    let (p_p, e_p) = buffer(&mut m, u32t, 4);
    let (v_a, v_b, v_c, v_p) = (m.id(), m.id(), m.id(), m.id());
    for (var, ptr, binding) in [(v_a, p_a, 0), (v_b, p_b, 1), (v_c, p_c, 2), (v_p, p_p, 3)] {
        ins(&mut m.decl, op::VARIABLE, &[ptr, var, 12]);
        ins(&mut m.dec, op::DECORATE, &[var, 34, 0]); // DescriptorSet 0
        ins(&mut m.dec, op::DECORATE, &[var, 33, binding]); // Binding
    }
    let (ptr_in, wg) = (m.id(), m.id());
    ins(&mut m.decl, op::TYPE_POINTER, &[ptr_in, 1, v3]); // Input
    ins(&mut m.decl, op::VARIABLE, &[ptr_in, wg, 1]);
    ins(&mut m.dec, op::DECORATE, &[wg, 11, 26]); // BuiltIn WorkgroupId
    // Sparse only: workgroup memory for two unpacked slices of B (8 words per column) and the
    // thread index.
    let width = 16 * tn as u32;
    let [p_shared, shared, local] = m.ids();
    if sparse {
        let len = konst(&mut m, 2 * width * 8);
        let [array, p_array] = m.ids();
        ins(&mut m.decl, op::TYPE_ARRAY, &[array, u32t, len]);
        ins(&mut m.decl, op::TYPE_POINTER, &[p_array, 4, array]); // Workgroup
        ins(&mut m.decl, op::TYPE_POINTER, &[p_shared, 4, u32t]);
        ins(&mut m.decl, op::VARIABLE, &[p_array, shared, 4]);
        ins(&mut m.decl, op::VARIABLE, &[ptr_in, local, 1]);
        ins(&mut m.dec, op::DECORATE, &[local, 11, 27]); // BuiltIn LocalInvocationId
    }
    let zero_acc = m.id();
    ins(&mut m.decl, op::CONSTANT_NULL, &[cm_c, zero_acc]);
    let boolean = m.id();
    ins(&mut m.decl, op::TYPE_BOOL, &[boolean]);
    let step: Vec<u32> = (0..tm.max(tn) as u32).map(|i| konst(&mut m, 16 * i)).collect();
    let (rows, cols) = (konst(&mut m, 16 * tm as u32), konst(&mut m, 16 * tn as u32));
    let main = m.id();
    let mut entry_ops = vec![5, main];
    entry_ops.extend(text("main"));
    entry_ops.extend([v_a, v_b, v_c, v_p, wg]);
    if sparse {
        entry_ops.extend([shared, local]);
    }
    ins(&mut m.entry, op::ENTRY_POINT, &entry_ops);
    ins(&mut m.mode, op::EXECUTION_MODE, &[main, 17, subgroup, 1, 1]); // LocalSize

    let (entry, header, check_l, body, cont, merge) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    let (wgv, tx, ty, pn_ptr, pk_ptr, nn, kk, row0, col0) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    let c = &mut m.code;
    ins(c, op::FUNCTION, &[void, main, 0, fnv]);
    ins(c, op::LABEL, &[entry]);
    ins(c, op::LOAD, &[v3, wgv, wg]);
    ins(c, op::COMPOSITE_EXTRACT, &[u32t, tx, wgv, 0]);
    ins(c, op::COMPOSITE_EXTRACT, &[u32t, ty, wgv, 1]);
    ins(c, op::ACCESS_CHAIN, &[e_p, pn_ptr, v_p, c0, c1]); // N = P[1], K = P[2]
    ins(c, op::ACCESS_CHAIN, &[e_p, pk_ptr, v_p, c0, c2]);
    ins(c, op::LOAD, &[u32t, nn, pn_ptr]);
    ins(c, op::LOAD, &[u32t, kk, pk_ptr]);
    ins(c, op::IMUL, &[u32t, row0, ty, rows]);
    ins(c, op::IMUL, &[u32t, col0, tx, cols]);
    // Sparse: the thread index, and N·j: the offset of word row j of a K step (j = 5: next step).
    let [lid, local_v] = m.ids();
    let rows_n: Vec<u32> = (0..=5).map(|j| match j { 0 => c0, 1 => nn, _ => m.id() }).collect();
    if sparse {
        let mul: Vec<u32> = (2..=5).map(|j| konst(&mut m, j)).collect();
        let c = &mut m.code;
        ins(c, op::LOAD, &[v3, local_v, local]);
        ins(c, op::COMPOSITE_EXTRACT, &[u32t, lid, local_v, 0]);
        for (j, &f) in (2..=5).zip(&mul) {
            ins(c, op::IMUL, &[u32t, rows_n[j], nn, f]);
        }
    }
    ins(&mut m.code, op::BRANCH, &[header]);

    let (k, knext) = (m.id(), m.id());
    let count = tm * tn;
    let accs: Vec<u32> = (0..count).map(|_| m.id()).collect();
    let accn: Vec<u32> = (0..count).map(|_| m.id()).collect();
    let lt = m.id();
    let kn = m.id();
    let c = &mut m.code;
    ins(c, op::LABEL, &[header]);
    ins(c, op::PHI, &[u32t, k, c0, entry, knext, cont]);
    for (a, n) in accs.iter().zip(&accn) {
        ins(c, op::PHI, &[cm_c, *a, zero_acc, entry, *n, cont]);
    }
    ins(c, op::LOOP_MERGE, &[merge, cont, 0]);
    ins(c, op::BRANCH, &[check_l]);
    ins(c, op::LABEL, &[check_l]);
    ins(c, op::ULESS_THAN, &[boolean, lt, k, kk]);
    ins(c, op::BRANCH_CONDITIONAL, &[lt, body, merge]);
    ins(c, op::LABEL, &[body]);
    let mut a_mats = vec![];
    for &offset in &step[..tm] {
        let ids: Vec<u32> = (0..5).map(|_| m.id()).collect();
        let (r, rk, idx, ptr, mat) = (ids[0], ids[1], ids[2], ids[3], ids[4]);
        let c = &mut m.code;
        ins(c, op::IADD, &[u32t, r, row0, offset]);
        ins(c, op::IMUL, &[u32t, rk, r, kk]);
        ins(c, op::IADD, &[u32t, idx, rk, k]);
        ins(c, op::ACCESS_CHAIN, &[e_a, ptr, v_a, c0, idx]);
        ins(c, op::COOP_LOAD, &[cm_a, mat, ptr, c0, kk]); // RowMajor, stride K
        a_mats.push(mat);
    }
    let mut b_mats = vec![];
    if sparse {
        // Unpack this K step's slice of B. Words j = 0..3 of a column hold groups 2j and 2j+1
        // (two kept bytes each), word 4 the rows they sit on (4 bits per group).
        let (c5, c8, c255) = (konst(&mut m, 5), konst(&mut m, 8), konst(&mut m, 255));
        let half = konst(&mut m, width * 8);
        let lane_step: Vec<u32> =
            (0..width.div_ceil(subgroup)).map(|it| konst(&mut m, it * subgroup)).collect();
        let shifts: Vec<u32> = (0..32).step_by(4).map(|s| konst(&mut m, s)).collect();
        let group: Vec<u32> = (0..8).map(|g| konst(&mut m, g)).collect();
        // Barrier: scope Workgroup (2), semantics AcquireRelease | WorkgroupMemory.
        let (c24, scope, semantics) = (konst(&mut m, 24), c2, konst(&mut m, 0x108));
        let [s, sb, par, wb] = m.ids();
        let c = &mut m.code;
        ins(c, op::SHIFT_RIGHT_LOGICAL, &[u32t, s, k, c5]);
        ins(c, op::IMUL, &[u32t, sb, s, rows_n[5]]);
        ins(c, op::BITWISE_AND, &[u32t, par, s, c1]);
        ins(c, op::IMUL, &[u32t, wb, par, half]);
        for (it, &lane0) in lane_step.iter().enumerate() {
            let [lc, guard, inside, after] = m.ids();
            ins(&mut m.code, op::IADD, &[u32t, lc, lid, lane0]);
            let guarded = (it as u32 + 1) * subgroup > width;
            if guarded {
                let c = &mut m.code;
                ins(c, op::ULESS_THAN, &[boolean, guard, lc, cols]);
                ins(c, op::SELECTION_MERGE, &[after, 0]);
                ins(c, op::BRANCH_CONDITIONAL, &[guard, inside, after]);
                ins(c, op::LABEL, &[inside]);
            }
            let [col, base, lc8, sbase] = m.ids();
            let c = &mut m.code;
            ins(c, op::IADD, &[u32t, col, col0, lc]);
            ins(c, op::IADD, &[u32t, base, sb, col]);
            ins(c, op::SHIFT_LEFT_LOGICAL, &[u32t, lc8, lc, c3]);
            ins(c, op::IADD, &[u32t, sbase, wb, lc8]);
            let mut words = [0u32; 5];
            for (j, word) in words.iter_mut().enumerate() {
                let [idx, ptr, w] = m.ids();
                let c = &mut m.code;
                ins(c, op::IADD, &[u32t, idx, base, rows_n[j]]);
                ins(c, op::ACCESS_CHAIN, &[e_b, ptr, v_b, c0, idx]);
                ins(c, op::LOAD, &[u32t, w, ptr]);
                *word = w;
            }
            for g in 0..8usize {
                let (lo, hi) = if g % 2 == 0 { (c0, c8) } else { (c16, c24) };
                let [v0s, v0, v1s, v1, nib, s0m, s0, s1d, s1m, s1, p0, p1, out, sidx, sptr] = m.ids();
                let c = &mut m.code;
                ins(c, op::SHIFT_RIGHT_LOGICAL, &[u32t, v0s, words[g / 2], lo]);
                ins(c, op::BITWISE_AND, &[u32t, v0, v0s, c255]);
                ins(c, op::SHIFT_RIGHT_LOGICAL, &[u32t, v1s, words[g / 2], hi]);
                ins(c, op::BITWISE_AND, &[u32t, v1, v1s, c255]);
                ins(c, op::SHIFT_RIGHT_LOGICAL, &[u32t, nib, words[4], shifts[g]]);
                ins(c, op::BITWISE_AND, &[u32t, s0m, nib, c3]);
                ins(c, op::SHIFT_LEFT_LOGICAL, &[u32t, s0, s0m, c3]);
                ins(c, op::SHIFT_RIGHT_LOGICAL, &[u32t, s1d, nib, c2]);
                ins(c, op::BITWISE_AND, &[u32t, s1m, s1d, c3]);
                ins(c, op::SHIFT_LEFT_LOGICAL, &[u32t, s1, s1m, c3]);
                ins(c, op::SHIFT_LEFT_LOGICAL, &[u32t, p0, v0, s0]);
                ins(c, op::SHIFT_LEFT_LOGICAL, &[u32t, p1, v1, s1]);
                ins(c, op::BITWISE_OR, &[u32t, out, p0, p1]);
                ins(c, op::IADD, &[u32t, sidx, sbase, group[g]]);
                ins(c, op::ACCESS_CHAIN, &[p_shared, sptr, shared, sidx]);
                ins(c, op::STORE, &[sptr, out]);
            }
            if guarded {
                let c = &mut m.code;
                ins(c, op::BRANCH, &[after]);
                ins(c, op::LABEL, &[after]);
            }
        }
        ins(&mut m.code, op::CONTROL_BARRIER, &[scope, scope, semantics]);
        // Each 16-column tile of B starts 16 · 8 words further on; a column is 8 words (32 rows).
        for j in 0..tn as u32 {
            let tile = konst(&mut m, 128 * j);
            let [idx, ptr, mat] = m.ids();
            let c = &mut m.code;
            ins(c, op::IADD, &[u32t, idx, wb, tile]);
            ins(c, op::ACCESS_CHAIN, &[p_shared, ptr, shared, idx]);
            ins(c, op::COOP_LOAD, &[cm_b, mat, ptr, c1, c8]); // ColumnMajor, stride 8 words
            b_mats.push(mat);
        }
    } else {
        ins(&mut m.code, op::IMUL, &[u32t, kn, k, nn]);
        for &offset in &step[..tn] {
            let ids: Vec<u32> = (0..4).map(|_| m.id()).collect();
            let (col, idx, ptr, mat) = (ids[0], ids[1], ids[2], ids[3]);
            let c = &mut m.code;
            ins(c, op::IADD, &[u32t, col, col0, offset]);
            ins(c, op::IADD, &[u32t, idx, kn, col]);
            ins(c, op::ACCESS_CHAIN, &[e_a, ptr, v_b, c0, idx]);
            ins(c, op::COOP_LOAD, &[cm_b, mat, ptr, c0, nn]); // RowMajor, stride N
            b_mats.push(mat);
        }
    }
    for i in 0..tm {
        for j in 0..tn {
            let q = i * tn + j;
            // Operands 15 = A, B, C and result all signed; no saturation, so int32 wraps like NumPy.
            ins(&mut m.code, op::COOP_MUL_ADD, &[cm_c, accn[q], a_mats[i], b_mats[j], accs[q], 15]);
        }
    }
    let c = &mut m.code;
    ins(c, op::BRANCH, &[cont]);
    ins(c, op::LABEL, &[cont]);
    ins(c, op::IADD, &[u32t, knext, k, c32]);
    ins(c, op::BRANCH, &[header]);
    ins(c, op::LABEL, &[merge]);
    for i in 0..tm {
        for j in 0..tn {
            let ids: Vec<u32> = (0..5).map(|_| m.id()).collect();
            let (r, rn, col, idx, ptr) = (ids[0], ids[1], ids[2], ids[3], ids[4]);
            let c = &mut m.code;
            ins(c, op::IADD, &[u32t, r, row0, step[i]]);
            ins(c, op::IMUL, &[u32t, rn, r, nn]);
            ins(c, op::IADD, &[u32t, col, col0, step[j]]);
            ins(c, op::IADD, &[u32t, idx, rn, col]);
            ins(c, op::ACCESS_CHAIN, &[e_c, ptr, v_c, c0, idx]);
            ins(c, op::COOP_STORE, &[ptr, accs[i * tn + j], c0, nn]);
        }
    }
    let c = &mut m.code;
    ins(c, op::RETURN, &[]);
    ins(c, op::FUNCTION_END, &[]);

    let mut out = vec![0x0723_0203, 0x0001_0500, 0, m.next + 1, 0];
    for part in [&m.caps, &m.exts, &m.mem, &m.entry, &m.mode, &m.dec, &m.decl, &m.code] {
        out.extend_from_slice(part);
    }
    out
}

// ---------- device ----------

/// Device objects that live as long as the context.
struct Device {
    device: ash::Device,
    queue: vk::Queue,
    memory: vk::PhysicalDeviceMemoryProperties,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    descriptors: vk::DescriptorPool,
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    /// Query pool for the four timestamps of a call, nanoseconds per tick and the mask of valid
    /// bits; None when the compute queue cannot write timestamps.
    clock: Option<(vk::QueryPool, f64, u64)>,
    subgroup: u32,
    name: String,
}

struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: usize,
}

/// A right-hand matrix kept on the card, zero-padded to `round_up(k, 32) x round_up(n, 64)`:
/// plain bytes, or packed by `pack_2_4` when `sparse`.
struct Weights {
    buffer: Buffer,
    k: usize,
    n: usize,
    sparse: bool,
}

/// Buffers kept between calls. Device copies of A, B, C and the parameters, plus host-visible
/// staging copies of A, B (compact rows, as given) and C (compact rows, as returned).
#[derive(Clone, Copy)]
enum Slot {
    A,
    B,
    C,
    Params,
    HostA,
    HostB,
    HostC,
}

impl Slot {
    const COUNT: usize = 7;

    /// (usage, host visible, read back by the host)
    fn kind(self) -> (vk::BufferUsageFlags, bool, bool) {
        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let from = vk::BufferUsageFlags::TRANSFER_SRC;
        let to = vk::BufferUsageFlags::TRANSFER_DST;
        match self {
            Slot::A | Slot::B | Slot::Params => (storage | to, false, false),
            Slot::C => (storage | from, false, false),
            Slot::HostA | Slot::HostB => (from, true, false),
            Slot::HostC => (to, true, true),
        }
    }
}

/// Where B comes from: rows on the host, or weights already on the card.
#[derive(Clone, Copy)]
enum Right<'a> {
    Host(&'a [i8]),
    Resident(u64),
}

struct Ctx {
    _entry: ash::Entry,
    _instance: ash::Instance,
    dev: Device,
    /// Built kernels by (tile, sparse).
    pipelines: Vec<(((u32, u32), bool), vk::Pipeline)>,
    tile: (u32, u32),
    scratch: [Option<Buffer>; Slot::COUNT],
    weights: Vec<(u64, Weights)>,
    next_weights: u64,
    /// Milliseconds of the last product: host staging, upload, kernel, download (GPU clock, NaN
    /// without timestamps), host read-out, and the wait from submit to done (host clock).
    times: [f64; 6],
}

// Handles are plain integers or function tables; every use goes through the mutex below.
unsafe impl Send for Ctx {}

static CONTEXTS: Mutex<Vec<(i32, Result<Ctx>)>> = Mutex::new(Vec::new());

fn open(index: i32) -> Result<Ctx> {
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader not available: {e}"))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let instance = check(
        unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) },
        "instance creation",
    )?;
    let devices = check(unsafe { instance.enumerate_physical_devices() }, "listing devices")?;
    let candidates: Vec<vk::PhysicalDevice> = if index < 0 {
        devices.clone()
    } else {
        match devices.get(index as usize) {
            Some(&d) => vec![d],
            None => return Err(format!("Vulkan device index {index} not found ({} available)", devices.len())),
        }
    };
    let mut why = String::from("no Vulkan device");
    for physical in candidates {
        // The default kernel must be accepted too, or this device cannot run the product.
        match open_on(&entry, &instance, physical).and_then(|dev| make_pipeline(&dev, DEFAULT_TILE, false).map(|p| (dev, p))) {
            Ok((dev, pipeline)) => {
                return Ok(Ctx {
                    _entry: entry,
                    _instance: instance,
                    dev,
                    pipelines: vec![((DEFAULT_TILE, false), pipeline)],
                    tile: DEFAULT_TILE,
                    scratch: std::array::from_fn(|_| None),
                    weights: vec![],
                    next_weights: 0,
                    times: [f64::NAN; 6],
                });
            }
            Err(e) => why = e,
        }
    }
    Err(why)
}

fn open_on(entry: &ash::Entry, instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Device> {
    let props = unsafe { instance.get_physical_device_properties(physical) };
    let name = props.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if props.api_version < vk::API_VERSION_1_2 {
        return Err(format!("{name}: Vulkan 1.2 needed"));
    }
    let exts = check(unsafe { instance.enumerate_device_extension_properties(physical) }, "listing extensions")?;
    if !exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == ash::khr::cooperative_matrix::NAME)) {
        return Err(format!("{name}: no VK_KHR_cooperative_matrix"));
    }
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut cf = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut cf);
    unsafe { instance.get_physical_device_features2(physical, &mut f2) };
    if f12.shader_int8 == 0 || f12.storage_buffer8_bit_access == 0 || f12.vulkan_memory_model == 0 || cf.cooperative_matrix == 0 {
        return Err(format!("{name}: int8 storage, memory model or cooperative matrix feature missing"));
    }
    let coop = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    let shapes = check(
        unsafe { coop.get_physical_device_cooperative_matrix_properties(physical) },
        "listing cooperative matrix shapes",
    )?;
    let has = shapes.iter().any(|s| {
        s.scope == vk::ScopeKHR::SUBGROUP
            && s.a_type == vk::ComponentTypeKHR::SINT8
            && s.b_type == vk::ComponentTypeKHR::SINT8
            && s.c_type == vk::ComponentTypeKHR::SINT32
            && s.result_type == vk::ComponentTypeKHR::SINT32
            && (s.m_size, s.n_size, s.k_size) == (16, 16, KSTEP as u32)
    });
    if !has {
        return Err(format!("{name}: no 16x16x32 int8 cooperative matrix shape"));
    }
    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
    unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
    if !sub.supported_stages.contains(vk::ShaderStageFlags::COMPUTE) || sub.subgroup_size == 0 {
        return Err(format!("{name}: no compute subgroups"));
    }
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let family = families
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .ok_or_else(|| format!("{name}: no compute queue"))?;
    let timestamp_bits = families[family].timestamp_valid_bits;
    let family = family as u32;

    let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
        .shader_int8(true)
        .storage_buffer8_bit_access(true)
        .vulkan_memory_model(true);
    let mut cf = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
    let priorities = [1.0];
    let queue_info = vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities);
    let names = [ash::khr::cooperative_matrix::NAME.as_ptr()];
    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(std::slice::from_ref(&queue_info))
        .enabled_extension_names(&names)
        .push_next(&mut f12)
        .push_next(&mut cf);
    let device = check(unsafe { instance.create_device(physical, &info, None) }, "device creation")?;
    let queue = unsafe { device.get_device_queue(family, 0) };
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };

    let bindings: Vec<_> = (0..4)
        .map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let set_layout = check(
        unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) },
        "descriptor layout",
    )?;
    let layout = check(
        unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&set_layout)),
                None,
            )
        },
        "pipeline layout",
    )?;
    let pool = check(
        unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        },
        "command pool",
    )?;
    let commands = check(
        unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        },
        "command buffer",
    )?[0];
    let fence = check(unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }, "fence")?;
    let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(4)];
    let descriptors = check(
        unsafe { device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) },
        "descriptor pool",
    )?;
    let clock = if timestamp_bits == 0 {
        None
    } else {
        let pool = check(
            unsafe {
                device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(4),
                    None,
                )
            },
            "timestamp pool",
        )?;
        let mask = if timestamp_bits >= 64 { u64::MAX } else { (1u64 << timestamp_bits) - 1 };
        Some((pool, f64::from(props.limits.timestamp_period), mask))
    };
    Ok(Device {
        device,
        queue,
        memory,
        layout,
        set_layout,
        descriptors,
        commands,
        fence,
        clock,
        subgroup: sub.subgroup_size,
        name,
    })
}

fn make_pipeline(dev: &Device, (tm, tn): (u32, u32), sparse: bool) -> Result<vk::Pipeline> {
    let d = &dev.device;
    let words = kernel(dev.subgroup, tm as usize, tn as usize, sparse);
    let module = check(
        unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) },
        "shader module (the driver refused the cooperative matrix kernel)",
    )?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let made = unsafe {
        d.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(dev.layout)],
            None,
        )
    }
    .map_err(|(_, e)| format!("Vulkan pipeline creation for tile {tm}x{tn} failed: {e:?}"));
    unsafe { d.destroy_shader_module(module, None) };
    Ok(made?[0])
}

fn with_context<T>(device: i32, f: impl FnOnce(&mut Ctx) -> Result<T>) -> Result<T> {
    let mut all = CONTEXTS.lock().map_err(|_| "cooperative matrix context poisoned".to_string())?;
    let at = match all.iter().position(|(i, _)| *i == device) {
        Some(at) => at,
        None => {
            all.push((device, open(device)));
            all.len() - 1
        }
    };
    match &mut all[at].1 {
        Ok(ctx) => f(ctx),
        Err(e) => Err(e.clone()),
    }
}

fn region(src: usize, dst: usize, size: usize) -> vk::BufferCopy {
    vk::BufferCopy::default().src_offset(src as u64).dst_offset(dst as u64).size(size as u64)
}

impl Device {
    fn buffer(&self, size: usize, usage: vk::BufferUsageFlags, host: bool, readback: bool) -> Result<Buffer> {
        let size = size.max(16);
        let buffer = check(
            unsafe {
                self.device.create_buffer(
                    &vk::BufferCreateInfo::default().size(size as u64).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
            },
            "buffer creation",
        )?;
        let need = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        // Host memory for reading back must be cached: reading write-combined memory is ~50x slower.
        let host_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let choices: Vec<vk::MemoryPropertyFlags> = if readback {
            vec![host_flags | vk::MemoryPropertyFlags::HOST_CACHED, host_flags]
        } else if host {
            vec![host_flags]
        } else {
            vec![vk::MemoryPropertyFlags::DEVICE_LOCAL]
        };
        let kind = choices
            .iter()
            .find_map(|&wanted| {
                (0..self.memory.memory_type_count).find(|&i| {
                    need.memory_type_bits & (1 << i) != 0
                        && self.memory.memory_types[i as usize].property_flags.contains(wanted)
                })
            })
            .ok_or("no suitable Vulkan memory type")?;
        let memory = check(
            unsafe {
                self.device.allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(kind),
                    None,
                )
            },
            "memory allocation",
        );
        let memory = match memory {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        if let Err(e) = check(unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }, "memory binding") {
            unsafe {
                self.device.free_memory(memory, None);
                self.device.destroy_buffer(buffer, None);
            }
            return Err(e);
        }
        Ok(Buffer { buffer, memory, size })
    }

    fn release(&self, b: &Buffer) {
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    /// Runs `f` on the host-visible bytes of `b`.
    fn mapped<T>(&self, b: &Buffer, f: impl FnOnce(&mut [u8]) -> T) -> Result<T> {
        let ptr = check(
            unsafe { self.device.map_memory(b.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) },
            "memory mapping",
        )?;
        let out = f(unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, b.size) });
        unsafe { self.device.unmap_memory(b.memory) };
        Ok(out)
    }

    /// Records commands with `record`, runs them and waits until the card is done.
    fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        let (d, cb) = (&self.device, self.commands);
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        check(unsafe { d.begin_command_buffer(cb, &begin) }, "begin")?;
        record(cb);
        check(unsafe { d.end_command_buffer(cb) }, "end")?;
        check(unsafe { d.reset_fences(&[self.fence]) }, "fence reset")?;
        let submit = [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb))];
        check(unsafe { d.queue_submit(self.queue, &submit, self.fence) }, "submit")?;
        check(unsafe { d.wait_for_fences(&[self.fence], true, u64::MAX) }, "waiting")
    }

    unsafe fn barrier(
        &self,
        cb: vk::CommandBuffer,
        (from, written): (vk::PipelineStageFlags, vk::AccessFlags),
        (to, read): (vk::PipelineStageFlags, vk::AccessFlags),
    ) {
        let m = vk::MemoryBarrier::default().src_access_mask(written).dst_access_mask(read);
        self.device.cmd_pipeline_barrier(cb, from, to, vk::DependencyFlags::empty(), &[m], &[], &[]);
    }

    unsafe fn stamp(&self, cb: vk::CommandBuffer, index: u32) {
        if let Some((pool, _, _)) = self.clock {
            if index == 0 {
                self.device.cmd_reset_query_pool(cb, pool, 0, 4);
                self.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, pool, 0);
            } else {
                self.device.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool, index);
            }
        }
    }

    /// Milliseconds between the four timestamps of the last call, NaN without timestamps.
    fn read_clock(&self) -> Result<[f64; 3]> {
        let Some((pool, period, mask)) = self.clock else { return Ok([f64::NAN; 3]) };
        let mut t = [0u64; 4];
        check(
            unsafe {
                self.device.get_query_pool_results(
                    pool,
                    0,
                    &mut t,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )
            },
            "reading timestamps",
        )?;
        let ms = |a: u64, b: u64| (b.wrapping_sub(a) & mask) as f64 * period / 1e6;
        Ok([ms(t[0], t[1]), ms(t[1], t[2]), ms(t[2], t[3])])
    }

    /// Records copying a compact `rows x cols` byte matrix into a zero-padded `rows_p x width`
    /// one. Only the real bytes cross the bus; the padding is filled on the card.
    unsafe fn record_padded_copy(
        &self,
        cb: vk::CommandBuffer,
        (src, dst): (vk::Buffer, vk::Buffer),
        (rows, cols): (usize, usize),
        (rows_p, width): (usize, usize),
    ) {
        let d = &self.device;
        if cols == width {
            if rows < rows_p {
                d.cmd_fill_buffer(cb, dst, (rows * width) as u64, ((rows_p - rows) * width) as u64, 0);
            }
            d.cmd_copy_buffer(cb, src, dst, &[region(0, 0, rows * cols)]);
        } else {
            d.cmd_fill_buffer(cb, dst, 0, (rows_p * width) as u64, 0);
            let filled = (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE);
            self.barrier(cb, filled, filled);
            let rows: Vec<_> = (0..rows).map(|r| region(r * cols, r * width, cols)).collect();
            d.cmd_copy_buffer(cb, src, dst, &rows);
        }
    }

    fn bind(&self, buffers: [(vk::Buffer, usize); 4]) -> Result<vk::DescriptorSet> {
        let d = &self.device;
        check(unsafe { d.reset_descriptor_pool(self.descriptors, vk::DescriptorPoolResetFlags::empty()) }, "descriptor reset")?;
        let set = check(
            unsafe {
                d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.descriptors)
                        .set_layouts(std::slice::from_ref(&self.set_layout)),
                )
            },
            "descriptor allocation",
        )?[0];
        let infos: Vec<_> = buffers
            .iter()
            .map(|&(b, size)| vk::DescriptorBufferInfo::default().buffer(b).offset(0).range(size as u64))
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        Ok(set)
    }
}

/// Packs 2:4 weights `b` (k x n, at most two non-zero values in each group of four rows of a
/// column) for the sparse kernel, padded to `kp x np`: for K step `s` (32 rows) and column `c`,
/// little-endian words `(s * 5 + j) * np + c`. Word `j < 4` holds the two kept bytes of groups 2j
/// and 2j+1; word 4 holds 4 bits per group: the row of the first kept value, then of the second.
/// A group with one value repeats its row with a zero; that keeps unpacking a plain OR.
fn pack_2_4(b: &[i8], k: usize, n: usize, kp: usize, np: usize) -> Result<Vec<u8>> {
    let mut out = vec![0u8; kp / KSTEP * 5 * np * 4];
    for group in 0..k.div_ceil(4) {
        let (s, g) = (group / 8, group % 8);
        for c in 0..n {
            let mut kept = [(0usize, 0i8); 2];
            let mut count = 0;
            for r in 0..4.min(k - 4 * group) {
                let v = b[(4 * group + r) * n + c];
                if v != 0 {
                    if count == 2 {
                        let rows = (4 * group, 4 * group + 3);
                        return Err(format!(
                            "weights are not 2:4: column {c}, rows {}..{} hold more than two non-zero values",
                            rows.0, rows.1
                        ));
                    }
                    kept[count] = (r, v);
                    count += 1;
                }
            }
            if count == 1 {
                kept[1] = (kept[0].0, 0);
            }
            let byte = |j: usize| 4 * ((s * 5 + j) * np + c);
            let at = byte(g / 2) + 2 * (g % 2);
            out[at] = kept[0].1 as u8;
            out[at + 1] = kept[1].1 as u8;
            out[byte(4) + g / 2] |= ((kept[0].0 | kept[1].0 << 2) as u8) << (4 * (g % 2));
        }
    }
    Ok(out)
}

fn round_up(x: usize, to: usize) -> usize {
    x.div_ceil(to) * to
}

fn as_bytes(x: &[i8]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len()) }
}

fn ms(from: Instant, to: Instant) -> f64 {
    (to - from).as_secs_f64() * 1e3
}

/// Padded sizes, or an error when a buffer would not fit 32-bit indices.
fn padded(m: usize, n: usize, k: usize) -> Result<(usize, usize, usize)> {
    let (mp, np, kp) = (round_up(m, PAD), round_up(n, PAD), round_up(k, KSTEP));
    if mp * kp >= MAX_BYTES || kp * np >= MAX_BYTES || mp * np * 4 >= MAX_BYTES {
        return Err("matrices too large for the cooperative matrix path".into());
    }
    Ok((mp, np, kp))
}

impl Ctx {
    fn pipeline(&mut self, sparse: bool) -> Result<vk::Pipeline> {
        let key = (self.tile, sparse);
        if let Some(&(_, p)) = self.pipelines.iter().find(|(t, _)| *t == key) {
            return Ok(p);
        }
        let p = make_pipeline(&self.dev, self.tile, sparse)?;
        self.pipelines.push((key, p));
        Ok(p)
    }

    fn set_tile(&mut self, tile: (u32, u32)) -> Result<()> {
        if !TILE_EDGES.contains(&tile.0) || !TILE_EDGES.contains(&tile.1) {
            return Err(format!("tile {}x{} not supported (edges {TILE_EDGES:?})", tile.0, tile.1));
        }
        let old = std::mem::replace(&mut self.tile, tile);
        self.pipeline(false).inspect_err(|_| self.tile = old).map(|_| ())
    }

    /// The buffer kept for `slot`, grown to at least `size` bytes.
    fn slot(&mut self, slot: Slot, size: usize) -> Result<&Buffer> {
        let i = slot as usize;
        if !self.scratch[i].as_ref().is_some_and(|b| b.size >= size) {
            if let Some(old) = self.scratch[i].take() {
                self.dev.release(&old);
            }
            let (usage, host, readback) = slot.kind();
            self.scratch[i] = Some(self.dev.buffer(size, usage, host, readback)?);
        }
        Ok(self.scratch[i].as_ref().expect("slot just filled"))
    }

    fn release_scratch(&mut self) {
        for b in self.scratch.iter_mut().filter_map(Option::take) {
            self.dev.release(&b);
        }
    }

    /// Copies `bytes` into the staging buffer of `slot`; returns its handle.
    fn stage(&mut self, slot: Slot, bytes: &[u8]) -> Result<vk::Buffer> {
        let b = self.slot(slot, bytes.len())?;
        let handle = b.buffer;
        let b = self.scratch[slot as usize].as_ref().expect("slot just filled");
        self.dev.mapped(b, |dst| dst[..bytes.len()].copy_from_slice(bytes))?;
        Ok(handle)
    }

    /// Uploads `b`; `sparse` packs it with `pack_2_4` (refused unless it is 2:4).
    fn add_weights(&mut self, b: &[i8], k: usize, n: usize, sparse: bool) -> Result<u64> {
        if k == 0 || n == 0 {
            return Err("empty weights".into());
        }
        let (_, np, kp) = padded(0, n, k)?;
        let packed = if sparse { pack_2_4(b, k, n, kp, np)? } else { vec![] };
        let (bytes, size) = if sparse { (&packed[..], packed.len()) } else { (as_bytes(b), kp * np) };
        let dev = &self.dev;
        let buffer = dev.buffer(size, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST, false, false)?;
        let staged = dev.buffer(bytes.len(), vk::BufferUsageFlags::TRANSFER_SRC, true, false).and_then(|host| {
            let done = dev.mapped(&host, |dst| dst[..bytes.len()].copy_from_slice(bytes)).and_then(|_| {
                dev.submit(|cb| unsafe {
                    if sparse {
                        dev.device.cmd_copy_buffer(cb, host.buffer, buffer.buffer, &[region(0, 0, size)]);
                    } else {
                        dev.record_padded_copy(cb, (host.buffer, buffer.buffer), (k, n), (kp, np));
                    }
                })
            });
            dev.release(&host);
            done
        });
        if let Err(e) = staged {
            dev.release(&buffer);
            return Err(e);
        }
        self.next_weights += 1;
        self.weights.push((self.next_weights, Weights { buffer, k, n, sparse }));
        Ok(self.next_weights)
    }

    fn weights(&self, id: u64) -> Result<&Weights> {
        self.weights.iter().find(|(i, _)| *i == id).map(|(_, w)| w).ok_or_else(|| format!("no weights with id {id}"))
    }

    fn free_weights(&mut self, id: u64) -> Result<()> {
        let at = self.weights.iter().position(|(i, _)| *i == id).ok_or_else(|| format!("no weights with id {id}"))?;
        let (_, w) = self.weights.remove(at);
        self.dev.release(&w.buffer);
        Ok(())
    }

    /// `c = a * B` where B is `right`; dimensions already checked against the slices.
    fn product(&mut self, a: &[i8], right: Right, (m, n, k): (usize, usize, usize), c: &mut [i32]) -> Result<()> {
        let (mp, np, kp) = padded(m, n, k)?;
        let (tm, tn) = (self.tile.0 as usize, self.tile.1 as usize);
        let groups = (np / (16 * tn), mp / (16 * tm));
        if groups.0 > 65535 || groups.1 > 65535 {
            return Err("matrices too large for the cooperative matrix path with this tile".into());
        }
        let sparse = match right {
            Right::Host(_) => false,
            Right::Resident(id) => self.weights(id)?.sparse,
        };
        let pipeline = self.pipeline(sparse)?;
        let start = Instant::now();
        let dev_a = self.slot(Slot::A, mp * kp)?.buffer;
        let dev_c = self.slot(Slot::C, mp * np * 4)?.buffer;
        let dev_p = self.slot(Slot::Params, 16)?.buffer;
        let host_c = self.slot(Slot::HostC, m * n * 4)?.buffer;
        let host_a = self.stage(Slot::HostA, as_bytes(a))?;
        let (dev_b, size_b, host_b) = match right {
            Right::Host(b) => {
                let dev_b = self.slot(Slot::B, kp * np)?.buffer;
                (dev_b, kp * np, Some(self.stage(Slot::HostB, as_bytes(b))?))
            }
            Right::Resident(id) => {
                let w = &self.weights(id)?.buffer;
                (w.buffer, w.size, None)
            }
        };
        let staged = Instant::now();
        let dev = &self.dev;
        let set = dev.bind([(dev_a, mp * kp), (dev_b, size_b), (dev_c, mp * np * 4), (dev_p, 16)])?;
        let params: Vec<u8> = [mp as u32, np as u32, kp as u32, 0].iter().flat_map(|w| w.to_le_bytes()).collect();
        let d = &dev.device;
        let written = (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE);
        let computed = (vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE);
        dev.submit(|cb| unsafe {
            dev.stamp(cb, 0);
            dev.record_padded_copy(cb, (host_a, dev_a), (m, k), (mp, kp));
            if let Some(host_b) = host_b {
                dev.record_padded_copy(cb, (host_b, dev_b), (k, n), (kp, np));
            }
            d.cmd_update_buffer(cb, dev_p, 0, &params);
            dev.barrier(cb, written, (vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ));
            dev.stamp(cb, 1);
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, dev.layout, 0, &[set], &[]);
            d.cmd_dispatch(cb, groups.0 as u32, groups.1 as u32, 1);
            dev.barrier(cb, computed, (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ));
            dev.stamp(cb, 2);
            // Only the m x n part comes back, already compact.
            if n == np {
                d.cmd_copy_buffer(cb, dev_c, host_c, &[region(0, 0, m * n * 4)]);
            } else {
                let rows: Vec<_> = (0..m).map(|r| region(r * np * 4, r * n * 4, n * 4)).collect();
                d.cmd_copy_buffer(cb, dev_c, host_c, &rows);
            }
            dev.stamp(cb, 3);
        })?;
        let ran = Instant::now();
        let gpu = dev.read_clock()?;
        let out = self.scratch[Slot::HostC as usize].as_ref().expect("slot filled above");
        dev.mapped(out, |src| {
            let dst = unsafe { std::slice::from_raw_parts_mut(c.as_mut_ptr() as *mut u8, m * n * 4) };
            dst.copy_from_slice(&src[..m * n * 4]);
        })?;
        let done = Instant::now();
        self.times = [ms(start, staged), gpu[0], gpu[1], gpu[2], ms(ran, done), ms(staged, ran)];
        Ok(())
    }
}

/// Name of the device that runs the product, or why none can.
pub fn ready(device: i32) -> Result<String> {
    with_context(device, |ctx| Ok(ctx.dev.name.clone()))
}

/// `c (m x n, int32) = a (m x k, int8) * b (k x n, int8)`, row-major. Err means "use another path";
/// nothing has been written to `c` in that case.
pub fn matmul_i8(device: i32, a: &[i8], b: &[i8], m: usize, n: usize, k: usize, c: &mut [i32]) -> Result<()> {
    if a.len() != m * k || b.len() != k * n || c.len() != m * n {
        return Err("matrix sizes do not match the lengths given".into());
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        c.fill(0);
        return Ok(());
    }
    padded(m, n, k)?;
    with_context(device, |ctx| ctx.product(a, Right::Host(b), (m, n, k), c))
}

/// `c = a * W` for weights `id` uploaded with `synbit_coop_weights`; `k`, `n` must match them.
pub fn matmul_weights(device: i32, id: u64, a: &[i8], m: usize, k: usize, n: usize, c: &mut [i32]) -> Result<()> {
    if a.len() != m * k || c.len() != m * n {
        return Err("matrix sizes do not match the lengths given".into());
    }
    with_context(device, |ctx| {
        let w = ctx.weights(id)?;
        if (w.k, w.n) != (k, n) {
            return Err(format!("weights {id} are {}x{}, not {k}x{n}", w.k, w.n));
        }
        if m == 0 {
            return Ok(());
        }
        ctx.product(a, Right::Resident(id), (m, n, k), c)
    })
}

// ---------- C interface ----------

fn message(text: String) -> *mut c_char {
    CString::new(text.replace('\0', " ")).unwrap().into_raw()
}

/// Null on success, otherwise a message (free with `synbit_free`).
fn outcome(f: impl FnOnce() -> Result<()>) -> *mut c_char {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| Err("Rust core panicked".into())) {
        Ok(()) => std::ptr::null_mut(),
        Err(e) => message(e),
    }
}

/// # Safety
/// `p` must be valid for `len` elements when `len > 0`.
unsafe fn slice<'a, T>(p: *const T, len: usize) -> &'a [T] {
    if len == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(p, len) }
    }
}

/// # Safety
/// `p` must be valid for `len` writable elements when `len > 0`.
unsafe fn slice_mut<'a, T>(p: *mut T, len: usize) -> &'a mut [T] {
    if len == 0 {
        &mut []
    } else {
        unsafe { std::slice::from_raw_parts_mut(p, len) }
    }
}

/// Name of the device that can run `synbit_coop_matmul_i8`, or an explanation. The result is a
/// C string (JSON-free, plain text) freed with `synbit_free`; `*ok` is 1 for a name, 0 for a reason.
///
/// # Safety
/// `ok` must point to a writable i32.
#[no_mangle]
pub unsafe extern "C" fn synbit_coop_ready(device: i32, ok: *mut i32) -> *mut c_char {
    let outcome = std::panic::catch_unwind(|| ready(device)).unwrap_or_else(|_| Err("Rust core panicked".into()));
    unsafe { *ok = i32::from(outcome.is_ok()) };
    message(outcome.unwrap_or_else(|e| e))
}

/// `c = a * b` for row-major int8 matrices (`a`: m x k, `b`: k x n) into int32 `c` (m x n).
/// Returns null on success, otherwise a message (free with `synbit_free`); on a message `c` is untouched.
///
/// # Safety
/// The pointers must be valid for `m*k`, `k*n` and `m*n` elements.
#[no_mangle]
pub unsafe extern "C" fn synbit_coop_matmul_i8(
    device: i32,
    a: *const i8,
    b: *const i8,
    m: usize,
    n: usize,
    k: usize,
    c: *mut i32,
) -> *mut c_char {
    outcome(|| unsafe { matmul_i8(device, slice(a, m * k), slice(b, k * n), m, n, k, slice_mut(c, m * n)) })
}

/// Uploads `b` (k x n, int8, row-major) to stay on the card; writes its id to `*id`.
///
/// # Safety
/// `b` must be valid for `k*n` elements and `id` writable.
#[no_mangle]
pub unsafe extern "C" fn synbit_coop_weights(device: i32, b: *const i8, k: usize, n: usize, id: *mut u64) -> *mut c_char {
    outcome(|| {
        let b = unsafe { slice(b, k * n) };
        let made = with_context(device, |ctx| ctx.add_weights(b, k, n, false))?;
        unsafe { *id = made };
        Ok(())
    })
}

/// Like `synbit_coop_weights` for 2:4 weights (at most two non-zero values in every group of four
/// rows of a column): they stay packed on the card at 5/8 of the size and are unpacked inside the
/// kernel, with the same results. Other matrices are refused with a message.
///
/// # Safety
/// `b` must be valid for `k*n` elements and `id` writable.
#[no_mangle]
pub unsafe extern "C" fn synbit_coop_weights_2_4(device: i32, b: *const i8, k: usize, n: usize, id: *mut u64) -> *mut c_char {
    outcome(|| {
        let b = unsafe { slice(b, k * n) };
        let made = with_context(device, |ctx| ctx.add_weights(b, k, n, true))?;
        unsafe { *id = made };
        Ok(())
    })
}

/// `c = a * W` with weights `id` (k x n) kept on the card; `a` is m x k, `c` m x n.
///
/// # Safety
/// The pointers must be valid for `m*k` and `m*n` elements.
#[no_mangle]
pub unsafe extern "C" fn synbit_coop_matmul_weights(
    device: i32,
    id: u64,
    a: *const i8,
    m: usize,
    k: usize,
    n: usize,
    c: *mut i32,
) -> *mut c_char {
    outcome(|| unsafe { matmul_weights(device, id, slice(a, m * k), m, k, n, slice_mut(c, m * n)) })
}

#[no_mangle]
pub extern "C" fn synbit_coop_weights_free(device: i32, id: u64) -> *mut c_char {
    outcome(|| with_context(device, |ctx| ctx.free_weights(id)))
}

/// Builds every product from now on with blocks of `tm x tn` tiles (each 1, 2 or 4).
#[no_mangle]
pub extern "C" fn synbit_coop_set_tile(device: i32, tm: u32, tn: u32) -> *mut c_char {
    outcome(|| with_context(device, |ctx| ctx.set_tile((tm, tn))))
}

/// Frees the buffers kept between calls (weights stay).
#[no_mangle]
pub extern "C" fn synbit_coop_release(device: i32) -> *mut c_char {
    outcome(|| {
        with_context(device, |ctx| {
            ctx.release_scratch();
            Ok(())
        })
    })
}

/// Writes the six timings of the last product (see `Ctx::times`) to `out`.
///
/// # Safety
/// `out` must be valid for 6 writable f64.
#[no_mangle]
pub unsafe extern "C" fn synbit_coop_last_times(device: i32, out: *mut f64) -> *mut c_char {
    outcome(|| {
        let times = with_context(device, |ctx| Ok(ctx.times))?;
        unsafe { slice_mut(out, 6) }.copy_from_slice(&times);
        Ok(())
    })
}

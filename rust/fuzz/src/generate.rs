//! Execution cases are bounded by construction, then checked by the real verifier.
use serde_json::{json, Value};
use synbit_core::Program;

const EDGES: [u32; 12] = [
    0,
    1,
    u32::MAX,
    0x80000000,
    0x7fffffff,
    32,
    0x7fc12345,
    0xff800001,
    0x7f800000,
    0xff800000,
    0x00800000,
    0x3f800000,
];

pub struct Case {
    pub program: Program,
    pub arrays: Vec<Vec<u32>>,
    pub n: u32,
    pub expected_fault: Option<Value>,
}

fn pack(op: u8, d: u8, a: u8, b: u8) -> u32 {
    u32::from_le_bytes([op, d, a, b])
}

pub fn word(data: &[u8], start: usize) -> u32 {
    u32::from_le_bytes(std::array::from_fn(|offset| {
        data.get(start + offset).copied().unwrap_or(0)
    }))
}

pub fn generate(data: &[u8], faults: bool) -> Case {
    let flags = data.first().copied().unwrap_or(0);
    let n = 1 + u32::from(faults) + u32::from((flags >> 4) & 7);
    let x = word(data, 1);
    let y = word(data, 5);
    let mut code = vec![pack(1, 1, 0, 0), pack(1, 2, 1, 0)];
    let mut consts = vec![x, y];
    consts.extend(EDGES);
    let mut arrays = vec![vec![0; n as usize], vec![y; n as usize]];
    let mut shared = vec![];
    let mut expected_fault = None;
    let body = data.get(9..).unwrap_or_default();
    // Leave room for either epilogue and use only single-byte jump targets.
    let words = body.len().div_ceil(4).min(48);
    for i in 0..words {
        let [raw, d, a, b] = word(body, 4 * i).to_le_bytes();
        let op = if faults { 1 + raw % 35 } else { raw % 51 };
        // The fault target reserves r0 as the immutable thread id.
        let dst = if faults { 1 + d % 4 } else { d % 8 };
        let ins = match op {
            0 | 48 => pack(op, 0, 0, 0),
            1 => pack(op, dst, a % consts.len() as u8, 0),
            2 | 30..=35 | 45 | 49 => pack(op, dst, a % 8, 0),
            36 => pack(op, dst, a % 2, 0),
            37 | 38 | 42..=44 => pack(op, dst, a % 2, b % 8),
            39 | 40 => pack(op, if op == 39 { 0 } else { dst }, a % (words as u8 + 3), 0),
            41 => pack(op, dst, 0, 0),
            46 | 47 => {
                shared = vec![n];
                pack(op, dst, 0, b % 8)
            }
            _ => pack(op, dst, a % 8, b % 8),
        };
        code.push(ins);
    }
    if faults {
        // Threads below pivot return. The pivot fails, optionally after a barrier.
        // Threads above pivot fail with the other kind, without waiting.
        let pivot = x % (n - 1);
        let slot = consts.len() as u8;
        consts.push(pivot);
        code.push(pack(1, 5, slot, 0));
        code.push(pack(18, 6, 0, 5)); // tid < pivot
        code.push(pack(40, 6, code.len() as u8 + 2, 0));
        code.push(pack(41, 1, 0, 0));
        if flags & 4 != 0 {
            code.push(pack(1, 4, 3, 0)); // EDGES[1] = 1
            code.push(pack(38, 4, 0, 0)); // A[tid] = 1
        }
        if flags & 8 != 0 {
            code.push(pack(42, 2, 1, 0)); // B[tid] += r2
        }
        code.push(pack(36, 7, 0, 0)); // r7 = length, always out of bounds
        code.push(pack(14, 6, 0, 5)); // tid == pivot
        let late = flags & 2 != 0;
        let pc = code.len() + 1 + usize::from(late);
        code.push(pack(40, 6, (pc + 1) as u8, 0));
        if late {
            code.push(pack(48, 0, 0, 0));
        }
        let bounds_first = flags & 1 == 0;
        for bounds in [bounds_first, !bounds_first] {
            code.push(if bounds {
                pack(37, 3, 0, 7)
            } else {
                pack(39, 0, code.len() as u8, 0)
            });
        }
        let kind = if bounds_first {
            "index out of bounds"
        } else {
            "loop budget exhausted"
        };
        expected_fault = Some(json!({"kind":kind, "tid":pivot, "pc":pc}));
    } else {
        arrays[0].fill(x);
        // Exercise short, empty and full arrays.
        arrays[1].truncate((flags as usize & 15).min(n as usize));
    }
    code.push(pack(41, flags % 8, 0, 0));
    let program = Program {
        code,
        consts,
        n_regs: 8,
        scalars: vec![],
        arrays: vec!["u32".into(), "i32".into()],
        returns: "u32".into(),
        budget: y % 8,
        scalar_names: vec![],
        array_names: vec![],
        shared,
    };
    Case {
        program,
        arrays,
        n,
        expected_fault,
    }
}

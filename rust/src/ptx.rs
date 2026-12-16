use crate::{grouped, shared_offsets, unpack, verify, Program, Result, GROUP};
use std::fmt::Write;

/// Where a forward JZ really ends up. `a and b` compiles to a JZ that lands on
/// another JZ of the same register; that one is taken too (the register is
/// still zero), and the driver does not see it by itself, which costs a
/// third more time in a short loop. Only forward jumps: a backward one counts
/// against the loop budget.
fn chained(code: &[u32], pc: usize, tested: usize, mut target: usize) -> usize {
    while target > pc && target < code.len() {
        let (op, d, a, b) = unpack(code[target]);
        let next = a | (b << 8);
        if op != 40 || d != tested || next <= target {
            break;
        }
        target = next;
    }
    target
}

/// Direct PTX generation. Every instruction uses 32-bit word semantics;
/// separate .rn float operations intentionally prohibit implicit FMA.
/// sm_50 is the minimum instruction-set target, not the detected device;
/// driver JIT still emits native machine code for the active GPU.
pub fn translate(p: &Program, arch: u32) -> Result<String> {
    translate_with(p, arch, false)
}

/// `fast` gives up bit-equality of f32 add, sub, mul and div with the CPU
/// reference: without a rounding modifier the driver may fuse a multiply and an
/// add, and div.full is within 2 ulp over the full range. Nothing else changes;
/// bounds and loop-budget checks stay.
pub fn translate_with(p: &Program, arch: u32, fast: bool) -> Result<String> {
    verify(p)?;
    if arch < 50 {
        return Err("PTX backend requires compute capability 5.0 or later".into());
    }
    // Shared memory (bitmap v5): one block of GROUP threads is one group, so launches of such
    // programs use 256-thread blocks that start at a multiple of 256.
    let words: u32 = p.shared.iter().sum();
    let offsets = shared_offsets(p);
    // Từ sm_70, barrier.sync cho phép các luồng tới cùng điểm chờ từ các nhánh khác nhau.
    let barriers = p.code.iter().any(|w| w & 255 == 48);
    // dp4a.s32 cần sm_61; card cũ hơn cộng từng byte.
    let dp4a = arch >= 61 && p.code.iter().any(|w| w & 255 == 50);
    let target = if barriers && arch >= 70 {
        70
    } else if dp4a {
        61
    } else {
        50
    };
    let mut s = format!(".version 7.0\n.target sm_{target}\n.address_size 64\n");
    if words > 0 {
        writeln!(s, ".shared .align 4 .b32 sh[{words}];").unwrap();
    }
    write!(s, ".visible .entry kernel(\n.param .u64 out, .param .u64 status, .param .u64 arr,\n.param .u64 lens, .param .u64 scalars, .param .u32 base, .param .u32 count) {{\n.reg .b32 %r<{}>;\n.reg .b32 %t<16>;\n.reg .b64 %v<16>;\n.reg .f32 %f<4>;\n.reg .pred %p<8>;\n", p.n_regs).unwrap();
    s.push_str("ld.param.u64 %v0, [out];\nld.param.u64 %v1, [status];\nld.param.u64 %v2, [arr];\nld.param.u64 %v3, [lens];\nld.param.u64 %v4, [scalars];\nmov.u32 %t0, %ctaid.x;\nmov.u32 %t1, %ntid.x;\nmov.u32 %t2, %tid.x;\nmad.lo.u32 %t0, %t0, %t1, %t2;\n");
    if grouped(p) {
        // Every thread of the block clears its share of the shared words and waits for the
        // others before any thread may leave: shared memory starts at zero, as in the reference.
        if words > 0 {
            write!(s, "mov.u32 %t3, %t2;\nZ0:\nsetp.ge.u32 %p1, %t3, {words};\n@%p1 bra Z1;\nmov.u32 %t4, sh;\nmad.lo.u32 %t4, %t3, 4, %t4;\nst.shared.u32 [%t4], 0;\nadd.u32 %t3, %t3, {GROUP};\nbra Z0;\nZ1:\n").unwrap();
        }
        s.push_str("bar.sync 0;\n");
    }
    s.push_str("ld.param.u32 %t1, [count];\nsetp.ge.u32 %p0, %t0, %t1;\n@%p0 ret;\nld.param.u32 %t1, [base];\nadd.u32 %t0, %t0, %t1;\n");
    writeln!(s, "mov.u32 %t15, {};", p.budget).unwrap();
    for r in 0..p.n_regs {
        writeln!(s, "mov.u32 %r{r}, 0;").unwrap();
    }
    s.push_str("mov.b32 %r0, %t0;\n");
    for i in 0..p.scalars.len() {
        writeln!(s, "ld.global.u32 %r{}, [%v4+{}];", i + 1, i * 4).unwrap();
    }
    // Array lengths and addresses never change during a launch: held in
    // registers, so accesses need not reload them after every store.
    if !p.arrays.is_empty() {
        writeln!(s, ".reg .b32 %len<{0}>;\n.reg .b64 %ptr<{0}>;", p.arrays.len()).unwrap();
        for k in 0..p.arrays.len() {
            writeln!(s, "ld.global.u32 %len{k}, [%v3+{}];\nld.global.u64 %ptr{k}, [%v2+{}];", k * 4, k * 8).unwrap();
        }
    }
    for (pc, &word) in p.code.iter().enumerate() {
        let (op, d, a, b) = unpack(word);
        let (rd, ra, rb) = (format!("%r{d}"), format!("%r{a}"), format!("%r{b}"));
        writeln!(s, "L{pc}:").unwrap();
        let line = match op {
            0 => String::new(), 1 => format!("mov.u32 {rd}, {};", p.consts[a]),
            2 => format!("mov.b32 {rd}, {ra};"),
            3..=5 | 24..=26 => {
                let ins = match op { 3 => "add.u32", 4 => "sub.u32", 5 => "mul.lo.u32", 24 => "and.b32", 25 => "or.b32", _ => "xor.b32" };
                format!("{ins} {rd}, {ra}, {rb};")
            }
            6..=9 => {
                // Scratch inputs are copied before writing rd (aliases are legal).
                let signed = op <= 7;
                let mut line = format!("mov.b32 %t1, {ra};\nmov.b32 %t2, {rb};\nmov.u32 {rd}, 0;\nsetp.eq.u32 %p0, %t2, 0;\n@%p0 bra D{pc};\n");
                if signed {
                    // INT_MIN/-1 must wrap, and remainder must be zero.
                    line += &format!("setp.eq.s32 %p0, %t2, -1;\n@!%p0 bra S{pc};\n");
                    line += &if op == 6 { format!("neg.s32 {rd}, %t1;\n") } else { String::new() };
                    line += &format!("bra D{pc};\nS{pc}:\ndiv.s32 %t3, %t1, %t2;\nrem.s32 %t4, %t1, %t2;\nxor.b32 %t5, %t1, %t2;\nsetp.lt.s32 %p0, %t5, 0;\nsetp.ne.s32 %p1, %t4, 0;\nand.pred %p0, %p0, %p1;\n@%p0 sub.s32 %t3, %t3, 1;\n@%p0 add.s32 %t4, %t4, %t2;\nmov.b32 {rd}, {};\n", if op == 6 { "%t3" } else { "%t4" });
                } else {
                    line += &format!("{}.u32 {rd}, %t1, %t2;\n", if op == 8 { "div" } else { "rem" });
                }
                line + &format!("D{pc}:")
            }
            10..=13 => {
                let ins = if fast {
                    ["add.f32", "sub.f32", "mul.f32", "div.full.f32"]
                } else {
                    ["add.rn.f32", "sub.rn.f32", "mul.rn.f32", "div.rn.f32"]
                }[op - 10];
                format!("mov.b32 %f0, {ra};\nmov.b32 %f1, {rb};\n{ins} %f2, %f0, %f1;\nmov.b32 {rd}, %f2;")
            }
            14..=23 => {
                let cmp = ["eq.u32", "ne.u32", "lt.s32", "le.s32", "lt.u32", "le.u32", "eq.f32", "neu.f32", "lt.f32", "le.f32"][op - 14];
                let prefix = if op >= 20 { format!("mov.b32 %f0, {ra};\nmov.b32 %f1, {rb};\n") } else { String::new() };
                let (x, y) = if op >= 20 { ("%f0", "%f1") } else { (ra.as_str(), rb.as_str()) };
                format!("{prefix}setp.{cmp} %p0, {x}, {y};\nselp.u32 {rd}, 1, 0, %p0;")
            }
            27..=29 => format!("and.b32 %t1, {rb}, 31;\n{} {rd}, {ra}, %t1;", ["shl.b32", "shr.u32", "shr.s32"][op - 27]),
            30 => format!("setp.eq.u32 %p0, {ra}, 0;\nselp.u32 {rd}, 1, 0, %p0;"),
            31 => format!("xor.b32 {rd}, {ra}, 2147483648;"),
            32 | 33 => format!("cvt.rn.f32.{} %f0, {ra};\nmov.b32 {rd}, %f0;", if op == 32 { "s32" } else { "u32" }),
            34 | 35 => {
                let (lo, hi, ty) = if op == 34 { ("0fCF000000", "0f4F000000", "s32") } else { ("0f00000000", "0f4F800000", "u32") };
                format!("mov.b32 %f0, {ra};\nsetp.ge.f32 %p0, %f0, {lo};\nsetp.lt.f32 %p1, %f0, {hi};\nand.pred %p0, %p0, %p1;\nmov.u32 {rd}, 0;\n@%p0 cvt.rzi.{ty}.f32 {rd}, %f0;")
            }
            36 => format!("mov.u32 {rd}, %len{a};"),
            // sqrt.rn is IEEE round-to-nearest (subnormals kept without .ftz);
            // the driver's NaN 0x7FFFFFFF becomes the shared quiet NaN.
            45 => format!("mov.b32 %f0, {ra};\nsqrt.rn.f32 %f1, %f0;\nmov.b32 {rd}, %f1;\nsetp.nan.f32 %p0, %f1, %f1;\n@%p0 mov.u32 {rd}, 2143289344;"),
            37 | 38 | 42..=44 => {
                let mem = match op {
                    37 => format!("ld.global.u32 {rd}, [%v6];"),
                    38 => format!("st.global.u32 [%v6], {rd};"),
                    _ => {
                        let ins = ["add", "min", "max"][op - 42];
                        let ty = if p.arrays[a] == "i32" { "s32" } else { "u32" };
                        format!("red.global.{ins}.{ty} [%v6], {rd};")
                    }
                };
                format!("setp.ge.u32 %p0, {rb}, %len{a};\n@%p0 bra oob;\nmul.wide.u32 %v6, {rb}, 4;\nadd.u64 %v6, %ptr{a}, %v6;\n{mem}")
            }
            39 | 40 => {
                let mut target = a | (b << 8);
                if op == 40 {
                    target = chained(&p.code, pc, d, target);
                }
                let mut line = if op == 40 { format!("setp.ne.u32 %p0, {rd}, 0;\n@%p0 bra D{pc};\n") } else { String::new() };
                if target <= pc {
                    // The branch back is the test of the budget itself (one branch a round):
                    // %t15 wraps to all ones exactly on the jump after the last allowed one.
                    line += &format!("sub.u32 %t15, %t15, 1;\nsetp.ne.u32 %p0, %t15, 4294967295;\n@%p0 bra L{target};\nbra spent;\n");
                } else {
                    line += &format!("bra L{target};\n");
                }
                if op == 40 { line += &format!("D{pc}:"); }
                line
            }
            46 | 47 => {
                let (size, offset) = (p.shared[a], offsets[a] * 4);
                let mem = if op == 46 {
                    format!("ld.shared.u32 {rd}, [%t6+{offset}];")
                } else {
                    format!("st.shared.u32 [%t6+{offset}], {rd};")
                };
                format!("setp.ge.u32 %p0, {rb}, {size};\n@%p0 bra oob;\nmov.u32 %t6, sh;\nmad.lo.u32 %t6, {rb}, 4, %t6;\n{mem}")
            }
            49 => format!("popc.b32 {rd}, {ra};"),
            50 if dp4a => format!("dp4a.s32.s32 {rd}, {ra}, {rb}, 0;"),
            50 => {
                // Tổng được giữ ở %t3 vì rd có thể trùng ra hoặc rb.
                let mut line = String::from("mov.u32 %t3, 0;\n");
                for bit in [0, 8, 16, 24] {
                    line += &format!("bfe.s32 %t1, {ra}, {bit}, 8;\nbfe.s32 %t2, {rb}, {bit}, 8;\nmad.lo.s32 %t3, %t1, %t2, %t3;\n");
                }
                line + &format!("mov.b32 {rd}, %t3;")
            }
            48 if target >= 70 =>"barrier.sync 0;".to_string(),
            48 => format!("mov.u32 %t14, {};\nbra wait_group;", pc + 1),
            41 => format!("mul.wide.u32 %v6, %t0, 4;\nadd.u64 %v6, %v0, %v6;\nst.global.u32 [%v6], {rd};\nret;"),
            _ => unreachable!("verified opcode"),
        };
        writeln!(s, "{line}").unwrap();
    }
    if barriers && target < 70 {
        s.push_str("wait_group:\nbar.sync 0;\n");
        for (pc, _) in p.code.iter().enumerate().filter(|(_, w)| *w & 255 == 48) {
            writeln!(s, "setp.eq.u32 %p0, %t14, {0};\n@%p0 bra L{0};", pc + 1).unwrap();
        }
    }
    s.push_str("oob:\natom.global.max.s32 %t1, [%v1], 1;\nret;\nspent:\natom.global.max.s32 %t1, [%v1], 2;\nret;\n}\n");
    Ok(s)
}

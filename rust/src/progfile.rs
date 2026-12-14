//! A program as compact bytes: little-endian words ending in a CRC32.
//! synbit/progfile.py is the independent reference.
use crate::{verify, Program, Result, LEGACY_REGS};
const MAGIC: u32 = 0x54494253;
const TYPES: [&str; 4] = ["none", "i32", "u32", "f32"];

fn crc(words: &[u32]) -> u32 {
    let mut crc = !0u32;
    for byte in words.iter().flat_map(|w| w.to_le_bytes()) {
        crc ^= byte as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb88320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}
fn type_bits(types: &[String]) -> u32 {
    types.iter().enumerate().fold(0, |bits, (i, t)| {
        bits | ((TYPES.iter().position(|s| s == t).unwrap() as u32) << (2 * i))
    })
}
fn version(code: &[u32], shared: &[u32], n_regs: usize) -> u32 {
    // v3 adds the atomics (42-44), v4 adds SQRT (45), v5 shared memory (46-48)
    // with the shared array sizes in the header. A program is written with the
    // lowest version that holds all its opcodes. v6 has the v5 header and lets a program
    // use more than LEGACY_REGS registers. v7 (same header) adds POPC/DP4A (49-50).
    let top = code.iter().map(|word| word & 255).max().unwrap_or(0);
    if top >= 49 {
        return 7;
    }
    if n_regs > LEGACY_REGS {
        return 6;
    }
    if !shared.is_empty() {
        return 5;
    }
    match top {
        46.. => 5,
        45 => 4,
        42.. => 3,
        _ => 2,
    }
}
pub fn to_words(p: &Program) -> Result<Vec<u32>> {
    verify(p)?;
    let v = version(&p.code, &p.shared, p.n_regs);
    let mut words = vec![
        MAGIC,
        v,
        p.code.len() as u32,
        p.consts.len() as u32,
        p.n_regs as u32,
        p.budget,
        p.scalars.len() as u32,
        p.arrays.len() as u32,
        type_bits(&p.scalars),
        type_bits(&p.arrays),
        TYPES.iter().position(|t| *t == p.returns).unwrap() as u32,
    ];
    if v >= 5 {
        words.push(p.shared.len() as u32);
        words.extend(&p.shared);
    }
    words.extend(&p.consts);
    words.extend(&p.code);
    words.push(crc(&words));
    Ok(words)
}
pub fn from_words(w: &[u32]) -> Result<Program> {
    if w.len() < 12 || w[0] != MAGIC || !matches!(w[1], 2..=7) {
        return Err("not a SynBit program".into());
    }
    let head = if w[1] >= 5 {
        if w[11] as usize > crate::MAX_SHARED {
            return Err("bad header".into());
        }
        12 + w[11] as usize
    } else {
        11
    };
    let end = head as u64 + w[2] as u64 + w[3] as u64;
    if end + 1 != w.len() as u64 {
        return Err("sizes do not match the data".into());
    }
    let end = end as usize;
    if crc(&w[..end]) != w[end] {
        return Err("checksum mismatch".into());
    }
    if w[6] > 16 || w[7] > 8 || w[10] >= 4 {
        return Err("bad header".into());
    }
    let types = |bits: u32, n: u32| {
        (0..n)
            .map(|i| TYPES[((bits >> (2 * i)) & 3) as usize].to_string())
            .collect()
    };
    let p = Program {
        code: w[head + w[3] as usize..end].to_vec(),
        consts: w[head..head + w[3] as usize].to_vec(),
        n_regs: w[4] as usize,
        budget: w[5],
        scalars: types(w[8], w[6]),
        arrays: types(w[9], w[7]),
        returns: TYPES[w[10] as usize].into(),
        scalar_names: vec![],
        array_names: vec![],
        shared: w[12.min(head)..head].to_vec(),
    };
    let needed = version(&p.code, &p.shared, p.n_regs);
    if w[1] < needed {
        return Err(format!("program requires format v{needed}"));
    }
    verify(&p)?;
    Ok(p)
}
pub fn encode(p: &Program) -> Result<Vec<u8>> {
    Ok(to_words(p)?.iter().flat_map(|w| w.to_le_bytes()).collect())
}
pub fn decode(data: &[u8]) -> Result<Program> {
    if !data.len().is_multiple_of(4) {
        return Err("not a SynBit program".into());
    }
    let words: Vec<u32> = data
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    from_words(&words)
}

//! Let values that are never needed at the same time share a register.
//! Same algorithm as synbit/registers.py; both must give identical results.
use crate::{KINDS, NAMES};
use std::collections::{BTreeSet, HashMap};

/// (operation, d, a, b) over unlimited registers.
pub type Instruction = (usize, usize, usize, usize);

fn accesses(&(op, d, a, b): &Instruction) -> (Vec<usize>, Option<usize>) {
    let kinds = KINDS[op].as_bytes();
    let (mut read, mut written) = (vec![], None);
    if kinds[0] == b'r' {
        let name = NAMES[op];
        if name == "STORE" || name == "SSTORE" || name.starts_with("ATOMIC_") || name == "JZ" || name == "RET" {
            read.push(d);
        } else {
            written = Some(d);
        }
    }
    for (kind, operand) in [(kinds[1], a), (kinds[2], b)] {
        if kind == b'r' {
            read.push(operand);
        }
    }
    (read, written)
}

fn successors(pc: usize, &(op, _, a, b): &Instruction) -> Vec<usize> {
    match NAMES[op] {
        "RET" => vec![],
        "JMP" => vec![a | b << 8],
        "JZ" => vec![pc + 1, a | b << 8],
        _ => vec![pc + 1],
    }
}

/// The first `n_params` registers are set by the runtime and keep their numbers.
/// Renames registers in place and returns the register count.
pub fn compact(code: &mut [Instruction], n_params: usize) -> usize {
    let accesses: Vec<_> = code.iter().map(accesses).collect();
    let successors: Vec<_> = code.iter().enumerate().map(|(pc, i)| successors(pc, i)).collect();
    let mut live_in = vec![BTreeSet::<usize>::new(); code.len() + 1];
    let live_out = |live_in: &[BTreeSet<usize>], pc: usize| {
        let mut out = BTreeSet::new();
        for &target in &successors[pc] {
            out.extend(live_in[target].iter().copied());
        }
        out
    };
    let mut changed = true;
    while changed {
        changed = false;
        for pc in (0..code.len()).rev() {
            let (read, written) = &accesses[pc];
            let mut live = live_out(&live_in, pc);
            if let Some(target) = written {
                live.remove(target);
            }
            live.extend(read.iter().copied());
            if live != live_in[pc] {
                live_in[pc] = live;
                changed = true;
            }
        }
    }

    let mut neighbours = HashMap::<usize, BTreeSet<usize>>::new();
    let mut interfere = |first: usize, second: usize| {
        neighbours.entry(first).or_default().insert(second);
        neighbours.entry(second).or_default().insert(first);
    };
    let mut used = BTreeSet::new();
    for (pc, (read, written)) in accesses.iter().enumerate() {
        used.extend(read.iter().copied());
        if let &Some(target) = written {
            used.insert(target);
            for other in live_out(&live_in, pc) {
                if other != target {
                    interfere(target, other);
                }
            }
        }
    }
    // parameters, and registers read before any write (they must start at zero)
    let mut at_entry: BTreeSet<usize> = (0..n_params).collect();
    at_entry.extend(live_in[0].iter().copied());
    let at_entry: Vec<_> = at_entry.into_iter().collect();
    for (i, &first) in at_entry.iter().enumerate() {
        for &second in &at_entry[i + 1..] {
            interfere(first, second);
        }
    }

    let mut colour: HashMap<usize, usize> = (0..n_params).map(|r| (r, r)).collect();
    for register in used {
        if colour.contains_key(&register) {
            continue;
        }
        let taken: BTreeSet<usize> = neighbours
            .get(&register)
            .into_iter()
            .flatten()
            .filter_map(|other| colour.get(other).copied())
            .collect();
        let free = (0..).find(|c| !taken.contains(c)).unwrap();
        colour.insert(register, free);
    }

    for instruction in code.iter_mut() {
        let kinds = KINDS[instruction.0].as_bytes();
        for (kind, value) in [
            (kinds[0], &mut instruction.1),
            (kinds[1], &mut instruction.2),
            (kinds[2], &mut instruction.3),
        ] {
            if kind == b'r' {
                *value = colour[value];
            }
        }
    }
    colour.values().max().map_or(0, |c| c + 1)
}

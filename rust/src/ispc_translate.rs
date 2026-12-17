//! ISPC source for a program: the Rust twin of synbit/ispc_translate.py, which stays as the
//! independent reference (tests/test_ispc_rust.py asks for the same text from both, byte for
//! byte). ISPC wants real ifs and loops and wants to know which values are equal in all the
//! threads that run together ("uniform") and which are not ("varying"). Three steps:
//!
//!   tree      ifs and loops from the jumps (structure.rs)
//!   Values    one variable per independent use of a register, so that a register the
//!             compiler reused does not mix two values
//!   varying   which of those variables can differ between threads running together
//!
//! Safety: every array access and every jump back is checked. The jump budget is one counter
//! for the whole group, so it can run out before any single thread would; a raised fault flag
//! therefore only means "run again on the interpreter", which either reports the ordinary
//! fault or returns the right result (ispc.rs).
use crate::{structure, unpack, Program, KINDS, NAMES};
use std::collections::{BTreeSet, HashMap, HashSet};

/// ISPC would otherwise fuse a*b+c, which changes results.
pub const FLAGS: [&str; 3] = ["-O3", "--opt=disable-fma", "--woff"];

/// A program with more (instructions x registers) than this is left to the interpreter: the
/// analysis below keeps a set per register per instruction.
const MAX_STATE: usize = 1 << 19;

type Var = i64;

enum Node {
    Op(usize),
    Ret(usize),
    Break(usize),
    Continue(usize),
    If { pc: usize, then: Block, other: Block, target: usize, join: usize },
    Loop { start: usize, body: Block, end: usize },
}

/// A list of nodes with an identity of its own: variables are declared in the innermost block
/// that holds every use.
struct Block {
    id: usize,
    nodes: Vec<Node>,
}

impl Node {
    fn pc(&self) -> usize {
        match *self {
            Node::Op(pc) | Node::Ret(pc) | Node::Break(pc) | Node::Continue(pc) => pc,
            Node::If { pc, .. } => pc,
            Node::Loop { start, .. } => start,
        }
    }
}

fn name(word: u32) -> &'static str {
    NAMES[(word & 255) as usize]
}

fn writes_memory(name: &str) -> bool {
    matches!(name, "STORE" | "ATOMIC_ADD" | "ATOMIC_MIN" | "ATOMIC_MAX")
}

struct Tree {
    blocks: usize,
}

impl Tree {
    fn block(&mut self, nodes: Vec<Node>) -> Block {
        self.blocks += 1;
        Block { id: self.blocks, nodes }
    }
}

impl structure::Builder for Tree {
    type Item = Node;
    fn op(pc: usize) -> Node { Node::Op(pc) }
    fn ret(pc: usize) -> Node { Node::Ret(pc) }
    fn leave(pc: usize) -> Node { Node::Break(pc) }
    fn again(pc: usize) -> Node { Node::Continue(pc) }
    fn repeat(&mut self, start: usize, end: usize, body: Vec<Node>) -> Node {
        Node::Loop { start, end, body: self.block(body) }
    }
    fn branch(&mut self, pc: usize, target: usize, join: usize, then: Vec<Node>, other: Vec<Node>) -> Node {
        Node::If { pc, target, join, then: self.block(then), other: self.block(other) }
    }
}

/// Registers an instruction reads (a STORE, a jump test and a RET read their `d` too).
fn reads(word: u32) -> Vec<usize> {
    let (op, d, a, b) = unpack(word);
    let kinds = KINDS[op].as_bytes();
    let mut used: Vec<usize> = [(kinds[1], a), (kinds[2], b)].iter().filter(|(k, _)| *k == b'r').map(|&(_, v)| v).collect();
    if matches!(NAMES[op], "JZ" | "RET") || writes_memory(NAMES[op]) {
        used.push(d);
    }
    used
}

/// The register an instruction assigns.
fn writes(word: u32) -> Option<usize> {
    let (op, d, _, _) = unpack(word);
    (!matches!(NAMES[op], "NOP" | "JMP" | "JZ" | "RET") && !writes_memory(NAMES[op])).then_some(d)
}

/// Variables: definitions of one register that can reach a common use belong together.
struct Values<'a> {
    p: &'a Program,
    /// Per instruction and register, the definitions that can be the register's value there
    /// (the instruction's pc, or -1-r for the value register r starts with); None where no
    /// thread can get to.
    reach: Vec<Option<Vec<BTreeSet<Var>>>>,
    live: Vec<BTreeSet<usize>>,
    parent: HashMap<Var, Var>,
}

impl<'a> Values<'a> {
    fn new(p: &'a Program) -> Option<Values<'a>> {
        let size = p.code.len();
        let follow: Vec<Vec<usize>> = p
            .code
            .iter()
            .enumerate()
            .map(|(pc, &word)| match (name(word), structure::jump(word)) {
                ("RET", _) => vec![],
                ("JMP", Some((_, to))) => vec![to],
                ("JZ", Some((_, to))) => vec![pc + 1, to],
                _ => vec![pc + 1],
            })
            .collect();
        let mut reach: Vec<Option<Vec<BTreeSet<Var>>>> = vec![None; size];
        reach[0] = Some((0..p.n_regs).map(|r| BTreeSet::from([-1 - r as Var])).collect());
        let mut work = vec![0];
        // A register may have many possible definitions. Bound the analysis even
        // for a long sequence of conditional writes to the same register.
        let mut remaining = 2 * MAX_STATE;
        while let Some(pc) = work.pop() {
            let mut out = reach[pc].clone().expect("queued");
            remaining = remaining.checked_sub(out.iter().map(BTreeSet::len).sum())?;
            if let Some(d) = writes(p.code[pc]) {
                out[d] = BTreeSet::from([pc as Var]);
            }
            for &to in &follow[pc] {
                match &mut reach[to] {
                    slot @ None => {
                        *slot = Some(out.clone());
                        work.push(to);
                    }
                    Some(known) => {
                        let mut changed = false;
                        for (r, set) in out.iter().enumerate() {
                            if !set.is_subset(&known[r]) {
                                known[r].extend(set.iter().copied());
                                changed = true;
                            }
                        }
                        if changed {
                            work.push(to);
                        }
                    }
                }
            }
        }
        let mut live = vec![BTreeSet::new(); size + 1];
        loop {
            let mut changed = false;
            for pc in (0..size).rev() {
                let mut now: BTreeSet<usize> = follow[pc].iter().flat_map(|&to| live[to].iter().copied()).collect();
                if let Some(d) = writes(p.code[pc]) {
                    now.remove(&d);
                }
                now.extend(reads(p.code[pc]));
                if now != live[pc] {
                    live[pc] = now;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut values = Values { p, reach, live, parent: HashMap::new() };
        for (pc, &word) in p.code.iter().enumerate() {
            if let Some(at) = &values.reach[pc] {
                for r in reads(word) {
                    // Sorted, like synbit/ispc_translate.py: the name of a variable is the
                    // smallest definition that was joined first.
                    let mut found = at[r].iter().copied();
                    let first = found.next().expect("a register always has a definition");
                    let others: Vec<Var> = found.collect();
                    for other in others {
                        let (to, from) = (values.find(first), values.find(other));
                        values.parent.insert(from, to);
                    }
                }
            }
        }
        Some(values)
    }

    fn find(&self, mut d: Var) -> Var {
        while let Some(&up) = self.parent.get(&d) {
            if up == d {
                break;
            }
            d = up;
        }
        d
    }

    /// The variable that holds register `r` before instruction `pc`.
    fn read(&self, pc: usize, r: usize) -> Var {
        let at = self.reach[pc].as_ref().expect("reachable");
        self.find(*at[r].iter().next().expect("a register always has a definition"))
    }

    fn written(&self, pc: usize) -> Option<Var> {
        writes(self.p.code[pc]).map(|_| self.find(pc as Var))
    }

    /// Variables still needed at `pc`.
    fn alive(&self, pc: usize) -> BTreeSet<Var> {
        if pc >= self.p.code.len() || self.reach[pc].is_none() {
            return BTreeSet::new();
        }
        self.live[pc].iter().map(|&r| self.read(pc, r)).collect()
    }

    /// The tested register of the jump at `pc`.
    fn condition(&self, pc: usize) -> Var {
        self.read(pc, ((self.p.code[pc] >> 8) & 255) as usize)
    }
}

/// Without code no thread can get to (after an endless loop, say): its registers hold nothing.
fn reachable(nodes: Vec<Node>, values: &Values) -> Vec<Node> {
    let keep = |block: Block| Block { id: block.id, nodes: reachable(block.nodes, values) };
    nodes
        .into_iter()
        .filter(|node| values.reach[node.pc()].is_some())
        .map(|node| match node {
            Node::If { pc, then, other, target, join } => Node::If { pc, then: keep(then), other: keep(other), target, join },
            Node::Loop { start, body, end } => Node::Loop { start, body: keep(body), end },
            other => other,
        })
        .collect()
}

/// Variables that are not uniform (starts with the thread number, marks until nothing changes).
struct Marker<'a> {
    p: &'a Program,
    values: &'a Values<'a>,
    written: HashSet<usize>,
    varying: HashSet<Var>,
}

impl Marker<'_> {
    fn tested(&self, pc: usize) -> bool {
        name(self.p.code[pc]) == "JZ" && self.varying.contains(&self.values.condition(pc))
    }

    /// (some threads leave the loop or start the next round, some start the next round) while
    /// others go on.
    fn exits(&self, body: &[Node], split: bool) -> (bool, bool) {
        let (mut leaves, mut again) = (false, false);
        for node in body {
            match node {
                Node::Break(pc) if split || self.tested(*pc) => leaves = true,
                Node::Continue(pc) if split || self.tested(*pc) => again = true,
                Node::If { pc, then, other, .. } => {
                    for part in [then, other] {
                        let (a, b) = self.exits(&part.nodes, split || self.tested(*pc));
                        leaves |= a;
                        again |= b;
                    }
                }
                _ => {}
            }
        }
        // Threads that do not take a tested jump back may fall out at the end of the loop.
        (leaves || again, again)
    }

    /// `apart`: variables a thread that is not running here still needs unchanged.
    fn mark(&mut self, body: &[Node], apart: &BTreeSet<Var>) {
        for node in body {
            match node {
                Node::Op(pc) => {
                    let Some(d) = self.values.written(*pc) else { continue };
                    if self.varying.contains(&d) {
                        continue;
                    }
                    let word = self.p.code[*pc];
                    let (op, _, a, _) = unpack(word);
                    let own = reads(word).iter().any(|&r| self.varying.contains(&self.values.read(*pc, r)));
                    if own || apart.contains(&d) || (NAMES[op] == "LOAD" && self.written.contains(&a)) {
                        self.varying.insert(d);
                    }
                }
                Node::If { pc, then, other, target, join } => {
                    let split = self.tested(*pc);
                    let (mut inside, mut after) = (apart.clone(), apart.clone());
                    if split {
                        inside.extend(self.values.alive(*target));
                        inside.extend(self.values.alive(*join));
                        after.extend(self.values.alive(*join));
                    }
                    self.mark(&then.nodes, &inside);
                    self.mark(&other.nodes, &after);
                }
                Node::Loop { start, body, end } => {
                    let (leaves, again) = self.exits(&body.nodes, false);
                    let mut inside = apart.clone();
                    if leaves {
                        inside.extend(self.values.alive(*end));
                    }
                    if again {
                        inside.extend(self.values.alive(*start));
                    }
                    self.mark(&body.nodes, &inside);
                }
                _ => {}
            }
        }
    }
}

fn varying_variables(p: &Program, root: &Block, values: &Values) -> HashSet<Var> {
    let written = p.code.iter().filter(|&&w| writes_memory(name(w))).map(|&w| ((w >> 16) & 255) as usize).collect();
    let mut marker = Marker { p, values, written, varying: HashSet::from([values.find(-1)]) }; // the thread number
    let mut before = 0;
    while before != marker.varying.len() {
        before = marker.varying.len();
        marker.mark(&root.nodes, &BTreeSet::new());
    }
    marker.varying
}

/// Whether some jump can send threads of a gang different ways.
fn splits(p: &Program, nodes: &[Node], values: &Values, varying: &HashSet<Var>) -> bool {
    nodes.iter().any(|node| {
        let jumps = matches!(node, Node::If { .. } | Node::Break(_) | Node::Continue(_))
            && name(p.code[node.pc()]) == "JZ"
            && varying.contains(&values.condition(node.pc()));
        jumps
            || match node {
                Node::If { then, other, .. } => splits(p, &then.nodes, values, varying) || splits(p, &other.nodes, values, varying),
                Node::Loop { body, .. } => splits(p, &body.nodes, values, varying),
                _ => false,
            }
    })
}

/// The innermost block that holds every use of each variable ({block id: variables declared in
/// it}, in order of first use) and the variables that start with a register's value.
fn places(p: &Program, root: &Block, values: &Values) -> (HashMap<usize, Vec<Var>>, HashMap<Var, usize>) {
    struct Visit<'a> {
        p: &'a Program,
        values: &'a Values<'a>,
        homes: Vec<(Var, Vec<usize>)>,
        index: HashMap<Var, usize>,
        needed_at_start: HashMap<usize, BTreeSet<Var>>,
    }
    impl Visit<'_> {
        fn visit(&mut self, body: &Block, path: &[usize]) {
            let mut path = path.to_vec();
            path.push(body.id);
            for node in &body.nodes {
                if !matches!(node, Node::Loop { .. }) {
                    let pc = node.pc();
                    let mut touched: Vec<Var> = reads(self.p.code[pc]).into_iter().map(|r| self.values.read(pc, r)).collect();
                    if let Node::Op(_) = node {
                        touched.extend(self.values.written(pc));
                    }
                    for value in touched {
                        match self.index.get(&value) {
                            Some(&at) => {
                                let known = &mut self.homes[at].1;
                                let same = known.iter().zip(&path).take_while(|(a, b)| a == b).count();
                                known.truncate(same);
                            }
                            None => {
                                self.index.insert(value, self.homes.len());
                                self.homes.push((value, path.clone()));
                            }
                        }
                    }
                }
                match node {
                    Node::If { then, other, .. } => {
                        self.visit(then, &path);
                        self.visit(other, &path);
                    }
                    Node::Loop { start, body, .. } => {
                        self.needed_at_start.insert(body.id, self.values.alive(*start));
                        self.visit(body, &path);
                    }
                    _ => {}
                }
            }
        }
    }
    let mut visit = Visit { p, values, homes: vec![], index: HashMap::new(), needed_at_start: HashMap::new() };
    visit.visit(root, &[]);
    // A register that needs its starting value (the thread number, a scalar): the last one wins.
    let starts: HashMap<Var, usize> = (0..p.n_regs).map(|r| (values.find(-1 - r as Var), r)).collect();
    let mut places: HashMap<usize, Vec<Var>> = HashMap::new();
    for (value, mut path) in visit.homes {
        if starts.contains_key(&value) {
            path.truncate(1);
        }
        // Kept from one round of a loop to the next: lives outside that loop.
        let cut = path
            .iter()
            .position(|block| visit.needed_at_start.get(block).is_some_and(|set| set.contains(&value)))
            .unwrap_or(path.len());
        places.entry(path[cut - 1]).or_default().push(value);
    }
    (places, starts)
}

/// Variables that can hold something else than float results, copies of them and constants.
///
/// x86 leaves its own NaN in a float result, where every backend must show 0x7FFFFFFF. In the
/// other variables ("floats") that is put right only where the bits are looked at, not after
/// every operation (which took up to three quarters of the time of float loops).
fn not_floats(p: &Program, values: &Values) -> HashSet<Var> {
    // The thread number and the scalars are any bits; other registers start at 0.
    let mut found: HashSet<Var> = (0..=p.scalars.len()).map(|r| values.find(-1 - r as Var)).collect();
    let mut copies = vec![];
    for (pc, &word) in p.code.iter().enumerate() {
        let Some(to) = values.reach[pc].as_ref().and(values.written(pc)) else { continue };
        let (op, _, a, _) = unpack(word);
        match NAMES[op] {
            "MOV" => copies.push((to, values.read(pc, a))),
            "CONST" => {
                let c = p.consts[a];
                if c & 0x7FFF_FFFF > 0x7F80_0000 && c != 0x7FFF_FFFF {
                    // another NaN
                    found.insert(to);
                }
            }
            "FADD" | "FSUB" | "FMUL" | "FDIV" => {}
            _ => {
                found.insert(to);
            }
        }
    }
    let mut before = 0;
    while before != found.len() {
        before = found.len();
        for &(to, source) in &copies {
            if found.contains(&source) {
                found.insert(to);
            }
        }
    }
    found
}

// NaN results are recognised from their bits: ISPC 1.32 drops a `s != s` test in code where
// some threads of a gang are off (the last, partial gang), leaving x86's own NaN.
const PRELUDE: &str = r#"
typedef unsigned int32 u32;
#define HELPERS(Q) \
static inline Q float b2f(Q u32 v) { return floatbits(v); } \
static inline Q u32 f2b(Q float f) { return intbits(f); } \
static inline Q u32 idiv_floor(Q u32 a, Q u32 b) { \
  Q int32 x = (Q int32)a, y = (Q int32)b; \
  Q bool odd = y == 0 || y == -1; \
  Q int32 by = odd ? 1 : y; \
  Q int32 q = x / by; \
  Q int32 m = x - q * by; \
  q = q - ((m != 0 && (m < 0) != (by < 0)) ? 1 : 0); \
  return y == 0 ? 0 : y == -1 ? 0 - a : (Q u32)q; } \
static inline Q u32 imod_floor(Q u32 a, Q u32 b) { \
  Q int32 x = (Q int32)a, y = (Q int32)b; \
  Q bool odd = y == 0 || y == -1; \
  Q int32 by = odd ? 1 : y; \
  Q int32 m = x - (x / by) * by; \
  m = m + ((m != 0 && (m < 0) != (by < 0)) ? by : 0); \
  return odd ? 0 : (Q u32)m; } \
static inline Q u32 udiv_0(Q u32 a, Q u32 b) { Q u32 by = b == 0 ? 1 : b; return b == 0 ? 0 : a / by; } \
static inline Q u32 umod_0(Q u32 a, Q u32 b) { Q u32 by = b == 0 ? 1 : b; return b == 0 ? 0 : a % by; } \
static inline Q u32 f2i(Q float f) { \
  Q bool ok = f >= -2147483648.0f && f < 2147483648.0f; \
  Q float g = ok ? f : 0.0f; return (Q u32)(Q int32)g; } \
static inline Q u32 f2u(Q float f) { \
  Q bool ok = f >= 0.0f && f < 4294967296.0f; \
  Q float g = ok ? f : 0.0f; return (Q u32)g; } \
static inline Q u32 farith(Q float f) { \
  Q u32 r = intbits(f); return (r & 0x7FFFFFFF) > 0x7F800000 ? 0x7FFFFFFF : r; } \
static inline Q u32 fsqrt_c(Q u32 v) { \
  Q u32 r = intbits(sqrt(floatbits(v))); return (r & 0x7FFFFFFF) > 0x7F800000 ? 0x7FC00000 : r; } \
static inline Q u32 bit(Q bool v) { return v ? 1 : 0; } \
static inline Q u32 popc_c(Q u32 v) { return (Q u32)popcnt((Q int32)v); } \
static inline Q int32 byte_c(Q u32 v, uniform int k) { return ((Q int32)(v << (24 - k))) >> 24; } \
static inline Q u32 dp4a_c(Q u32 a, Q u32 b) { \
  return (Q u32)(byte_c(a, 0) * byte_c(b, 0) + byte_c(a, 8) * byte_c(b, 8) \
                 + byte_c(a, 16) * byte_c(b, 16) + byte_c(a, 24) * byte_c(b, 24)); }
HELPERS(uniform)
HELPERS(varying)
"#;

const THREAD: &str = "static inline void thread(varying u32 tid, const uniform u32 * uniform s, \
uniform u32 * uniform * uniform mem, const uniform u32 * uniform len, \
uniform u32 * uniform out, uniform int32 * uniform fault) {";

const SPAN: &str = "export uniform int32 span(uniform u32 first, uniform u32 end, const uniform u32 * uniform s,
    uniform u32 * uniform * uniform mem, const uniform u32 * uniform len, uniform u32 * uniform out) {
  uniform int32 fault = 0;
  foreach (t = first ... end) thread((u32)t, s, mem, len, out, &fault);
  return fault;
}";

/// These give the same result whichever NaN a float they read holds.
fn any_nan(name: &str) -> bool {
    matches!(name, "FADD" | "FSUB" | "FMUL" | "FDIV" | "FEQ" | "FNE" | "FLT" | "FLE" | "F2I" | "F2U" | "SQRT")
}

/// The expression of an instruction: {a} and {b} are its operands, {q} "uniform" or "varying".
fn expression(name: &str) -> Option<&'static str> {
    Some(match name {
        "MOV" => "{a}",
        "ADD" => "{a} + {b}",
        "SUB" => "{a} - {b}",
        "MUL" => "{a} * {b}",
        "IDIV" => "idiv_floor({a}, {b})",
        "IMOD" => "imod_floor({a}, {b})",
        "UDIV" => "udiv_0({a}, {b})",
        "UMOD" => "umod_0({a}, {b})",
        "FADD" => "b2f({a}) + b2f({b})",
        "FSUB" => "b2f({a}) - b2f({b})",
        "FMUL" => "b2f({a}) * b2f({b})",
        "FDIV" => "b2f({a}) / b2f({b})",
        "EQ" => "bit({a} == {b})",
        "NE" => "bit({a} != {b})",
        "ULT" => "bit({a} < {b})",
        "ULE" => "bit({a} <= {b})",
        "ILT" => "bit(({q} int32){a} < ({q} int32){b})",
        "ILE" => "bit(({q} int32){a} <= ({q} int32){b})",
        "FEQ" => "bit(b2f({a}) == b2f({b}))",
        "FNE" => "bit(b2f({a}) != b2f({b}))",
        "FLT" => "bit(b2f({a}) < b2f({b}))",
        "FLE" => "bit(b2f({a}) <= b2f({b}))",
        "AND" => "{a} & {b}",
        "OR" => "{a} | {b}",
        "XOR" => "{a} ^ {b}",
        "SHL" => "{a} << ({b} & 31)",
        "SHR" => "{a} >> ({b} & 31)",
        "SAR" => "({q} u32)(({q} int32){a} >> ({b} & 31))",
        "NOT" => "bit({a} == 0)",
        "FNEG" => "{a} ^ 0x80000000",
        "I2F" => "f2b(({q} float)({q} int32){a})",
        "U2F" => "f2b(({q} float){a})",
        "F2I" => "f2i(b2f({a}))",
        "F2U" => "f2u(b2f({a}))",
        "SQRT" => "fsqrt_c({a})",
        "POPC" => "popc_c({a})",
        "DP4A" => "dp4a_c({a}, {b})",
        _ => return None,
    })
}

// ISPC 1.32 goes wrong where values or conditions equal in all threads (uniform) meet threads
// leaving on their own: a `break` under such a condition ends the loop for the threads that did
// `continue`, a loop every thread has returned from never ends, and uniform variables still
// change after the last thread has left. So if the threads of a gang can ever take different
// ways, everything is written as differing between threads, which is ISPC's ordinary case.
// Only programs whose threads stay together share values, and there it is faster.
struct Emit<'a> {
    p: &'a Program,
    values: &'a Values<'a>,
    varying: HashSet<Var>,
    /// Some jump can split a gang: everything is varying.
    split: bool,
    not_floats: HashSet<Var>,
    places: HashMap<usize, Vec<Var>>,
    starts: HashMap<Var, usize>,
    lines: Vec<String>,
}

impl Emit<'_> {
    fn is_varying(&self, v: Var) -> bool {
        self.split || self.varying.contains(&v)
    }

    fn kind(&self, found: &[Var]) -> &'static str {
        if found.iter().any(|&v| self.is_varying(v)) {
            "varying"
        } else {
            "uniform"
        }
    }

    fn every(&self) -> &'static str {
        if self.split {
            "if (programIndex >= 0) "
        } else {
            ""
        }
    }

    fn name_of(v: Var) -> String {
        if v >= 0 {
            format!("v{v}")
        } else {
            format!("start{}", -1 - v)
        }
    }

    /// Variable `v` where its bits are looked at.
    fn bits(&self, v: Var) -> String {
        if self.not_floats.contains(&v) {
            Self::name_of(v)
        } else {
            format!("farith(b2f({}))", Self::name_of(v))
        }
    }

    fn condition(&self, pc: usize) -> String {
        let value = Self::name_of(self.values.condition(pc));
        if self.split {
            format!("(varying u32){value}")
        } else {
            value
        }
    }

    fn charge(&self, pad: &str) -> String {
        // `break`, not only a flag: ends the loop even when no thread is left running in it.
        // Stops at 0: this line also runs after every thread has left, and a budget that wrapped
        // round would let the threads still in the loop go on for billions of rounds.
        let cast = if self.split { "(varying u32)" } else { "" };
        format!("{pad}if ({cast}budget == 0) {{ *fault = 1; break; }}\n{pad}budget = budget == 0 ? 0 : budget - 1;")
    }

    /// The lines of the instruction at `pc`; None for one that cannot be translated.
    fn operation(&self, pc: usize, pad: &str) -> Option<Vec<String>> {
        let word = self.p.code[pc];
        let (op, d, a, b) = unpack(word);
        let which = NAMES[op];
        let kinds = KINDS[op].as_bytes();
        let written = self.values.written(pc);
        let to = written.map(Self::name_of).unwrap_or_default();
        if let Some(template) = expression(which) {
            let used: Vec<(&str, Var)> = [("{a}", kinds[1], a), ("{b}", kinds[2], b)]
                .into_iter()
                .filter(|&(_, kind, _)| kind == b'r')
                .map(|(key, _, r)| (key, self.values.read(pc, r)))
                .collect();
            // A copy from one float variable to another does not look at the bits.
            let keep = any_nan(which) || (which == "MOV" && !written.is_some_and(|w| self.not_floats.contains(&w)));
            let mut given: Vec<(&str, String)> =
                used.iter().map(|&(key, v)| (key, if keep { Self::name_of(v) } else { self.bits(v) })).collect();
            // Helpers are overloaded on uniform/varying; a mixed pair must be all varying.
            let mixed = used.iter().any(|&(_, v)| self.is_varying(v)) && used.iter().any(|&(_, v)| !self.is_varying(v));
            if mixed && matches!(which, "IDIV" | "IMOD" | "UDIV" | "UMOD") {
                for (_, text) in &mut given {
                    *text = format!("(varying u32){text}");
                }
            }
            let found: Vec<Var> = used.iter().map(|&(_, v)| v).collect();
            let mut text = template.replace("{q}", self.kind(&found));
            for (key, value) in &given {
                text = text.replace(key, value);
            }
            if matches!(which, "FADD" | "FSUB" | "FMUL" | "FDIV") {
                text = if written.is_some_and(|w| self.not_floats.contains(&w)) {
                    format!("farith({text})")
                } else {
                    format!("f2b({text})")
                };
            }
            return Some(vec![format!("{pad}{to} = {text};")]);
        }
        match which {
            "CONST" => return Some(vec![format!("{pad}{to} = {}u;", self.p.consts[a])]),
            "LEN" => return Some(vec![format!("{pad}{to} = len[{a}];")]),
            "LOAD" | "STORE" | "ATOMIC_ADD" | "ATOMIC_MIN" | "ATOMIC_MAX" => {}
            _ => return None,
        }
        let index = self.values.read(pc, b);
        // Signed: threads with consecutive indices are loaded as one vector from the first
        // lane's address, even a lane that skipped the load; its t - 1 == 0xFFFFFFFF must be -1.
        let i = self.bits(index);
        let cell = format!("mem[{a}][(int32){i}]");
        let outside =
            if self.is_varying(index) && !self.split { format!("any({i} >= len[{a}])") } else { format!("{i} >= len[{a}]") };
        if which == "LOAD" && !self.is_varying(index) {
            // No thread may be running here, with an index that means nothing.
            return Some(vec![format!(
                "{pad}if ({outside}) {{ if (lanemask() != 0) *fault = 1; {to} = 0; }} else {to} = {cell};"
            )]);
        }
        let mut lines = vec![format!("{pad}if ({outside}) {{ *fault = 1; return; }}")];
        if which == "LOAD" {
            lines.push(format!("{pad}{to} = {cell};"));
            return Some(lines);
        }
        let value = self.bits(self.values.read(pc, d));
        lines.push(match which {
            "STORE" => format!("{pad}{cell} = {value};"),
            // Threads that run together are independent (cpu.rs `independent`), so no two share a word.
            "ATOMIC_ADD" => format!("{pad}{cell} = {cell} + {value};"),
            _ => {
                let less = if which == "ATOMIC_MIN" { "<" } else { ">" };
                let cast = if self.p.arrays[a] == "i32" { "(int32)" } else { "" };
                format!("{pad}if ({cast}{value} {less} {cast}{cell}) {cell} = {value};")
            }
        });
        Some(lines)
    }

    fn block(&mut self, body: &Block, pad: &str) -> Option<()> {
        for value in self.places.get(&body.id).cloned().unwrap_or_default() {
            let shape = self.kind(&[value]);
            let declared = Self::name_of(value);
            match self.starts.get(&value) {
                None => self.lines.push(format!("{pad}{shape} u32 {declared};")),
                Some(&r) => {
                    let begin = if r == 0 {
                        "tid".to_string()
                    } else if r <= self.p.scalars.len() {
                        format!("s[{}]", r - 1)
                    } else {
                        "0".to_string()
                    };
                    self.lines.push(format!("{pad}{shape} u32 {declared} = {begin};"));
                }
            }
        }
        for node in &body.nodes {
            match node {
                Node::Op(pc) => {
                    let lines = self.operation(*pc, pad)?;
                    self.lines.extend(lines);
                }
                Node::Ret(pc) => {
                    let value = self.bits(self.values.condition(*pc));
                    self.lines.push(format!("{pad}out[tid] = {value};"));
                    self.lines.push(format!("{pad}return;"));
                }
                Node::Break(pc) | Node::Continue(pc) => {
                    let tested = name(self.p.code[*pc]) == "JZ";
                    let mut inner = pad.to_string();
                    if tested {
                        self.lines.push(format!("{pad}if ({} == 0) {{", self.condition(*pc)));
                        inner = format!("{pad}  ");
                    }
                    let is_break = matches!(node, Node::Break(_));
                    if !is_break {
                        let line = self.charge(&inner);
                        self.lines.push(line);
                    }
                    self.lines.push(format!("{inner}{}{};", self.every(), if is_break { "break" } else { "continue" }));
                    if tested {
                        self.lines.push(format!("{pad}}}"));
                    }
                }
                Node::If { pc, then, other, .. } => {
                    self.lines.push(format!("{pad}if ({} != 0) {{", self.condition(*pc)));
                    let deeper = format!("{pad}  ");
                    self.block(then, &deeper)?;
                    if !other.nodes.is_empty() {
                        self.lines.push(format!("{pad}}} else {{"));
                        self.block(other, &deeper)?;
                    }
                    self.lines.push(format!("{pad}}}"));
                }
                Node::Loop { body, .. } => {
                    if self.split {
                        // a varying condition: ends when no thread is left
                        self.lines.push(format!("{pad}while (programIndex >= 0) {{"));
                    } else {
                        // all threads may return inside: then stop going round
                        self.lines.push(format!("{pad}while (true) {{"));
                        self.lines.push(format!("{pad}  if (lanemask() == 0) break;"));
                    }
                    let deeper = format!("{pad}  ");
                    self.block(body, &deeper)?;
                    let ends_the_round = body.nodes.last().is_some_and(|last| {
                        matches!(last, Node::Ret(_) | Node::Break(_) | Node::Continue(_))
                            && name(self.p.code[last.pc()]) != "JZ"
                    });
                    if !ends_the_round {
                        // falls out of the loop's last conditional jump
                        self.lines.push(format!("{pad}  {}break;", self.every()));
                    }
                    self.lines.push(format!("{pad}}}"));
                }
            }
        }
        Some(())
    }
}

/// ISPC source with an exported `span`, called for a range of threads; None when the jumps do
/// not nest (or the program is too big to analyse): only the interpreter can run it.
/// The program must be verified.
pub fn translate(p: &Program) -> Option<String> {
    if p.code.len().saturating_mul(p.n_regs) > MAX_STATE {
        return None;
    }
    let mut tree = Tree { blocks: 0 };
    let nodes = structure::build(p, &mut tree)?;
    let values = Values::new(p)?;
    let root = tree.block(reachable(nodes, &values));
    let mut varying = varying_variables(p, &root, &values);
    let split = splits(p, &root.nodes, &values, &varying);
    if split {
        varying.clear();
    }
    let (places, starts) = places(p, &root, &values);
    let not_floats = not_floats(p, &values);
    let mut emit = Emit {
        p,
        values: &values,
        varying,
        split,
        not_floats,
        places,
        starts,
        lines: vec![PRELUDE.to_string(), THREAD.to_string(), format!("  uniform u32 budget = {}u;", p.budget)],
    };
    emit.block(&root, "  ")?;
    emit.lines.push("}".to_string());
    emit.lines.push(SPAN.to_string());
    Some(emit.lines.join("\n"))
}

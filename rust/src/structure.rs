//! Recovers ifs and loops from the jumps of a program, for backends that need
//! structured control flow. Only nested shapes are accepted (the ones the
//! compiler emits); anything else returns `None` and the backend keeps its
//! general jump dispatch.
use crate::{unpack, Program};

/// A program counter in a `Node` names the instruction it was built from.
pub enum Node {
    /// An instruction without control flow.
    Op(usize),
    Ret(usize),
    /// JMP or JZ leaving the innermost loop.
    Break(usize),
    /// JMP or JZ back to the start of the innermost loop.
    Continue(usize),
    /// JZ: `then` runs when the tested register is non-zero, `other` when zero.
    If { pc: usize, then: Vec<Node>, other: Vec<Node> },
    Loop(Vec<Node>),
}

/// Bounds the recursion here and the nesting handed to drivers (SPIR-V allows 1023).
const MAX_DEPTH: usize = 256;

fn jump(word: u32) -> Option<(usize, usize)> {
    let (op, _, a, b) = unpack(word);
    matches!(op, 39 | 40).then(|| (op, a | (b << 8)))
}

/// The program must already be verified.
pub fn structure(p: &Program) -> Option<Vec<Node>> {
    // ends[h]: one past the last jump back to h, or 0 when h starts no loop.
    let mut ends = vec![0; p.code.len()];
    for (pc, &word) in p.code.iter().enumerate() {
        if let Some((_, target)) = jump(word) {
            if target <= pc {
                ends[target] = pc + 1;
            }
        }
    }
    Walker { code: &p.code, ends }.region(0, p.code.len(), None, 0)
}

struct Walker<'a> {
    code: &'a [u32],
    ends: Vec<usize>,
}

impl Walker<'_> {
    /// Nodes for `code[pc..end]`, where reaching `end` leaves the construct.
    /// `enclosing` is the (start, exit) of the innermost loop. Instructions
    /// after a return or jump cannot be reached and are dropped.
    fn region(
        &self,
        mut pc: usize,
        end: usize,
        enclosing: Option<(usize, usize)>,
        depth: usize,
    ) -> Option<Vec<Node>> {
        if depth > MAX_DEPTH {
            return None;
        }
        let mut nodes = vec![];
        while pc < end {
            let loop_end = self.ends[pc];
            if loop_end != 0 && enclosing.map_or(true, |(start, _)| start != pc) {
                if loop_end > end {
                    return None;
                }
                let body = self.region(pc, loop_end, Some((pc, loop_end)), depth + 1)?;
                nodes.push(Node::Loop(body));
                pc = loop_end;
                continue;
            }
            let op = unpack(self.code[pc]).0;
            if op == 41 {
                nodes.push(Node::Ret(pc));
                return Some(nodes);
            }
            let Some((_, target)) = jump(self.code[pc]) else {
                if op != 0 {
                    nodes.push(Node::Op(pc));
                }
                pc += 1;
                continue;
            };
            let leaving = match enclosing {
                Some((_, exit)) if target == exit => Some(Node::Break(pc)),
                Some((start, _)) if target == start => Some(Node::Continue(pc)),
                _ => None,
            };
            if let Some(node) = leaving {
                nodes.push(node);
                if op == 39 {
                    return Some(nodes);
                }
                pc += 1;
                continue;
            }
            if target <= pc || target > end {
                return None;
            }
            if op == 39 {
                // Only a jump to the end of the construct needs no extra shape.
                return (target == end).then_some(nodes);
            }
            // `JZ other; then...; JMP join; other...; join:` is an if/else.
            let skip = target - 1;
            let join = (skip > pc)
                .then(|| jump(self.code[skip]))
                .flatten()
                .filter(|&(op, join)| {
                    op == 39
                        && join > target
                        && join <= end
                        && enclosing.map_or(true, |(_, exit)| join != exit)
                })
                .map(|(_, join)| join);
            let then_end = if join.is_some() { skip } else { target };
            let then = self.region(pc + 1, then_end, enclosing, depth + 1)?;
            let other = match join {
                Some(join) => self.region(target, join, enclosing, depth + 1)?,
                None => vec![],
            };
            nodes.push(Node::If { pc, then, other });
            pc = join.unwrap_or(target);
        }
        Some(nodes)
    }
}

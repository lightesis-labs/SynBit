//! Jump over a linear integer loop by squaring a matrix. The rules and the emitted
//! instructions are those of synbit/linear_loops.py, which explains them.
use super::{kind, list, Compiler, Operand};
use crate::Result;
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, HashSet};

const MAX_STATE: usize = 4;
const MIN_TRIPS: u32 = 32;
const TRIPS_PER_CELL: u32 = 16;

pub(super) struct Plan {
    counter: String,
    bound: Value,
    step: i64,
    strict: bool,
    state: Vec<String>,
}

type Depends = Option<BTreeSet<String>>;

pub(super) fn count_loops(v: &Value) -> usize {
    match v {
        Value::Object(fields) => {
            (kind(v) == "While") as usize + fields.values().map(count_loops).sum::<usize>()
        }
        Value::Array(items) => items.iter().map(count_loops).sum(),
        _ => 0,
    }
}

fn int_type(t: &str) -> bool {
    matches!(t, "i32" | "u32")
}

fn int_literal(v: &Value) -> Option<i128> {
    if kind(v) == "UnaryOp" && kind(&v["op"]) == "USub" {
        return int_literal(&v["operand"])?.checked_neg();
    }
    if kind(v) == "Constant" {
        return v["integer"].as_str()?.parse().ok();
    }
    None
}

/// (target, value) of a plain assignment to a name.
fn statement(s: &Value) -> Option<(String, Value)> {
    let (target, value) = match kind(s) {
        "Assign" if s["targets"].as_array()?.len() == 1 => (&s["targets"][0], s["value"].clone()),
        "AugAssign" => (
            &s["target"],
            json!({"_type":"BinOp", "left":s["target"], "op":s["op"], "right":s["value"]}),
        ),
        "AnnAssign"
            if !s["value"].is_null()
                && kind(&s["annotation"]) == "Name"
                && int_type(s["annotation"]["id"].as_str()?) =>
        {
            (&s["target"], s["value"].clone())
        }
        _ => return None,
    };
    (kind(target) == "Name").then_some((target["id"].as_str()?.to_string(), value))
}

fn int_call(v: &Value) -> bool {
    kind(v) == "Call"
        && kind(&v["func"]) == "Name"
        && int_type(v["func"]["id"].as_str().unwrap_or(""))
        && v["args"].as_array().is_some_and(|a| a.len() == 1)
        && v["keywords"].as_array().is_some_and(|k| k.is_empty())
}

/// Names an integer expression reads, left to right; false if it is not one we understand.
fn reads(v: &Value, out: &mut Vec<String>) -> bool {
    match kind(v) {
        "Constant" => v["integer"].is_string(),
        "Name" => {
            out.push(v["id"].as_str().unwrap_or("").into());
            true
        }
        "BinOp" => {
            matches!(
                kind(&v["op"]),
                "Add" | "Sub" | "Mult" | "FloorDiv" | "Mod" | "BitAnd" | "BitOr" | "BitXor"
                    | "LShift" | "RShift"
            ) && reads(&v["left"], out)
                && reads(&v["right"], out)
        }
        "UnaryOp" => kind(&v["op"]) == "USub" && reads(&v["operand"], out),
        "Call" => int_call(v) && reads(&v["args"][0], out),
        _ => false,
    }
}

/// The carried start values an expression depends on, or None if not linearly.
fn depends(v: &Value, dep: &HashMap<String, BTreeSet<String>>) -> Depends {
    match kind(v) {
        "Constant" => Some(BTreeSet::new()),
        "Name" => Some(dep.get(v["id"].as_str()?).cloned().unwrap_or_default()),
        "UnaryOp" => depends(&v["operand"], dep),
        "Call" => depends(&v["args"][0], dep),
        _ => {
            let mut a = depends(&v["left"], dep)?;
            let b = depends(&v["right"], dep)?;
            match kind(&v["op"]) {
                "Add" | "Sub" => {
                    a.extend(b);
                    Some(a)
                }
                "Mult" => (a.is_empty() || b.is_empty()).then(|| {
                    a.extend(b);
                    a
                }),
                "LShift" => b.is_empty().then_some(a), // x << s is x * 2^s
                _ => (a.is_empty() && b.is_empty()).then_some(a),
            }
        }
    }
}

fn counter_step(assignments: &[(String, Value)], counter: &str) -> Option<i128> {
    let mut values = assignments.iter().filter(|(t, _)| t == counter);
    let (_, value) = values.next()?;
    let sign = match kind(&value["op"]) {
        "Add" => 1,
        "Sub" => -1,
        _ => return None,
    };
    let own = kind(value) == "BinOp"
        && kind(&value["left"]) == "Name"
        && value["left"]["id"].as_str() == Some(counter);
    if values.next().is_some() || !own {
        return None;
    }
    int_literal(&value["right"])?.checked_mul(sign)
}

/// A plan for this `while`, or None. `types` maps the variables defined before it to their type.
pub(super) fn analyze(s: &Value, types: &HashMap<String, String>) -> Option<Plan> {
    let test = &s["test"];
    if kind(test) != "Compare"
        || test["ops"].as_array()?.len() != 1
        || kind(&test["left"]) != "Name"
    {
        return None;
    }
    let (strict, ascending) = match kind(&test["ops"][0]) {
        "Lt" => (true, true),
        "LtE" => (false, true),
        "Gt" => (true, false),
        "GtE" => (false, false),
        _ => return None,
    };
    let counter = test["left"]["id"].as_str()?;
    let bound = &test["comparators"][0];
    let mut assignments = Vec::new();
    for s in s["body"].as_array()? {
        if kind(s) != "Pass" {
            assignments.push(statement(s)?);
        }
    }
    let written: HashSet<&str> = assignments.iter().map(|(t, _)| t.as_str()).collect();
    let step = counter_step(&assignments, counter)?;
    let size = if ascending { step } else { step.checked_neg()? };
    if size <= 0 || size >= 1 << 31 {
        return None;
    }
    let fixed = kind(bound) == "Name" && !written.contains(bound["id"].as_str()?);
    if int_literal(bound).is_none() && !fixed {
        return None;
    }
    let int_variable = |name: &str| types.get(name).is_some_and(|t| int_type(t));
    let mut carried: Vec<String> = Vec::new(); // read before written in a round
    let mut done = HashSet::new();
    for (target, value) in &assignments {
        let mut names = Vec::new();
        if !reads(value, &mut names) {
            return None;
        }
        for name in names {
            let inside = written.contains(name.as_str());
            if !inside && !int_variable(&name) {
                return None;
            }
            if inside && !done.contains(&name) && !carried.contains(&name) {
                carried.push(name);
            }
        }
        done.insert(target.clone());
    }
    if !carried.iter().all(|n| int_variable(n))
        || written.iter().any(|n| types.get(*n).is_some_and(|t| !int_type(t)))
    {
        return None;
    }
    let mut dep: HashMap<String, BTreeSet<String>> = carried
        .iter()
        .map(|n| (n.clone(), BTreeSet::from([n.clone()])))
        .collect();
    for (target, value) in &assignments {
        let found = depends(value, &dep)?;
        dep.insert(target.clone(), found);
    }
    let needs_counter = carried
        .iter()
        .any(|n| n != counter && dep[n].contains(counter));
    let state: Vec<String> = carried
        .into_iter()
        .filter(|n| needs_counter || n != counter)
        .collect();
    (state.len() <= MAX_STATE).then(|| Plan {
        counter: counter.into(),
        bound: bound.clone(),
        step: step as i64,
        strict,
        state,
    })
}

impl Compiler {
    fn new_op(&mut self, op: &str, a: Operand, b: Operand) -> Result<Operand> {
        let r = self.reg()?;
        self.emit(op, r, a, b);
        Ok(r)
    }

    fn mov(&mut self, d: Operand, a: Operand) {
        self.emit("MOV", d, a, Operand::Reg(0));
    }

    fn jz(&mut self, condition: Operand) -> usize {
        self.emit("JZ", condition, Operand::Reg(0), Operand::Reg(0))
    }

    fn jmp(&mut self) -> usize {
        let z = Operand::Reg(0);
        self.emit("JMP", z, z, z)
    }

    /// rows * v + shift
    fn affine(
        &mut self,
        rows: &[Vec<Operand>],
        v: &[Operand],
        shift: &[Operand],
    ) -> Result<Vec<Operand>> {
        let mut out = Vec::new();
        for (row, &start) in rows.iter().zip(shift) {
            let total = self.new_op("MOV", start, Operand::Reg(0))?;
            for (&cell, &value) in row.iter().zip(v) {
                let product = self.new_op("MUL", cell, value)?;
                self.emit("ADD", total, total, product);
            }
            out.push(total);
        }
        Ok(out)
    }

    /// Guard and jump, before the plain loop. Returns the branch into that loop and the jump past it.
    pub(super) fn jump_over_loop(&mut self, s: &Value, plan: &Plan) -> Result<(usize, usize)> {
        let none = Operand::Reg(0);
        let n = plan.state.len();
        let body = list(s, "body")?;
        // every condition is 0 or 1 and cannot fault: one branch keeps the control flow an if / else
        let (mut ok, _) = self.expr(&s["test"], None)?;
        let (i, t) = self.vars[&plan.counter].clone();
        let (bound, _) = self.expr(&plan.bound, Some(&t))?;
        let size = plan.step.unsigned_abs() as u32;
        let ascending = plan.step > 0;
        let signed = t == "i32";
        let at_most = if signed { "ILE" } else { "ULE" };
        // the counter's last value must not overflow
        let room = if plan.strict { size - 1 } else { size };
        let distance = if ascending {
            let top = if signed { i32::MAX as u32 } else { u32::MAX };
            let limit = self.constant(top.wrapping_sub(room));
            let fits = self.new_op(at_most, bound, limit)?;
            ok = self.new_op("AND", ok, fits)?;
            self.new_op("SUB", bound, i)?
        } else {
            let bottom = if signed { i32::MIN as u32 } else { 0 };
            let limit = self.constant(bottom.wrapping_add(room));
            let fits = self.new_op(at_most, limit, bound)?;
            ok = self.new_op("AND", ok, fits)?;
            self.new_op("SUB", i, bound)?
        };
        let stride = self.constant(size);
        let one = self.constant(1);
        let whole = self.new_op("UDIV", distance, stride)?;
        let trips = if plan.strict {
            let rest = self.new_op("UMOD", distance, stride)?;
            let zero = self.constant(0);
            let partial = self.new_op("NE", rest, zero)?;
            self.new_op("ADD", whole, partial)?
        } else {
            self.new_op("ADD", whole, one)?
        };
        let least = self.constant(MIN_TRIPS.max(TRIPS_PER_CELL * (n * n) as u32));
        let long = self.new_op("ULT", least, trips)?;
        ok = self.new_op("AND", ok, long)?;
        let budget = self.constant(self.budget);
        let safe = self.new_op("ULE", trips, budget)?;
        ok = self.new_op("AND", ok, safe)?;
        let slow = self.jz(ok);

        let rounds = self.new_op("SUB", trips, one)?; // the last round runs as written
        let zero = self.constant(0);
        let unit = self.constant(1);
        let registers: Vec<Operand> = plan.state.iter().map(|name| self.vars[name].0).collect();
        let mut start = Vec::new();
        for &r in &registers {
            start.push(self.new_op("MOV", r, none)?);
        }
        let first = if plan.state.contains(&plan.counter) {
            None
        } else {
            Some(self.new_op("MOV", i, none)?)
        };
        let mut probes = Vec::new();
        for probe in 0..=n {
            for (j, &r) in registers.iter().enumerate() {
                self.mov(r, if probe == j + 1 { unit } else { zero });
            }
            self.block(body)?;
            let mut out = Vec::new();
            for &r in &registers {
                out.push(self.new_op("MOV", r, none)?);
            }
            probes.push(out);
        }
        let constant = probes[0].clone();
        let mut matrix = Vec::new();
        for row in 0..n {
            let mut cells = Vec::new();
            for col in 0..n {
                cells.push(self.new_op("SUB", probes[col + 1][row], constant[row])?);
            }
            matrix.push(cells);
        }
        let mut vector = Vec::new();
        for &r in &start {
            vector.push(self.new_op("MOV", r, none)?);
        }
        if n > 0 {
            let e = self.new_op("MOV", rounds, none)?;
            let top = self.code.len();
            let empty = self.constant(0);
            let more = self.new_op("NE", e, empty)?;
            let leave = self.jz(more);
            let odd = self.new_op("AND", e, one)?;
            let even = self.jz(odd);
            let applied = self.affine(&matrix, &vector, &constant)?;
            for (&r, &value) in vector.iter().zip(&applied) {
                self.mov(r, value);
            }
            self.patch(even, self.code.len());
            let mut columns = Vec::new();
            for col in 0..n {
                let column: Vec<Operand> = matrix.iter().map(|row| row[col]).collect();
                let nothing = self.constant(0);
                columns.push(self.affine(&matrix, &column, &vec![nothing; n])?);
            }
            let shifted = self.affine(&matrix, &constant, &constant)?;
            for row in 0..n {
                for col in 0..n {
                    self.mov(matrix[row][col], columns[col][row]);
                }
                self.mov(constant[row], shifted[row]);
            }
            self.emit("SHR", e, e, one);
            let back = self.jmp();
            self.patch(back, top);
            self.patch(leave, self.code.len());
        }
        for (&r, &value) in registers.iter().zip(&vector) {
            self.mov(r, value);
        }
        if let Some(first) = first {
            let step = self.constant(plan.step as u32);
            let advance = self.new_op("MUL", rounds, step)?;
            self.emit("ADD", i, first, advance);
        }
        self.block(body)?;
        Ok((slow, self.jmp()))
    }
}

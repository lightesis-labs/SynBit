//! Lower a structured Python AST into SynBit words. Python only parses source;
//! type checking, allocation, control flow and instruction emission live here.
use crate::{registers, verify, Program, Result, LEGACY_REGS, MAX_REGS, MAX_SHARED, MAX_SHARED_WORDS, NAMES};
use serde_json::Value;
use std::collections::HashMap;

mod linear_loops;

/// Over a program limit; a smaller translation of the same source may still fit.
const TOO_MANY_CONSTANTS: &str = "kernel has too many constants";
const TOO_MANY_REGISTERS: &str = "kernel needs too many registers";

fn kind(v: &Value) -> &str {
    v["_type"].as_str().unwrap_or("")
}
fn text<'a>(v: &'a Value, key: &str) -> Result<&'a str> {
    v[key].as_str().ok_or_else(|| format!("missing {key}"))
}
fn list<'a>(v: &'a Value, key: &str) -> Result<&'a Vec<Value>> {
    v[key].as_array().ok_or_else(|| format!("missing {key}"))
}
/// Rounds a literal to f32; finite literals must stay finite, as in the Python reference.
fn f32_bits(number: f64) -> Result<u32> {
    let value = number as f32;
    if number.is_finite() && !value.is_finite() {
        return Err("literal exceeds f32 range".into());
    }
    Ok(value.to_bits())
}
fn ann(v: &Value) -> Result<String> {
    match kind(v) {
        "Name" => Ok(text(v, "id")?.into()),
        "Constant" if v.get("value") == Some(&Value::Null) => Ok("none".into()),
        "Constant" => Ok(text(v, "value")?.into()),
        "" if v.is_null() => Ok("none".into()),
        _ => Err("unsupported annotation".into()),
    }
}
fn line_of(v: &Value) -> Option<u64> {
    v["lineno"].as_u64()
}
fn at_line(line: Option<u64>, msg: String) -> String {
    match line {
        Some(l) if !msg.starts_with("line ") => format!("line {l}: {msg}"),
        _ => msg,
    }
}
fn scalar(t: &str) -> bool {
    matches!(t, "i32" | "u32" | "f32")
}
/// Same text as synbit/compiler.py `mismatch`.
fn mismatch(ta: &str, tb: &str) -> String {
    let mut text = format!("type mismatch {ta} / {tb} (convert with i32(), u32(), f32()");
    if matches!((ta, tb), ("i32", "u32") | ("u32", "i32")) {
        text.push_str("; a variable first given a plain integer is i32: start it with `x: u32 = 0`");
    }
    text.push(')');
    text
}
#[derive(Clone, Copy)]
enum Operand {
    Reg(usize),
    Const(usize),
}
#[derive(Clone)]
struct Instruction {
    op: usize,
    d: Operand,
    a: Operand,
    b: Operand,
}
type Typed = (Operand, String);
#[derive(Default)]
struct Loop {
    continues: Vec<usize>,
    breaks: Vec<usize>,
}
struct Compiler {
    code: Vec<Instruction>,
    consts: Vec<u32>,
    vars: HashMap<String, Typed>,
    arrays: Vec<(String, String)>,
    /// Shared arrays declared with `shared(n)`: name, element type, words.
    shared: Vec<(String, String, u32)>,
    scalars: Vec<String>,
    scalar_names: Vec<String>,
    locals: HashMap<String, Operand>,
    loops: Vec<Loop>,
    next: usize,
    max: usize,
    returns: String,
    line: Option<u64>,
    budget: u32,
    /// Whether a linear loop may be jumped over (see compiler/linear_loops.rs).
    jump: bool,
}
impl Compiler {
    fn with_line<T>(&mut self, v: &Value, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let prev = self.line;
        if let Some(l) = line_of(v) {
            self.line = Some(l);
        }
        let res = f(self);
        if res.is_ok() {
            self.line = prev;
        }
        res
    }
    /// Registers are unlimited here; the finished program is fitted into MAX_REGS.
    fn reg(&mut self) -> Result<Operand> {
        let r = self.next;
        self.next += 1;
        self.max = self.max.max(self.next);
        Ok(Operand::Reg(r))
    }
    fn emit(&mut self, op: &str, d: Operand, a: Operand, b: Operand) -> usize {
        let at = self.code.len();
        self.code.push(Instruction {
            op: NAMES.iter().position(|s| *s == op).unwrap(),
            d,
            a,
            b,
        });
        at
    }
    fn patch(&mut self, at: usize, target: usize) {
        self.code[at].a = Operand::Reg(target & 255);
        self.code[at].b = Operand::Reg(target >> 8);
    }
    fn constant(&mut self, bits: u32) -> Operand {
        let index = self
            .consts
            .iter()
            .position(|b| *b == bits)
            .unwrap_or_else(|| {
                self.consts.push(bits);
                self.consts.len() - 1
            });
        Operand::Const(index)
    }
    fn unary(&mut self, op: &str, value: Operand) -> Result<Operand> {
        let r = self.reg()?;
        self.emit(op, r, value, Operand::Reg(0));
        Ok(r)
    }
    fn array(&self, v: &Value) -> Result<(usize, String)> {
        if kind(v) != "Name" {
            return Err("expected an array parameter".into());
        }
        let name = text(v, "id")?;
        self.arrays
            .iter()
            .enumerate()
            .find(|(_, (n, _))| n == name)
            .map(|(i, (_, t))| (i, t.clone()))
            .ok_or("expected an array parameter".into())
    }
    /// (is shared, slot, element type): a shared array or an array parameter.
    fn any_array(&self, v: &Value) -> Result<(bool, usize, String)> {
        if kind(v) == "Name" {
            let name = text(v, "id")?;
            if let Some(i) = self.shared.iter().position(|(n, _, _)| n == name) {
                return Ok((true, i, self.shared[i].1.clone()));
            }
        }
        let (slot, t) = self.array(v)?;
        Ok((false, slot, t))
    }
    fn declare_shared(&mut self, s: &Value) -> Result<()> {
        let name = text(&s["target"], "id")?.to_string();
        let t = ann(&s["annotation"])?;
        let call = &s["value"];
        if !matches!(t.as_str(), "i32s" | "u32s" | "f32s") {
            return Err("a shared array is annotated i32s, u32s or f32s, as in `tile: f32s = shared(256)`".into());
        }
        let args = list(call, "args")?;
        if args.len() != 1
            || !list(call, "keywords")?.is_empty()
            || kind(&args[0]) != "Constant"
            || args[0]["integer"].is_null()
        {
            return Err("shared() takes one integer literal: the number of elements".into());
        }
        if self.vars.contains_key(&name)
            || self.arrays.iter().any(|(n, _)| *n == name)
            || self.shared.iter().any(|(n, _, _)| *n == name)
        {
            return Err(format!("{name} is already defined"));
        }
        let words: u32 = text(&args[0], "integer")?.parse().map_err(|_| "bad shared size")?;
        let used: u32 = self.shared.iter().map(|(_, _, w)| *w).sum();
        if words < 1 || words > MAX_SHARED_WORDS - used || self.shared.len() >= MAX_SHARED {
            return Err(format!(
                "shared memory holds at most {MAX_SHARED} arrays and {MAX_SHARED_WORDS} elements in total"
            ));
        }
        self.shared.push((name, t[..3].into(), words));
        Ok(())
    }
    /// The register of an i32 or u32 argument that `function` reads as a bit pattern.
    fn bits(&mut self, node: &Value, function: &str) -> Result<Operand> {
        let (value, t) = self.expr(node, Some("i32"))?;
        if t == "f32" {
            return Err(format!("{function}() takes integers"));
        }
        Ok(value)
    }
    fn operands(
        &mut self,
        left: &Value,
        right: &Value,
        want: Option<&str>,
    ) -> Result<(Operand, Operand, String)> {
        let (mut a, mut ta) = self.expr(left, want)?;
        let (b, mut tb) = self.expr(right, if ta == "int-literal" { want } else { Some(&ta) })?;
        if ta == "int-literal" && tb != "int-literal" {
            (a, ta) = self.expr(left, Some(&tb))?;
        }
        if ta == "int-literal" {
            ta = "i32".into();
            tb = ta.clone();
        }
        if ta != tb {
            return Err(mismatch(&ta, &tb));
        }
        Ok((a, b, ta))
    }
    /// The result has the type of the value shifted; the count may be any integer.
    fn shift_operands(
        &mut self,
        left: &Value,
        right: &Value,
        want: Option<&str>,
    ) -> Result<(Operand, Operand, String)> {
        let (mut a, mut ta) = self.expr(left, want)?;
        let (b, mut tb) = self.expr(right, None)?;
        if tb == "int-literal" {
            tb = "i32".into();
        }
        if ta == "int-literal" {
            (a, ta) = self.expr(left, Some(&tb))?; // `1 << k`: the literal takes the count's type
        }
        if ta != tb && (ta == "f32" || tb == "f32") {
            return Err(mismatch(&ta, &tb));
        }
        Ok((a, b, ta))
    }
    /// `a if c else b`: only the chosen side runs; both sides have one type.
    fn conditional(&mut self, v: &Value, want: Option<&str>) -> Result<Typed> {
        let z = Operand::Reg(0);
        let (cond, _) = self.expr(&v["test"], None)?;
        let out = self.reg()?;
        let skip = self.emit("JZ", cond, z, z);
        let (a, mut ta) = self.expr(&v["body"], want)?;
        let first = self.emit("MOV", out, a, z);
        let end = self.emit("JMP", z, z, z);
        self.patch(skip, self.code.len());
        let wanted = if ta == "int-literal" {
            want.map(String::from)
        } else {
            Some(ta.clone())
        };
        let (b, mut tb) = self.expr(&v["orelse"], wanted.as_deref())?;
        if ta == "int-literal" && tb != "int-literal" {
            // the literal takes the other side's type
            let (literal, t) = self.expr(&v["body"], Some(&tb))?;
            self.code[first].a = literal;
            ta = t;
        } else if ta == "int-literal" {
            ta = "i32".into();
            tb = ta.clone();
        }
        if ta != tb {
            return Err(mismatch(&ta, &tb));
        }
        self.emit("MOV", out, b, z);
        self.patch(end, self.code.len());
        Ok((out, ta))
    }
    fn binary(
        &mut self,
        op: &str,
        left: &Value,
        right: &Value,
        want: Option<&str>,
    ) -> Result<Typed> {
        let (a, b, t) = if matches!(op, "LShift" | "RShift") {
            self.shift_operands(left, right, want)?
        } else {
            self.operands(left, right, want)?
        };
        let instruction = if t == "f32" {
            match op {
                "Add" => "FADD",
                "Sub" => "FSUB",
                "Mult" => "FMUL",
                "Div" => "FDIV",
                _ => return Err(format!("operator {op} not supported for {t}")),
            }
        } else {
            match op {
                "Add" => "ADD",
                "Sub" => "SUB",
                "Mult" => "MUL",
                "FloorDiv" => {
                    if t == "i32" {
                        "IDIV"
                    } else {
                        "UDIV"
                    }
                }
                "Mod" => {
                    if t == "i32" {
                        "IMOD"
                    } else {
                        "UMOD"
                    }
                }
                "BitAnd" => "AND",
                "BitOr" => "OR",
                "BitXor" => "XOR",
                "LShift" => "SHL",
                "RShift" => {
                    if t == "i32" {
                        "SAR"
                    } else {
                        "SHR"
                    }
                }
                _ => return Err(format!("operator {op} not supported for {t}")),
            }
        };
        let r = self.reg()?;
        self.emit(instruction, r, a, b);
        Ok((r, t))
    }
    fn expr(&mut self, v: &Value, want: Option<&str>) -> Result<Typed> {
        self.with_line(v, |this| this.expr_inner(v, want))
    }
    fn expr_inner(&mut self, v: &Value, want: Option<&str>) -> Result<Typed> {
        let zero = Operand::Reg(0);
        match kind(v) {
            "Constant" => {
                if let Some(integer) = v["integer"].as_str() {
                    let t = want.filter(|s| scalar(s)).unwrap_or("int-literal");
                    let digits = integer.strip_prefix('-').unwrap_or(integer);
                    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                        return Err("bad integer literal".into());
                    }
                    let bits = if t == "f32" {
                        f32_bits(integer.parse::<f64>().map_err(|_| "bad integer literal")?)?
                    } else {
                        let value = digits.bytes().fold(0u32, |n, b| {
                            n.wrapping_mul(10).wrapping_add((b - b'0') as u32)
                        });
                        if integer.starts_with('-') {
                            0u32.wrapping_sub(value)
                        } else {
                            value
                        }
                    };
                    return Ok((self.constant(bits), t.into()));
                }
                if let Some(bits) = v["float_bits"].as_str() {
                    let bits = bits.parse::<u64>().map_err(|_| "bad float literal")?;
                    let bits = f32_bits(f64::from_bits(bits))?;
                    return Ok((self.constant(bits), "f32".into()));
                }
                let val = &v["value"];
                if val.is_f64() {
                    let bits = f32_bits(val.as_f64().unwrap())?;
                    return Ok((self.constant(bits), "f32".into()));
                }
                if val.is_boolean() || val.is_i64() || val.is_u64() {
                    let t = want.filter(|s| scalar(s)).unwrap_or("int-literal");
                    let value = if let Some(b) = val.as_bool() {
                        b as u32 as f64
                    } else {
                        val.as_f64().unwrap()
                    };
                    // Integer values are reduced in integer arithmetic, without a lossy float round trip.
                    let operand = if t == "f32" {
                        self.constant(f32_bits(value)?)
                    } else if let Some(n) = val.as_i64() {
                        self.constant(n as u32)
                    } else if let Some(n) = val.as_u64() {
                        self.constant(n as u32)
                    } else {
                        self.constant(value as u32)
                    };
                    return Ok((operand, t.into()));
                }
                Err("unsupported constant".into())
            }
            "Name" => self
                .vars
                .get(text(v, "id")?)
                .cloned()
                .ok_or_else(|| format!("unknown variable {}", v["id"])),
            "BinOp" => self.binary(kind(&v["op"]), &v["left"], &v["right"], want),
            "IfExp" => self.conditional(v, want),
            "UnaryOp" => {
                let op = kind(&v["op"]);
                if op == "USub" && kind(&v["operand"]) == "Constant" {
                    let mut constant = v["operand"].clone();
                    if let Some(integer) = constant["integer"].as_str() {
                        constant["integer"] =
                            Value::from(if let Some(positive) = integer.strip_prefix('-') {
                                positive.to_string()
                            } else {
                                format!("-{integer}")
                            });
                        return self.expr(&constant, want);
                    }
                    if let Some(bits) = constant["float_bits"].as_str() {
                        let bits = bits.parse::<u64>().map_err(|_| "bad float literal")?;
                        constant["float_bits"] = Value::from((bits ^ (1u64 << 63)).to_string());
                        return self.expr(&constant, want);
                    }
                    let number = &constant["value"];
                    constant["value"] =
                        if let Some(n) = number.as_i64().and_then(|n| n.checked_neg()) {
                            Value::from(n)
                        } else if number.as_u64().is_some_and(|n| n == 1u64 << 63) {
                            Value::from(i64::MIN)
                        } else {
                            Value::from(-number.as_f64().ok_or("unsupported negative literal")?)
                        };
                    return self.expr(&constant, want);
                }
                let (a, t) = self.expr(&v["operand"], if op == "Not" { None } else { want })?;
                if op == "Not" {
                    return Ok((self.unary("NOT", a)?, "i32".into()));
                }
                if op == "USub" {
                    if t == "f32" {
                        return Ok((self.unary("FNEG", a)?, t));
                    }
                    let r = self.reg()?;
                    let z = self.constant(0);
                    self.emit("SUB", r, z, a);
                    return Ok((r, t));
                }
                Err("unsupported unary operator".into())
            }
            "Compare" => {
                let ops = list(v, "ops")?;
                let values = list(v, "comparators")?;
                if ops.len() != 1 || values.len() != 1 {
                    return Err("chained comparisons are not supported".into());
                }
                let (mut a, mut b, t) = self.operands(&v["left"], &values[0], None)?;
                let mut op = kind(&ops[0]);
                if matches!(op, "Gt" | "GtE") {
                    std::mem::swap(&mut a, &mut b);
                    op = if op == "Gt" { "Lt" } else { "LtE" };
                }
                let ins = match (op, t.as_str()) {
                    ("Eq", "f32") => "FEQ",
                    ("NotEq", "f32") => "FNE",
                    ("Eq", _) => "EQ",
                    ("NotEq", _) => "NE",
                    ("Lt", "i32") => "ILT",
                    ("LtE", "i32") => "ILE",
                    ("Lt", "u32") => "ULT",
                    ("LtE", "u32") => "ULE",
                    ("Lt", "f32") => "FLT",
                    ("LtE", "f32") => "FLE",
                    _ => return Err("unsupported comparison".into()),
                };
                let r = self.reg()?;
                self.emit(ins, r, a, b);
                Ok((r, "i32".into()))
            }
            "BoolOp" => {
                let values = list(v, "values")?;
                if values.is_empty() {
                    return Err("empty boolean operation".into());
                }
                let out = self.reg()?;
                let mut ends = vec![];
                for (i, value) in values.iter().enumerate() {
                    let (r, _) = self.expr(value, None)?;
                    let truth = self.unary("NOT", r)?;
                    self.emit("NOT", out, truth, zero);
                    if i + 1 < values.len() {
                        let cond = if kind(&v["op"]) == "And" {
                            out
                        } else {
                            self.unary("NOT", out)?
                        };
                        ends.push(self.emit("JZ", cond, zero, zero));
                    }
                }
                for at in ends {
                    self.patch(at, self.code.len());
                }
                Ok((out, "i32".into()))
            }
            "Subscript" => {
                let (shared, slot, t) = self.any_array(&v["value"])?;
                let (idx, ti) = self.expr(&v["slice"], Some("i32"))?;
                if shared && ti == "f32" {
                    return Err("shared array index must be an integer".into());
                }
                let r = self.reg()?;
                self.emit(if shared { "SLOAD" } else { "LOAD" }, r, Operand::Reg(slot), idx);
                Ok((r, t))
            }
            "Call"
                if kind(&v["func"]) == "Name"
                    && v["func"]["id"] == "dot4"
                    && list(v, "args")?.len() == 2
                    && list(v, "keywords")?.is_empty() =>
            {
                let a = self.bits(&v["args"][0], "dot4")?;
                let b = self.bits(&v["args"][1], "dot4")?;
                let r = self.reg()?;
                self.emit("DP4A", r, a, b);
                Ok((r, "i32".into()))
            }
            "Call"
                if kind(&v["func"]) == "Name"
                    && list(v, "args")?.len() == 1
                    && list(v, "keywords")?.is_empty() =>
            {
                let name = text(&v["func"], "id")?;
                let arg = &v["args"][0];
                if name == "len" {
                    let (shared, slot, _) = self.any_array(arg)?;
                    if shared {
                        let words = self.shared[slot].2;
                        return Ok((self.constant(words), "i32".into()));
                    }
                    let r = self.reg()?;
                    self.emit("LEN", r, Operand::Reg(slot), zero);
                    return Ok((r, "i32".into()));
                }
                if name == "popcount" {
                    let a = self.bits(arg, name)?;
                    return Ok((self.unary("POPC", a)?, "i32".into()));
                }
                if name == "sqrt" {
                    // Hardware-free, correctly rounded square root (opcode 45, bitmap v4).
                    let (a, t) = self.expr(arg, Some("f32"))?;
                    let a = match t.as_str() {
                        "f32" => a,
                        "u32" => self.unary("U2F", a)?,
                        _ => self.unary("I2F", a)?,
                    };
                    return Ok((self.unary("SQRT", a)?, "f32".into()));
                }
                if scalar(name) {
                    let (a, mut t) = self.expr(arg, None)?;
                    if t == "int-literal" {
                        t = "i32".into();
                    }
                    let r = if t == name {
                        a
                    } else if name == "f32" {
                        self.unary(if t == "i32" { "I2F" } else { "U2F" }, a)?
                    } else if t == "f32" {
                        self.unary(if name == "i32" { "F2I" } else { "F2U" }, a)?
                    } else {
                        a
                    };
                    return Ok((r, name.into()));
                }
                Err("unsupported call".into())
            }
            _ => Err(format!("unsupported expression: {}", kind(v))),
        }
    }
    fn store(&mut self, op: &str, array: &Value, index: &Value, value: &Value) -> Result<()> {
        let (shared, slot, t) = self.any_array(array)?;
        let op = if shared {
            if op != "STORE" {
                return Err("atomics on shared arrays are not supported".into());
            }
            "SSTORE"
        } else {
            op
        };
        let (idx, ti) = self.expr(index, Some("i32"))?;
        if shared && ti == "f32" {
            return Err("shared array index must be an integer".into());
        }
        if op != "STORE" && op != "SSTORE" && (t == "f32" || ti == "f32") {
            return Err("atomic requires an integer array and index".into());
        }
        let (v, tv) = self.expr(value, Some(&t))?;
        if tv != t && tv != "int-literal" {
            return Err(format!("storing {tv} into {t} array"));
        }
        self.emit(op, v, Operand::Reg(slot), idx);
        Ok(())
    }
    fn assign(&mut self, target: &Value, value: &Value, declared: Option<&str>) -> Result<()> {
        let z = Operand::Reg(0);
        match kind(target) {
            "Name" => {
                let name = text(target, "id")?;
                if self.shared.iter().any(|(n, _, _)| n == name) {
                    return Err(format!(
                        "{name} is a shared array: assign its elements, as in `{name}[i] = v`"
                    ));
                }
                let known = self.vars.get(name).cloned();
                if let Some(declared) = declared {
                    if !scalar(declared) {
                        return Err(format!("{name} can only be annotated i32, u32 or f32"));
                    }
                    if known.as_ref().is_some_and(|(_, old)| old != declared) {
                        return Err(format!("{name} changes type"));
                    }
                }
                let wanted = known.as_ref().map(|(_, t)| t.as_str()).or(declared);
                let (v, mut t) = self.expr(value, wanted)?;
                if t == "int-literal" {
                    t = "i32".into();
                }
                if let Some(declared) = declared.filter(|d| *d != t) {
                    return Err(format!(
                        "{name} is annotated {declared} but the value is {t} (convert with {declared}())"
                    ));
                }
                if known.as_ref().is_some_and(|(_, old)| *old != t) {
                    return Err(format!("{name} changes type"));
                }
                let r = known
                    .map(|(r, _)| r)
                    .or_else(|| self.locals.get(name).copied())
                    .ok_or("unreserved local")?;
                self.vars.insert(name.into(), (r, t));
                self.emit("MOV", r, v, z);
            }
            "Subscript" => {
                self.store("STORE", &target["value"], &target["slice"], value)?;
            }
            _ => return Err("unsupported assignment target".into()),
        }
        Ok(())
    }
    fn block(&mut self, body: &[Value]) -> Result<()> {
        for s in body {
            let mark = self.next;
            self.stmt(s)?;
            self.next = mark;
        }
        Ok(())
    }
    fn stmt(&mut self, s: &Value) -> Result<()> {
        self.with_line(s, |this| this.stmt_inner(s))
    }
    fn stmt_inner(&mut self, s: &Value) -> Result<()> {
        let z = Operand::Reg(0);
        match kind(s) {
            "Assign" if list(s, "targets")?.len() == 1 => {
                self.assign(&s["targets"][0], &s["value"], None)
            }
            "AugAssign" => {
                let expr = serde_json::json!({"_type":"BinOp", "left":s["target"], "op":s["op"], "right":s["value"]});
                self.assign(&s["target"], &expr, None)
            }
            "AnnAssign"
                if kind(&s["target"]) == "Name"
                    && kind(&s["value"]) == "Call"
                    && kind(&s["value"]["func"]) == "Name"
                    && text(&s["value"]["func"], "id")? == "shared" =>
            {
                self.declare_shared(s)
            }
            "AnnAssign" => {
                if kind(&s["target"]) != "Name" || s["value"].is_null() {
                    return Err(
                        "an annotated assignment needs a name and a value, as in `x: u32 = 0`".into(),
                    );
                }
                let declared = ann(&s["annotation"])?;
                self.assign(&s["target"], &s["value"], Some(&declared))
            }
            "If" => {
                let (cond, _) = self.expr(&s["test"], None)?;
                let skip = self.emit("JZ", cond, z, z);
                self.block(list(s, "body")?)?;
                if !list(s, "orelse")?.is_empty() {
                    let end = self.emit("JMP", z, z, z);
                    self.patch(skip, self.code.len());
                    self.block(list(s, "orelse")?)?;
                    self.patch(end, self.code.len());
                } else {
                    self.patch(skip, self.code.len());
                }
                Ok(())
            }
            "While" if list(s, "orelse")?.is_empty() => {
                let types = self.vars.iter().map(|(n, (_, t))| (n.clone(), t.clone())).collect();
                let plan = self.jump.then(|| linear_loops::analyze(s, &types)).flatten();
                let mut past = None;
                if let Some(plan) = plan {
                    let (slow, jump) = self.jump_over_loop(s, &plan)?;
                    self.patch(slow, self.code.len());
                    past = Some(jump);
                }
                let top = self.code.len();
                let (cond, _) = self.expr(&s["test"], None)?;
                let exit = self.emit("JZ", cond, z, z);
                self.loops.push(Loop::default());
                self.block(list(s, "body")?)?;
                let patches = self.loops.pop().unwrap();
                let back = self.emit("JMP", z, z, z);
                self.patch(back, top);
                self.patch(exit, self.code.len());
                for at in patches.continues {
                    self.patch(at, top);
                }
                for at in patches.breaks {
                    self.patch(at, self.code.len());
                }
                if let Some(at) = past {
                    self.patch(at, self.code.len());
                }
                Ok(())
            }
            "Break" | "Continue" if !self.loops.is_empty() => {
                let at = self.emit("JMP", z, z, z);
                let patches = self.loops.last_mut().unwrap();
                if kind(s) == "Break" {
                    patches.breaks.push(at);
                } else {
                    patches.continues.push(at);
                }
                Ok(())
            }
            "Return" => {
                let v = if s["value"].is_null() {
                    z
                } else {
                    let returns = self.returns.clone();
                    let (v, t) = self.expr(&s["value"], Some(&returns))?;
                    if t != returns && t != "int-literal" {
                        return Err(format!("returning {t}, declared {returns}"));
                    }
                    v
                };
                self.emit("RET", v, z, z);
                Ok(())
            }
            "Pass" => Ok(()),
            "Expr" if kind(&s["value"]) == "Constant" => Ok(()),
            "Expr" if kind(&s["value"]) == "Call" && kind(&s["value"]["func"]) == "Name" => {
                let call = &s["value"];
                let name = text(&call["func"], "id")?;
                if name == "barrier" {
                    if !list(call, "args")?.is_empty() || !list(call, "keywords")?.is_empty() {
                        return Err("barrier() takes no arguments".into());
                    }
                    self.emit("BARRIER", z, z, z);
                    return Ok(());
                }
                let op = match name {
                    "atomic_add" => "ATOMIC_ADD",
                    "atomic_min" => "ATOMIC_MIN",
                    "atomic_max" => "ATOMIC_MAX",
                    _ => return Err("unsupported statement call".into()),
                };
                let args = list(call, "args")?;
                if args.len() != 3 || !list(call, "keywords")?.is_empty() {
                    return Err(format!("{name} takes exactly three positional arguments"));
                }
                self.store(op, &args[0], &args[1], &args[2])
            }
            _ => Err(format!("unsupported statement: {}", kind(s))),
        }
    }
}
pub fn compile(tree: &Value, budget: u64) -> Result<Program> {
    match translate(tree, budget, true) {
        // the jump needs extra registers and constants
        Err(e) if e == TOO_MANY_CONSTANTS || e == TOO_MANY_REGISTERS => {
            translate(tree, budget, false)
        }
        result => result,
    }
}

fn translate(tree: &Value, budget: u64, jump_linear_loops: bool) -> Result<Program> {
    let budget = u32::try_from(budget).map_err(|_| "bad loop budget")?;
    let f = &tree["function"];
    if kind(f) != "FunctionDef" {
        return Err("expected one function".into());
    }
    let fn_line = line_of(f);
    let args = list(&f["args"], "args")?;
    if args.is_empty() || ann(&args[0]["annotation"]).map_err(|e| at_line(fn_line, e))? != "index" {
        return Err(at_line(fn_line, "first parameter must be annotated `index`".into()));
    }
    for field in ["posonlyargs", "kwonlyargs", "defaults", "kw_defaults"] {
        if !list(&f["args"], field)?.is_empty() {
            return Err(at_line(fn_line, "unsupported parameter form".into()));
        }
    }
    if !f["args"]["vararg"].is_null() || !f["args"]["kwarg"].is_null() {
        return Err(at_line(fn_line, "variadic parameters are not supported".into()));
    }
    let returns = ann(&f["returns"]).map_err(|e| at_line(fn_line, e))?;
    if !scalar(&returns) && returns != "none" {
        return Err(at_line(fn_line, "bad return type".into()));
    }
    let mut c = Compiler {
        code: vec![],
        consts: vec![],
        vars: HashMap::new(),
        arrays: vec![],
        shared: vec![],
        scalars: vec![],
        scalar_names: vec![],
        locals: HashMap::new(),
        loops: vec![],
        next: 1,
        max: 1,
        returns,
        line: fn_line,
        budget,
        jump: jump_linear_loops && linear_loops::count_loops(f) == 1,
    };
    c.vars.insert(
        text(&args[0], "arg")?.into(),
        (Operand::Reg(0), "i32".into()),
    );
    for arg in &args[1..] {
        let arg_line = line_of(arg).or(fn_line);
        let t = ann(&arg["annotation"]).map_err(|e| at_line(arg_line, e))?;
        let name = text(arg, "arg")?.to_string();
        if c.vars.contains_key(&name) || c.arrays.iter().any(|(n, _)| *n == name) {
            return Err(at_line(arg_line, "duplicate parameter".into()));
        }
        if scalar(&t) {
            let r = c.reg()?;
            c.vars.insert(name.clone(), (r, t.clone()));
            c.scalars.push(t);
            c.scalar_names.push(name);
        } else if matches!(t.as_str(), "i32s" | "u32s" | "f32s") {
            c.arrays.push((name, t[..3].into()));
        } else {
            return Err(at_line(arg_line, format!("unknown parameter type {t}")));
        }
    }
    for local in list(tree, "locals")? {
        let name = local.as_str().ok_or("bad local name")?;
        if !c.vars.contains_key(name) && !c.locals.contains_key(name) {
            let r = c.reg()?;
            c.locals.insert(name.into(), r);
        }
    }
    if let Err(e) = c.block(list(f, "body")?) {
        return Err(at_line(c.line, e));
    }
    c.emit("RET", Operand::Reg(0), Operand::Reg(0), Operand::Reg(0));
    let base = c.max;
    let n = c.consts.len();
    if n > 256 {
        return Err(TOO_MANY_CONSTANTS.into()); // CONST holds an 8-bit index
    }
    let reg = |o: Operand| match o {
        Operand::Reg(r) => r,
        Operand::Const(k) => base + k,
    };
    let mut code: Vec<registers::Instruction> = (0..n).map(|i| (1, base + i, i, 0)).collect();
    for i in &c.code {
        let (mut a, mut b) = (reg(i.a), reg(i.b));
        if matches!(i.op, 39 | 40) {
            let target = (a | b << 8) + n;
            a = target & 255;
            b = target >> 8;
        }
        code.push((i.op, reg(i.d), a, b));
    }
    let mut n_regs = base + n;
    if n_regs > LEGACY_REGS {
        n_regs = registers::compact(&mut code, 1 + c.scalars.len());
    }
    if n_regs > LEGACY_REGS {
        // Still more than the older formats hold: load each constant just before the
        // instruction that uses it, into a short-lived register, instead of holding
        // them all. Keep that version only if it needs fewer registers.
        let mut again = constants_at_use(&c.code, base);
        let count = registers::compact(&mut again, 1 + c.scalars.len());
        if count < n_regs {
            code = again;
            n_regs = count;
        }
    }
    if n_regs > MAX_REGS {
        return Err(TOO_MANY_REGISTERS.into());
    }
    let mut words = Vec::with_capacity(code.len());
    for (op, d, a, b) in code {
        if d > 255 || a > 255 || b > 255 {
            return Err("instruction operand overflow".into());
        }
        words.push(op as u32 | ((d as u32) << 8) | ((a as u32) << 16) | ((b as u32) << 24));
    }
    let p = Program {
        code: words,
        consts: c.consts,
        n_regs,
        scalars: c.scalars,
        arrays: c.arrays.iter().map(|(_, t)| t.clone()).collect(),
        array_names: c.arrays.into_iter().map(|(n, _)| n).collect(),
        scalar_names: c.scalar_names,
        returns: c.returns,
        budget,
        shared: c.shared.iter().map(|(_, _, w)| *w).collect(),
    };
    verify(&p)?;
    Ok(p)
}

/// `body` with a CONST into a new register (numbered from `fresh`) before each
/// instruction, for each distinct constant it reads; jumps land on the first
/// load of their target. Same as synbit/compiler.py `constants_at_use`.
fn constants_at_use(body: &[Instruction], mut fresh: usize) -> Vec<registers::Instruction> {
    let (mut start, mut code) = (Vec::with_capacity(body.len() + 1), vec![]);
    for i in body {
        start.push(code.len());
        let jump = matches!(i.op, 39 | 40);
        let operands: &[Operand] = if jump { &[i.d] } else { &[i.d, i.a, i.b] };
        let mut loaded: Vec<(usize, usize)> = vec![];
        for o in operands {
            if let Operand::Const(k) = *o {
                if !loaded.iter().any(|&(c, _)| c == k) {
                    loaded.push((k, fresh));
                    code.push((1, fresh, k, 0));
                    fresh += 1;
                }
            }
        }
        let reg = |o: Operand| match o {
            Operand::Reg(r) => r,
            Operand::Const(k) => loaded.iter().find(|&&(c, _)| c == k).unwrap().1,
        };
        // jump targets are stored as Reg operands, so `reg` keeps them as they are
        code.push((i.op, reg(i.d), reg(i.a), reg(i.b)));
    }
    start.push(code.len());
    for instruction in code.iter_mut() {
        if matches!(instruction.0, 39 | 40) {
            let target = start[instruction.2 | instruction.3 << 8];
            instruction.2 = target & 255;
            instruction.3 = target >> 8;
        }
    }
    code
}

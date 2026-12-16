//! Sort, take, group_by and join over arrays a resident context keeps on the card, for both
//! CUDA and Vulkan, so that every host language gets them without moving data off the card.
//!
//! The kernels are those of synbit/tables.py (`tables_kernels.json`, written by
//! synbit/native_tables.py) and the sort and float folds launch them in the same order, so
//! the results are the same bits. synbit/tables.py stays the independent reference
//! (tests/test_native_tables.py). Grouping and joining here always sort.

use crate::{Program, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::OnceLock;

/// What a resident context offers to the operations here.
pub(crate) trait Card {
    /// Length of the array stored under `id`.
    fn words(&self, id: u64) -> Option<usize>;
    /// Room for `words` under `id`; the content is undefined.
    fn reserve(&mut self, id: u64, words: usize) -> Result<()>;
    fn download(&mut self, id: u64, out: &mut [u32]) -> Result<()>;
    fn free(&mut self, id: u64);
    /// Queues `n` threads; a fault is reported by a later `flush` or `download`.
    fn launch(&mut self, key: u64, program: &Program, n: u32, scalars: &[u32], arrays: &[u64], out: u64) -> Result<()>;
    fn flush(&mut self) -> Result<()>;
}

/// Request operations answered by `call`.
pub(crate) const OPS: [&str; 5] = ["argsort", "sort", "take", "group_by", "join"];

/// Array ids and kernel keys with this bit belong to this module.
pub(crate) const INTERNAL: u64 = 1 << 63;
const TEMPORARY: u64 = INTERNAL | 1 << 32;
/// Kernels index with i32; also where the running sums stop growing.
const MAX_ROWS: u32 = 1 << 30;
const NAN_KEY: u32 = u32::MAX;
const DIGIT_BITS: u32 = 8;
const SUM_CHUNK: usize = 256;
/// Segmented fold: fixes the order of float sums (the value of synbit/tables.py).
const CHUNK: usize = 8;

/// (kernel key, program) by name, parsed once from the generated file.
type Kernels = std::result::Result<HashMap<String, (u64, Program)>, String>;

fn kernel(name: &str) -> Result<(u64, &'static Program)> {
    static KERNELS: OnceLock<Kernels> = OnceLock::new();
    let kernels = KERNELS.get_or_init(|| {
        let parsed: std::collections::BTreeMap<String, Program> =
            serde_json::from_str(include_str!("tables_kernels.json")).map_err(|e| e.to_string())?;
        Ok(parsed.into_iter().enumerate().map(|(i, (name, p))| (name, (INTERNAL | i as u64, p))).collect())
    });
    let (key, program) = kernels.as_ref()?.get(name).ok_or_else(|| format!("no kernel {name}"))?;
    Ok((*key, program))
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    I32,
    U32,
    F32,
}

impl Kind {
    fn parse(value: &Value) -> Result<Self> {
        match value.as_str() {
            Some("i32") => Ok(Kind::I32),
            Some("u32") => Ok(Kind::U32),
            Some("f32") => Ok(Kind::F32),
            _ => Err("the element type must be i32, u32 or f32".into()),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Kind::I32 => "i32",
            Kind::U32 => "u32",
            Kind::F32 => "f32",
        }
    }

    /// Start value of a fold: adding it or comparing with it never changes a value.
    fn identity(self, op: &str) -> u32 {
        match (op, self) {
            ("add", _) => 0,
            ("min", Kind::I32) => i32::MAX as u32,
            ("min", Kind::U32) => u32::MAX,
            ("min", Kind::F32) => f32::INFINITY.to_bits(),
            (_, Kind::I32) => i32::MIN as u32,
            (_, Kind::U32) => 0,
            (_, Kind::F32) => f32::NEG_INFINITY.to_bits(),
        }
    }
}

/// The launches of one operation and the card arrays it made for itself.
struct Work<'a, C: Card> {
    card: &'a mut C,
    made: u64,
    /// Every temporary, and the ones free to be used again, by length.
    temporaries: Vec<u64>,
    spare: HashMap<usize, Vec<u64>>,
    /// Takes the return values of kernels that have none.
    sink: u64,
}

impl<'a, C: Card> Work<'a, C> {
    fn new(card: &'a mut C) -> Self {
        Work { card, made: 1, temporaries: vec![], spare: HashMap::new(), sink: TEMPORARY }
    }

    fn temp(&mut self, words: usize) -> Result<u64> {
        if let Some(id) = self.spare.get_mut(&words).and_then(Vec::pop) {
            return Ok(id);
        }
        let id = TEMPORARY + self.made;
        self.made += 1;
        self.temporaries.push(id);
        self.card.reserve(id, words)?;
        Ok(id)
    }

    /// The array is no longer read by any launch still to be queued.
    fn recycle(&mut self, id: u64) {
        if let Some(words) = self.card.words(id) {
            self.spare.entry(words).or_default().push(id);
        }
    }

    fn release_temporaries(&mut self) {
        for id in std::mem::take(&mut self.temporaries) {
            self.card.free(id);
        }
        self.card.free(self.sink);
        self.spare.clear();
    }

    fn launch_into(&mut self, name: &str, n: usize, scalars: &[u32], arrays: &[u64], out: u64) -> Result<()> {
        let (key, program) = kernel(name)?;
        let n = u32::try_from(n).map_err(|_| "too many rows")?;
        self.card.launch(key, program, n, scalars, arrays, out)
    }

    /// A kernel whose results are its return values.
    fn launch(&mut self, name: &str, n: usize, scalars: &[u32], arrays: &[u64]) -> Result<u64> {
        let out = self.temp(n)?;
        self.launch_into(name, n, scalars, arrays, out)?;
        Ok(out)
    }

    /// A kernel that only writes into its arrays.
    fn effect(&mut self, name: &str, n: usize, scalars: &[u32], arrays: &[u64]) -> Result<()> {
        self.launch_into(name, n, scalars, arrays, self.sink)
    }

    /// The last word of an array of `n` words, on the host.
    fn last(&mut self, id: u64) -> Result<u32> {
        let word = self.launch("last", 1, &[], &[id])?;
        let mut out = [0u32];
        self.card.download(word, &mut out)?;
        self.recycle(word);
        Ok(out[0])
    }

    /// Running sum of the u32 array `values` of `n` words; stops at MAX_ROWS.
    fn scan(&mut self, values: u64, n: usize, inclusive: bool) -> Result<u64> {
        let chunks = n.div_ceil(SUM_CHUNK);
        let scalars = [MAX_ROWS, SUM_CHUNK as u32];
        let offsets = if chunks == 1 {
            let zero = self.temp(1)?;
            self.effect("fill", 1, &[0], &[zero])?;
            zero
        } else {
            let totals = self.launch("sum_total", chunks, &scalars, &[values])?;
            let offsets = self.scan(totals, chunks, false)?;
            self.recycle(totals);
            offsets
        };
        let running = self.temp(n)?;
        let name = if inclusive { "sum_scan" } else { "sum_scan_exclusive" };
        self.effect(name, chunks, &scalars, &[values, offsets, running])?;
        self.recycle(offsets);
        Ok(running)
    }

    /// Stable radix sort of `n > 0` keys. Returns the sortable keys in order and writes the
    /// input position of each into `position`.
    fn sort(&mut self, keys: u64, n: usize, kind: Kind, descending: bool, position: u64) -> Result<u64> {
        let flip = if descending { NAN_KEY } else { 0 };
        let mut key = self.launch(&format!("key_{}", kind.name()), n, &[flip], &[keys, position])?;
        let mut position = position;
        let mut next_key = self.temp(n)?;
        let mut next_position = self.temp(n)?;
        let radix = 1usize << DIGIT_BITS;
        let block = (n >> 12).clamp(128, 4096);
        let blocks = n.div_ceil(block);
        let histogram = self.temp(radix * blocks)?;
        // 32 / DIGIT_BITS is even: the positions end in the buffer they started in
        for shift in (0..32).step_by(DIGIT_BITS as usize) {
            let scalars = [shift, block as u32, blocks as u32, radix as u32];
            self.effect("count_digits", blocks, &scalars, &[key, histogram])?;
            let offsets = self.scan(histogram, radix * blocks, false)?;
            self.effect("scatter", blocks, &scalars, &[key, position, offsets, next_key, next_position])?;
            self.recycle(offsets);
            std::mem::swap(&mut key, &mut next_key);
            std::mem::swap(&mut position, &mut next_position);
        }
        self.recycle(next_key);
        self.recycle(next_position);
        self.recycle(histogram);
        Ok(key)
    }

    /// Running fold of `values` that restarts where `heads` is set.
    fn segmented(&mut self, values: u64, heads: u64, n: usize, kind: Kind, op: &str, inclusive: bool) -> Result<u64> {
        let chunks = n.div_ceil(CHUNK);
        let scalars = [kind.identity(op), CHUNK as u32];
        let suffix = format!("{op}_{}", kind.name());
        let offsets = if chunks == 1 {
            let start = self.temp(1)?;
            self.effect("fill", 1, &[scalars[0]], &[start])?;
            start
        } else {
            let seen = self.temp(chunks)?;
            let totals = self.launch(&format!("segment_total_{suffix}"), chunks, &scalars, &[values, heads, seen])?;
            let offsets = self.segmented(totals, seen, chunks, kind, op, false)?;
            self.recycle(totals);
            self.recycle(seen);
            offsets
        };
        let running = self.temp(n)?;
        let direction = if inclusive { "inclusive" } else { "exclusive" };
        self.effect(&format!("segment_{direction}_{suffix}"), chunks, &scalars, &[values, heads, offsets, running])?;
        self.recycle(offsets);
        Ok(running)
    }
}

/// An array named by the request: its id and length.
#[derive(Clone, Copy)]
struct Input {
    id: u64,
    words: usize,
}

fn user_id(value: &Value, name: &str) -> Result<u64> {
    match value.as_u64() {
        Some(id) if id < INTERNAL => Ok(id),
        _ => Err(format!("missing {name}")),
    }
}

fn input<C: Card>(card: &C, request: &Value, name: &str) -> Result<Input> {
    let id = user_id(&request[name], name)?;
    let words = card.words(id).ok_or("unknown device array")?;
    if words > MAX_ROWS as usize {
        return Err("too many rows".into());
    }
    Ok(Input { id, words })
}

enum Task {
    Order { keys: Input, kind: Kind, descending: bool, values: bool, out: u64 },
    Take { values: Input, rows: Input, fill: Option<u32>, out: u64 },
    Group { keys: Input, kind: Kind, values: Option<(Input, Kind)>, key: u64, count: u64, folds: Vec<(&'static str, u64)> },
    Join { left: Input, right: Input, kind: Kind, keep_left: bool, out: [u64; 2] },
}

impl Task {
    /// Reads and checks the whole request before anything on the card changes.
    fn parse<C: Card>(card: &C, op: &str, request: &Value) -> Result<Self> {
        let task = match op {
            "argsort" | "sort" => Task::Order {
                keys: input(card, request, if op == "sort" { "values" } else { "keys" })?,
                kind: Kind::parse(&request["kind"])?,
                descending: request["descending"].as_bool().unwrap_or(false),
                values: op == "sort",
                out: user_id(&request["out"], "out")?,
            },
            "take" => Task::Take {
                values: input(card, request, "values")?,
                rows: input(card, request, "rows")?,
                fill: match &request["fill"] {
                    Value::Null => None,
                    v => Some(v.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or("fill must be a 32-bit word")?),
                },
                out: user_id(&request["out"], "out")?,
            },
            "group_by" => {
                let keys = input(card, request, "keys")?;
                let wanted = match &request["ops"] {
                    Value::Null => vec![],
                    v => v.as_array().ok_or("ops must be a list")?.clone(),
                };
                let mut folds: Vec<(&'static str, u64)> = vec![];
                for name in &wanted {
                    let name = ["add", "min", "max"]
                        .into_iter()
                        .find(|op| name.as_str() == Some(op))
                        .ok_or("ops must be taken from add, min, max")?;
                    if folds.iter().all(|(op, _)| *op != name) {
                        folds.push((name, user_id(&request["out"][name], name)?));
                    }
                }
                let values = if folds.is_empty() {
                    if !request["values"].is_null() {
                        return Err("give both values and ops, or neither".into());
                    }
                    None
                } else {
                    let values = input(card, request, "values")?;
                    if values.words != keys.words {
                        return Err("keys and values differ in length".into());
                    }
                    Some((values, Kind::parse(&request["values_kind"])?))
                };
                Task::Group {
                    keys,
                    kind: Kind::parse(&request["kind"])?,
                    values,
                    key: user_id(&request["out"]["key"], "key")?,
                    count: user_id(&request["out"]["count"], "count")?,
                    folds,
                }
            }
            "join" => Task::Join {
                left: input(card, request, "left")?,
                right: input(card, request, "right")?,
                kind: Kind::parse(&request["kind"])?,
                keep_left: match request["how"].as_str() {
                    None | Some("inner") => false,
                    Some("left") => true,
                    _ => return Err("how must be \"inner\" or \"left\"".into()),
                },
                out: [user_id(&request["out"][0], "out")?, user_id(&request["out"][1], "out")?],
            },
            _ => return Err(format!("unknown operation: {op}")),
        };
        let outputs = task.outputs();
        let inputs = task.inputs();
        for (i, out) in outputs.iter().enumerate() {
            if outputs[..i].contains(out) || inputs.contains(out) {
                return Err("every output must be an array of its own".into());
            }
        }
        Ok(task)
    }

    fn inputs(&self) -> Vec<u64> {
        match self {
            Task::Order { keys, .. } => vec![keys.id],
            Task::Take { values, rows, .. } => vec![values.id, rows.id],
            Task::Group { keys, values, .. } => std::iter::once(keys.id).chain(values.map(|v| v.0.id)).collect(),
            Task::Join { left, right, .. } => vec![left.id, right.id],
        }
    }

    fn outputs(&self) -> Vec<u64> {
        match self {
            Task::Order { out, .. } | Task::Take { out, .. } => vec![*out],
            Task::Group { key, count, folds, .. } => {
                [*key, *count].into_iter().chain(folds.iter().map(|f| f.1)).collect()
            }
            Task::Join { out, .. } => out.to_vec(),
        }
    }

    /// Runs the task and returns the length of its outputs.
    fn run<C: Card>(&self, work: &mut Work<C>) -> Result<usize> {
        // every output is stored, also when it is empty
        let empty = |work: &mut Work<C>| -> Result<usize> {
            for id in self.outputs() {
                work.card.reserve(id, 0)?;
            }
            Ok(0)
        };
        match *self {
            Task::Order { keys, kind, descending, values, out } => {
                let n = keys.words;
                if n == 0 {
                    return empty(work);
                }
                let position = if values { work.temp(n)? } else { out };
                if !values {
                    work.card.reserve(out, n)?;
                }
                work.sort(keys.id, n, kind, descending, position)?;
                if values {
                    work.launch_into("gather", n, &[], &[keys.id, position], out)?;
                }
                Ok(n)
            }
            Task::Take { values, rows, fill, out } => {
                let n = rows.words;
                if n == 0 {
                    return empty(work);
                }
                if values.words == 0 {
                    let wanted = match fill {
                        None => true,
                        Some(_) => {
                            let mut host = vec![0u32; n];
                            work.card.download(rows.id, &mut host)?;
                            host.iter().any(|&row| row as i32 >= 0)
                        }
                    };
                    if wanted {
                        return Err("row number outside an empty array".into());
                    }
                    work.card.reserve(out, n)?;
                    work.effect("fill", n, &[fill.unwrap_or(0)], &[out])?;
                } else {
                    match fill {
                        None => work.launch_into("gather", n, &[], &[values.id, rows.id], out)?,
                        Some(word) => work.launch_into("gather_fill", n, &[word], &[values.id, rows.id], out)?,
                    }
                }
                Ok(n)
            }
            Task::Group { keys, kind, values, key, count, ref folds } => {
                let n = keys.words;
                if n == 0 {
                    return empty(work);
                }
                let position = work.temp(n)?;
                let sorted = work.sort(keys.id, n, kind, false, position)?;
                let heads = work.launch("head", n, &[], &[sorted])?;
                let ids = work.scan(heads, n, true)?;
                let groups = work.last(ids)? as usize;
                let starts = work.temp(groups)?;
                let ends = work.temp(groups)?;
                work.effect("start", n, &[], &[heads, ids, starts])?;
                work.launch_into("group_size", groups, &[n as u32], &[starts, ends], count)?;
                let first = work.launch("gather", groups, &[], &[position, starts])?;
                work.launch_into("gather", groups, &[], &[keys.id, first], key)?;
                if let Some((values, value_kind)) = values {
                    let ordered = work.launch("gather", n, &[], &[values.id, position])?;
                    for &(op, out) in folds {
                        let running = work.segmented(ordered, heads, n, value_kind, op, true)?;
                        work.launch_into("gather", groups, &[], &[running, ends], out)?;
                        work.recycle(running);
                    }
                }
                Ok(groups)
            }
            Task::Join { left, right, kind, keep_left, out: [left_out, right_out] } => {
                let (n, m) = (left.words, right.words);
                if n == 0 || (m == 0 && !keep_left) {
                    return empty(work);
                }
                if m == 0 {
                    work.launch_into("iota", n, &[], &[], left_out)?;
                    work.card.reserve(right_out, n)?;
                    work.effect("fill", n, &[u32::MAX], &[right_out])?;
                    return Ok(n);
                }
                let position = work.temp(m)?;
                let right_key = work.sort(right.id, m, kind, false, position)?;
                let unused = work.temp(n)?;
                let left_key = work.launch(&format!("key_{}", kind.name()), n, &[0], &[left.id, unused])?;
                let first = work.temp(n)?;
                let is_f32 = u32::from(kind == Kind::F32);
                let counts = work.launch("match", n, &[NAN_KEY, is_f32], &[left_key, right_key, first])?;
                let per_row = if keep_left { work.launch("at_least_one", n, &[], &[counts])? } else { counts };
                let ends = work.scan(per_row, n, true)?;
                let total = work.last(ends)? as usize;
                if total >= MAX_ROWS as usize {
                    return Err(format!("the join would give at least {MAX_ROWS} rows; the limit is {MAX_ROWS}"));
                }
                if total == 0 {
                    return empty(work);
                }
                work.card.reserve(right_out, total)?;
                work.launch_into("expand", total, &[], &[ends, first, counts, position, right_out], left_out)?;
                Ok(total)
            }
        }
    }
}

/// One table operation on a resident context. On success every output holds `rows` words;
/// on a fault or another failure no output is left behind.
pub(crate) fn call<C: Card>(card: &mut C, op: &str, request: &Value) -> Result<Value> {
    // a fault of an earlier queued launch belongs to the caller, not to this operation
    card.flush()?;
    let task = Task::parse(card, op, request)?;
    let mut work = Work::new(card);
    let result = task.run(&mut work).and_then(|rows| work.card.flush().map(|()| rows));
    if result.is_err() {
        let _ = work.card.flush();
        for id in task.outputs() {
            work.card.free(id);
        }
    }
    work.release_temporaries();
    result.map(|rows| json!({ "rows": rows }))
}

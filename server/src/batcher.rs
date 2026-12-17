//! One thread owns the compiled kernel and the resident table. Requests queue up
//! while it is busy, so batches grow with the load by themselves; when idle, a
//! request waits at most `max_wait` for company. Both single-value queries and
//! pre-formed arrays share the same batch launch when they fit in `max_batch`.
use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use synbit_core::{cpu, gpu, vulkan, Program, Result};
use tokio::sync::{mpsc, oneshot};

#[derive(Clone, Debug)]
pub enum BatchError {
    TimedOut,
    Engine(String),
}

pub enum Payload {
    Single(u32),
    Owned(Vec<u32>),
    Batch(Rows),
}

pub enum BatchAnswer {
    Owned(Vec<u32>),
    Slice(Rows),
}

impl std::ops::Deref for BatchAnswer {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        match self {
            Self::Owned(v) => v,
            Self::Slice(r) => r,
        }
    }
}

/// Some rows of one request body. A long request is queued in parts that all
/// share the same words, so splitting it copies nothing.
pub struct Rows {
    words: Arc<Vec<u32>>,
    range: Range<usize>,
}

impl Rows {
    pub fn new(words: Arc<Vec<u32>>, range: Range<usize>) -> Self {
        Self { words, range }
    }
}

impl std::ops::Deref for Rows {
    type Target = [u32];
    fn deref(&self) -> &[u32] {
        &self.words[self.range.clone()]
    }
}

pub enum Reply {
    Single(oneshot::Sender<std::result::Result<u32, BatchError>>),
    Batch(oneshot::Sender<std::result::Result<BatchAnswer, BatchError>>),
}

impl Reply {
    fn is_closed(&self) -> bool {
        match self {
            Reply::Single(tx) => tx.is_closed(),
            Reply::Batch(tx) => tx.is_closed(),
        }
    }

    fn send_err(self, err: BatchError) {
        match self {
            Reply::Single(tx) => {
                let _ = tx.send(Err(err));
            }
            Reply::Batch(tx) => {
                let _ = tx.send(Err(err));
            }
        }
    }
}

pub struct Request {
    pub payload: Payload,
    pub deadline: Option<Instant>,
    pub reply: Reply,
}

impl Request {
    fn len(&self, fields: usize) -> usize {
        match &self.payload {
            Payload::Single(_) => 1,
            Payload::Owned(v) => v.len() / fields,
            Payload::Batch(v) => v.len() / fields,
        }
    }
}

pub enum Command {
    Run(Request),
    Replace(Vec<u32>, oneshot::Sender<std::result::Result<u64, BatchError>>),
    Shutdown,
}

#[derive(Default)]
pub struct Metrics {
    pub generation: AtomicU64,
    pub overlap_submissions: AtomicU64,
    pub batches: AtomicU64,
    pub requests: AtomicU64,
    pub failed_batches: AtomicU64,
    pub timed_out: AtomicU64,
    pub rejected: AtomicU64,
    pub batch_ns_total: AtomicU64,
    pub largest_batch: AtomicUsize,
    pub in_flight: AtomicUsize,
}

impl Metrics {
    fn record_largest(&self, size: usize) {
        let mut cur = self.largest_batch.load(Ordering::Relaxed);
        while size > cur {
            match self.largest_batch.compare_exchange_weak(
                cur,
                size,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }
}

#[derive(Clone, Copy)]
pub enum Backend {
    Gpu(i32),
    /// Any adapter with a Vulkan driver (AMD, Intel, NVIDIA, integrated).
    Vulkan(i32),
    /// The Rust interpreter, on all cores when the program allows it.
    Cpu,
}

pub struct Config {
    pub fields: usize,
    pub depth: usize,
    pub program: Program,
    /// Optional second pass; see [`Split`].
    pub reduce: Option<Program>,
    /// Programs run in order on each batch's answers, which never leave the
    /// card between them; see [`gpu::check_chain`].
    pub then: Vec<Program>,
    pub table: Vec<u32>,
    pub backend: Backend,
    pub max_batch: usize,
    pub max_wait: Duration,
    /// Threads to keep busy per batch when splitting; 0 asks the device.
    pub split_threads: usize,
}

/// A request's scan split over `parts` threads, then combined.
///
/// `program` arrays are (table, request columns..., scratch...) and its only scalar is
/// `parts`. Thread t = request * parts + part works on its slice of the table
/// and leaves a partial answer in the scratch arrays; `reduce`, with the same
/// arrays and scalar, runs one thread per request to combine its `parts`
/// partial answers and returns the answer. `parts` shrinks as the batch grows,
/// so a small batch still fills the device and a large one pays no overhead.
struct Split {
    reduce: Program,
    /// Threads wanted in flight; the worst case is max(target, batch).
    target: usize,
    table_len: usize,
}

impl Split {
    fn parts(&self, batch: usize) -> usize {
        (self.target / batch).clamp(1, self.table_len.max(1))
    }
}

/// The most threads, and so scratch slots, that [`Split::parts`] can ask for
/// over all batches of up to `max_batch` requests.
fn widest_split(max_batch: usize, target: usize, table_len: usize) -> usize {
    max_batch.max(target.min(max_batch.saturating_mul(table_len)))
}

fn zeros(len: usize) -> Result<Vec<u32>> {
    let mut words = Vec::new();
    words.try_reserve_exact(len).map_err(|e| {
        format!("cannot allocate {len} scratch words, lower --max-batch or --split-threads: {e}")
    })?;
    words.resize(len, 0);
    Ok(words)
}

enum Engine {
    Gpu(Box<gpu::BatchPipeline>, Option<Split>),
    Cpu(Program, Vec<Vec<u32>>, Option<Split>),
    Vulkan(Box<Kept>, Option<Split>),
}

/// The table stays on the adapter; each batch sends its request columns.
/// Array ids: 0 holds the answers, 1.. the program's arrays in order.
struct Kept {
    session: vulkan::Resident,
    program: Program,
    ids: Vec<u64>,
    /// Zeros sent to the scratch arrays before each split batch.
    scratch: Vec<u32>,
}

impl Kept {
    fn batch(&mut self, values: &[u32], fields: usize, split: Option<&Split>, then: &[Program]) -> Result<Vec<u32>> {
        let rows = values.len() / fields;
        for j in 0..fields {
            let column: Vec<u32> = values[j..].iter().step_by(fields).copied().collect();
            self.session.upload(self.ids[j + 1], &column)?;
        }
        let mut output = vec![0; rows];
        match split {
            None => self.session.run(0, Some(&self.program), rows as u32, &[], &self.ids, 0, false)?,
            Some(split) => {
                for &id in &self.ids[fields + 1..] {
                    self.session.upload(id, &self.scratch)?;
                }
                let parts = split.parts(rows);
                let scalars = [parts as u32];
                // Its returns are discarded; the answers come from the reduce pass.
                self.session.run(0, Some(&self.program), (rows * parts) as u32, &scalars, &self.ids, 0, false)?;
                self.session.run(1, Some(&split.reduce), rows as u32, &scalars, &self.ids, 0, false)?;
            }
        }
        // Array ids after the program's arrays hold the answers of each stage.
        let mut answers = 0;
        for (index, stage) in then.iter().enumerate() {
            let next = (self.ids.len() + 1 + index) as u64;
            let inputs = if stage.arrays.len() == 2 { vec![self.ids[0], answers] } else { vec![answers] };
            self.session.run(2 + index as u64, Some(stage), rows as u32, &[], &inputs, next, false)?;
            answers = next;
        }
        self.session.download(answers, &mut output)?;
        Ok(output)
    }
}

/// The chained programs on the interpreter: each reads the answers before it.
fn chain_on_cpu(then: &[Program], table: &mut Vec<u32>, mut answers: Vec<u32>) -> Result<Vec<u32>> {
    for stage in then {
        let rows = answers.len() as u32;
        answers = if stage.arrays.len() == 2 {
            // The table is lent to this run and taken back even when it fails.
            let mut inputs = [std::mem::take(table), answers];
            let next = cpu::run(stage, rows, &[], &mut inputs);
            *table = std::mem::take(&mut inputs[0]);
            next?
        } else {
            cpu::run(stage, rows, &[], &mut [answers])?
        };
    }
    Ok(answers)
}

impl Engine {
    fn open(config: &Config, table: Vec<u32>) -> Result<Self> {
        let (program, fields, max_batch) = (&config.program, config.fields, config.max_batch);
        let table_len = table.len();
        let count = program.arrays.len();
        if fields == 0 || fields >= count || !(1..=2).contains(&config.depth) {
            return Err("invalid --fields or --pipeline-depth".into());
        }
        for p in std::iter::once(program).chain(&config.reduce) {
            synbit_core::verify(p)?;
            if gpu::writes_first_array(p) {
                return Err("batch table must be read-only".into());
            }
        }
        let answers = config.reduce.as_ref().unwrap_or(program);
        gpu::check_chain(&program.arrays[0], &answers.returns, &config.then)?;
        let split = if let Some(reduce) = &config.reduce {
            if count < fields + 2 || program.scalars.len() != 1 {
                return Err("split kernel needs (table, requests, scratch...) and one scalar: parts".into());
            }
            if reduce.arrays != program.arrays || reduce.scalars != program.scalars || reduce.returns == "none" {
                return Err("--reduce must have matching arguments and return an answer".into());
            }
            let target = match (config.backend, config.split_threads) {
                (Backend::Gpu(device), 0) => gpu::in_flight_threads(device)?,
                // Vulkan has no query for this: fill at least one batch.
                (Backend::Vulkan(_), 0) => max_batch,
                (_, n) => n.max(1),
            };
            Some(Split { reduce: reduce.clone(), target, table_len })
        } else {
            if count != fields + 1 || !program.scalars.is_empty() || program.returns == "none" {
                return Err("expected (table, input arrays...) and one return value".into());
            }
            None
        };
        let width = split.as_ref().map_or(max_batch, |s| widest_split(max_batch, s.target, table_len));
        match config.backend {
            Backend::Cpu => {
                let mut arrays = vec![table];
                arrays.resize_with(fields + 1, Vec::new);
                while arrays.len() < count {
                    arrays.push(zeros(width)?);
                }
                Ok(Self::Cpu(program.clone(), arrays, split))
            }
            Backend::Vulkan(device) => {
                let mut session = vulkan::Resident::open(device)?;
                session.upload(1, &table)?;
                let ids = (1..=count as u64).collect();
                let scratch = if split.is_some() { zeros(width)? } else { Vec::new() };
                let kept = Kept { session, program: program.clone(), ids, scratch };
                Ok(Self::Vulkan(Box::new(kept), split))
            }
            Backend::Gpu(device) => {
                let pipe = gpu::BatchPipeline::open(program, config.reduce.as_ref(), &config.then,
                    &table, fields, max_batch, width, device, config.depth)?;
                Ok(Self::Gpu(Box::new(pipe), split))
            }
        }
    }

    /// None nghĩa là lô đang chạy trên card, cần gọi finish trước khi dùng lại chỗ.
    fn submit(&mut self, slot: usize, values: &[u32], fields: usize, then: &[Program]) -> Result<Option<Vec<u32>>> {
        let rows = values.len() / fields;
        match self {
            Engine::Vulkan(kept, split) => kept.batch(values, fields, split.as_ref(), then).map(Some),
            Engine::Gpu(pipe, split) => {
                let parts = split.as_ref().map_or(1, |s| s.parts(rows));
                pipe.submit(slot, values, parts)?;
                Ok(None)
            }
            Engine::Cpu(program, arrays, split) => {
                for (j, column) in arrays[1..=fields].iter_mut().enumerate() {
                    column.clear();
                    column.extend(values[j..].iter().step_by(fields).copied());
                }
                let output = match split {
                    None => cpu::run(program, rows as u32, &[], arrays)?,
                    Some(split) => {
                        for scratch in &mut arrays[fields + 1..] {
                            scratch.fill(0);
                        }
                        let parts = split.parts(rows);
                        cpu::run(program, (rows * parts) as u32, &[parts as u32], arrays)?;
                        cpu::run(&split.reduce, rows as u32, &[parts as u32], arrays)?
                    }
                };
                chain_on_cpu(then, &mut arrays[0], output).map(Some)
            }
        }
    }
}

struct Pending {
    slot: usize,
    started: Instant,
    requests: Vec<Request>,
    rows: usize,
}

impl Pending {
    fn finish(self, engine: &mut Engine, metrics: &Metrics, fields: usize) {
        let Engine::Gpu(pipe, _) = engine else { unreachable!() };
        let result = pipe.finish(self.slot);
        self.reply(result, metrics, fields);
    }

    fn reply(mut self, result: Result<Vec<u32>>, metrics: &Metrics, fields: usize) {
        match result {
            Ok(answers) => {
                metrics.batches.fetch_add(1, Ordering::Relaxed);
                metrics.requests.fetch_add(self.rows as u64, Ordering::Relaxed);
                metrics.batch_ns_total.fetch_add(self.started.elapsed().as_nanos() as u64, Ordering::Relaxed);
                metrics.record_largest(self.rows);
                if self.requests.len() == 1 {
                    let req = self.requests.pop().unwrap();
                    match req.reply {
                        Reply::Single(tx) => { let _ = tx.send(Ok(answers[0])); }
                        Reply::Batch(tx) => { let _ = tx.send(Ok(BatchAnswer::Owned(answers))); }
                    }
                    return;
                }
                if self.requests.iter().any(|r| matches!(r.reply, Reply::Batch(_))) {
                    let shared = Arc::new(answers);
                    let mut offset = 0;
                    for req in self.requests {
                        let len = req.len(fields);
                        match req.reply {
                            Reply::Single(tx) => { let _ = tx.send(Ok(shared[offset])); }
                            Reply::Batch(tx) => {
                                let _ = tx.send(Ok(BatchAnswer::Slice(Rows::new(shared.clone(), offset..offset + len))));
                            }
                        }
                        offset += len;
                    }
                } else {
                    for (offset, req) in self.requests.into_iter().enumerate() {
                        if let Reply::Single(tx) = req.reply {
                            let _ = tx.send(Ok(answers[offset]));
                        }
                    }
                }
            }
            Err(error) => {
                metrics.failed_batches.fetch_add(1, Ordering::Relaxed);
                for req in self.requests {
                    req.reply.send_err(BatchError::Engine(error.clone()));
                }
            }
        }
    }
}

fn admit(req: Request, max_batch: usize, fields: usize, metrics: &Metrics) -> Option<Request> {
    if req.reply.is_closed() {
        return None;
    }
    if req.deadline.is_some_and(|d| Instant::now() >= d) {
        metrics.timed_out.fetch_add(1, Ordering::Relaxed);
        req.reply.send_err(BatchError::TimedOut);
        return None;
    }
    let len = req.len(fields);
    if len == 0 {
        if let Reply::Batch(tx) = req.reply {
            let _ = tx.send(Ok(BatchAnswer::Owned(Vec::new())));
        }
        return None;
    }
    if len > max_batch {
        req.reply.send_err(BatchError::Engine(format!(
            "batch of {len} exceeds --max-batch ({max_batch})"
        )));
        return None;
    }
    Some(req)
}

/// Start the worker thread. Returns once the kernel is ready or has failed.
pub fn start(
    mut config: Config,
    metrics: Arc<Metrics>,
) -> Result<(mpsc::UnboundedSender<Command>, JoinHandle<()>)> {
    let (sender, mut queue) = mpsc::unbounded_channel::<Command>();
    let (ready, started) = std::sync::mpsc::channel::<Result<()>>();
    let handle = std::thread::spawn(move || {
        let (max_batch, max_wait) = (config.max_batch, config.max_wait);
        let fields = config.fields;
        let table = std::mem::take(&mut config.table);
        let mut engine = match Engine::open(&config, table) {
            Ok(engine) => engine,
            Err(error) => {
                let _ = ready.send(Err(error));
                return;
            }
        };
        if ready.send(Ok(())).is_err() {
            return;
        }
        let wait = !max_wait.is_zero();
        let mut held = None;
        let mut pending: Option<Pending> = None;
        let mut slot = 0;
        let mut values = Vec::new();
        let mut batch = Vec::new();
        loop {
            // Trả lô đang chạy trước khi ngủ, đổi bảng hoặc dừng.
            let next = held.take().or_else(|| queue.try_recv().ok());
            if !matches!(next, Some(Command::Run(_))) {
                if let Some(job) = pending.take() {
                    job.finish(&mut engine, &metrics, fields);
                }
            }
            let first = match next.or_else(|| queue.blocking_recv()) {
                Some(Command::Run(req)) => req,
                Some(Command::Replace(table, reply)) => {
                    if !reply.is_closed() {
                        let result = Engine::open(&config, table).map(|new| {
                            engine = new;
                            metrics.generation.fetch_add(1, Ordering::AcqRel) + 1
                        }).map_err(BatchError::Engine);
                        let _ = reply.send(result);
                    }
                    continue;
                }
                Some(Command::Shutdown) | None => break,
            };
            let Some(first) = admit(first, max_batch, fields, &metrics) else { continue };
            let mut rows = first.len(fields);
            batch.clear();
            batch.push(first);
            let wait_until = (wait && pending.is_none()).then(|| Instant::now() + max_wait);
            let mut waited = false;
            while rows < max_batch {
                match queue.try_recv() {
                    Ok(Command::Run(req)) if req.len(fields) <= max_batch - rows => {
                        if let Some(req) = admit(req, max_batch, fields, &metrics) {
                            rows += req.len(fields);
                            batch.push(req);
                        }
                    }
                    Ok(other) => {
                        held = Some(other);
                        break;
                    }
                    Err(mpsc::error::TryRecvError::Empty)
                        if wait_until.is_some_and(|until| Instant::now() < until) =>
                    {
                        waited = true;
                        std::hint::spin_loop();
                    }
                    Err(_) => break,
                }
            }
            let active = if waited {
                let mut kept = Vec::with_capacity(batch.len());
                for req in batch.drain(..) {
                    if let Some(req) = admit(req, max_batch, fields, &metrics) {
                        kept.push(req);
                    }
                }
                if kept.is_empty() { continue; }
                kept
            } else {
                std::mem::take(&mut batch)
            };
            // An array request alone in its batch is already in the engine's layout.
            let words: &[u32] = match active.as_slice() {
                [Request { payload: Payload::Batch(rows), .. }] => rows,
                [Request { payload: Payload::Owned(words), .. }] => words,
                _ => {
                    values.clear();
                    for req in &active {
                        match &req.payload {
                            Payload::Single(v) => values.push(*v),
                            Payload::Owned(vs) => values.extend_from_slice(vs),
                            Payload::Batch(vs) => values.extend_from_slice(vs),
                        }
                    }
                    &values
                }
            };
            let (rows, started) = (words.len() / fields, Instant::now());
            let submitted = engine.submit(slot, words, fields, &config.then);
            let job = Pending { slot, started, requests: active, rows };
            match submitted {
                Ok(Some(out)) => job.reply(Ok(out), &metrics, fields),
                Err(error) => job.reply(Err(error), &metrics, fields),
                Ok(None) if config.depth == 1 => job.finish(&mut engine, &metrics, fields),
                Ok(None) => {
                    if let Some(previous) = pending.replace(job) {
                        metrics.overlap_submissions.fetch_add(1, Ordering::Relaxed);
                        previous.finish(&mut engine, &metrics, fields);
                    }
                    slot ^= 1;
                }
            }
        }
    });
    started
        .recv()
        .map_err(|_| "batch worker stopped while starting".to_string())??;
    Ok((sender, handle))
}

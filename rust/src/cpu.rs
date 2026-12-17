//! CPU backend. Threads run in order 0..n; when they cannot affect one another
//! (see `independent`) a long run is finished on all cores with identical results.
use crate::{grouped, shared_offsets, unpack, verify, written_arrays, Program, Result, GROUP};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// A run shorter than this stays on the calling thread: starting workers would
/// cost about as much as the work left.
const PROBE: Duration = Duration::from_millis(1);

/// Run threads 0..n; arrays (owned vectors or borrowed slices) update in place.
pub fn run<A: AsMut<[u32]>>(p: &Program, n: u32, scalars: &[u32], arrays: &mut [A]) -> Result<Vec<u32>> {
    let mut out = vec![0u32; n as usize];
    run_into(p, scalars, arrays, &mut out)?;
    Ok(out)
}

/// Like `run` with `out.len()` threads, writing their return values into `out`.
pub fn run_into<A: AsMut<[u32]>>(p: &Program, scalars: &[u32], arrays: &mut [A], out: &mut [u32]) -> Result<()> {
    run_measured(p, scalars, arrays, out, true).map(|_| ())
}

/// Exclude one-time compilation from the time auto uses to choose a backend.
pub(crate) fn run_measured<A: AsMut<[u32]>>(
    p: &Program, scalars: &[u32], arrays: &mut [A], out: &mut [u32], compile: bool,
) -> Result<Duration> {
    verify(p)?;
    if scalars.len() != p.scalars.len() || arrays.len() != p.arrays.len() {
        return Err("wrong number of arguments".into());
    }
    let mut arrays: Vec<&mut [u32]> = arrays.iter_mut().map(|a| a.as_mut()).collect();
    if arrays.iter().any(|a| a.len() > u32::MAX as usize) || out.len() > u32::MAX as usize {
        return Err("array exceeds u32 indexing".into());
    }
    let free = independent(p) && default_floats();
    let workers = if free { workers()? } else { 1 };
    let n = out.len();
    let kernel = if compile && free && !grouped(p) {
        crate::ispc::kernel(p, &arrays, n)
    } else {
        None
    };
    let start = Instant::now();
    if let Some(kernel) = kernel {
        if attempt(p, &mut arrays, out, 0, |arrays, out| kernel.run(scalars, arrays, out, workers)) {
            return Ok(start.elapsed());
        }
    }
    let mut done = 0;
    // Sequential blocks of doubling size until the run proves long. A group is
    // never split, so grouped programs start with a whole one.
    let mut block = if grouped(p) { GROUP as usize } else { 1 };
    while done < n {
        if workers > 1 && start.elapsed() >= PROBE {
            if attempt(p, &mut arrays, out, done, |arrays, out| parallel(p, scalars, arrays, out, done, workers)) {
                return Ok(start.elapsed());
            }
            // A thread faulted and everything it touched is restored: finishing
            // in order gives the same fault and the same partial data as ever.
            block = n;
        }
        let end = n.min(done.saturating_add(block));
        span(p, scalars, arrays.as_mut_slice(), done..end, |tid, value| out[tid] = value)?;
        done = end;
        block = block.saturating_mul(2);
    }
    Ok(start.elapsed())
}

/// `SYNBIT_CPU_THREADS` limits the workers (1 keeps every run on the calling
/// thread); unset or empty means every core this process may use.
fn workers() -> Result<usize> {
    match std::env::var_os("SYNBIT_CPU_THREADS") {
        Some(text) if !text.is_empty() => text
            .to_str()
            .and_then(|t| t.trim().parse().ok())
            .filter(|&n: &usize| n > 0)
            .ok_or_else(|| format!("SYNBIT_CPU_THREADS must be a positive integer, got {text:?}")),
        _ => Ok(std::thread::available_parallelism().map_or(1, |n| n.get())),
    }
}

/// New threads start with default rounding and subnormal handling, not the
/// caller's, so only a caller that still has them may split its run.
fn default_floats() -> bool {
    use std::hint::black_box;
    let tiny = black_box(f32::MIN_POSITIVE);
    let half = black_box(tiny * black_box(0.5));
    let one = black_box(1.0f32);
    half != 0.0 // not flush-to-zero
        && black_box(half * black_box(2.0)) == tiny // not denormals-are-zero
        && one + tiny == one // not rounding up
        && -one - tiny == -one // not rounding down
        && one - tiny == one // not rounding toward zero
}

/// True when thread t can only observe and change element t of every array the
/// program writes, so threads may run in any order, or at once.
pub(crate) fn independent(p: &Program) -> bool {
    let written = written_arrays(p);
    // r0 holds the thread number until an instruction assigns it: STORE, jumps,
    // RET, atomics, SSTORE and BARRIER only read the register named by `d`.
    let index_is_thread = p.code.iter().all(|&word| {
        let (op, d, _, _) = unpack(word);
        d != 0 || matches!(op, 0 | 38..=44 | 47 | 48)
    });
    p.code.iter().all(|&word| {
        let (op, _, slot, index) = unpack(word);
        !matches!(op, 37 | 38 | 42..=44) || !written[slot] || (index == 0 && index_is_thread)
    })
}

/// Both parallel execution and ISPC can touch later elements before a fault.
fn attempt(
    p: &Program,
    arrays: &mut [&mut [u32]],
    out: &mut [u32],
    done: usize,
    run: impl FnOnce(&mut [&mut [u32]], &mut [u32]) -> bool,
) -> bool {
    let n = out.len();
    let written = written_arrays(p);
    // Only elements `done..n` of a written array can change (see `independent`).
    let touched = |a: &[u32]| done.min(a.len())..n.min(a.len());
    let saved: Vec<Vec<u32>> = arrays
        .iter()
        .zip(&written)
        .map(|(a, &w)| if w { a[touched(a)].to_vec() } else { vec![] })
        .collect();
    let saved_out = out[done..].to_vec();
    if run(arrays, out) {
        return true;
    }
    for ((a, before), &w) in arrays.iter_mut().zip(&saved).zip(&written) {
        if w {
            let range = touched(a);
            a[range].copy_from_slice(before);
        }
    }
    out[done..].copy_from_slice(&saved_out);
    false
}

fn parallel(
    p: &Program,
    scalars: &[u32],
    arrays: &mut [&mut [u32]],
    out: &mut [u32],
    done: usize,
    workers: usize,
) -> bool {
    let n = out.len();
    let failed = AtomicBool::new(false);
    {
        let views: Vec<&[AtomicU32]> = arrays.iter_mut().map(|a| atomics(a)).collect();
        let results = atomics(out);
        // Several chunks per worker even out threads of unequal cost.
        let mut chunk = ((n - done) / workers.saturating_mul(8)).max(1);
        if grouped(p) {
            chunk = chunk.next_multiple_of(GROUP as usize);
        }
        let chunks = (n - done).div_ceil(chunk);
        let next = AtomicUsize::new(0);
        let work = || {
            let mut memory = views.clone();
            while !failed.load(Ordering::Relaxed) {
                let index = next.fetch_add(1, Ordering::Relaxed);
                if index >= chunks {
                    break;
                }
                let first = done + index * chunk;
                let end = n.min(first + chunk);
                let put = |tid: usize, value| results[tid].store(value, Ordering::Relaxed);
                if span(p, scalars, memory.as_mut_slice(), first..end, put).is_err() {
                    failed.store(true, Ordering::Relaxed);
                }
            }
        };
        run_workers(workers.min(chunks), work);
    }
    !failed.into_inner()
}

pub(crate) fn run_workers(workers: usize, work: impl Fn() + Sync) {
    std::thread::scope(|scope| {
        for _ in 1..workers {
            // Without a new thread the calling one takes over its chunks.
            if std::thread::Builder::new().spawn_scoped(scope, &work).is_err() {
                break;
            }
        }
        work();
    });
}

/// The same words seen as atomics, so workers may share them without a data race.
fn atomics(words: &mut [u32]) -> &[AtomicU32] {
    // SAFETY: AtomicU32 has the size and alignment of u32, and the exclusive
    // borrow lasts as long as the returned view.
    unsafe { std::slice::from_raw_parts(words.as_mut_ptr().cast(), words.len()) }
}

/// Array arguments as the interpreter sees them.
trait Memory {
    fn len(&self, slot: usize) -> usize;
    fn load(&self, slot: usize, index: usize) -> Option<u32>;
    /// `index` has been checked by `load`.
    fn store(&mut self, slot: usize, index: usize, value: u32);
}
impl Memory for [&mut [u32]] {
    fn len(&self, slot: usize) -> usize {
        self[slot].len()
    }
    fn load(&self, slot: usize, index: usize) -> Option<u32> {
        self[slot].get(index).copied()
    }
    fn store(&mut self, slot: usize, index: usize, value: u32) {
        self[slot][index] = value;
    }
}
impl Memory for [&[AtomicU32]] {
    fn len(&self, slot: usize) -> usize {
        self[slot].len()
    }
    fn load(&self, slot: usize, index: usize) -> Option<u32> {
        self[slot].get(index).map(|v| v.load(Ordering::Relaxed))
    }
    fn store(&mut self, slot: usize, index: usize, value: u32) {
        self[slot][index].store(value, Ordering::Relaxed);
    }
}

/// Run `threads` in order, handing each return value to `put`. For a grouped
/// program `threads` starts at a group boundary and holds whole groups (the last
/// group of the run may be short).
fn span<M: Memory + ?Sized>(
    p: &Program,
    scalars: &[u32],
    arrays: &mut M,
    threads: Range<usize>,
    mut put: impl FnMut(usize, u32),
) -> Result<()> {
    let start = |tid: usize| {
        let mut r = [0u32; crate::MAX_REGS];
        r[0] = tid as u32;
        r[1..1 + scalars.len()].copy_from_slice(scalars);
        Thread { r, pc: 0, budget: p.budget }
    };
    if !grouped(p) {
        for tid in threads {
            match go(p, &mut start(tid), arrays, &mut [], &[])? {
                Stop::End(value) => put(tid, value),
                Stop::Barrier => unreachable!("BARRIER makes a program grouped"),
            }
        }
        return Ok(());
    }
    // Groups of GROUP threads share zeroed memory; each thread runs until its
    // next barrier or its end, and a barrier opens when every thread of the
    // group that has not ended waits at it (same order as synbit/cpu_ref.py).
    let offsets = shared_offsets(p);
    let words: u32 = p.shared.iter().sum();
    for first in threads.clone().step_by(GROUP as usize) {
        let count = (GROUP as usize).min(threads.end - first);
        let mut shared = vec![0u32; words as usize];
        let mut running: Vec<Option<Thread>> = (first..first + count).map(|tid| Some(start(tid))).collect();
        while running.iter().any(Option::is_some) {
            for (offset, slot) in running.iter_mut().enumerate() {
                if let Some(thread) = slot {
                    if let Stop::End(value) = go(p, thread, arrays, &mut shared, &offsets)? {
                        put(first + offset, value);
                        *slot = None;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Bits of an add, subtract, multiply or divide result. A NaN is the one NVIDIA
/// cards produce, so CPU and card agree bit for bit (the x86 would keep the
/// operand's payload). Moves, negation, min and max keep payloads everywhere.
fn arithmetic(value: f32) -> u32 {
    if value.is_nan() { 0x7FFF_FFFF } else { value.to_bits() }
}

struct Thread {
    r: [u32; crate::MAX_REGS],
    pc: usize,
    budget: u32,
}

enum Stop {
    End(u32),
    Barrier,
}

/// Runs one thread until it returns (`End`) or reaches a BARRIER (`Barrier`,
/// with `pc` after it). `shared` holds the group's shared arrays at `offsets`.
fn go<M: Memory + ?Sized>(
    p: &Program,
    t: &mut Thread,
    arrays: &mut M,
    shared: &mut [u32],
    offsets: &[u32],
) -> Result<Stop> {
    let Thread { r, pc, budget } = t;
    loop {
        {
            let here = *pc;
            let (op, d, a, b) = unpack(p.code[here]);
            *pc += 1;
            let (x, y) = if (2..=35).contains(&op) || matches!(op, 45 | 49 | 50) {
                (r[a], r[b])
            } else {
                (0, 0)
            };
            let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
            r[d] = match op {
                0 => continue,
                1 => p.consts[a],
                2 => x,
                3 => x.wrapping_add(y),
                4 => x.wrapping_sub(y),
                5 => x.wrapping_mul(y),
                6 | 7 => {
                    let (x, y) = (x as i32 as i64, y as i32 as i64);
                    if y == 0 {
                        0
                    } else {
                        let mut q = x / y;
                        let mut m = x % y;
                        if m != 0 && (x < 0) != (y < 0) {
                            q -= 1;
                            m += y;
                        }
                        if op == 6 {
                            q as u32
                        } else {
                            m as u32
                        }
                    }
                }
                8 => x.checked_div(y).unwrap_or(0),
                9 => x.checked_rem(y).unwrap_or(0),
                10 => arithmetic(fx + fy),
                11 => arithmetic(fx - fy),
                12 => arithmetic(fx * fy),
                13 => arithmetic(fx / fy),
                14 => (x == y) as u32,
                15 => (x != y) as u32,
                16 => ((x as i32) < (y as i32)) as u32,
                17 => ((x as i32) <= (y as i32)) as u32,
                18 => (x < y) as u32,
                19 => (x <= y) as u32,
                20 => (fx == fy) as u32,
                21 => (fx != fy) as u32,
                22 => (fx < fy) as u32,
                23 => (fx <= fy) as u32,
                24 => x & y,
                25 => x | y,
                26 => x ^ y,
                27 => x << (y & 31),
                28 => x >> (y & 31),
                29 => ((x as i32) >> (y & 31)) as u32,
                30 => (x == 0) as u32,
                31 => x ^ 0x80000000,
                32 => (x as i32 as f32).to_bits(),
                33 => (x as f32).to_bits(),
                34 => {
                    if (-2147483648.0..2147483648.0).contains(&fx) {
                        (fx as i32) as u32
                    } else {
                        0
                    }
                }
                35 => {
                    if (0.0..4294967296.0).contains(&fx) {
                        fx as u32
                    } else {
                        0
                    }
                }
                36 => arrays.len(a) as u32,
                37 | 38 | 42..=44 => {
                    let idx = r[b] as usize;
                    let value = arrays
                        .load(a, idx)
                        .ok_or_else(|| format!("index out of bounds at pc {here}"))?;
                    if op == 37 {
                        value
                    } else {
                        let v = r[d];
                        let stored = match op {
                            38 => v,
                            42 => value.wrapping_add(v),
                            43 if p.arrays[a] == "i32" => (value as i32).min(v as i32) as u32,
                            44 if p.arrays[a] == "i32" => (value as i32).max(v as i32) as u32,
                            43 => value.min(v),
                            44 => value.max(v),
                            _ => unreachable!(),
                        };
                        arrays.store(a, idx, stored);
                        continue;
                    }
                }
                39 | 40 => {
                    if op == 39 || r[d] == 0 {
                        let target = a | (b << 8);
                        if target <= here {
                            *budget = budget.checked_sub(1).ok_or("loop budget exhausted")?;
                        }
                        *pc = target;
                    }
                    continue;
                }
                41 => return Ok(Stop::End(r[d])),
                46 | 47 => {
                    let idx = r[b];
                    if idx >= p.shared[a] {
                        return Err(format!("index out of bounds at pc {here}"));
                    }
                    let cell = &mut shared[(offsets[a] + idx) as usize];
                    if op == 46 {
                        *cell
                    } else {
                        *cell = r[d];
                        continue;
                    }
                }
                48 => return Ok(Stop::Barrier),
                49 => x.count_ones(),
                // Dot product of the four signed bytes of two words.
                50 => x
                    .to_le_bytes()
                    .iter()
                    .zip(y.to_le_bytes())
                    .map(|(&a, b)| a as i8 as i32 * b as i8 as i32)
                    .sum::<i32>() as u32,
                // IEEE square root (correctly rounded); NaN results are one quiet NaN.
                45 => {
                    let s = fx.sqrt();
                    if s.is_nan() { 0x7FC0_0000 } else { s.to_bits() }
                }
                _ => unreachable!("verified opcode"),
            };
        }
    }
}

//! Backend "auto": each call runs on the processor or the card, whichever this
//! machine has measured to be quicker for that program at that size. Results
//! are bit-identical on both, so switching changes only the time taken.
use crate::{cpu, gpu, unpack, vulkan, Program, Result};
use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::time::Instant;

/// A program's first run tries the processor only up to this many threads: with
/// no measurement yet, a big job there could take very long.
const FIRST_CPU_THREADS: usize = 1 << 16;
/// The slower side is measured again this often (machines get busy or idle) ...
const RECHECK: u32 = 16;
/// ... and a side is only tried when it is not expected to be this much slower.
const WORTH_TRYING: f64 = 4.0;

const CPU: usize = 0;
const CARD: usize = 1;

/// Seconds of the last run on each side for one (program, size) class.
#[derive(Default, Clone, Copy)]
struct Seen {
    time: [Option<f64>; 2],
    calls: u32,
}

#[derive(Default)]
struct History {
    /// By program, then by the size class (log2 of threads, log2 of array words).
    seen: HashMap<String, HashMap<(u32, u32), Seen>>,
    /// Programs the card has already compiled: the first run is not timed.
    compiled: HashSet<(String, i32)>,
    /// The card to use per device index, looked up once.
    cards: HashMap<i32, Option<&'static str>>,
}
static HISTORY: Mutex<Option<History>> = Mutex::new(None);
/// Programs and size classes remembered; all are forgotten past these limits.
const MAX_PROGRAMS: usize = 1024;

fn with<T>(work: impl FnOnce(&mut History) -> T) -> T {
    let mut history = HISTORY.lock().unwrap_or_else(|e| e.into_inner());
    work(history.get_or_insert_with(Default::default))
}

fn find_card(device: i32) -> Option<&'static str> {
    if let Some(card) = with(|h| h.cards.get(&device).copied()) {
        return card;
    }
    let card = if gpu::in_flight_threads(device).is_ok() {
        Some("gpu")
    } else if vulkan::Resident::open(device).is_ok() {
        Some("vulkan")
    } else {
        None
    };
    with(|h| h.cards.insert(device, card));
    card
}

/// The side to use for `n` threads over `words` array words.
fn choose(classes: &mut HashMap<(u32, u32), Seen>, class: (u32, u32), n: usize) -> usize {
    // What each side would take here, guessed from the nearest measured class.
    // The processor's time shrinks and grows with the size. The card's is
    // dominated by the call itself, so it is guessed unchanged: a hopeful guess,
    // corrected by the one run it leads to.
    let size = |c: (u32, u32)| f64::from(c.0.max(c.1));
    let guess = |side: usize| -> Option<f64> {
        classes
            .iter()
            .filter_map(|(&c, s)| s.time[side].map(|t| (c, t)))
            .min_by(|a, b| (size(a.0) - size(class)).abs().total_cmp(&(size(b.0) - size(class)).abs()))
            .map(|(c, t)| if side == CARD { t } else { t * (size(class) - size(c)).exp2() })
    };
    let (cpu, card) = (guess(CPU), guess(CARD));
    let here = classes.entry(class).or_default();
    here.calls = here.calls.wrapping_add(1);
    let time = [here.time[CPU].or(cpu), here.time[CARD].or(card)];
    match (time[CPU], time[CARD]) {
        (None, None) => usize::from(n > FIRST_CPU_THREADS),
        (Some(_), None) => CARD,
        // Only the card is known: the processor gets its first try on a small job.
        (None, Some(_)) => usize::from(n > FIRST_CPU_THREADS),
        (Some(a), Some(b)) => {
            let fast = usize::from(b < a);
            let slow = 1 - fast;
            let unmeasured = here.time[slow].is_none();
            if (unmeasured || here.calls.is_multiple_of(RECHECK)) && time[slow] < time[fast].map(|t| t * WORTH_TRYING) {
                slow
            } else {
                fast
            }
        }
    }
}

/// Like `cpu::run_into`, on the side chosen; returns its backend name.
pub fn run_into(
    p: &Program,
    scalars: &[u32],
    arrays: &mut [&mut [u32]],
    out: &mut [u32],
    device: i32,
    out_in_use: bool,
    vulkan_run: impl FnOnce(&mut [&mut [u32]], &mut [u32]) -> Result<()>,
) -> Result<&'static str> {
    let card = if out.is_empty() { None } else { find_card(device) };
    let Some(card) = card else {
        cpu::run_into(p, scalars, arrays, out)?;
        return Ok("cpu");
    };
    // Programs whose threads see each other's writes (atomics, shared memory,
    // neighbours) may answer differently in another order, so they never switch.
    let free = cpu::independent(p)
        && !p.code.iter().any(|&w| matches!(unpack(w).0, 42..=44))
        && !crate::grouped(p);
    let words: usize = arrays.iter().map(|a| a.len()).sum();
    let class = (out.len().ilog2(), words.max(1).ilog2());
    let key = serde_json::to_string(p).map_err(|e| e.to_string())?;
    let side = if free {
        with(|h| {
            if h.seen.len() >= MAX_PROGRAMS && !h.seen.contains_key(&key) {
                h.seen.clear();
                h.compiled.clear();
            }
            choose(h.seen.entry(key.clone()).or_default(), class, out.len())
        })
    } else {
        CARD
    };
    let began = Instant::now();
    let mut cpu_time = None;
    let mut used = if side == CPU { "cpu" } else { card };
    let result = match used {
        "cpu" => cpu::run_measured(p, scalars, arrays, out, true).map(|time| cpu_time = Some(time)),
        "gpu" => gpu::run_into(p, scalars, arrays, out, device, out_in_use),
        _ => vulkan_run(arrays, out),
    };
    match result {
        Ok(()) => {}
        // The card ran out of memory before the kernel started: the caller's
        // data is untouched, so the processor can still answer.
        Err(e) if side == CARD && e.starts_with("CUDA error 2:") => {
            used = "cpu";
            cpu::run_into(p, scalars, arrays, out)?;
        }
        Err(e) => return Err(e),
    }
    if free && (side == CPU) == (used == "cpu") {
        let took = cpu_time.unwrap_or_else(|| began.elapsed()).as_secs_f64();
        with(|h| {
            if side == CARD && h.compiled.insert((key.clone(), device)) {
                return;
            }
            if let Some(seen) = h.seen.get_mut(&key) {
                seen.entry(class).or_default().time[side] = Some(took);
            }
        });
    }
    Ok(used)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_the_measurements() {
        let mut classes = HashMap::new();
        // Nothing known: small jobs start on the processor, big ones on the card.
        assert_eq!(choose(&mut classes, (4, 4), 16), CPU);
        assert_eq!(choose(&mut HashMap::new(), (20, 20), 1 << 20), CARD);
        classes.get_mut(&(4, 4)).unwrap().time[CPU] = Some(1e-6);
        // The card gets one try, after which the quicker side wins.
        assert_eq!(choose(&mut classes, (4, 4), 16), CARD);
        classes.get_mut(&(4, 4)).unwrap().time[CARD] = Some(1e-4);
        assert_eq!(choose(&mut classes, (4, 4), 16), CPU);
        // A far bigger job is expected to suit the card: the processor's time grows.
        assert_eq!(choose(&mut classes, (20, 20), 1 << 20), CARD);
    }
}

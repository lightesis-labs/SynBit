//! SynBit v2-v5: checked programs, checksummed program bytes, direct PTX (NVIDIA)
//! and direct SPIR-V for Vulkan (any vendor).
pub mod auto;
pub mod columns;
pub mod compiler;
pub mod coop;
pub mod cpu;
pub mod gpu;
mod ispc;
mod ispc_translate;
pub mod progfile;
pub mod ptx;
pub mod registers;
pub mod spirv;
pub mod structure;
pub(crate) mod tables;
pub mod vulkan;

use serde::{Deserialize, Serialize};

pub type Result<T> = std::result::Result<T, String>;
pub const NAMES: [&str; 51] = [
    "NOP", "CONST", "MOV", "ADD", "SUB", "MUL", "IDIV", "IMOD", "UDIV", "UMOD", "FADD", "FSUB",
    "FMUL", "FDIV", "EQ", "NE", "ILT", "ILE", "ULT", "ULE", "FEQ", "FNE", "FLT", "FLE", "AND",
    "OR", "XOR", "SHL", "SHR", "SAR", "NOT", "FNEG", "I2F", "U2F", "F2I", "F2U", "LEN", "LOAD",
    "STORE", "JMP", "JZ", "RET", "ATOMIC_ADD", "ATOMIC_MIN", "ATOMIC_MAX", "SQRT", "SLOAD",
    "SSTORE", "BARRIER", "POPC", "DP4A",
];
/// A program with up to LEGACY_REGS registers is written in the older formats; one that
/// needs more is format v6, up to MAX_REGS (an instruction names a register with 8 bits).
pub const LEGACY_REGS: usize = 64;
pub const MAX_REGS: usize = 256;
pub(crate) const KINDS: [&str; NAMES.len()] = [
    "---", "rk-", "rr-", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr",
    "rrr", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr", "rrr",
    "rrr", "rrr", "rrr", "rrr", "rr-", "rr-", "rr-", "rr-", "rr-", "rr-", "rs-", "rsr", "rsr",
    "-tt", "rtt", "r--", "rsr", "rsr", "rsr", "rr-", "rhr", "rhr", "---",
    "rr-", "rrr",
];
/// Shared memory (bitmap v5): at most 8 arrays and 4096 words (16 KiB) per group,
/// the work-group memory every Vulkan device must offer.
pub const MAX_SHARED: usize = 8;
pub const MAX_SHARED_WORDS: u32 = 4096;
/// Threads per group: thread t belongs to group t / GROUP.
pub const GROUP: u32 = 256;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Program {
    pub code: Vec<u32>,
    pub consts: Vec<u32>,
    pub n_regs: usize,
    pub scalars: Vec<String>,
    pub arrays: Vec<String>,
    pub returns: String,
    pub budget: u32,
    #[serde(default)]
    pub scalar_names: Vec<String>,
    #[serde(default)]
    pub array_names: Vec<String>,
    /// Word count of each shared array (bitmap v5).
    #[serde(default)]
    pub shared: Vec<u32>,
}

/// True when threads must run in groups of GROUP: the program has shared
/// memory or barriers (opcodes 46-48).
pub fn grouped(p: &Program) -> bool {
    !p.shared.is_empty() || p.code.iter().any(|w| matches!(w & 255, 46..=48))
}

/// Word offset of each shared array inside the group's shared memory.
pub fn shared_offsets(p: &Program) -> Vec<u32> {
    p.shared
        .iter()
        .scan(0u32, |at, &n| {
            let start = *at;
            *at += n;
            Some(start)
        })
        .collect()
}

pub fn unpack(w: u32) -> (usize, usize, usize, usize) {
    (
        (w & 255) as usize,
        ((w >> 8) & 255) as usize,
        ((w >> 16) & 255) as usize,
        (w >> 24) as usize,
    )
}

/// Which arrays `p` can change (targets of STORE and the atomics). The others
/// still hold the caller's data after a run, so they need not be copied back.
pub(crate) fn written_arrays(p: &Program) -> Vec<bool> {
    let mut written = vec![false; p.arrays.len()];
    for &word in &p.code {
        let (op, _, slot, _) = unpack(word);
        if NAMES.get(op).is_some_and(|name| *name == "STORE" || name.starts_with("ATOMIC_")) {
            if let Some(flag) = written.get_mut(slot) {
                *flag = true;
            }
        }
    }
    written
}

pub fn verify(p: &Program) -> Result<()> {
    if p.code.is_empty() || p.code.len() >= 65536 {
        return Err("bad code size".into());
    }
    if p.n_regs < 1 + p.scalars.len() || p.n_regs > MAX_REGS {
        return Err("bad register count".into());
    }
    if p.scalars.len() > 16 || p.arrays.len() > 8 {
        return Err("too many arguments".into());
    }
    if p.scalars
        .iter()
        .chain(&p.arrays)
        .any(|t| !matches!(t.as_str(), "i32" | "u32" | "f32"))
        || !matches!(p.returns.as_str(), "none" | "i32" | "u32" | "f32")
    {
        return Err("bad argument or return type".into());
    }
    if p.shared.len() > MAX_SHARED
        || p.shared.iter().any(|&n| n == 0 || n > MAX_SHARED_WORDS)
        || p.shared.iter().map(|&n| n as u64).sum::<u64>() > MAX_SHARED_WORDS as u64
    {
        return Err(format!(
            "shared memory: at most {MAX_SHARED} arrays, {MAX_SHARED_WORDS} words in total"
        ));
    }
    // The reference CUDA interpreter has a signed 32-bit backward-jump counter.
    if p.budget > i32::MAX as u32 {
        return Err("loop budget exceeds signed 32-bit range".into());
    }
    for (pc, &word) in p.code.iter().enumerate() {
        let (op, d, a, b) = unpack(word);
        let kinds = KINDS
            .get(op)
            .ok_or_else(|| format!("pc {pc}: unknown opcode {op}"))?
            .as_bytes();
        let fields = if kinds[1] == b't' {
            vec![(kinds[0], d), (b't', a | (b << 8))]
        } else {
            vec![(kinds[0], d), (kinds[1], a), (kinds[2], b)]
        };
        for (kind, v) in fields {
            let limit = match kind {
                b'r' => p.n_regs,
                b'k' => p.consts.len(),
                b's' => p.arrays.len(),
                b'h' => p.shared.len(),
                b't' => p.code.len(),
                _ => 1,
            };
            if v >= limit {
                return Err(format!("pc {pc}: {} operand out of range", NAMES[op]));
            }
        }
        if matches!(op, 42..=44) && p.arrays[a] == "f32" {
            return Err(format!("pc {pc}: atomic requires an integer array"));
        }
    }
    if !matches!(p.code.last().unwrap() & 255, 39 | 41) {
        return Err("code can run past its end".into());
    }
    Ok(())
}

pub fn dispatch(input: &str) -> Result<serde_json::Value> {
    use serde_json::{json, Value};
    let request: Value = serde_json::from_str(input).map_err(|e| e.to_string())?;
    let op = request["op"].as_str().ok_or("missing operation")?;
    if op == "compile" {
        return Ok(json!(compiler::compile(
            &request["tree"],
            match request.get("budget") {
                None => 1 << 24,
                Some(v) => v.as_u64().ok_or("bad loop budget")?,
            }
        )?));
    }
    if op == "decode" {
        let data: Vec<u8> =
            serde_json::from_value(request["data"].clone()).map_err(|e| e.to_string())?;
        return Ok(json!(progfile::decode(&data)?));
    }
    let p: Program =
        serde_json::from_value(request["program"].clone()).map_err(|e| e.to_string())?;
    verify(&p)?;
    match op {
        "verify" => Ok(json!(true)),
        "ispc" => Ok(json!(if !grouped(&p) && cpu::independent(&p) {
            ispc_translate::translate(&p)
        } else {
            None
        })),
        "encode" => Ok(json!(progfile::encode(&p)?)),
        "ptx" => Ok(json!(ptx::translate_with(
            &p,
            u32::try_from(request["arch"].as_u64().ok_or("missing GPU architecture")?)
                .map_err(|_| "bad GPU architecture")?,
            match request.get("fast") {
                None => false,
                Some(v) => v.as_bool().ok_or("bad fast flag")?,
            }
        )?)),
        "spirv" => Ok(json!(spirv::translate(
            &p,
            match request.get("denorm_preserve") {
                None => true,
                Some(v) => v.as_bool().ok_or("bad denorm_preserve flag")?,
            }
        )?)),
        "cpu" | "gpu" | "vulkan" => {
            let n = request["n"].as_u64().ok_or("missing thread count")?;
            let n = u32::try_from(n).map_err(|_| "thread count exceeds u32")?;
            let scalars: Vec<u32> =
                serde_json::from_value(request["scalars"].clone()).map_err(|e| e.to_string())?;
            let mut arrays: Vec<Vec<u32>> =
                serde_json::from_value(request["arrays"].clone()).map_err(|e| e.to_string())?;
            if scalars.len() != p.scalars.len() || arrays.len() != p.arrays.len() {
                return Err("wrong number of arguments".into());
            }
            let device = match request.get("device") {
                None => 0,
                Some(v) => i32::try_from(v.as_i64().ok_or("bad device index")?)
                    .map_err(|_| "bad device index")?,
            };
            let (out, kernel_ms) = match op {
                "cpu" => (cpu::run(&p, n, &scalars, &mut arrays)?, None),
                "gpu" => (gpu::run(&p, n, &scalars, &mut arrays, device)?, None),
                _ => vulkan::run(&p, n, &scalars, &mut arrays, device)?,
            };
            Ok(json!({"out": out, "arrays": arrays, "kernel_ms": kernel_ms}))
        }
        _ => Err(format!("unknown operation: {op}")),
    }
}

// JSON boundary keeps the C ABI small; returned strings belong to Rust.
// No device memory crosses this boundary; only the Vulkan sequence call below
// borrows the caller's host arrays, to avoid copying bulk data through JSON.
use std::ffi::{c_char, CStr, CString};
/// # Safety
/// `input` must point to a valid NUL-terminated UTF-8 C string until this returns.
#[no_mangle]
pub unsafe extern "C" fn synbit_request(input: *const c_char) -> *mut c_char {
    let result = std::panic::catch_unwind(|| {
        if input.is_null() {
            return Err("null request".to_string());
        }
        let s = unsafe { CStr::from_ptr(input) }
            .to_str()
            .map_err(|e| e.to_string())?;
        dispatch(s)
    });
    let value = match result {
        Ok(Ok(v)) => serde_json::json!({"ok": v}),
        Ok(Err(e)) => serde_json::json!({"error": e}),
        Err(_) => serde_json::json!({"error": "Rust core panicked"}),
    };
    CString::new(value.to_string()).unwrap().into_raw()
}
/// # Safety
/// `s` must be a pointer returned by `synbit_request`, freed exactly once.
#[no_mangle]
pub unsafe extern "C" fn synbit_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

#[derive(serde::Deserialize)]
struct RunRequest {
    backend: String,
    /// The Python CPU binding already tried its own compiler (including fault recovery).
    #[serde(default)]
    interpreted: bool,
    program: Program,
    scalars: Vec<u32>,
    #[serde(default)]
    device: i32,
    /// Vulkan only: measure GPU kernel time with a one-shot session.
    #[serde(default)]
    timing: bool,
    /// CUDA only: the output memory has been written before (the caller reuses
    /// it), so pinning it for the copy back pays. Same results either way.
    #[serde(default)]
    out_in_use: bool,
}

/// One kept Vulkan session per device for `synbit_run`, with the kernel key of
/// each program it has built. Rebuilt after any failed call, so a fault or
/// device error never leaves stale state behind.
struct KeptVulkan {
    device: i32,
    session: vulkan::Resident,
    keys: std::collections::HashMap<String, u64>,
}
static KEPT_VULKAN: std::sync::Mutex<Vec<KeptVulkan>> = std::sync::Mutex::new(Vec::new());
/// Kernels built per kept session; the session is reopened when this is reached.
const MAX_VULKAN_KERNELS: usize = 256;

fn vulkan_kept(
    p: &Program,
    scalars: &[u32],
    arrays: &mut [&mut [u32]],
    out: &mut [u32],
    device: i32,
) -> Result<()> {
    let mut kept = KEPT_VULKAN.lock().unwrap_or_else(|e| e.into_inner());
    let index = match kept.iter().position(|k| k.device == device) {
        Some(i) if kept[i].keys.len() < MAX_VULKAN_KERNELS => i,
        found => {
            if let Some(i) = found {
                kept.remove(i);
            }
            let session = vulkan::Resident::open(device)?;
            kept.push(KeptVulkan { device, session, keys: Default::default() });
            kept.len() - 1
        }
    };
    let k = &mut kept[index];
    let result = (|| {
        let text = serde_json::to_string(p).map_err(|e| e.to_string())?;
        let next = k.keys.len() as u64;
        let (key, new) = match k.keys.get(&text) {
            Some(&key) => (key, false),
            None => (next, true),
        };
        // Buffer ids: 0 is the output, 1.. the arrays; same sizes reuse buffers.
        let ids: Vec<u64> = (1..=arrays.len() as u64).collect();
        for (id, array) in ids.iter().zip(arrays.iter()) {
            k.session.upload(*id, array)?;
        }
        k.session.run(key, new.then_some(p), out.len() as u32, scalars, &ids, 0, false)?;
        if new {
            k.keys.insert(text, key);
        }
        k.session.download(0, out)?;
        for ((id, array), written) in ids.iter().zip(arrays.iter_mut()).zip(written_arrays(p)) {
            if written {
                k.session.download(*id, array)?;
            }
        }
        Ok(())
    })();
    if result.is_err() {
        kept.remove(index);
    }
    result
}

/// Run `n` threads of one program over caller-owned memory: the JSON part only
/// carries the program and scalars; arrays are read and updated in place and
/// the return values written to `out`, without converting data to text. CUDA
/// keeps its context and compiled kernels between calls (see gpu.rs).
/// Vulkan keeps one session per device too, unless `timing` asks for GPU
/// timestamps (one-shot session). Reply: `{"ok": {"kernel_ms": ...}}`.
///
/// # Safety
/// `input` must be a valid NUL-terminated string. `buffers[i]` must point to
/// `lens[i]` writable u32 words for each `i < count`, `out` to `n` writable
/// words, and none of them may overlap.
#[no_mangle]
pub unsafe extern "C" fn synbit_run(
    input: *const c_char,
    buffers: *const *mut u32,
    lens: *const usize,
    count: usize,
    out: *mut u32,
    n: usize,
) -> *mut c_char {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if input.is_null()
            || (count > 0 && (buffers.is_null() || lens.is_null()))
            || (n > 0 && out.is_null())
        {
            return Err("null input".to_string());
        }
        let text = CStr::from_ptr(input).to_str().map_err(|e| e.to_string())?;
        let request: RunRequest = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let threads = u32::try_from(n).map_err(|_| "thread count exceeds u32")?;
        let mut slices: Vec<&mut [u32]> = Vec::with_capacity(count);
        for i in 0..count {
            let pointer = *buffers.add(i);
            let len = *lens.add(i);
            if pointer.is_null() && len > 0 {
                return Err("null buffer".into());
            }
            slices.push(if len == 0 { &mut [] } else { std::slice::from_raw_parts_mut(pointer, len) });
        }
        let out: &mut [u32] = if n == 0 { &mut [] } else { std::slice::from_raw_parts_mut(out, n) };
        // Shared memory between arguments would make the answer depend on how
        // each backend copies or splits the work.
        let mut spans: Vec<(usize, usize)> = slices
            .iter()
            .map(|a| &**a)
            .chain([&*out])
            .filter(|a| !a.is_empty())
            .map(|a| (a.as_ptr() as usize, a.as_ptr() as usize + std::mem::size_of_val(a)))
            .collect();
        spans.sort_unstable();
        if spans.windows(2).any(|pair| pair[1].0 < pair[0].1) {
            return Err("argument buffers overlap".into());
        }
        let p = &request.program;
        verify(p)?;
        if request.scalars.len() != p.scalars.len() || slices.len() != p.arrays.len() {
            return Err("wrong number of arguments".into());
        }
        let mut used = None;
        let kernel_ms = match request.backend.as_str() {
            "auto" => {
                let vulkan = |arrays: &mut [&mut [u32]], out: &mut [u32]| {
                    vulkan_kept(p, &request.scalars, arrays, out, request.device)
                };
                used = Some(auto::run_into(p, &request.scalars, &mut slices, out, request.device, request.out_in_use, vulkan)?);
                None
            }
            "cpu" => {
                cpu::run_measured(p, &request.scalars, &mut slices, out, !request.interpreted)?;
                None
            }
            "gpu" => gpu::run_into(p, &request.scalars, &mut slices, out, request.device, request.out_in_use)
                .map(|()| None)?,
            "vulkan" if !request.timing => {
                if n > 0 {
                    vulkan_kept(p, &request.scalars, &mut slices, out, request.device)?;
                }
                None
            }
            "vulkan" => {
                let step = vulkan::Step {
                    program: 0,
                    n: threads,
                    scalars: request.scalars.clone(),
                    arrays: (1..=slices.len()).collect(),
                    out: 0,
                };
                let mut all = vec![out];
                all.extend(slices);
                let timing = vulkan::run_steps(
                    std::slice::from_ref(p),
                    &[step],
                    &mut all,
                    1,
                    request.device,
                )?;
                timing.gpu_ms.first().copied()
            }
            other => return Err(format!("unknown backend: {other}")),
        };
        // `backend` names the side "auto" picked; null otherwise.
        Ok(serde_json::json!({ "kernel_ms": kernel_ms, "backend": used }))
    }))
    .unwrap_or_else(|_| Err("Rust core panicked".into()));
    let response = match result {
        Ok(value) => serde_json::json!({"ok": value}),
        Err(error) => serde_json::json!({"error": error}),
    };
    CString::new(response.to_string())
        .expect("JSON escapes NUL")
        .into_raw()
}

#[derive(serde::Deserialize)]
struct StepsRequest {
    programs: Vec<Program>,
    steps: Vec<vulkan::Step>,
    repeats: u32,
    #[serde(default)]
    device: i32,
}

/// Vulkan launch sequence over caller-owned memory, so bulk data is not copied
/// through JSON. `input` describes programs and steps; the reply holds timings.
///
/// # Safety
/// `input` must be a valid NUL-terminated string. `buffers[i]` must point to
/// `lens[i]` writable u32 words for each `i < count`, and no two may overlap.
#[no_mangle]
pub unsafe extern "C" fn synbit_vulkan_steps(
    input: *const c_char,
    buffers: *const *mut u32,
    lens: *const usize,
    count: usize,
) -> *mut c_char {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if input.is_null() || (count > 0 && (buffers.is_null() || lens.is_null())) {
            return Err("null input".to_string());
        }
        let text = CStr::from_ptr(input).to_str().map_err(|e| e.to_string())?;
        let request: StepsRequest = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let mut slices = Vec::with_capacity(count);
        for i in 0..count {
            let pointer = *buffers.add(i);
            if pointer.is_null() {
                return Err("null buffer".into());
            }
            slices.push(std::slice::from_raw_parts_mut(pointer, *lens.add(i)));
        }
        let timing = vulkan::run_steps(
            &request.programs,
            &request.steps,
            &mut slices,
            request.repeats,
            request.device,
        )?;
        serde_json::to_value(timing).map_err(|e| e.to_string())
    }))
    .unwrap_or_else(|_| Err("Rust core panicked".into()));
    let response = match result {
        Ok(value) => serde_json::json!({"ok": value}),
        Err(error) => serde_json::json!({"error": error}),
    };
    CString::new(response.to_string())
        .expect("JSON escapes NUL")
        .into_raw()
}

/// Long-lived Vulkan context (device, kernels and arrays kept between calls).
/// `input` is a JSON operation; `data`/`len` is caller memory read by `upload`
/// and written by `download`, and may be null with length 0 otherwise.
///
/// # Safety
/// `input` must be a valid NUL-terminated string; `data` must point to `len`
/// writable u32 words when `len > 0`.
#[no_mangle]
pub unsafe extern "C" fn synbit_vulkan_resident(
    input: *const c_char,
    data: *mut u32,
    len: usize,
) -> *mut c_char {
    unsafe { resident(input, data, len, vulkan::resident_call) }
}

/// The same kept context on a CUDA card: operations `open`, `upload`,
/// `download`, `free`, `run`, `flush` and `close` as in `synbit_vulkan_resident`.
///
/// # Safety
/// As `synbit_vulkan_resident`.
#[no_mangle]
pub unsafe extern "C" fn synbit_cuda_resident(
    input: *const c_char,
    data: *mut u32,
    len: usize,
) -> *mut c_char {
    unsafe { resident(input, data, len, gpu::resident_call) }
}

type ResidentCall = fn(&serde_json::Value, &mut [u32]) -> Result<serde_json::Value>;

/// # Safety
/// As `synbit_vulkan_resident`.
unsafe fn resident(input: *const c_char, data: *mut u32, len: usize, call: ResidentCall) -> *mut c_char {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if input.is_null() || (len > 0 && data.is_null()) {
            return Err("null input".to_string());
        }
        let text = CStr::from_ptr(input).to_str().map_err(|e| e.to_string())?;
        let request: serde_json::Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let slice: &mut [u32] =
            if len == 0 { &mut [] } else { std::slice::from_raw_parts_mut(data, len) };
        call(&request, slice)
    }))
    .unwrap_or_else(|_| Err("Rust core panicked".into()));
    let response = match result {
        Ok(value) => serde_json::json!({"ok": value}),
        Err(error) => serde_json::json!({"error": error}),
    };
    CString::new(response.to_string())
        .expect("JSON escapes NUL")
        .into_raw()
}

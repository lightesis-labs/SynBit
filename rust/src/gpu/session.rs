// Arrays and compiled kernels kept on a CUDA card between calls, with the same
// operations and fault reporting as the Vulkan resident context (vulkan.rs).
// Included inside `mod api`.

/// Launches that may wait in the stream before the session waits for them.
const QUEUE_DEPTH: usize = 64;
/// Argument block of one launch: 8 array addresses, 8 lengths, 16 scalars
/// (the limits `verify` enforces).
const LENGTHS_AT: usize = 8 * 8;
const SCALARS_AT: usize = LENGTHS_AT + 8 * 4;
const ARGUMENT_BYTES: usize = SCALARS_AT + 16 * 4;
/// Scratch memory of the table operations that a session keeps between calls: allocating
/// and freeing it again for every sort took a tenth to a fifth of the call.
const SPARE_WORDS: usize = (128 << 20) / 4;
/// Most scratch allocations kept, so that many small ones cannot pile up.
const SPARE_COUNT: usize = 64;

struct Built {
    function: Handle,
    scalars: usize,
    arrays: usize,
}

#[derive(Clone, Copy)]
struct Held {
    ptr: u64,
    words: usize,
    /// Words allocated; a shorter content reuses the allocation.
    capacity: usize,
}

/// Arrays the table operations made for themselves; no caller can name them.
fn scratch(id: u64) -> bool {
    id & crate::tables::INTERNAL != 0
}

struct Session {
    /// Owns the context, which is current on no thread between calls.
    kernel: Kernel,
    /// Highest fault code raised since the queue was last empty.
    status: u64,
    /// Argument blocks of the queued launches, on the card and in pinned host
    /// memory: a block is not reused until the queue has drained.
    ring: u64,
    staged: *mut u8,
    held: HashMap<u64, Held>,
    /// Allocations dropped while launches that may use them were still queued, with
    /// their size when they are scratch that may be used again.
    retired: Vec<(u64, Option<usize>)>,
    /// Scratch ready for reuse as (words, address), oldest first.
    spare: std::collections::VecDeque<(usize, u64)>,
    kernels: HashMap<u64, Built>,
    /// Output of each launch not yet waited for.
    queued: Vec<u64>,
    /// The first fault of launches that finished while no caller was waiting.
    deferred: Option<String>,
}

// SAFETY: the raw handles are only used through `current`, under the lock of
// the registry entry that owns the session.
unsafe impl Send for Session {}

impl Drop for Session {
    fn drop(&mut self) {
        let staged = self.staged;
        // Destroying the context (Kernel::drop) releases everything on the card;
        // pinned host memory is freed first, while the context still exists.
        if let Err(error) = self.current(|s| unsafe {
            let d = &s.kernel.driver;
            d.check((d.cu_ctx_synchronize)())?;
            d.check((d.host_free)(staged.cast()))
        }) {
            eprintln!("CUDA session cleanup failed: {error}");
        }
    }
}

impl Session {
    fn open(device: i32) -> Result<Self> {
        unsafe {
            // Current on this thread until popped below; dropped with the
            // session, or here if an allocation fails.
            let kernel = Kernel::open_device(device)?;
            let d = &kernel.driver;
            let status = d.alloc(&[0i32])?;
            let ring = d.alloc_empty(QUEUE_DEPTH * ARGUMENT_BYTES)?;
            let mut staged = std::ptr::null_mut();
            d.check((d.host_alloc)(&mut staged, QUEUE_DEPTH * ARGUMENT_BYTES, 0))?;
            let mut floating = std::ptr::null_mut();
            d.check((d.cu_ctx_pop_current_v2)(&mut floating))?;
            Ok(Self {
                kernel,
                status,
                ring,
                staged: staged.cast(),
                held: HashMap::new(),
                retired: vec![],
                spare: Default::default(),
                kernels: HashMap::new(),
                queued: vec![],
                deferred: None,
            })
        }
    }

    /// Run `work` with the session's context current on the calling thread.
    fn current<T>(&mut self, work: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let d = &self.kernel.driver;
        d.check(unsafe { (d.cu_ctx_push_current_v2)(self.kernel.context) })?;
        let result = work(self);
        let d = &self.kernel.driver;
        let mut popped = std::ptr::null_mut();
        let left = d.check(unsafe { (d.cu_ctx_pop_current_v2)(&mut popped) });
        result.and_then(|value| left.map(|()| value))
    }

    /// Wait for the queued launches; a fault is kept in `deferred`.
    fn complete(&mut self) {
        if self.queued.is_empty() {
            return;
        }
        let d = &self.kernel.driver;
        let mut code = [0i32];
        let outcome = d
            .check(unsafe { (d.cu_ctx_synchronize)() })
            .and_then(|()| d.download(self.status, &mut code))
            .and_then(|()| fault(code[0]));
        let outs = std::mem::take(&mut self.queued);
        if let Err(error) = outcome {
            // No output of launches that include a failed one is trustworthy.
            for id in outs {
                self.release(id);
            }
            self.deferred.get_or_insert(error);
        }
        self.sweep();
    }

    fn flush(&mut self) -> Result<()> {
        self.complete();
        self.deferred.take().map_or(Ok(()), Err)
    }

    /// Forget `id`. Waiting here would report a queued fault from the wrong call,
    /// so memory a queued launch may use is freed once the queue has drained.
    fn release(&mut self, id: u64) {
        if let Some(held) = self.held.remove(&id) {
            self.retired.push((held.ptr, scratch(id).then_some(held.capacity)));
            if self.queued.is_empty() {
                self.sweep();
            }
        }
    }

    /// Free retired allocations, keeping the latest scratch; no launch is queued.
    fn sweep(&mut self) {
        for (ptr, words) in std::mem::take(&mut self.retired) {
            match words {
                Some(words) if words <= SPARE_WORDS => self.spare.push_back((words, ptr)),
                _ => self.discard(ptr),
            }
        }
        let mut kept: usize = self.spare.iter().map(|&(words, _)| words).sum();
        while kept > SPARE_WORDS || self.spare.len() > SPARE_COUNT {
            let Some((words, ptr)) = self.spare.pop_front() else { break };
            kept -= words;
            self.discard(ptr);
        }
    }

    fn discard(&mut self, ptr: u64) {
        let d = &self.kernel.driver;
        if let Err(error) = d.check(unsafe { (d.cu_mem_free_v2)(ptr) }) {
            self.deferred.get_or_insert(error);
        }
    }

    /// Refuse an allocation that would leave the card less than a sixteenth of
    /// its memory: other programs need room, and a driver asked for more than
    /// the card has may page it to the computer's memory instead of failing.
    fn room_for(&self, bytes: usize) -> Result<()> {
        let d = &self.kernel.driver;
        let (mut free, mut total) = (0, 0);
        d.check(unsafe { (d.cu_mem_get_info)(&mut free, &mut total) })?;
        if bytes <= free.saturating_sub(total / 16) {
            Ok(())
        } else {
            Err(format!("not enough card memory: {bytes} bytes wanted, {free} of {total} free"))
        }
    }

    /// Give `id` room for `words`, reusing its allocation when it is big enough.
    fn reserve(&mut self, id: u64, words: usize) -> Result<u64> {
        if let Some(held) = self.held.get_mut(&id) {
            if held.capacity >= words {
                held.words = words;
                return Ok(held.ptr);
            }
            self.release(id);
        }
        let bytes = words.checked_mul(4).ok_or("array too large")?;
        if scratch(id) {
            // The newest of the right size; kernels write scratch before they read it.
            if let Some(at) = self.spare.iter().rposition(|&(size, _)| size == words) {
                if let Some((_, ptr)) = self.spare.remove(at) {
                    self.held.insert(id, Held { ptr, words, capacity: words });
                    return Ok(ptr);
                }
            }
        }
        if self.room_for(bytes).is_err() && !self.retired.is_empty() {
            // Retired memory may be what fills the card: wait for it and retry.
            self.complete();
        }
        if self.room_for(bytes).is_err() {
            // Kept scratch is the next thing to give back.
            for (_, ptr) in std::mem::take(&mut self.spare) {
                self.discard(ptr);
            }
        }
        self.room_for(bytes)?;
        let ptr = self.kernel.driver.alloc_empty(bytes)?;
        self.held.insert(id, Held { ptr, words, capacity: words });
        Ok(ptr)
    }

    fn upload(&mut self, id: u64, data: &[u32]) -> Result<()> {
        self.flush()?;
        array_len(data.len())?;
        let ptr = self.reserve(id, data.len())?;
        self.kernel.driver.upload(ptr, data)
    }

    fn download(&mut self, id: u64, out: &mut [u32]) -> Result<()> {
        self.flush()?;
        let held = *self.held.get(&id).ok_or("unknown device array")?;
        if held.words != out.len() {
            return Err("download length differs from the stored array".into());
        }
        self.kernel.driver.download(held.ptr, out)
    }

    /// Run `n` threads of the program named `key` over stored arrays and store
    /// their return values under `out`. `program` is only needed the first time.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        key: u64,
        program: Option<&Program>,
        n: u32,
        scalars: &[u32],
        arrays: &[u64],
        out: u64,
        defer: bool,
    ) -> Result<()> {
        let (scalar_count, array_count) = match (self.kernels.get(&key), program) {
            (Some(built), _) => (built.scalars, built.arrays),
            (None, Some(p)) => {
                verify(p)?;
                (p.scalars.len(), p.arrays.len())
            }
            (None, None) => return Err("unknown kernel: send the program".into()),
        };
        if scalars.len() != scalar_count || arrays.len() != array_count {
            return Err("wrong number of arguments".into());
        }
        if arrays.contains(&out) {
            // `out` is cleared below, so the kernel would not see this argument.
            return Err("output array is also an argument".into());
        }
        if arrays.iter().any(|id| !self.held.contains_key(id)) {
            return Err("unknown device array".into());
        }
        if n == 0 {
            self.release(out);
            return Ok(());
        }
        let launched = self.enqueue(key, program, n, scalars, arrays, out);
        // A failed run leaves no output behind, neither partial nor from an earlier call.
        if launched.is_err() {
            self.release(out);
            return launched;
        }
        self.queued.push(out);
        if defer {
            Ok(())
        } else {
            self.flush()
        }
    }

    fn enqueue(
        &mut self,
        key: u64,
        program: Option<&Program>,
        n: u32,
        scalars: &[u32],
        arrays: &[u64],
        out: u64,
    ) -> Result<()> {
        if !self.kernels.contains_key(&key) {
            let p = program.ok_or("unknown kernel: send the program")?;
            let function = unsafe { self.kernel.load(p)?.1 };
            self.kernels.insert(key, Built { function, scalars: scalars.len(), arrays: arrays.len() });
        }
        if self.queued.len() >= QUEUE_DEPTH {
            self.flush()?;
        }
        let out = self.reserve(out, n as usize)?;
        let at = self.queued.len() * ARGUMENT_BYTES;
        let block = self.ring + at as u64;
        let mut bytes = [0u8; ARGUMENT_BYTES];
        for (i, id) in arrays.iter().enumerate() {
            let held = self.held.get(id).ok_or("unknown device array")?;
            bytes[i * 8..][..8].copy_from_slice(&held.ptr.to_ne_bytes());
            bytes[LENGTHS_AT + i * 4..][..4].copy_from_slice(&array_len(held.words)?.to_ne_bytes());
        }
        for (i, value) in scalars.iter().enumerate() {
            bytes[SCALARS_AT + i * 4..][..4].copy_from_slice(&value.to_ne_bytes());
        }
        let args = Arguments {
            out,
            status: self.status,
            table: block,
            lengths: block + LENGTHS_AT as u64,
            scalars: block + SCALARS_AT as u64,
        };
        let function = self.kernels[&key].function;
        let d = &self.kernel.driver;
        let stream = std::ptr::null_mut();
        unsafe {
            // SAFETY: `at` stays inside the pinned ring, whose block is free
            // until the queue drains.
            let staged = self.staged.add(at);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), staged, ARGUMENT_BYTES);
            d.check((d.upload_async)(block, staged.cast(), ARGUMENT_BYTES, stream))?;
            if self.queued.is_empty() {
                d.check((d.zero_async)(self.status, 0, 4, stream))?;
            }
            d.check((d.zero_async)(out, 0, n as usize * 4, stream))?;
            self.kernel.enqueue(function, &args, n, stream, false)
        }
    }
}

/// Called with the session's context current.
impl crate::tables::Card for Session {
    fn words(&self, id: u64) -> Option<usize> {
        self.held.get(&id).map(|held| held.words)
    }

    fn reserve(&mut self, id: u64, words: usize) -> Result<()> {
        Session::reserve(self, id, words).map(|_| ())
    }

    fn download(&mut self, id: u64, out: &mut [u32]) -> Result<()> {
        Session::download(self, id, out)
    }

    fn free(&mut self, id: u64) {
        self.release(id);
    }

    fn launch(&mut self, key: u64, program: &Program, n: u32, scalars: &[u32], arrays: &[u64], out: u64) -> Result<()> {
        self.run(key, Some(program), n, scalars, arrays, out, true)
    }

    fn flush(&mut self) -> Result<()> {
        Session::flush(self)
    }
}

type Sessions = HashMap<u64, std::sync::Arc<Mutex<Session>>>;
/// All open sessions, addressed by number so the C boundary stays small.
static SESSIONS: Mutex<Option<(u64, Sessions)>> = Mutex::new(None);

/// One session operation described by JSON; `data` is the caller's memory for
/// `upload` (read) and `download` (written).
pub fn resident_call(request: &serde_json::Value, data: &mut [u32]) -> Result<serde_json::Value> {
    let op = request["op"].as_str().ok_or("missing operation")?;
    let num = |name: &str| request[name].as_u64().ok_or_else(|| format!("missing {name}"));
    if op == "open" {
        let device = match request.get("device") {
            None => 0,
            Some(v) => i32::try_from(v.as_i64().ok_or("bad device index")?).map_err(|_| "bad device index")?,
        };
        let session = std::sync::Arc::new(Mutex::new(Session::open(device)?));
        let mut guard = SESSIONS.lock().map_err(|_| "CUDA registry poisoned")?;
        let (last, sessions) = guard.get_or_insert_with(Default::default);
        *last += 1;
        sessions.insert(*last, session);
        return Ok(serde_json::json!({ "ctx": *last }));
    }
    let ctx = num("ctx")?;
    // The registry is locked only to find the session: waiting for one card must
    // not stop calls on another one.
    let session = {
        let mut guard = SESSIONS.lock().map_err(|_| "CUDA registry poisoned")?;
        let (_, sessions) = guard.get_or_insert_with(Default::default);
        if op == "close" {
            sessions.remove(&ctx);
            return Ok(serde_json::json!(true));
        }
        std::sync::Arc::clone(sessions.get(&ctx).ok_or("unknown CUDA context")?)
    };
    let mut session = session.lock().map_err(|_| "CUDA context poisoned")?;
    if crate::tables::OPS.contains(&op) {
        return session.current(|s| crate::tables::call(s, op, request));
    }
    session.current(|s| match op {
        "alloc" => {
            let words = u32::try_from(num("words")?).map_err(|_| "array exceeds u32 indexing")?;
            s.reserve(num("id")?, words as usize).map(|_| ())
        }
        "upload" => s.upload(num("id")?, data),
        "download" => s.download(num("id")?, data),
        "free" => {
            s.release(num("id")?);
            Ok(())
        }
        "flush" => s.flush(),
        "run" => {
            let program: Option<Program> = match request.get("program") {
                None | Some(serde_json::Value::Null) => None,
                Some(v) => Some(serde_json::from_value(v.clone()).map_err(|e| e.to_string())?),
            };
            let n = u32::try_from(num("n")?).map_err(|_| "thread count exceeds u32")?;
            let scalars: Vec<u32> =
                serde_json::from_value(request["scalars"].clone()).map_err(|e| e.to_string())?;
            let arrays: Vec<u64> =
                serde_json::from_value(request["arrays"].clone()).map_err(|e| e.to_string())?;
            let defer = request.get("defer").and_then(|v| v.as_bool()).unwrap_or(false);
            s.run(num("key")?, program.as_ref(), n, &scalars, &arrays, num("out")?, defer)
        }
        _ => Err(format!("unknown operation: {op}")),
    })?;
    Ok(serde_json::json!(true))
}

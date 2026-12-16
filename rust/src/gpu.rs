//! Minimal dynamically loaded CUDA Driver API. No CUDA Toolkit or NVRTC.
use crate::{ptx, verify, Program, Result};
use libloading::Library;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::Mutex;

type Handle = *mut c_void;
macro_rules! driver {
    ($($name:ident => $symbol:literal: $ty:ty),* $(,)?) => {
        struct Driver { _library: Library, $($name: $ty,)* }
        impl Driver {
            unsafe fn load() -> Result<Self> {
                let library = unsafe { Library::new(if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" }) }.map_err(|e| e.to_string())?;
                $(let $name = *unsafe { library.get::<$ty>(concat!($symbol, "\0").as_bytes()) }.map_err(|e| e.to_string())?;)*
                Ok(Self { _library: library, $($name,)* })
            }
        }
    }
}
// CUDA Driver API uses the system calling convention (stdcall on Windows).
mod api {
    use super::*;
    driver! {
        cu_init => "cuInit": unsafe extern "system" fn(c_uint) -> c_int,
        cu_device_get => "cuDeviceGet": unsafe extern "system" fn(*mut c_int, c_int) -> c_int,
        cu_device_get_attribute => "cuDeviceGetAttribute": unsafe extern "system" fn(*mut c_int, c_int, c_int) -> c_int,
        cu_ctx_create_v2 => "cuCtxCreate_v2": unsafe extern "system" fn(*mut Handle, c_uint, c_int) -> c_int,
        cu_ctx_destroy_v2 => "cuCtxDestroy_v2": unsafe extern "system" fn(Handle) -> c_int,
        cu_ctx_synchronize => "cuCtxSynchronize": unsafe extern "system" fn() -> c_int,
        cu_ctx_push_current_v2 => "cuCtxPushCurrent_v2": unsafe extern "system" fn(Handle) -> c_int,
        cu_ctx_pop_current_v2 => "cuCtxPopCurrent_v2": unsafe extern "system" fn(*mut Handle) -> c_int,
        cu_module_unload => "cuModuleUnload": unsafe extern "system" fn(Handle) -> c_int,
        cu_mem_free_v2 => "cuMemFree_v2": unsafe extern "system" fn(u64) -> c_int,
        cu_get_error_string => "cuGetErrorString": unsafe extern "system" fn(c_int, *mut *const c_char) -> c_int,
        cu_module_load_data_ex => "cuModuleLoadDataEx": unsafe extern "system" fn(*mut Handle, *const c_void, u32, *mut c_int, *mut *mut c_void) -> c_int,
        cu_module_get_function => "cuModuleGetFunction": unsafe extern "system" fn(*mut Handle, Handle, *const c_char) -> c_int,
        cu_mem_alloc_v2 => "cuMemAlloc_v2": unsafe extern "system" fn(*mut u64, usize) -> c_int,
        cu_mem_get_info => "cuMemGetInfo_v2": unsafe extern "system" fn(*mut usize, *mut usize) -> c_int,
        cu_memcpy_hto_d_v2 => "cuMemcpyHtoD_v2": unsafe extern "system" fn(u64, *const c_void, usize) -> c_int,
        cu_memcpy_dto_h_v2 => "cuMemcpyDtoH_v2": unsafe extern "system" fn(*mut c_void, u64, usize) -> c_int,
        cu_memset_d8_v2 => "cuMemsetD8_v2": unsafe extern "system" fn(u64, u8, usize) -> c_int,
        stream_create => "cuStreamCreate": unsafe extern "system" fn(*mut Handle, u32) -> c_int,
        stream_sync => "cuStreamSynchronize": unsafe extern "system" fn(Handle) -> c_int,
        host_alloc => "cuMemHostAlloc": unsafe extern "system" fn(*mut Handle, usize, u32) -> c_int,
        host_free => "cuMemFreeHost": unsafe extern "system" fn(Handle) -> c_int,
        host_register => "cuMemHostRegister_v2": unsafe extern "system" fn(*mut c_void, usize, c_uint) -> c_int,
        host_unregister => "cuMemHostUnregister": unsafe extern "system" fn(*mut c_void) -> c_int,
        upload_async => "cuMemcpyHtoDAsync_v2": unsafe extern "system" fn(u64, *const c_void, usize, Handle) -> c_int,
        download_async => "cuMemcpyDtoHAsync_v2": unsafe extern "system" fn(*mut c_void, u64, usize, Handle) -> c_int,
        zero_async => "cuMemsetD8Async": unsafe extern "system" fn(u64, u8, usize, Handle) -> c_int,
        cu_launch_kernel => "cuLaunchKernel": unsafe extern "system" fn(Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Handle, *mut *mut c_void, *mut *mut c_void) -> c_int,
    }
    impl Driver {
        fn check(&self, code: c_int) -> Result<()> {
            if code == 0 {
                return Ok(());
            }
            let mut message = std::ptr::null();
            unsafe {
                (self.cu_get_error_string)(code, &mut message);
            }
            let message = if message.is_null() {
                "unknown error".into()
            } else {
                unsafe { CStr::from_ptr(message) }.to_string_lossy()
            };
            Err(format!("CUDA error {code}: {message}"))
        }
        fn alloc_empty(&self, bytes: usize) -> Result<u64> {
            let mut ptr = 0;
            // Safety: the driver writes one device address into `ptr`.
            unsafe {
                self.check((self.cu_mem_alloc_v2)(&mut ptr, bytes.max(4)))?;
            }
            Ok(ptr)
        }
        /// Runs one synchronous copy with a big host range pinned where it lies: from or to pinned
        /// memory the copy engine runs at ~22 GB/s, ordinary memory is staged by the driver at
        /// 5-10 GB/s and pinning costs ~45% of the copy, so it pays from ~16 MB
        /// (SYNBIT_PIN_UPLOAD_MB changes that for both directions; 0 turns it off). If the range
        /// cannot be pinned (already registered, refused) or another copy is pinning, the plain copy
        /// gives the same bytes.
        ///
        /// Returns the driver's code: the caller handles `INVALID_VALUE`.
        ///
        /// # Safety
        /// `host` must stay valid for `bytes` during `copy`.
        unsafe fn pinned(&self, host: *mut c_void, bytes: usize, copy: impl FnOnce() -> c_int) -> c_int {
            // A range is only unregistered by the call that registered it, under `PIN_LOCK`.
            let held = if bytes >= pin_threshold() {
                PIN_LOCK.try_lock().ok().and_then(|guard| {
                    ((self.host_register)(host, bytes, 0) == 0).then_some(guard)
                })
            } else {
                None
            };
            let code = copy();
            if held.is_some() {
                (self.host_unregister)(host);
            }
            code
        }
        /// Copies `data` to the card.
        fn upload<T>(&self, ptr: u64, data: &[T]) -> Result<()> {
            let bytes = std::mem::size_of_val(data);
            if bytes == 0 {
                return Ok(());
            }
            let source = data.as_ptr() as *mut c_void;
            // Safety: `source` stays valid for `bytes` while `data` is borrowed.
            unsafe {
                let code = self.pinned(source, bytes, || (self.cu_memcpy_hto_d_v2)(ptr, source, bytes));
                if code != INVALID_VALUE {
                    return self.check(code);
                }
                // Another thread has part of this range pinned: the driver refuses a copy that
                // starts inside a pinned range and ends after it. A private copy overlaps nobody's.
                let own = std::slice::from_raw_parts(source.cast::<u8>(), bytes).to_vec();
                self.check((self.cu_memcpy_hto_d_v2)(ptr, own.as_ptr().cast(), bytes))
            }
        }
        fn alloc<T>(&self, data: &[T]) -> Result<u64> {
            let ptr = self.alloc_empty(std::mem::size_of_val(data))?;
            self.upload(ptr, data)?;
            Ok(ptr)
        }
        /// Copies from the card into memory that may never have been touched.
        fn download<T>(&self, ptr: u64, out: &mut [T]) -> Result<()> {
            self.download_to(ptr, out, false)
        }
        /// `in_use`: the pages of `out` have been written before. Only then is it pinned:
        /// pinning fresh memory gained nothing and calls came out slower.
        fn download_to<T>(&self, ptr: u64, out: &mut [T], in_use: bool) -> Result<()> {
            let bytes = std::mem::size_of_val(out);
            if bytes == 0 {
                return Ok(());
            }
            let target: *mut c_void = out.as_mut_ptr().cast();
            // Safety: `target` stays valid for `bytes` while `out` is borrowed; `own` has `bytes`.
            unsafe {
                let copy = || (self.cu_memcpy_dto_h_v2)(target, ptr, bytes);
                let code = if in_use { self.pinned(target, bytes, copy) } else { copy() };
                if code != INVALID_VALUE {
                    return self.check(code);
                }
                // As in `upload`.
                let mut own = vec![0u8; bytes];
                self.check((self.cu_memcpy_dto_h_v2)(own.as_mut_ptr().cast(), ptr, bytes))?;
                std::ptr::copy_nonoverlapping(own.as_ptr(), target.cast::<u8>(), bytes);
                Ok(())
            }
        }
    }
    const INVALID_VALUE: c_int = 1; // CUDA_ERROR_INVALID_VALUE
    static PIN_LOCK: Mutex<()> = Mutex::new(());
    fn pin_threshold() -> usize {
        static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *MIN.get_or_init(|| {
            let mb = std::env::var("SYNBIT_PIN_UPLOAD_MB").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(16.0);
            if mb <= 0.0 { usize::MAX } else { (mb * 1048576.0) as usize }
        })
    }
    // A compiled kernel in its own context. Destroying the context releases all
    // modules and allocations, including when an earlier operation failed, and
    // restores the caller's context. It is current on the thread that opened it.
    pub(super) struct Kernel {
        driver: Driver,
        context: Handle,
        function: Handle,
        block: u32,
        max_launch: u32,
        /// Compute capability, major * 10 + minor.
        arch: u32,
    }
    impl Drop for Kernel {
        fn drop(&mut self) {
            if !self.context.is_null() {
                if let Err(error) = self
                    .driver
                    .check(unsafe { (self.driver.cu_ctx_destroy_v2)(self.context) })
                {
                    eprintln!("CUDA context cleanup failed: {error}");
                }
            }
        }
    }
    // Device addresses of the kernel's out, status, array table, lengths and scalars.
    struct Arguments {
        out: u64,
        status: u64,
        table: u64,
        lengths: u64,
        scalars: u64,
    }
    impl Kernel {
        unsafe fn open(p: &Program, device: i32) -> Result<Self> {
            let mut kernel = Self::open_device(device)?;
            kernel.function = kernel.load(p)?.1;
            Ok(kernel)
        }
        /// A context on `device` (current on this thread) with no kernel loaded.
        unsafe fn open_device(device: i32) -> Result<Self> {
            let d = Driver::load()?;
            d.check((d.cu_init)(0))?;
            let mut dev = 0;
            d.check((d.cu_device_get)(&mut dev, device))?;
            let (mut major, mut minor) = (0, 0);
            d.check((d.cu_device_get_attribute)(&mut major, 75, dev))?;
            d.check((d.cu_device_get_attribute)(&mut minor, 76, dev))?;
            let (mut max_threads, mut max_grid) = (0, 0);
            d.check((d.cu_device_get_attribute)(&mut max_threads, 1, dev))?;
            d.check((d.cu_device_get_attribute)(&mut max_grid, 5, dev))?;
            let block = 256u32.min(max_threads as u32);
            let mut kernel = Kernel {
                driver: d,
                context: std::ptr::null_mut(),
                function: std::ptr::null_mut(),
                block,
                arch: (major * 10 + minor) as u32,
                // Keep each launch bounded by the device grid limit. Kernels still
                // enforce per-thread budgets; display watchdog limits are OS policy.
                // A multiple of the block: launches of grouped programs start at group boundaries.
                max_launch: ((max_grid as u64 * block as u64).min(u32::MAX as u64) as u32) / block * block,
            };
            let d = &kernel.driver;
            d.check((d.cu_ctx_create_v2)(&mut kernel.context, 0, dev))?;
            Ok(kernel)
        }
        /// Compile `p` into this kernel's context; returns its module and entry point.
        unsafe fn load(&self, p: &Program) -> Result<(Handle, Handle)> {
            let d = &self.driver;
            if crate::grouped(p) && self.block != crate::GROUP {
                return Err(format!("this device cannot run {}-thread groups", crate::GROUP));
            }
            let source = CString::new(ptx::translate(p, self.arch)?).map_err(|e| e.to_string())?;
            let mut module = std::ptr::null_mut();
            // NVIDIA's optimiser has miscompiled jumps that do not nest into
            // loops and ifs (a loop entered in the middle lost its budget), so
            // such bitmaps, which only damage or hand assembly produce, are
            // loaded unoptimised. 7 is CU_JIT_OPTIMIZATION_LEVEL, value 0.
            let mut option: c_int = 7;
            let mut level: *mut c_void = std::ptr::null_mut();
            let options = u32::from(crate::structure::structure(p).is_none());
            d.check((d.cu_module_load_data_ex)(
                &mut module,
                source.as_ptr().cast(),
                options,
                &mut option,
                &mut level,
            ))?;
            let mut function = std::ptr::null_mut();
            let found = (d.cu_module_get_function)(&mut function, module, c"kernel".as_ptr());
            if let Err(error) = d.check(found) {
                (d.cu_module_unload)(module);
                return Err(error);
            }
            Ok((module, function))
        }
        /// Run threads 0..n of `function` and wait; a kernel fault becomes an error.
        unsafe fn launch(&self, function: Handle, args: &Arguments, n: u32) -> Result<()> {
            self.enqueue(function, args, n, std::ptr::null_mut(), true)
        }
        unsafe fn enqueue(&self, function: Handle, args: &Arguments, n: u32, stream: Handle, wait: bool) -> Result<()> {
            let d = &self.driver;
            let mut base = 0u32;
            while base < n {
                let mut count = self.max_launch.min(n - base);
                let mut launch_base = base;
                let (mut out, mut status) = (args.out, args.status);
                let (mut table, mut lengths, mut scalars) =
                    (args.table, args.lengths, args.scalars);
                let mut params = [
                    (&mut out as *mut u64).cast(),
                    (&mut status as *mut u64).cast(),
                    (&mut table as *mut u64).cast(),
                    (&mut lengths as *mut u64).cast(),
                    (&mut scalars as *mut u64).cast(),
                    (&mut launch_base as *mut u32).cast(),
                    (&mut count as *mut u32).cast(),
                ];
                if wait {
                    d.check((d.cu_memset_d8_v2)(status, 0, 4))?;
                }
                d.check((d.cu_launch_kernel)(
                    function,
                    count.div_ceil(self.block),
                    1,
                    1,
                    self.block,
                    1,
                    1,
                    0,
                    stream,
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                ))?;
                base += count;
                if !wait {
                    continue;
                }
                d.check((d.cu_ctx_synchronize)())?;
                let mut code = [0i32];
                d.download(args.status, &mut code)?;
                fault(code[0])?;
            }
            Ok(())
        }
    }
    /// One context per device shared by all one-shot runs: created on first use
    /// and kept, with its compiled kernels and buffers, so later calls skip
    /// context creation and PTX compilation. Between calls it is current on no
    /// thread; a call pushes it onto the calling thread under the cache lock.
    struct Shared {
        device: i32,
        kernel: Kernel,
        modules: HashMap<String, (Handle, Handle)>,
        /// Reused device buffers: out, status, table, lengths, scalars, arrays...
        buffers: Vec<(u64, usize)>,
    }
    // Safety: the raw handles are only used while SHARED's lock is held.
    unsafe impl Send for Shared {}
    static SHARED: Mutex<Vec<Shared>> = Mutex::new(Vec::new());
    /// Compiled kernels kept per device; all are unloaded when this is reached.
    const MAX_MODULES: usize = 256;
    impl Shared {
        unsafe fn open(device: i32) -> Result<Self> {
            let kernel = Kernel::open_device(device)?;
            let mut floating = std::ptr::null_mut();
            kernel.driver.check((kernel.driver.cu_ctx_pop_current_v2)(&mut floating))?;
            Ok(Self { device, kernel, modules: HashMap::new(), buffers: vec![] })
        }
        /// Device buffer number `slot` with room for at least `bytes`.
        unsafe fn buffer(&mut self, slot: usize, bytes: usize) -> Result<u64> {
            let bytes = bytes.max(4);
            if self.buffers.len() <= slot {
                self.buffers.resize(slot + 1, (0, 0));
            }
            let (ptr, capacity) = self.buffers[slot];
            if capacity >= bytes {
                return Ok(ptr);
            }
            let d = &self.kernel.driver;
            if ptr != 0 {
                self.buffers[slot] = (0, 0);
                d.check((d.cu_mem_free_v2)(ptr))?;
            }
            let ptr = d.alloc_empty(bytes)?;
            self.buffers[slot] = (ptr, bytes);
            Ok(ptr)
        }
        unsafe fn function(&mut self, p: &Program) -> Result<Handle> {
            let key = serde_json::to_string(p).map_err(|e| e.to_string())?;
            if let Some(&(_, function)) = self.modules.get(&key) {
                return Ok(function);
            }
            if self.modules.len() >= MAX_MODULES {
                for (_, (module, _)) in self.modules.drain() {
                    self.kernel.driver.check((self.kernel.driver.cu_module_unload)(module))?;
                }
            }
            let loaded = self.kernel.load(p)?;
            self.modules.insert(key, loaded);
            Ok(loaded.1)
        }
        unsafe fn run<A: AsMut<[u32]>>(
            &mut self,
            p: &Program,
            scalars: &[u32],
            arrays: &mut [A],
            out: &mut [u32],
            out_in_use: bool,
        ) -> Result<()> {
            let function = self.function(p)?;
            let (mut pointers, mut lens) = (vec![], vec![]);
            for (i, array) in arrays.iter_mut().enumerate() {
                let array = array.as_mut();
                lens.push(array_len(array.len())?);
                let ptr = self.buffer(5 + i, std::mem::size_of_val(array))?;
                self.kernel.driver.upload(ptr, array)?;
                pointers.push(ptr);
            }
            let args = Arguments {
                out: self.buffer(0, out.len() * 4)?,
                status: self.buffer(1, 4)?,
                table: self.buffer(2, pointers.len() * 8)?,
                lengths: self.buffer(3, lens.len() * 4)?,
                scalars: self.buffer(4, scalars.len() * 4)?,
            };
            let d = &self.kernel.driver;
            d.upload(args.table, &pointers)?;
            d.upload(args.lengths, &lens)?;
            d.upload(args.scalars, scalars)?;
            d.check((d.cu_memset_d8_v2)(args.out, 0, out.len() * 4))?;
            self.kernel.launch(function, &args, array_len(out.len())?)?;
            d.download_to(args.out, out, out_in_use)?;
            for ((array, ptr), written) in arrays.iter_mut().zip(pointers).zip(crate::written_arrays(p)) {
                if written {
                    // Just uploaded from, so already in use.
                    d.download_to(ptr, array.as_mut(), true)?;
                }
            }
            Ok(())
        }
    }
    /// Run `out.len()` threads on `device` over caller memory (updated in place).
    pub(super) fn execute<A: AsMut<[u32]>>(
        p: &Program,
        scalars: &[u32],
        arrays: &mut [A],
        out: &mut [u32],
        device: i32,
        out_in_use: bool,
    ) -> Result<()> {
        let mut cache = SHARED.lock().unwrap_or_else(|e| e.into_inner());
        let index = match cache.iter().position(|s| s.device == device) {
            Some(index) => index,
            None => {
                cache.push(unsafe { Shared::open(device)? });
                cache.len() - 1
            }
        };
        let shared = &mut cache[index];
        // All unsafe calls are contained here and in Driver; pointers refer to
        // live caller buffers, and CUDA copies complete before returning.
        let result = unsafe {
            let d = &shared.kernel.driver;
            d.check((d.cu_ctx_push_current_v2)(shared.kernel.context))
                .and_then(|()| {
                    let result = shared.run(p, scalars, arrays, out, out_in_use);
                    let mut popped = std::ptr::null_mut();
                    let d = &shared.kernel.driver;
                    result.and(d.check((d.cu_ctx_pop_current_v2)(&mut popped)))
                })
        };
        // Program faults (bounds, budget) leave the context usable; a driver
        // error may not, so the context is destroyed and rebuilt next call.
        if matches!(&result, Err(e) if e.starts_with("CUDA error")) {
            cache.remove(index);
        }
        result
    }
    fn array_len(len: usize) -> Result<u32> {
        u32::try_from(len).map_err(|_| "array exceeds u32 indexing".to_string())
    }
    /// Threads device `device` can keep in flight at once.
    pub fn in_flight_threads(device: i32) -> Result<usize> {
        unsafe {
            let d = Driver::load()?;
            d.check((d.cu_init)(0))?;
            let mut dev = 0;
            d.check((d.cu_device_get)(&mut dev, device))?;
            // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, ..._MAX_THREADS_PER_MULTIPROCESSOR
            let (mut multiprocessors, mut per_multiprocessor) = (0, 0);
            d.check((d.cu_device_get_attribute)(&mut multiprocessors, 16, dev))?;
            d.check((d.cu_device_get_attribute)(&mut per_multiprocessor, 39, dev))?;
            Ok(multiprocessors as usize * per_multiprocessor as usize)
        }
    }
    include!("gpu/pipeline.rs");
    include!("gpu/session.rs");

    /// What a kernel left in its status word.
    fn fault(code: i32) -> Result<()> {
        match code {
            0 => Ok(()),
            1 => Err("index out of bounds".into()),
            2 => Err("loop budget exhausted".into()),
            v => Err(format!("GPU fault {v}")),
        }
    }

    /// A kernel whose buffers stay on the device between runs.
    pub struct Resident {
        kernel: Kernel,
        args: Arguments,
        arrays: Vec<u64>,
        capacities: Vec<usize>,
        lens: Vec<u32>,
        max_threads: usize,
        /// Entry points; stage 0 is the program the session was opened with.
        stages: Vec<Handle>,
        shape: (Vec<String>, Vec<String>),
    }
    impl Resident {
        /// `capacities[i]` is the largest element count array i will ever hold,
        /// `max_threads` the largest `n` of a run. Use from the opening thread only.
        pub fn open(
            p: &Program,
            scalars: &[u32],
            capacities: &[usize],
            max_threads: usize,
            device: i32,
        ) -> Result<Self> {
            verify(p)?;
            if scalars.len() != p.scalars.len() || capacities.len() != p.arrays.len() {
                return Err("wrong number of arguments".into());
            }
            array_len(max_threads)?;
            unsafe {
                let kernel = Kernel::open(p, device)?;
                let d = &kernel.driver;
                let mut arrays = Vec::with_capacity(capacities.len());
                for &capacity in capacities {
                    array_len(capacity)?;
                    arrays.push(d.alloc_empty(capacity * 4)?);
                }
                let lens = vec![0u32; capacities.len()];
                let args = Arguments {
                    out: d.alloc_empty(max_threads * 4)?,
                    status: d.alloc(&[0i32])?,
                    table: d.alloc(&arrays)?,
                    lengths: d.alloc(&lens)?,
                    scalars: d.alloc(scalars)?,
                };
                Ok(Self {
                    stages: vec![kernel.function],
                    shape: (p.arrays.clone(), p.scalars.clone()),
                    kernel,
                    args,
                    arrays,
                    capacities: capacities.to_vec(),
                    lens,
                    max_threads,
                })
            }
        }
        /// Replace the contents of array `index`; its length becomes `data.len()`.
        pub fn upload(&mut self, index: usize, data: &[u32]) -> Result<()> {
            if data.len() > self.capacities[index] {
                return Err("data exceeds the array capacity".into());
            }
            let d = &self.kernel.driver;
            d.upload(self.arrays[index], data)?;
            self.lens[index] = data.len() as u32;
            d.upload(self.args.lengths, &self.lens)
        }
        /// Run `out.len()` threads of stage 0 and copy their results back.
        pub fn run(&mut self, out: &mut [u32]) -> Result<()> {
            self.run_stage(0, out.len())?;
            self.kernel.driver.download(self.args.out, out)
        }
        /// Add a program that works on the same arrays and scalars (same names,
        /// types and order), e.g. a second pass over what stage 0 left in a
        /// scratch array. Returns its stage number.
        pub fn add_stage(&mut self, p: &Program) -> Result<usize> {
            verify(p)?;
            if (&p.arrays, &p.scalars) != (&self.shape.0, &self.shape.1) {
                return Err("stage arrays and scalars must match stage 0".into());
            }
            self.stages.push(unsafe { self.kernel.load(p)?.1 });
            Ok(self.stages.len() - 1)
        }
        /// Replace the scalar arguments, shared by all stages.
        pub fn set_scalars(&mut self, scalars: &[u32]) -> Result<()> {
            if scalars.len() != self.shape.1.len() {
                return Err("wrong number of scalars".into());
            }
            self.kernel.driver.upload(self.args.scalars, scalars)
        }
        /// Run `threads` threads of one stage and wait. Their return values are
        /// left in the out buffer, which the next stage may overwrite.
        pub fn run_stage(&mut self, stage: usize, threads: usize) -> Result<()> {
            if threads > self.max_threads {
                return Err("more threads than the session was opened for".into());
            }
            let function = *self.stages.get(stage).ok_or("no such stage")?;
            let threads = u32::try_from(threads).map_err(|_| "too many threads".to_string())?;
            unsafe { self.kernel.launch(function, &self.args, threads) }
        }
        /// Copy the first `out.len()` return values of the last stage run.
        pub fn read_results(&self, out: &mut [u32]) -> Result<()> {
            if out.len() > self.max_threads {
                return Err("more results than the session holds".into());
            }
            self.kernel.driver.download(self.args.out, out)
        }
    }
}
pub use api::{in_flight_threads, resident_call, BatchPipeline, Resident};

/// Programs that each take the answers of the step before them, one thread per
/// request. A stage's arrays are (answers) or (table, answers); it has no
/// scalars and returns the next answers. Returns the type of the last answers.
pub fn check_chain<'a>(table: &str, mut answer: &'a str, stages: &'a [Program]) -> Result<&'a str> {
    for (index, stage) in stages.iter().enumerate() {
        verify(stage)?;
        let reads_table = stage.arrays.len() == 2;
        let fits = match stage.arrays.as_slice() {
            [input] => input == answer,
            [first, input] => first == table && input == answer,
            _ => false,
        };
        if !fits || !stage.scalars.is_empty() || stage.returns == "none" {
            return Err(format!(
                "stage {} must take ({answer}) or ({table}, {answer}), no scalars, and return a value",
                index + 1
            ));
        }
        if reads_table && writes_first_array(stage) {
            return Err("batch table must be read-only".into());
        }
        answer = &stage.returns;
    }
    Ok(answer)
}

/// Whether a kernel stores into its first array (stores and atomics).
pub fn writes_first_array(program: &Program) -> bool {
    program.code.iter().any(|&word| {
        let (op, _, array, _) = crate::unpack(word);
        matches!(op, 38 | 42..=44) && array == 0
    })
}
/// Run threads 0..n on CUDA device `device`; arrays are updated in place.
pub fn run<A: AsMut<[u32]>>(
    p: &Program,
    n: u32,
    scalars: &[u32],
    arrays: &mut [A],
    device: i32,
) -> Result<Vec<u32>> {
    let mut out = vec![0u32; n as usize];
    run_into(p, scalars, arrays, &mut out, device, false)?;
    Ok(out)
}
/// Like `run` with `out.len()` threads, writing their return values into `out`.
/// `out_in_use` says `out` has been written before; it only picks how to copy.
pub fn run_into<A: AsMut<[u32]>>(
    p: &Program,
    scalars: &[u32],
    arrays: &mut [A],
    out: &mut [u32],
    device: i32,
    out_in_use: bool,
) -> Result<()> {
    verify(p)?;
    if scalars.len() != p.scalars.len() || arrays.len() != p.arrays.len() {
        return Err("wrong number of arguments".into());
    }
    if out.is_empty() {
        return Ok(());
    }
    api::execute(p, scalars, arrays, out, device, out_in_use)
}

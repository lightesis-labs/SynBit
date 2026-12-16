//! Vendor-neutral GPU execution through Vulkan compute (NVIDIA, AMD, Intel,
//! Android; macOS through a portability driver such as MoltenVK).
//!
//! Devices must guarantee exact f32 behaviour (denormals, signed zero,
//! Inf/NaN, round-to-nearest-even); others are rejected rather than giving
//! results that differ from the CPU reference.
use crate::{spirv, tables, verify, Program, Result};
use ash::vk;
use std::{
    collections::HashMap,
    sync::{atomic::{AtomicBool, Ordering}, Arc, Mutex, OnceLock},
};

fn check<T>(result: std::result::Result<T, vk::Result>, what: &str) -> Result<T> {
    result.map_err(|e| format!("Vulkan {what} failed: {e:?}"))
}

/// A process-wide instance keeps the loader and driver alive across sessions.
struct VulkanInstance {
    _entry: ash::Entry,
    instance: ash::Instance,
}

impl VulkanInstance {
    fn shared() -> Result<&'static ash::Instance> {
        static INSTANCE: OnceLock<Result<VulkanInstance>> = OnceLock::new();
        INSTANCE
            .get_or_init(Self::open)
            .as_ref()
            .map(|root| &root.instance)
            .map_err(Clone::clone)
    }

    fn open() -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|e| format!("Vulkan loader not available: {e}"))?;
        let available = check(
            unsafe { entry.enumerate_instance_extension_properties(None) },
            "listing instance extensions",
        )?;
        // Portability drivers (e.g. MoltenVK) are only listed when asked for.
        let portability = available
            .iter()
            .any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == ash::khr::portability_enumeration::NAME));
        let extensions = [ash::khr::portability_enumeration::NAME.as_ptr()];
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
        let mut info = vk::InstanceCreateInfo::default().application_info(&app);
        if portability {
            info = info.enabled_extension_names(&extensions)
                .flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        let instance = check(unsafe { entry.create_instance(&info, None) }, "instance creation")?;
        Ok(Self { _entry: entry, instance })
    }
}

/// Sessions on the same adapter share one device and queue. Their resources are separate.
struct SharedDevice {
    device: ash::Device,
    queue: Mutex<vk::Queue>,
    opened: Opened,
    // Mỗi phần tử của DEVICES giữ kết quả riêng. Khi mất card, thử lại
    // trên thiết bị mới. Hai luồng trên hai card không chờ nhau ở bước thử.
    features: OnceLock<Result<spirv::Features>>,
    // Thiết bị có chạy hết vòng lặp dài không; thử khi gặp chương trình có vòng lặp đầu tiên.
    keeps_loops: OnceLock<bool>,
    lost: AtomicBool,
}

impl SharedDevice {
    fn shared(instance: &ash::Instance, index: i32) -> Result<Arc<Self>> {
        static DEVICES: Mutex<Option<HashMap<i32, Arc<SharedDevice>>>> = Mutex::new(None);
        let mut cache = DEVICES.lock().map_err(|_| "Vulkan device cache poisoned")?;
        let devices = cache.get_or_insert_with(HashMap::new);
        if let Some(device) = devices.get(&index) {
            if !device.lost.load(Ordering::Acquire) {
                return Ok(Arc::clone(device));
            }
        }
        let device = Arc::new(Self::open(instance, index)?);
        devices.insert(index, Arc::clone(&device));
        Ok(device)
    }

    fn submit(&self, commands: &[vk::CommandBuffer], fence: vk::Fence) -> Result<()> {
        let d = &self.device;
        unsafe {
            check(d.reset_fences(&[fence]), "fence reset")?;
            let submitted = {
                // Vulkan requires external synchronization for calls using the same queue.
                let queue = self.queue.lock().map_err(|_| "Vulkan queue poisoned")?;
                d.queue_submit(*queue, &[vk::SubmitInfo::default().command_buffers(commands)], fence)
            };
            if submitted == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.lost.store(true, Ordering::Release);
            }
            check(submitted, "submission")?;
            let waited = d.wait_for_fences(&[fence], true, u64::MAX);
            if waited == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.lost.store(true, Ordering::Release);
            } else if waited.is_err() {
                // Keep submitted resources alive until the queue is done, even on a wait error.
                let queue = self.queue.lock().map_err(|_| "Vulkan queue poisoned")?;
                check(d.queue_wait_idle(*queue), "waiting for the Vulkan queue after a fence error")?;
            }
            check(waited, "waiting for the GPU")
        }
    }
}

impl Drop for SharedDevice {
    fn drop(&mut self) {
        unsafe { self.device.destroy_device(None) };
    }
}

/// Owns the resources of one run, including on error.
struct Session {
    instance: &'static ash::Instance,
    shared: Arc<SharedDevice>,
    features: spirv::Features,
    /// Set only for the session that runs the loop probe itself.
    probing_loops: bool,
    buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
    kernels: Vec<Kernel>,
    descriptor_pool: vk::DescriptorPool,
    command_pool: vk::CommandPool,
    fence: vk::Fence,
    query_pool: vk::QueryPool,
}

impl Drop for Session {
    fn drop(&mut self) {
        let d = self.device();
        unsafe {
            // All submissions wait on this session's fence. Recorded work can be discarded.
            d.destroy_query_pool(self.query_pool, None);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.command_pool, None);
            d.destroy_descriptor_pool(self.descriptor_pool, None);
            for k in &self.kernels {
                k.destroy(d);
            }
            for &(buffer, memory) in &self.buffers {
                d.destroy_buffer(buffer, None);
                d.free_memory(memory, None);
            }
        }
    }
}

/// The compiled form of one program.
#[derive(Clone, Copy, Default)]
struct Kernel {
    /// Threads per workgroup (a group of 256 for programs with shared memory).
    local: u32,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Kernel {
    unsafe fn destroy(&self, d: &ash::Device) {
        d.destroy_pipeline(self.pipeline, None);
        d.destroy_pipeline_layout(self.pipeline_layout, None);
        d.destroy_descriptor_set_layout(self.set_layout, None);
        d.destroy_shader_module(self.module, None);
    }
}

/// One launch of a sequence: `n` threads of `programs[program]`, with its
/// output and array arguments taken from the shared buffers by index.
#[derive(serde::Deserialize)]
pub struct Step {
    pub program: usize,
    pub n: u32,
    pub scalars: Vec<u32>,
    pub arrays: Vec<usize>,
    pub out: usize,
}

/// Times of each repetition in milliseconds: wall time from submitting the
/// kernels until the GPU signals completion, and the GPU's own timestamps
/// (empty when the queue has none). Transfers are not included.
#[derive(serde::Serialize)]
pub struct Timing {
    pub ms: Vec<f64>,
    pub gpu_ms: Vec<f64>,
}

#[derive(Clone, Copy)]
struct Opened {
    physical: vk::PhysicalDevice,
    family: u32,
    memory_budget: bool,
    /// The driver promises denormal preservation for f32.
    denorm_preserve: bool,
}

/// A device-local storage buffer with a host-visible staging twin. A buffer kept by
/// `Resident` gets the twin only when the CPU first writes or reads it (`with_host`):
/// until then `host` is null and `mapped` 0.
#[derive(Clone, Copy)]
struct Pair {
    gpu: vk::Buffer,
    host: vk::Buffer,
    bytes: u64,
    /// Address of the host buffer's memory, mapped once for its whole life (freeing it unmaps it).
    /// Mapping again for every transfer made the first touch of each page fault again:
    /// filling a 16 MB staging buffer took about twice as long as plain memory.
    mapped: usize,
}

impl SharedDevice {
    fn open(instance: &ash::Instance, index: i32) -> Result<Self> {
        let devices = check(
            unsafe { instance.enumerate_physical_devices() },
            "listing devices",
        )?;
        let physical = *usize::try_from(index)
            .ok()
            .and_then(|i| devices.get(i))
            .ok_or_else(|| format!("Vulkan device index {index} not found ({} available)", devices.len()))?;
        let props = unsafe { instance.get_physical_device_properties(physical) };
        if props.api_version < vk::API_VERSION_1_2 {
            return Err("Vulkan device must support API version 1.2".into());
        }
        let mut controls = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut controls);
        unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
        if controls.shader_signed_zero_inf_nan_preserve_float32 == 0
            || controls.shader_rounding_mode_rte_float32 == 0
        {
            return Err("Vulkan device cannot guarantee exact f32 results \
                        (signed zero/Inf/NaN or rounding control missing)"
                .into());
        }
        let denorm_preserve = controls.shader_denorm_preserve_float32 != 0;
        let family = unsafe { instance.get_physical_device_queue_family_properties(physical) }
            .iter()
            .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or("Vulkan device has no compute queue")? as u32;
        let device_extensions = check(
            unsafe { instance.enumerate_device_extension_properties(physical) },
            "listing device extensions",
        )?;
        // The portability subset must be enabled whenever a driver offers it.
        let extensions: Vec<_> = device_extensions
            .iter()
            .filter_map(|e| e.extension_name_as_c_str().ok())
            .filter(|&n| n == ash::khr::portability_subset::NAME || n == ash::ext::memory_budget::NAME)
            .collect();
        let memory_budget = extensions.contains(&ash::ext::memory_budget::NAME);
        let names: Vec<_> = extensions.iter().map(|n| n.as_ptr()).collect();
        let priorities = [1.0];
        let queue = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue))
            .enabled_extension_names(&names);
        let device = check(
            unsafe { instance.create_device(physical, &info, None) },
            "device creation",
        )?;
        let queue = Mutex::new(unsafe { device.get_device_queue(family, 0) });
        Ok(Self {
            device,
            queue,
            opened: Opened { physical, family, memory_budget, denorm_preserve },
            features: OnceLock::new(),
            keeps_loops: OnceLock::new(),
            lost: AtomicBool::new(false),
        })
    }
}

impl Session {
    fn open(index: i32) -> Result<(Self, Opened)> {
        let instance = VulkanInstance::shared()?;
        let shared = SharedDevice::shared(instance, index)?;
        let opened = shared.opened;
        let features = shared.features.get_or_init(|| {
            let trial = spirv::Features { native_compare: true, fast_div: true };
            device_features(Self::new(instance, Arc::clone(&shared), trial))
        }).clone()?;
        Ok((Self::new(instance, shared, features), opened))
    }

    fn new(instance: &'static ash::Instance, shared: Arc<SharedDevice>, features: spirv::Features) -> Self {
        Self {
            instance,
            shared,
            features,
            probing_loops: false,
            buffers: vec![],
            kernels: vec![],
            descriptor_pool: vk::DescriptorPool::null(),
            command_pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
            query_pool: vk::QueryPool::null(),
        }
    }

    /// Refuses a device that leaves a loop before the program does. Mesa's CPU driver before
    /// 25.0 stops after 65535 iterations per thread, over all its loops, and reports nothing:
    /// the program would end normally with a wrong answer.
    fn require_whole_loops(&self) -> Result<()> {
        if self.probing_loops {
            return Ok(());
        }
        let keeps = match self.shared.keeps_loops.get() {
            Some(&keeps) => keeps,
            None => {
                let mut s = Session::new(self.instance, Arc::clone(&self.shared), self.features);
                s.probing_loops = true;
                // Only a finished probe is remembered: an error (say, no memory left) may pass.
                let keeps = keeps_loops(s)?;
                *self.shared.keeps_loops.get_or_init(|| keeps)
            }
        };
        if keeps {
            return Ok(());
        }
        Err("this Vulkan device stops long loops early without reporting it, so programs with \
             loops could give wrong answers; update its driver or use another backend".into())
    }

    /// Compiles one program into a pipeline owned (and later released) by the session.
    fn add_kernel(&mut self, p: &Program, denorm_preserve: bool) -> Result<usize> {
        let d = self.device().clone();
        let s = self;
        let local = spirv::local_size(p);
        if local > spirv::WORKGROUP {
            // Shared memory and barriers need a whole group of GROUP threads in one workgroup.
            let limits = unsafe { s.instance.get_physical_device_properties(s.shared.opened.physical) }.limits;
            let words = spirv::workgroup_words(p);
            if limits.max_compute_work_group_invocations < local
                || limits.max_compute_work_group_size[0] < local
                || limits.max_compute_shared_memory_size < 4 * words
            {
                return Err(format!(
                    "this Vulkan device cannot run {local}-thread groups with {} bytes of shared memory",
                    4 * words
                ));
            }
        }
        let code = spirv::translate_with(p, denorm_preserve, s.features)?;
        if spirv::has_loop(&code) {
            s.require_whole_loops()?;
        }
        let bindings: Vec<_> = (0..spirv::FIRST_ARRAY + p.arrays.len() as u32)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        // Pushed first so that the session releases partially built kernels too.
        s.kernels.push(Kernel::default());
        let k = s.kernels.last_mut().expect("just pushed");
        k.local = local;
        unsafe {
            k.module = check(
                d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None),
                "shader creation",
            )?;
            k.set_layout = check(
                d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                ),
                "descriptor layout creation",
            )?;
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(8)];
            let set_layouts = [k.set_layout];
            k.pipeline_layout = check(
                d.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&set_layouts)
                        .push_constant_ranges(&push),
                    None,
                ),
                "pipeline layout creation",
            )?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(k.module)
                .name(c"main");
            let pipeline_info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(k.pipeline_layout);
            k.pipeline = check(
                d.create_compute_pipelines(vk::PipelineCache::null(), &[pipeline_info], None)
                    .map_err(|(_, e)| e),
                "pipeline creation",
            )?[0];
        }
        Ok(s.kernels.len() - 1)
    }

    fn device(&self) -> &ash::Device {
        &self.shared.device
    }

    fn buffer(
        &mut self,
        memory: &vk::PhysicalDeviceMemoryProperties,
        bytes: u64,
        usage: vk::BufferUsageFlags,
        flags: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Result<(vk::Buffer, vk::DeviceMemory)> {
        let d = self.device().clone();
        let info = vk::BufferCreateInfo::default()
            .size(bytes)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = check(unsafe { d.create_buffer(&info, None) }, "buffer creation")?;
        self.buffers.push((buffer, vk::DeviceMemory::null()));
        let needs = unsafe { d.get_buffer_memory_requirements(buffer) };
        let find = |wanted: vk::MemoryPropertyFlags| {
            (0..memory.memory_type_count).find(|&i| {
                needs.memory_type_bits & (1 << i) != 0
                    && memory.memory_types[i as usize].property_flags.contains(wanted)
            })
        };
        let kind = find(flags | preferred)
            .or_else(|| find(flags))
            .ok_or_else(|| format!("no Vulkan memory type with property flags {:#x}", flags.as_raw()))?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(kind);
        let mem = check(unsafe { d.allocate_memory(&alloc, None) }, "memory allocation")?;
        self.buffers.last_mut().unwrap().1 = mem;
        check(unsafe { d.bind_buffer_memory(buffer, mem, 0) }, "memory binding")?;
        Ok((buffer, mem))
    }

    fn pair(
        &mut self,
        memory: &vk::PhysicalDeviceMemoryProperties,
        words: usize,
        limit: u32,
    ) -> Result<Pair> {
        let mut pair = self.device_only(memory, words, limit)?;
        self.add_host(memory, &mut pair)?;
        Ok(pair)
    }

    /// A pair without its host twin.
    fn device_only(
        &mut self,
        memory: &vk::PhysicalDeviceMemoryProperties,
        words: usize,
        limit: u32,
    ) -> Result<Pair> {
        // Vulkan buffers cannot be empty; length checks keep accesses in range.
        let bytes = 4 * words.max(1) as u64;
        if bytes > limit as u64 {
            return Err(format!("buffer of {bytes} bytes exceeds the device storage buffer limit"));
        }
        use vk::BufferUsageFlags as U;
        let (gpu, _) = self.buffer(
            memory,
            bytes,
            U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            vk::MemoryPropertyFlags::empty(),
        )?;
        Ok(Pair { gpu, host: vk::Buffer::null(), bytes, mapped: 0 })
    }

    fn add_host(&mut self, memory: &vk::PhysicalDeviceMemoryProperties, pair: &mut Pair) -> Result<()> {
        let bytes = pair.bytes;
        let (host, host_memory) = self.buffer(
            memory,
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            // Without it the CPU reads results back uncached, tens of times slower.
            vk::MemoryPropertyFlags::HOST_CACHED,
        )?;
        let mapped = check(
            unsafe { self.device().map_memory(host_memory, 0, bytes, vk::MemoryMapFlags::empty()) },
            "memory mapping",
        )? as usize;
        (pair.host, pair.mapped) = (host, mapped);
        Ok(())
    }

    fn write(&self, pair: Pair, data: &[u32]) -> Result<()> {
        self.write_at(pair, 0, data)
    }

    /// Writes `data` at word `at` of the host side of `pair`.
    fn write_at(&self, pair: Pair, at: usize, data: &[u32]) -> Result<()> {
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), (pair.mapped as *mut u32).add(at), data.len()) };
        Ok(())
    }

    fn read(&self, pair: Pair, out: &mut [u32]) -> Result<()> {
        unsafe { std::ptr::copy_nonoverlapping(pair.mapped as *const u32, out.as_mut_ptr(), out.len()) };
        Ok(())
    }
}

/// Runs `n` threads. Returns the outputs and the GPU time of the dispatches
/// in milliseconds (None when the queue has no timestamps).
pub fn run(
    p: &Program,
    n: u32,
    scalars: &[u32],
    arrays: &mut [Vec<u32>],
    device: i32,
) -> Result<(Vec<u32>, Option<f64>)> {
    let mut out = vec![0u32; n as usize];
    let step = Step {
        program: 0,
        n,
        scalars: scalars.to_vec(),
        arrays: (1..=arrays.len()).collect(),
        out: 0,
    };
    let mut buffers = vec![out.as_mut_slice()];
    buffers.extend(arrays.iter_mut().map(Vec::as_mut_slice));
    let timing = run_steps(std::slice::from_ref(p), &[step], &mut buffers, 1, device)?;
    Ok((out, timing.gpu_ms.first().copied()))
}

/// Uploads the buffers once, runs the steps in order with their results visible
/// to later steps, and downloads the buffers. Each of the `repeats` runs starts
/// again from the uploaded data.
pub fn run_steps(
    programs: &[Program],
    steps: &[Step],
    buffers: &mut [&mut [u32]],
    repeats: u32,
    device: i32,
) -> Result<Timing> {
    for p in programs {
        verify(p)?;
    }
    if buffers.iter().any(|b| b.len() > u32::MAX as usize) {
        return Err("array exceeds u32 indexing".into());
    }
    for step in steps {
        let p = programs.get(step.program).ok_or("step names an unknown program")?;
        if step.scalars.len() != p.scalars.len() || step.arrays.len() != p.arrays.len() {
            return Err("wrong number of arguments".into());
        }
        if step.arrays.iter().any(|&i| i >= buffers.len()) {
            return Err("step names an unknown buffer".into());
        }
        if step.n > 0 && buffers.get(step.out).is_none_or(|b| b.len() < step.n as usize) {
            return Err("output buffer is missing or shorter than the thread count".into());
        }
    }
    if repeats == 0 || steps.iter().all(|s| s.n == 0) {
        return Ok(Timing { ms: vec![], gpu_ms: vec![] });
    }
    let (s, opened) = Session::open(device)?;
    execute(s, &opened, programs, steps, buffers, repeats)
}

const REQUIRED: [&str; 3] = ["FADD", "FSUB", "FMUL"];
const OPTIONAL: [&str; 5] = ["FDIV", "FEQ", "FNE", "FLT", "FLE"];

fn pack(op: &str, d: u32, a: u32, b: u32) -> u32 {
    let code = crate::NAMES.iter().position(|&n| n == op).expect("opcode name") as u32;
    code | d << 8 | a << 16 | b << 24
}

/// Iterations of the loop probe: four times what a 16-bit counter holds, the only limit known
/// in a real driver. A device that stops later than this is not noticed; a longer loop would
/// cost every process more.
const LOOP_PROBE: u32 = 1 << 18;

/// Whether a thread runs a long loop to its end. Each step mixes the value with a shift, so a
/// compiler cannot replace the loop with a formula.
fn keeps_loops(s: Session) -> Result<bool> {
    let opened = s.shared.opened;
    let program = Program {
        // 1: steps left, 2: value, 3: one, 4: multiplier, 5: shift, 6: scratch
        code: vec![
            pack("CONST", 3, 0, 0),
            pack("CONST", 4, 1, 0),
            pack("CONST", 5, 2, 0),
            pack("MUL", 2, 2, 4),
            pack("ADD", 2, 2, 3),
            pack("SHR", 6, 2, 5),
            pack("XOR", 2, 2, 6),
            pack("SUB", 1, 1, 3),
            pack("JZ", 1, 10, 0),
            pack("JMP", 0, 3, 0),
            pack("RET", 2, 0, 0),
        ],
        consts: vec![1, 0x0019_660D, 15],
        n_regs: 7,
        scalars: vec!["u32".into()],
        arrays: vec![],
        returns: "u32".into(),
        budget: LOOP_PROBE,
        scalar_names: vec![],
        array_names: vec![],
        shared: vec![],
    };
    let want = (0..LOOP_PROBE).fold(0u32, |x, _| {
        let x = x.wrapping_mul(0x0019_660D).wrapping_add(1);
        x ^ (x >> 15)
    });
    let mut out = [0u32];
    let step = Step { program: 0, n: 1, scalars: vec![LOOP_PROBE], arrays: vec![], out: 0 };
    execute(s, &opened, &[program], &[step], &mut [&mut out], 1)?;
    Ok(out[0] == want)
}

fn float_probe(ops: &[&str]) -> (Program, Vec<Vec<u32>>) {
    let mut code = vec![pack("LOAD", 1, 0, 0), pack("LOAD", 2, 1, 0)];
    for (slot, op) in ops.iter().enumerate() {
        code.extend([pack(op, 3, 1, 2), pack("STORE", 3, slot as u32 + 2, 0)]);
    }
    code.push(pack("RET", 3, 0, 0));
    let values = [
        0x0000_0001, 0x8000_0001, 0x0040_0000, 0x007F_FFFF, 0x0080_0000, 0x0080_0001,
        0x3F00_0000, 0x4000_0000, 0x3400_0000, 0x0000_0000, 0x8000_0000,
        0x807F_FFFF, 0x8080_0000, 0x3F7F_FFFF, 0x3F80_0000, 0x3F80_0001,
        0xBF80_0000, 0x4040_0000, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x7F80_0000,
        0xFF80_0000, 0x7FC0_0000, 0xFFA0_0001,
    ];
    let a: Vec<u32> = values.iter().flat_map(|&x| values.iter().map(move |_| x)).collect();
    let b: Vec<u32> = values.iter().flat_map(|_| values.iter().copied()).collect();
    let n = a.len();
    let program = Program {
        code,
        consts: vec![],
        n_regs: 4,
        scalars: vec![],
        arrays: vec!["f32".into(); 2 + ops.len()],
        returns: "f32".into(),
        budget: 0,
        scalar_names: vec![],
        array_names: vec![],
        shared: vec![],
    };
    let mut arrays = vec![a, b];
    arrays.extend(std::iter::repeat_n(vec![0u32; n], ops.len()));
    (program, arrays)
}

/// So sánh đúng mẫu bit. CPU có thể giữ dấu và phần dữ liệu của NaN,
/// trong khi phép chia Vulkan quy ước chỉ trả một NaN chuẩn.
fn check_probe(s: Session, ops: &[&str]) -> Result<spirv::Features> {
    let opened = s.shared.opened;
    let mut features = s.features;
    let (p, mut got) = float_probe(ops);
    let n = got[0].len();
    let mut want = got.clone();
    crate::cpu::run(&p, n as u32, &[], &mut want)?;
    let mut out = vec![0; n];
    let mut buffers = vec![out.as_mut_slice()];
    buffers.extend(got.iter_mut().map(Vec::as_mut_slice));
    let step = Step {
        program: 0,
        n: n as u32,
        scalars: vec![],
        arrays: (1..buffers.len()).collect(),
        out: 0,
    };
    execute(s, &opened, &[p], &[step], &mut buffers, 1)?;
    for (slot, &op) in ops.iter().enumerate() {
        for i in 0..n {
            let actual = got[slot + 2][i];
            let expected = want[slot + 2][i];
            let matches = if f32::from_bits(expected).is_nan() {
                if op == "FDIV" { actual == 0x7FFF_FFFF } else { f32::from_bits(actual).is_nan() }
            } else {
                actual == expected
            };
            if !matches {
                match op {
                    "FDIV" => features.fast_div = false,
                    "FEQ" | "FNE" | "FLT" | "FLE" => features.native_compare = false,
                    _ => return Err(format!(
                        "Vulkan device does not keep f32 exact: {op} {:#010x} {:#010x} \
                         gave {actual:#010x}, CPU reference {expected:#010x}",
                        want[0][i], want[1][i]
                    )),
                }
                break;
            }
        }
    }
    Ok(features)
}

fn device_features(s: Session) -> Result<spirv::Features> {
    let shared = Arc::clone(&s.shared);
    let instance = s.instance;
    let opened = shared.opened;
    let limits = unsafe { instance.get_physical_device_properties(opened.physical) }.limits;
    let max_buffers = limits.max_per_stage_descriptor_storage_buffers
        .min(limits.max_descriptor_set_storage_buffers);
    // Chương trình chỉ được có tối đa 8 mảng, tách hai nhóm để
    // giữ phép thử bắt buộc độc lập với phần tối ưu.
    if !opened.denorm_preserve {
        check_probe(Session::new(instance, Arc::clone(&shared), Default::default()), &REQUIRED)?;
    }
    // Không loại card chỉ vì chương trình thử cần nhiều bộ đệm hơn
    // chương trình thật hoặc trình điều khiển không dịch được đường nhanh.
    if max_buffers < spirv::FIRST_ARRAY + 2 + OPTIONAL.len() as u32 {
        return Ok(Default::default());
    }
    let mut features = match check_probe(s, &OPTIONAL) {
        Ok(features) => features,
        Err(e) if shared.lost.load(Ordering::Acquire) => return Err(e),
        Err(_) => return Ok(Default::default()),
    };
    features.fast_div &= std::env::var_os("SYNBIT_VULKAN_NO_FAST_DIV").is_none();
    features.native_compare &= std::env::var_os("SYNBIT_VULKAN_NO_NATIVE_COMPARE").is_none();
    Ok(features)
}

fn execute(
    mut s: Session,
    opened: &Opened,
    programs: &[Program],
    steps: &[Step],
    buffers: &mut [&mut [u32]],
    repeats: u32,
) -> Result<Timing> {
    let (physical, family) = (opened.physical, opened.family);
    let props = unsafe { s.instance.get_physical_device_properties(physical) };
    let memory = unsafe { s.instance.get_physical_device_memory_properties(physical) };
    let timestamps = unsafe { s.instance.get_physical_device_queue_family_properties(physical) }
        [family as usize]
        .timestamp_valid_bits
        > 0;
    let limit = props.limits.max_storage_buffer_range;
    let d = s.device().clone();
    let steps: Vec<&Step> = steps.iter().filter(|step| step.n > 0).collect();

    let status = s.pair(&memory, 1, limit)?;
    let pairs = buffers
        .iter()
        .map(|b| s.pair(&memory, b.len(), limit))
        .collect::<Result<Vec<_>>>()?;
    for (pair, data) in pairs.iter().zip(buffers.iter()) {
        s.write(*pair, data)?;
    }
    let mut infos = vec![];
    for step in &steps {
        let mut words = step.scalars.clone();
        words.extend(step.arrays.iter().map(|&i| buffers[i].len() as u32));
        let info = s.pair(&memory, words.len(), limit)?;
        s.write(info, &words)?;
        infos.push(info);
    }

    for p in programs {
        s.add_kernel(p, opened.denorm_preserve)?;
    }

    let descriptors: usize = steps
        .iter()
        .map(|step| spirv::FIRST_ARRAY as usize + step.arrays.len())
        .sum();
    let sizes = [vk::DescriptorPoolSize {
        ty: vk::DescriptorType::STORAGE_BUFFER,
        descriptor_count: descriptors as u32,
    }];
    let mut sets = vec![];
    unsafe {
        s.descriptor_pool = check(
            d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(steps.len() as u32)
                    .pool_sizes(&sizes),
                None,
            ),
            "descriptor pool creation",
        )?;
        for (step, info) in steps.iter().zip(&infos) {
            let set_layouts = [s.kernels[step.program].set_layout];
            let set = check(
                d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(s.descriptor_pool)
                        .set_layouts(&set_layouts),
                ),
                "descriptor set allocation",
            )?[0];
            let mut targets = vec![pairs[step.out], status, *info];
            targets.extend(step.arrays.iter().map(|&i| pairs[i]));
            let buffer_infos: Vec<_> = targets
                .iter()
                .map(|t| [vk::DescriptorBufferInfo::default().buffer(t.gpu).range(vk::WHOLE_SIZE)])
                .collect();
            let writes: Vec<_> = buffer_infos
                .iter()
                .enumerate()
                .map(|(b, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(b as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            d.update_descriptor_sets(&writes, &[]);
            sets.push(set);
        }

        s.command_pool = check(
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            ),
            "command pool creation",
        )?;
        // Upload, kernels and download are separate so only kernels are timed.
        let cbs = check(
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(s.command_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(3),
            ),
            "command buffer allocation",
        )?;
        let (upload, work, download) = (cbs[0], cbs[1], cbs[2]);
        if timestamps {
            s.query_pool = check(
                d.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                ),
                "query pool creation",
            )?;
        }
        let begin = |cb| {
            check(
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()),
                "command recording",
            )
        };
        let copy = |cb, src: vk::Buffer, dst: vk::Buffer, bytes: u64| {
            d.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy::default().size(bytes)]);
        };
        let barrier = |cb,
                       src: vk::AccessFlags,
                       dst: vk::AccessFlags,
                       from: vk::PipelineStageFlags,
                       to: vk::PipelineStageFlags| {
            let b = vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst);
            d.cmd_pipeline_barrier(cb, from, to, vk::DependencyFlags::empty(), &[b], &[], &[]);
        };

        begin(upload)?;
        d.cmd_fill_buffer(upload, status.gpu, 0, vk::WHOLE_SIZE, 0);
        for pair in infos.iter().chain(&pairs) {
            copy(upload, pair.host, pair.gpu, pair.bytes);
        }
        barrier(
            upload,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        );
        check(d.end_command_buffer(upload), "command recording")?;

        begin(work)?;
        if timestamps {
            d.cmd_reset_query_pool(work, s.query_pool, 0, 2);
            d.cmd_write_timestamp(work, vk::PipelineStageFlags::TOP_OF_PIPE, s.query_pool, 0);
        }
        // Each dispatch stays within the device workgroup-count limit.
        let batch = (props.limits.max_compute_work_group_count[0] as u64
            * spirv::WORKGROUP as u64)
            .min(u32::MAX as u64) as u32;
        for (step, &set) in steps.iter().zip(&sets) {
            let k = s.kernels[step.program];
            // Dispatches of grouped programs start at a multiple of their group size.
            let batch = batch / k.local.max(1) * k.local.max(1);
            d.cmd_bind_pipeline(work, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            d.cmd_bind_descriptor_sets(
                work,
                vk::PipelineBindPoint::COMPUTE,
                k.pipeline_layout,
                0,
                &[set],
                &[],
            );
            let mut base = 0u32;
            while base < step.n {
                let count = batch.min(step.n - base);
                let constants: Vec<u8> =
                    [base, count].iter().flat_map(|v| v.to_le_bytes()).collect();
                d.cmd_push_constants(
                    work,
                    k.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &constants,
                );
                d.cmd_dispatch(work, count.div_ceil(k.local), 1, 1);
                base += count;
            }
            // Later steps read what this one wrote.
            barrier(
                work,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            );
        }
        if timestamps {
            d.cmd_write_timestamp(work, vk::PipelineStageFlags::BOTTOM_OF_PIPE, s.query_pool, 1);
        }
        check(d.end_command_buffer(work), "command recording")?;

        begin(download)?;
        barrier(
            download,
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::TRANSFER_READ,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
        );
        for pair in [status].iter().chain(&pairs) {
            copy(download, pair.gpu, pair.host, pair.bytes);
        }
        barrier(
            download,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::HOST_READ,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
        );
        check(d.end_command_buffer(download), "command recording")?;

        s.fence = check(d.create_fence(&vk::FenceCreateInfo::default(), None), "fence creation")?;
        let submit = |cb: vk::CommandBuffer| s.shared.submit(&[cb], s.fence);
        let mut timing = Timing { ms: vec![], gpu_ms: vec![] };
        for _ in 0..repeats {
            submit(upload)?;
            let start = std::time::Instant::now();
            submit(work)?;
            timing.ms.push(start.elapsed().as_secs_f64() * 1000.0);
            if timestamps {
                let mut ticks = [0u64; 2];
                check(
                    d.get_query_pool_results(
                        s.query_pool,
                        0,
                        &mut ticks,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    ),
                    "timestamp query",
                )?;
                timing.gpu_ms.push(
                    ticks[1].wrapping_sub(ticks[0]) as f64 * props.limits.timestamp_period as f64
                        / 1e6,
                );
            }
        }
        submit(download)?;

        let mut fault = [0u32];
        s.read(status, &mut fault)?;
        match fault[0] {
            0 => (),
            spirv::FAULT_BOUNDS => return Err("index out of bounds".into()),
            spirv::FAULT_BUDGET => return Err("loop budget exhausted".into()),
            v => return Err(format!("GPU fault {v}")),
        }
        for (pair, data) in pairs.iter().zip(buffers.iter_mut()) {
            s.read(*pair, data)?;
        }
        Ok(timing)
    }
}

// ---------------------------------------------------------------------------
// Resident context: the device, compiled kernels and buffers stay alive between
// calls, so repeated launches pay neither device creation nor data upload.

/// Upload-only buffers for `upload_file`, used in turn: while the card copies one, reader
/// threads fill others with the next ranges of the file. Their memory is plain host-visible
/// (not cached): the CPU only writes it, and filling it from the file was about 10% faster
/// than into cached memory (results/chunk_sweep.md).
#[derive(Default)]
struct Staging {
    slots: Vec<Option<Pair>>,
    /// Reads started ahead, in the order the caller said it will ask for them.
    ahead: std::collections::VecDeque<Ahead>,
}

/// Most reads started ahead at once (each holds an upload buffer of one chunk).
const MAX_AHEAD: usize = 8;

/// A read started for the range the caller said comes next.
struct Ahead {
    path: String,
    offset: u64,
    words: usize,
    direct: bool,
    slot: usize,
    /// Where in the upload buffer the range starts (see `fill`).
    job: std::thread::JoinHandle<std::io::Result<u64>>,
}

impl Ahead {
    fn reads(&self, path: &str, offset: u64, words: usize, direct: bool) -> bool {
        self.path == path && self.offset == offset && self.words == words && self.direct == direct
    }

    fn wait(self) -> std::io::Result<u64> {
        self.job.join().unwrap_or_else(|_| Err(std::io::Error::other("reader thread failed")))
    }
}

impl Staging {
    /// Waits for the oldest read started ahead; its slot and outcome if it read this range.
    /// Otherwise the caller left the announced order: every read ahead is waited out and dropped.
    fn take(&mut self, path: &str, offset: u64, words: usize, direct: bool) -> Option<(usize, std::io::Result<u64>)> {
        let ahead = self.ahead.pop_front()?;
        if ahead.reads(path, offset, words, direct) {
            let slot = ahead.slot;
            return Some((slot, ahead.wait()));
        }
        let _ = ahead.wait();
        self.wait_all();
        None
    }

    fn wait_all(&mut self) {
        for ahead in self.ahead.drain(..) {
            let _ = ahead.wait();
        }
    }

    /// An upload buffer that is neither `used` nor being filled.
    fn free_slot(&mut self, used: usize) -> usize {
        let slot = (0..self.slots.len())
            .find(|&k| k != used && self.ahead.iter().all(|a| a.slot != k))
            .unwrap_or(self.slots.len());
        if slot == self.slots.len() {
            self.slots.push(None);
        }
        slot
    }
}

impl Drop for Staging {
    /// Reader threads write into mapped device memory: they must end before that is freed.
    fn drop(&mut self) {
        self.wait_all();
    }
}

/// A device buffer kept between calls, addressed by an id the caller chooses.
struct Held {
    pair: Pair,
    words: usize,
}

/// Freed buffers kept for the next request of the same length: allocating and
/// freeing device memory costs several times a small kernel.
const SPARE_BYTES: u64 = 64 << 20;

/// Parts of one read that run at the same time: copying out of the OS file cache is bound
/// by one core (~3 GB/s on the test machine), as FileReader found for CUDA (results/fileio.md).
const READ_THREADS: usize = 4;
/// Smaller reads are not split: starting threads would cost more than they save.
const READ_PART: usize = 8 << 20;

/// Uncached reads start, end and land at multiples of this (the sector size of usual disks
/// divides it).
const SECTOR: usize = 4096;

/// Reads `words` words of the file at `path`, from byte `offset`, into the upload buffer
/// mapped at `mapped`. Returns where in the buffer they start: 0, or with `direct` (Windows)
/// the distance from the sector before `offset`, as an uncached read covers whole sectors.
/// The buffer must hold 4 * words + 2 * SECTOR bytes for a direct read.
fn fill(path: &str, mapped: usize, offset: u64, words: usize, direct: bool) -> std::io::Result<u64> {
    let bytes = 4 * words;
    #[cfg(windows)]
    if direct && mapped % SECTOR == 0 {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_FLAG_NO_BUFFERING: u32 = 0x2000_0000;
        let file = std::fs::OpenOptions::new().read(true).custom_flags(FILE_FLAG_NO_BUFFERING).open(path)?;
        let start = offset / SECTOR as u64 * SECTOR as u64;
        let skip = (offset - start) as usize;
        let target = unsafe { std::slice::from_raw_parts_mut(mapped as *mut u8, (skip + bytes).next_multiple_of(SECTOR)) };
        read_parallel(&file, target, start, skip + bytes, true)?;
        return Ok(skip as u64);
    }
    let _ = direct; // elsewhere a direct read is a cached one (results/chunk_sweep.md)
    let file = std::fs::File::open(path)?;
    let target = unsafe { std::slice::from_raw_parts_mut(mapped as *mut u8, bytes) };
    read_parallel(&file, target, offset, bytes, false)?;
    Ok(0)
}

/// `read_at` split into up to READ_THREADS parts read in parallel (parts start at sector
/// multiples). The first `need` bytes of `target` must be filled; the rest may lie past the
/// end of the file.
fn read_parallel(file: &std::fs::File, target: &mut [u8], offset: u64, need: usize, direct: bool) -> std::io::Result<()> {
    let parts = (target.len() / READ_PART).clamp(1, READ_THREADS);
    let size = target.len().div_ceil(parts).next_multiple_of(SECTOR);
    let got: Vec<std::io::Result<usize>> = if parts == 1 {
        vec![read_at(file, target, offset, direct)]
    } else {
        std::thread::scope(|scope| {
            let jobs: Vec<_> = target
                .chunks_mut(size)
                .enumerate()
                .map(|(k, part)| scope.spawn(move || read_at(file, part, offset + (k * size) as u64, direct)))
                .collect();
            jobs.into_iter()
                .map(|job| job.join().unwrap_or_else(|_| Err(std::io::Error::other("reader thread failed"))))
                .collect()
        })
    };
    for (k, got) in got.into_iter().enumerate() {
        if got? < need.saturating_sub(k * size).min(size) {
            return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "the file ends before the requested range"));
        }
    }
    Ok(())
}

/// Reads `file` from byte `offset` into `target` until it is full or the file ends; the
/// number of bytes read. An uncached read shorter than asked ends the file: the next one
/// would start off a sector.
fn read_at(file: &std::fs::File, mut target: &mut [u8], mut offset: u64, direct: bool) -> std::io::Result<usize> {
    let mut total = 0;
    while !target.is_empty() {
        #[cfg(windows)]
        let got = std::os::windows::fs::FileExt::seek_read(file, target, offset)?;
        #[cfg(unix)]
        let got = std::os::unix::fs::FileExt::read_at(file, target, offset)?;
        if got == 0 {
            break;
        }
        total += got;
        let short = got < target.len();
        target = &mut target[got..];
        offset += got as u64;
        if direct && short {
            break;
        }
    }
    Ok(total)
}

/// Words reserved for the argument block of one launch (256 bytes: a legal buffer offset).
const INFO_WORDS: usize = 64;
/// Launches recorded in one command buffer before it is sent.
const BATCH_LAUNCHES: usize = 128;

/// Launches waiting to be sent together.
struct Batch {
    cb: vk::CommandBuffer,
    sets: Vec<vk::DescriptorSet>,
    outs: Vec<u64>,
}

/// One long-lived Vulkan session. `run` with `defer` only records; every other call, `flush`
/// and a full batch send what was recorded and wait for it, so faults surface there.
pub struct Resident {
    /// First, so that dropping it (which waits for a reader thread) comes before `s` frees the memory.
    staging: Staging,
    s: Session,
    opened: Opened,
    memory: vk::PhysicalDeviceMemoryProperties,
    limit: u32,
    batch: u32,
    status: Pair,
    held: std::collections::HashMap<u64, Held>,
    kernels: std::collections::HashMap<u64, usize>,
    /// Scalar and array counts of each built kernel, so a repeat call needs no program.
    shapes: std::collections::HashMap<u64, (usize, usize)>,
    /// Argument blocks of the launches of one batch, `INFO_WORDS` apart.
    ring: Pair,
    /// Launches recorded but not yet sent: one command buffer, one submission, one wait.
    open: Option<Batch>,
    /// The first fault of a batch that finished while no caller was waiting for it.
    deferred: Option<String>,
    spare: std::collections::HashMap<usize, Vec<Pair>>,
    spare_bytes: u64,
}

impl Resident {
    /// Driver estimate for the largest local heap. No estimate on older drivers.
    fn budget(&self) -> Option<(u64, u64)> {
        if !self.opened.memory_budget {
            return None;
        }
        let heaps = &self.memory.memory_heaps[..self.memory.memory_heap_count as usize];
        let (i, _) = heaps.iter().enumerate()
            .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .max_by_key(|(_, heap)| heap.size)?;
        let mut info = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut info);
        unsafe {
            self.s.instance.get_physical_device_memory_properties2(self.opened.physical, &mut properties);
        }
        let total = info.heap_budget[i];
        Some((total.saturating_sub(info.heap_usage[i]), total))
    }

    fn forget_kernel(&mut self, key: u64) {
        self.complete();
        self.shapes.remove(&key);
        if let Some(index) = self.kernels.remove(&key) {
            // Resident launches wait for completion. No command still references this pipeline.
            let old = self.s.kernels.swap_remove(index);
            unsafe { old.destroy(self.s.device()) };
            let last = self.s.kernels.len();
            if let Some(moved) = self.kernels.values_mut().find(|i| **i == last) {
                *moved = index;
            }
        }
    }

    pub fn open(device: i32) -> Result<Self> {
        let (mut s, opened) = Session::open(device)?;
        let props = unsafe { s.instance.get_physical_device_properties(opened.physical) };
        let memory = unsafe { s.instance.get_physical_device_memory_properties(opened.physical) };
        let limit = props.limits.max_storage_buffer_range;
        let batch = (props.limits.max_compute_work_group_count[0] as u64 * spirv::WORKGROUP as u64)
            .min(u32::MAX as u64) as u32;
        let d = s.device().clone();
        unsafe {
            s.command_pool = check(
                d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(opened.family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                ),
                "command pool creation",
            )?;
            s.fence = check(d.create_fence(&vk::FenceCreateInfo::default(), None), "fence creation")?;
            // One set per launch, freed right after it; the pool is only a bounded scratch space.
            let sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 4096,
            }];
            s.descriptor_pool = check(
                d.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                        .max_sets(BATCH_LAUNCHES as u32)
                        .pool_sizes(&sizes),
                    None,
                ),
                "descriptor pool creation",
            )?;
        }
        let status = s.pair(&memory, 1, limit)?;
        let ring = s.pair(&memory, INFO_WORDS * BATCH_LAUNCHES, limit)?;
        Ok(Resident {
            staging: Staging::default(),
            s,
            opened,
            memory,
            limit,
            batch,
            status,
            held: Default::default(),
            kernels: Default::default(),
            shapes: Default::default(),
            ring,
            open: None,
            deferred: None,
            spare: Default::default(),
            spare_bytes: 0,
        })
    }

    fn release(&mut self, pair: Pair) {
        self.complete(); // a recorded launch may still use this buffer
        let d = self.s.device().clone();
        self.s.buffers.retain(|&(buffer, memory)| {
            if buffer == pair.gpu || buffer == pair.host {
                unsafe {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                }
                false
            } else {
                true
            }
        });
    }

    pub fn free(&mut self, id: u64) {
        if let Some(h) = self.held.remove(&id) {
            if self.spare_bytes + h.pair.bytes <= SPARE_BYTES {
                self.spare_bytes += h.pair.bytes;
                self.spare.entry(h.words).or_default().push(h.pair);
            } else {
                self.release(h.pair);
            }
        }
    }

    /// A buffer of `words`, with whatever an earlier owner left in it. It has a host twin
    /// only if an earlier owner needed one (`with_host`).
    fn pair(&mut self, words: usize) -> Result<Pair> {
        if let Some(pair) = self.spare.get_mut(&words).and_then(Vec::pop) {
            self.spare_bytes -= pair.bytes;
            return Ok(pair);
        }
        let made = self.s.device_only(&self.memory, words, self.limit);
        if made.is_ok() || !self.drop_spares() {
            return made;
        }
        self.s.device_only(&self.memory, words, self.limit)
    }

    /// Gives the spare buffers back (they may be what fills the memory); false if there were none.
    fn drop_spares(&mut self) -> bool {
        if self.spare.is_empty() {
            return false;
        }
        for pair in std::mem::take(&mut self.spare).into_values().flatten() {
            self.release(pair);
        }
        self.spare_bytes = 0;
        true
    }

    /// The buffer held under `id`, given its host twin if it has none yet. Buffers that are
    /// filled from a file or by kernels and never read back by the CPU never need one: a
    /// stream of 64 MB chunks from a file kept 64 MB of host memory it did not use.
    fn with_host(&mut self, id: u64) -> Result<Pair> {
        let mut pair = self.held.get(&id).ok_or("unknown device array")?.pair;
        if pair.host == vk::Buffer::null() {
            if let Err(e) = self.s.add_host(&self.memory, &mut pair) {
                if !self.drop_spares() {
                    return Err(e);
                }
                self.s.add_host(&self.memory, &mut pair)?;
            }
            self.held.get_mut(&id).ok_or("unknown device array")?.pair = pair;
        }
        Ok(pair)
    }

    /// Records `record` into a one-shot command buffer, submits it and waits.
    fn submit(&mut self, record: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        let d = self.s.device().clone();
        unsafe {
            let cb = check(
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.s.command_pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                ),
                "command buffer allocation",
            )?[0];
            let result = (|| {
                check(
                    d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()),
                    "command recording",
                )?;
                record(&d, cb);
                check(d.end_command_buffer(cb), "command recording")?;
                self.s.shared.submit(&[cb], self.s.fence)
            })();
            d.free_command_buffers(self.s.command_pool, &[cb]);
            result
        }
    }

    /// Stores `data` on the device under `id`, replacing what was there.
    pub fn upload(&mut self, id: u64, data: &[u32]) -> Result<()> {
        self.flush()?;
        if data.len() > u32::MAX as usize {
            return Err("array exceeds u32 indexing".into());
        }
        // Same length: write into the buffers already held (every submit has finished),
        // which costs far less than freeing and allocating them again.
        if self.held.get(&id).is_none_or(|h| h.words != data.len()) {
            self.free(id);
            let pair = self.pair(data.len())?;
            // Registered first so that a failure below still releases it with the context.
            self.held.insert(id, Held { pair, words: data.len() });
        }
        let pair = self.with_host(id)?;
        self.s.write(pair, data)?;
        self.submit(|d, cb| unsafe {
            d.cmd_copy_buffer(cb, pair.host, pair.gpu, &[vk::BufferCopy::default().size(pair.bytes)]);
        })
    }

    /// Stores `words` words of the file at `path`, starting at byte `offset`, under `id`.
    /// The file is read straight into an upload buffer: no copy through the caller's
    /// memory. Bytes are taken as they are on disk (little-endian words). `next` lists the
    /// ranges (offset, words) the caller will ask for next, in order: threads read up to
    /// MAX_AHEAD of them into other upload buffers while the card copies this one. A later
    /// call for a range out of that order waits those reads out and ignores them.
    pub fn upload_file(
        &mut self,
        id: u64,
        path: &str,
        offset: u64,
        words: usize,
        next: &[(u64, usize)],
        direct: bool,
    ) -> Result<()> {
        self.flush()?;
        if words > u32::MAX as usize || next.iter().any(|&(_, w)| w > u32::MAX as usize) {
            return Err("array exceeds u32 indexing".into());
        }
        let pair = match self.held.get(&id) {
            Some(h) if h.words == words => h.pair,
            _ => {
                self.free(id);
                let pair = self.pair(words)?;
                self.held.insert(id, Held { pair, words });
                pair
            }
        };
        // A direct read covers whole sectors around the range.
        let room = |words: usize| if direct { words + 2 * SECTOR / 4 } else { words };
        let (slot, skip) = match self.staging.take(path, offset, words, direct) {
            Some((slot, got)) => (slot, got.map_err(|e| format!("reading {path}: {e}"))?),
            None => {
                // `take` found no read ahead for this range, so none is running.
                let stage = self.stage(0, room(words))?;
                (0, fill(path, stage.mapped, offset, words, direct).map_err(|e| format!("reading {path}: {e}"))?)
            }
        };
        let stage = self.staging.slots[slot].ok_or("upload buffer missing")?;
        // Reads still running must be the first of the announced ranges; the rest are started.
        let running = self.staging.ahead.len();
        if running > next.len() || !self.staging.ahead.iter().zip(next).all(|(a, &(o, w))| a.reads(path, o, w, direct)) {
            self.staging.wait_all();
        }
        let running = self.staging.ahead.len();
        for &(next_offset, next_words) in next.iter().take(MAX_AHEAD).skip(running) {
            let other = self.staging.free_slot(slot);
            let mapped = self.stage(other, room(next_words))?.mapped;
            let owned = path.to_owned();
            // Only this thread touches the slot until `Staging::take` or `wait_all` joins it.
            let job = std::thread::spawn(move || fill(&owned, mapped, next_offset, next_words, direct));
            let ahead = Ahead { path: path.to_owned(), offset: next_offset, words: next_words, direct, slot: other, job };
            self.staging.ahead.push_back(ahead);
        }
        self.submit(|d, cb| unsafe {
            d.cmd_copy_buffer(cb, stage.host, pair.gpu, &[vk::BufferCopy::default().src_offset(skip).size(4 * words as u64)]);
        })
    }

    /// Upload buffer `slot`, holding at least `words` words. No reader may be using it.
    fn stage(&mut self, slot: usize, words: usize) -> Result<Pair> {
        if slot >= self.staging.slots.len() {
            self.staging.slots.resize(slot + 1, None);
        }
        if let Some(stage) = self.staging.slots[slot] {
            if stage.bytes >= 4 * words as u64 {
                return Ok(stage);
            }
            self.staging.slots[slot] = None;
            self.release(stage);
        }
        let bytes = 4 * words.max(1) as u64;
        let (host, memory) = self.s.buffer(
            &self.memory,
            bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::empty(),
        )?;
        let mapped = check(
            unsafe { self.s.device().map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty()) },
            "memory mapping",
        )? as usize;
        let stage = Pair { gpu: vk::Buffer::null(), host, bytes, mapped };
        self.staging.slots[slot] = Some(stage);
        Ok(stage)
    }

    /// Waits for any read started ahead and frees the upload buffers.
    pub fn upload_end(&mut self) {
        let mut staging = std::mem::take(&mut self.staging);
        staging.wait_all();
        for stage in std::mem::take(&mut staging.slots).into_iter().flatten() {
            self.release(stage);
        }
    }

    /// Reserves `words` under `id` without sending anything; a kernel fills it.
    pub fn alloc(&mut self, id: u64, words: u32) -> Result<()> {
        self.free(id);
        let pair = self.pair(words as usize)?;
        self.held.insert(id, Held { pair, words: words as usize });
        Ok(())
    }

    pub fn download(&mut self, id: u64, out: &mut [u32]) -> Result<()> {
        self.flush()?;
        let held = self.held.get(&id).ok_or("unknown device array")?;
        if held.words != out.len() {
            return Err("download length differs from the stored array".into());
        }
        let pair = self.with_host(id)?;
        self.submit(|d, cb| unsafe {
            let b = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[b],
                &[],
                &[],
            );
            d.cmd_copy_buffer(cb, pair.gpu, pair.host, &[vk::BufferCopy::default().size(pair.bytes)]);
            let b = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[b],
                &[],
                &[],
            );
        })?;
        self.s.read(pair, out)
    }

    /// Runs `n` threads of `p` over stored arrays and stores the result under `out`.
    /// `key` identifies the program so its pipeline is built once; after that `p` may be
    /// `None` (the caller need not serialise the program again).
    pub fn run(
        &mut self,
        key: u64,
        p: Option<&Program>,
        n: u32,
        scalars: &[u32],
        arrays: &[u64],
        out: u64,
        defer: bool,
    ) -> Result<()> {
        let (scalar_count, array_count) = match (self.shapes.get(&key), p) {
            (Some(&shape), _) => shape,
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
            // `out` is cleared or replaced below, so the kernel would not see this argument
            return Err("output array is also an argument".into());
        }
        let mut targets = vec![];
        for id in arrays {
            targets.push(self.held.get(id).ok_or("unknown device array")?.clone_parts());
        }
        if n == 0 {
            self.free(out);
            return Ok(());
        }
        let result = (|| {
            let kernel = match self.kernels.get(&key) {
                Some(&k) => k,
                None => {
                    let p = p.ok_or("unknown kernel: send the program")?;
                    let k = self.s.add_kernel(p, self.opened.denorm_preserve)?;
                    self.kernels.insert(key, k);
                    self.shapes.insert(key, (scalar_count, array_count));
                    k
                }
            };
            // An output of the same size is written again (launch clears it first):
            // allocating it on every call costs more than the kernel itself.
            if self.held.get(&out).is_none_or(|h| h.words != n as usize) {
                self.alloc(out, n)?;
            }
            let out_pair = self.held[&out].pair;
            let mut words = scalars.to_vec();
            words.extend(targets.iter().map(|&(_, w)| w as u32));
            self.record(kernel, n, &words, out, out_pair, &targets)
        })();
        // A failed run leaves no output behind, neither partial nor from an earlier call.
        if result.is_err() {
            self.free(out);
            return result;
        }
        if defer {
            Ok(())
        } else {
            self.flush()
        }
    }

    /// Sends the recorded launches, waits, and reports the first fault since the last call.
    pub fn flush(&mut self) -> Result<()> {
        self.complete();
        self.deferred.take().map_or(Ok(()), Err)
    }

    /// Like `flush` for a caller that already learned of, or no longer cares about, the faults
    /// of an earlier run (a new run starts clean).
    pub fn discard(&mut self) {
        self.complete();
        self.deferred = None;
    }

    /// Sends the open batch, if any; a fault is kept in `deferred`.
    fn complete(&mut self) {
        if let Some(batch) = self.open.take() {
            if let Err(e) = self.finish(batch) {
                self.deferred.get_or_insert(e);
            }
        }
    }

    fn finish(&mut self, batch: Batch) -> Result<()> {
        let d = self.s.device().clone();
        let status = self.status;
        let sent = unsafe {
            use vk::{AccessFlags as A, PipelineStageFlags as S};
            let cb = batch.cb;
            let b = vk::MemoryBarrier::default()
                .src_access_mask(A::SHADER_WRITE)
                .dst_access_mask(A::TRANSFER_READ);
            d.cmd_pipeline_barrier(cb, S::COMPUTE_SHADER, S::TRANSFER, vk::DependencyFlags::empty(), &[b], &[], &[]);
            d.cmd_copy_buffer(cb, status.gpu, status.host, &[vk::BufferCopy::default().size(status.bytes)]);
            let b = vk::MemoryBarrier::default()
                .src_access_mask(A::TRANSFER_WRITE)
                .dst_access_mask(A::HOST_READ);
            d.cmd_pipeline_barrier(cb, S::TRANSFER, S::HOST, vk::DependencyFlags::empty(), &[b], &[], &[]);
            let result = check(d.end_command_buffer(cb), "command recording")
                .and_then(|_| self.s.shared.submit(&[cb], self.s.fence));
            let _ = d.free_descriptor_sets(self.s.descriptor_pool, &batch.sets);
            d.free_command_buffers(self.s.command_pool, &[cb]);
            result
        };
        let outcome = sent.and_then(|_| {
            let mut fault = [0u32];
            self.s.read(status, &mut fault)?;
            match fault[0] {
                0 => Ok(()),
                spirv::FAULT_BOUNDS => Err("index out of bounds".into()),
                spirv::FAULT_BUDGET => Err("loop budget exhausted".into()),
                v => Err(format!("GPU fault {v}")),
            }
        });
        if outcome.is_err() {
            // No output of a batch that failed is trustworthy.
            for id in batch.outs {
                self.free(id);
            }
        }
        outcome
    }

    /// Adds one launch to the open batch (started here), sending the batch first when it is full.
    fn record(
        &mut self,
        kernel: usize,
        n: u32,
        words: &[u32],
        out_id: u64,
        out: Pair,
        arrays: &[(Pair, usize)],
    ) -> Result<()> {
        if words.len() > INFO_WORDS {
            return Err("too many kernel arguments".into());
        }
        if self.open.as_ref().is_some_and(|b| b.sets.len() >= BATCH_LAUNCHES) {
            self.flush()?;
        }
        let d = self.s.device().clone();
        if self.open.is_none() {
            unsafe {
                let cb = check(
                    d.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(self.s.command_pool)
                            .level(vk::CommandBufferLevel::PRIMARY)
                            .command_buffer_count(1),
                    ),
                    "command buffer allocation",
                )?[0];
                let started = check(
                    d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()),
                    "command recording",
                );
                if let Err(e) = started {
                    d.free_command_buffers(self.s.command_pool, &[cb]);
                    return Err(e);
                }
                // One status word for the whole batch: it stays set once any launch faults.
                d.cmd_fill_buffer(cb, self.status.gpu, 0, vk::WHOLE_SIZE, 0);
                self.open = Some(Batch { cb, sets: vec![], outs: vec![] });
            }
        }
        let batch = self.open.as_mut().expect("opened above");
        let slot = batch.sets.len();
        let offset = (slot * INFO_WORDS * 4) as u64;
        self.s.write_at(self.ring, slot * INFO_WORDS, words)?;
        let k = self.s.kernels[kernel];
        let status = self.status;
        let ring = self.ring;
        let bytes = 4 * words.len().max(1) as u64;
        let mut buffers = vec![(out.gpu, 0, vk::WHOLE_SIZE), (status.gpu, 0, vk::WHOLE_SIZE), (ring.gpu, offset, bytes)];
        buffers.extend(arrays.iter().map(|(p, _)| (p.gpu, 0, vk::WHOLE_SIZE)));
        let set_layouts = [k.set_layout];
        let set = check(
            unsafe {
                d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.s.descriptor_pool)
                        .set_layouts(&set_layouts),
                )
            },
            "descriptor set allocation",
        )?[0];
        let infos: Vec<_> = buffers
            .iter()
            .map(|&(b, offset, range)| [vk::DescriptorBufferInfo::default().buffer(b).offset(offset).range(range)])
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(b, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(b as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        batch.sets.push(set);
        batch.outs.push(out_id);
        let cb = batch.cb;
        let dispatch = if k.local > spirv::WORKGROUP { self.batch / k.local * k.local } else { self.batch };
        unsafe {
            use vk::{AccessFlags as A, PipelineStageFlags as S};
            let barrier = |src: A, dst: A, from: S, to: S| {
                let b = vk::MemoryBarrier::default().src_access_mask(src).dst_access_mask(dst);
                d.cmd_pipeline_barrier(cb, from, to, vk::DependencyFlags::empty(), &[b], &[], &[]);
            };
            // Earlier launches and uploads must be complete and visible.
            barrier(
                A::SHADER_WRITE | A::TRANSFER_WRITE,
                A::TRANSFER_WRITE,
                S::COMPUTE_SHADER | S::TRANSFER,
                S::TRANSFER,
            );
            d.cmd_fill_buffer(cb, out.gpu, 0, vk::WHOLE_SIZE, 0);
            d.cmd_copy_buffer(
                cb,
                ring.host,
                ring.gpu,
                &[vk::BufferCopy::default().src_offset(offset).dst_offset(offset).size(bytes)],
            );
            barrier(
                A::TRANSFER_WRITE | A::SHADER_WRITE,
                A::SHADER_READ | A::SHADER_WRITE,
                S::TRANSFER | S::COMPUTE_SHADER,
                S::COMPUTE_SHADER,
            );
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, k.pipeline);
            d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, k.pipeline_layout, 0, &[set], &[]);
            let mut base = 0u32;
            while base < n {
                let count = dispatch.min(n - base);
                let constants: Vec<u8> = [base, count].iter().flat_map(|v| v.to_le_bytes()).collect();
                d.cmd_push_constants(cb, k.pipeline_layout, vk::ShaderStageFlags::COMPUTE, 0, &constants);
                d.cmd_dispatch(cb, count.div_ceil(k.local), 1, 1);
                base += count;
            }
        }
        Ok(())
    }
}

impl Held {
    fn clone_parts(&self) -> (Pair, usize) {
        (self.pair, self.words)
    }
}

impl tables::Card for Resident {
    fn words(&self, id: u64) -> Option<usize> {
        self.held.get(&id).map(|held| held.words)
    }

    fn reserve(&mut self, id: u64, words: usize) -> Result<()> {
        if self.held.get(&id).is_some_and(|held| held.words == words) {
            return Ok(());
        }
        self.alloc(id, u32::try_from(words).map_err(|_| "array exceeds u32 indexing")?)
    }

    fn download(&mut self, id: u64, out: &mut [u32]) -> Result<()> {
        Resident::download(self, id, out)
    }

    fn free(&mut self, id: u64) {
        Resident::free(self, id);
    }

    fn launch(&mut self, key: u64, program: &Program, n: u32, scalars: &[u32], arrays: &[u64], out: u64) -> Result<()> {
        self.run(key, Some(program), n, scalars, arrays, out, true)
    }

    fn flush(&mut self) -> Result<()> {
        Resident::flush(self)
    }
}

type Registry = std::collections::HashMap<u64, Arc<Mutex<Resident>>>;

/// Every adapter the loader lists, in the index order `open` takes.
fn devices() -> Result<serde_json::Value> {
    let instance = VulkanInstance::shared()?;
    let listed = check(unsafe { instance.enumerate_physical_devices() }, "listing devices")?;
    let mut found = Vec::with_capacity(listed.len());
    for physical in listed {
        let props = unsafe { instance.get_physical_device_properties(physical) };
        let kind = match props.device_type {
            vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
            vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
            vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
            vk::PhysicalDeviceType::CPU => "cpu",
            _ => "other",
        };
        let name = props
            .device_name_as_c_str()
            .map_err(|_| "device name is not terminated")?
            .to_string_lossy()
            .into_owned();
        found.push(serde_json::json!({"name": name, "kind": kind}));
    }
    Ok(found.into())
}

/// All open resident contexts, addressed by number so the C boundary stays small.
fn registry() -> &'static std::sync::Mutex<(u64, Registry)> {
    static R: std::sync::OnceLock<std::sync::Mutex<(u64, Registry)>> = std::sync::OnceLock::new();
    R.get_or_init(Default::default)
}

/// One resident-context operation described by JSON; `data` is the caller's
/// memory for `upload` (read) and `download` (written).
pub fn resident_call(request: &serde_json::Value, data: &mut [u32]) -> Result<serde_json::Value> {
    let op = request["op"].as_str().ok_or("missing operation")?;
    let num = |name: &str| request[name].as_u64().ok_or_else(|| format!("missing {name}"));
    if op == "devices" {
        return devices();
    }
    if op == "open" || op == "features" {
        let device = match request.get("device") {
            None => 0,
            Some(v) => i32::try_from(v.as_i64().ok_or("bad device index")?).map_err(|_| "bad device index")?,
        };
        if op == "features" {
            return Ok(serde_json::json!(Session::open(device)?.0.features));
        }
        let context = Arc::new(Mutex::new(Resident::open(device)?));
        let mut guard = registry().lock().map_err(|_| "Vulkan registry poisoned")?;
        guard.0 += 1;
        let id = guard.0;
        guard.1.insert(id, context);
        return Ok(serde_json::json!({"ctx": id}));
    }
    let ctx = num("ctx")?;
    // The registry is locked only to find the context: waiting for one card must not
    // stop calls on another one.
    let context = {
        let mut guard = registry().lock().map_err(|_| "Vulkan registry poisoned")?;
        if op == "close" {
            guard.1.remove(&ctx);
            return Ok(serde_json::json!(true));
        }
        Arc::clone(guard.1.get(&ctx).ok_or("unknown Vulkan context")?)
    };
    let mut r = context.lock().map_err(|_| "Vulkan context poisoned")?;
    if tables::OPS.contains(&op) {
        return tables::call(&mut *r, op, request);
    }
    match op {
        "budget" => return Ok(serde_json::json!(r.budget())),
        "forget_kernel" => r.forget_kernel(num("key")?),
        "upload" => r.upload(num("id")?, data)?,
        "upload_file" => {
            let path = request["path"].as_str().ok_or("missing path")?;
            let words = usize::try_from(num("words")?).map_err(|_| "array exceeds u32 indexing")?;
            // `next`: [[offset, words], ...] of the ranges asked for next, in order.
            let mut next = Vec::new();
            for range in request.get("next").and_then(|v| v.as_array()).into_iter().flatten() {
                let pair = |k: usize| range.get(k).and_then(|v| v.as_u64()).ok_or("next holds [offset, words] pairs");
                next.push((pair(0)?, usize::try_from(pair(1)?).map_err(|_| "array exceeds u32 indexing")?));
            }
            let direct = request.get("direct").and_then(|v| v.as_bool()).unwrap_or(false);
            r.upload_file(num("id")?, path, num("offset")?, words, &next, direct)?
        }
        "upload_end" => r.upload_end(),
        "download" => r.download(num("id")?, data)?,
        "free" => r.free(num("id")?),
        "flush" => r.flush()?,
        "begin" => r.discard(),
        "alloc" => r.alloc(num("id")?, u32::try_from(num("words")?).map_err(|_| "array exceeds u32 indexing")?)?,
        "run" => {
            let p: Option<Program> = match request.get("program") {
                None | Some(serde_json::Value::Null) => None,
                Some(v) => Some(serde_json::from_value(v.clone()).map_err(|e| e.to_string())?),
            };
            let n = u32::try_from(num("n")?).map_err(|_| "thread count exceeds u32")?;
            let scalars: Vec<u32> =
                serde_json::from_value(request["scalars"].clone()).map_err(|e| e.to_string())?;
            let arrays: Vec<u64> =
                serde_json::from_value(request["arrays"].clone()).map_err(|e| e.to_string())?;
            let defer = request.get("defer").and_then(|v| v.as_bool()).unwrap_or(false);
            r.run(num("key")?, p.as_ref(), n, &scalars, &arrays, num("out")?, defer)?
        }
        _ => return Err(format!("unknown operation: {op}")),
    }
    Ok(serde_json::json!(true))
}

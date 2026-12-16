//! Int8 x int8 -> int32 matrix product on Vulkan cooperative matrices (`VK_KHR_cooperative_matrix`).
//!
//! The same silicon as CUDA's tensor cores, reached through the vendor-neutral API. The sum is
//! integer, so the order of additions does not matter: the result equals NumPy's int32 product
//! value for value, including int32 wrap-around, on every device that offers the shape.
//!
//! This is a host-level operation, not an instruction of the program format: a cooperative matrix
//! is shared by a whole subgroup, while the SynBit model is one thread per element. The device
//! and shader here are separate from the program backend in `vulkan.rs` (own device with the
//! extra extension and features switched on), so the program path is untouched.
//!
//! Kernel: one workgroup = one subgroup computes a 64 x 64 block of C as 4 x 4 tiles of 16 x 16,
//! stepping K by 32 (the shape `16x16x32 s8*s8+s32`). Each step loads 4 A tiles and 4 B tiles
//! and issues 16 multiply-adds. Tiles are loaded straight from storage buffers; the caches do the
//! reuse (a version with shared-memory tiling is possible but not done).
use crate::Result;
use ash::vk;
use std::{
    ffi::{c_char, CString},
    sync::Mutex,
};

/// Rows and columns of C per workgroup (4 tiles of 16), and K per step.
const BLOCK: usize = 64;
const KSTEP: usize = 32;
/// Every buffer stays below 2 GiB so that 32-bit element indices in the shader are enough.
const MAX_BYTES: usize = 1 << 31;

fn check<T>(result: std::result::Result<T, vk::Result>, what: &str) -> Result<T> {
    result.map_err(|e| format!("Vulkan {what} failed: {e:?}"))
}

// ---------- SPIR-V assembly ----------

mod op {
    pub const EXTENSION: u32 = 10;
    pub const MEMORY_MODEL: u32 = 14;
    pub const ENTRY_POINT: u32 = 15;
    pub const EXECUTION_MODE: u32 = 16;
    pub const CAPABILITY: u32 = 17;
    pub const TYPE_VOID: u32 = 19;
    pub const TYPE_BOOL: u32 = 20;
    pub const TYPE_INT: u32 = 21;
    pub const TYPE_VECTOR: u32 = 23;
    pub const TYPE_RUNTIME_ARRAY: u32 = 29;
    pub const TYPE_STRUCT: u32 = 30;
    pub const TYPE_POINTER: u32 = 32;
    pub const TYPE_FUNCTION: u32 = 33;
    pub const CONSTANT: u32 = 43;
    pub const CONSTANT_NULL: u32 = 46;
    pub const FUNCTION: u32 = 54;
    pub const FUNCTION_END: u32 = 56;
    pub const VARIABLE: u32 = 59;
    pub const LOAD: u32 = 61;
    pub const ACCESS_CHAIN: u32 = 65;
    pub const DECORATE: u32 = 71;
    pub const MEMBER_DECORATE: u32 = 72;
    pub const COMPOSITE_EXTRACT: u32 = 81;
    pub const IADD: u32 = 128;
    pub const IMUL: u32 = 132;
    pub const ULESS_THAN: u32 = 176;
    pub const PHI: u32 = 245;
    pub const LOOP_MERGE: u32 = 246;
    pub const LABEL: u32 = 248;
    pub const BRANCH: u32 = 249;
    pub const BRANCH_CONDITIONAL: u32 = 250;
    pub const RETURN: u32 = 253;
    pub const TYPE_COOP_MAT: u32 = 4456;
    pub const COOP_LOAD: u32 = 4457;
    pub const COOP_STORE: u32 = 4458;
    pub const COOP_MUL_ADD: u32 = 4459;
}

#[derive(Default)]
struct Module {
    next: u32,
    caps: Vec<u32>,
    exts: Vec<u32>,
    mem: Vec<u32>,
    entry: Vec<u32>,
    mode: Vec<u32>,
    dec: Vec<u32>,
    decl: Vec<u32>,
    code: Vec<u32>,
}

fn ins(out: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | opcode);
    out.extend_from_slice(operands);
}

fn text(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

impl Module {
    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next
    }
}

/// The product kernel for `subgroup` threads per workgroup. Buffers (set 0): 0 = A (int8, M x K,
/// row-major), 1 = B (int8, K x N, row-major), 2 = C (int32, M x N), 3 = [M, N, K, 0] (u32).
/// M and N must be multiples of 64 and K of 32.
fn kernel(subgroup: u32) -> Vec<u32> {
    let mut m = Module { next: 0, ..Default::default() };
    for cap in [1, 39, 4448, 5345, 6022] {
        // Shader, Int8, StorageBuffer8BitAccess, VulkanMemoryModel, CooperativeMatrixKHR
        ins(&mut m.caps, op::CAPABILITY, &[cap]);
    }
    for name in ["SPV_KHR_8bit_storage", "SPV_KHR_vulkan_memory_model", "SPV_KHR_cooperative_matrix"] {
        ins(&mut m.exts, op::EXTENSION, &text(name));
    }
    ins(&mut m.mem, op::MEMORY_MODEL, &[0, 3]); // Logical, Vulkan

    let (void, fnv, u32t, i32t, i8t, v3) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    ins(&mut m.decl, op::TYPE_VOID, &[void]);
    ins(&mut m.decl, op::TYPE_FUNCTION, &[fnv, void]);
    ins(&mut m.decl, op::TYPE_INT, &[u32t, 32, 0]);
    ins(&mut m.decl, op::TYPE_INT, &[i32t, 32, 1]);
    ins(&mut m.decl, op::TYPE_INT, &[i8t, 8, 1]);
    ins(&mut m.decl, op::TYPE_VECTOR, &[v3, u32t, 3]);

    let mut consts: Vec<(u32, u32)> = vec![];
    let mut konst = |m: &mut Module, value: u32| -> u32 {
        if let Some(&(_, id)) = consts.iter().find(|(v, _)| *v == value) {
            return id;
        }
        let id = m.id();
        ins(&mut m.decl, op::CONSTANT, &[u32t, id, value]);
        consts.push((value, id));
        id
    };
    let (c0, c1, c2, c3, c16, c32) = (
        konst(&mut m, 0),
        konst(&mut m, 1),
        konst(&mut m, 2),
        konst(&mut m, 3),
        konst(&mut m, 16),
        konst(&mut m, 32),
    );
    let (cm_a, cm_b, cm_c) = (m.id(), m.id(), m.id());
    // Use: 0 = MatrixAKHR, 1 = MatrixBKHR, 2 = MatrixAccumulatorKHR. Scope 3 = Subgroup.
    ins(&mut m.decl, op::TYPE_COOP_MAT, &[cm_a, i8t, c3, c16, c32, c0]);
    ins(&mut m.decl, op::TYPE_COOP_MAT, &[cm_b, i8t, c3, c32, c16, c1]);
    ins(&mut m.decl, op::TYPE_COOP_MAT, &[cm_c, i32t, c3, c16, c16, c2]);

    // A storage buffer holding one runtime array; returns (pointer to the struct, pointer to an element).
    let buffer = |m: &mut Module, elem: u32, stride: u32| -> (u32, u32) {
        let (rt, st, ptr_st, ptr_el) = (m.id(), m.id(), m.id(), m.id());
        ins(&mut m.decl, op::TYPE_RUNTIME_ARRAY, &[rt, elem]);
        ins(&mut m.dec, op::DECORATE, &[rt, 6, stride]); // ArrayStride
        ins(&mut m.decl, op::TYPE_STRUCT, &[st, rt]);
        ins(&mut m.dec, op::DECORATE, &[st, 2]); // Block
        ins(&mut m.dec, op::MEMBER_DECORATE, &[st, 0, 35, 0]); // Offset 0
        ins(&mut m.decl, op::TYPE_POINTER, &[ptr_st, 12, st]); // StorageBuffer
        ins(&mut m.decl, op::TYPE_POINTER, &[ptr_el, 12, elem]);
        (ptr_st, ptr_el)
    };
    let (p_a, e_a) = buffer(&mut m, i8t, 1);
    let (p_b, _) = buffer(&mut m, i8t, 1);
    let (p_c, e_c) = buffer(&mut m, i32t, 4);
    let (p_p, e_p) = buffer(&mut m, u32t, 4);
    let (v_a, v_b, v_c, v_p) = (m.id(), m.id(), m.id(), m.id());
    for (var, ptr, binding) in [(v_a, p_a, 0), (v_b, p_b, 1), (v_c, p_c, 2), (v_p, p_p, 3)] {
        ins(&mut m.decl, op::VARIABLE, &[ptr, var, 12]);
        ins(&mut m.dec, op::DECORATE, &[var, 34, 0]); // DescriptorSet 0
        ins(&mut m.dec, op::DECORATE, &[var, 33, binding]); // Binding
    }
    let (ptr_in, wg) = (m.id(), m.id());
    ins(&mut m.decl, op::TYPE_POINTER, &[ptr_in, 1, v3]); // Input
    ins(&mut m.decl, op::VARIABLE, &[ptr_in, wg, 1]);
    ins(&mut m.dec, op::DECORATE, &[wg, 11, 26]); // BuiltIn WorkgroupId
    let zero_acc = m.id();
    ins(&mut m.decl, op::CONSTANT_NULL, &[cm_c, zero_acc]);
    let boolean = m.id();
    ins(&mut m.decl, op::TYPE_BOOL, &[boolean]);
    let tiles = BLOCK / 16;
    let step: Vec<u32> = (0..tiles as u32).map(|i| konst(&mut m, 16 * i)).collect();
    let size = konst(&mut m, BLOCK as u32);
    let main = m.id();
    let mut entry_ops = vec![5, main];
    entry_ops.extend(text("main"));
    entry_ops.extend([v_a, v_b, v_c, v_p, wg]);
    ins(&mut m.entry, op::ENTRY_POINT, &entry_ops);
    ins(&mut m.mode, op::EXECUTION_MODE, &[main, 17, subgroup, 1, 1]); // LocalSize

    let (entry, header, check_l, body, cont, merge) = (m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    let (wgv, tx, ty, pn_ptr, pk_ptr, nn, kk, row0, col0) =
        (m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id(), m.id());
    let c = &mut m.code;
    ins(c, op::FUNCTION, &[void, main, 0, fnv]);
    ins(c, op::LABEL, &[entry]);
    ins(c, op::LOAD, &[v3, wgv, wg]);
    ins(c, op::COMPOSITE_EXTRACT, &[u32t, tx, wgv, 0]);
    ins(c, op::COMPOSITE_EXTRACT, &[u32t, ty, wgv, 1]);
    ins(c, op::ACCESS_CHAIN, &[e_p, pn_ptr, v_p, c0, c1]); // N = P[1], K = P[2]
    ins(c, op::ACCESS_CHAIN, &[e_p, pk_ptr, v_p, c0, c2]);
    ins(c, op::LOAD, &[u32t, nn, pn_ptr]);
    ins(c, op::LOAD, &[u32t, kk, pk_ptr]);
    ins(c, op::IMUL, &[u32t, row0, ty, size]);
    ins(c, op::IMUL, &[u32t, col0, tx, size]);
    ins(c, op::BRANCH, &[header]);

    let (k, knext) = (m.id(), m.id());
    let count = tiles * tiles;
    let accs: Vec<u32> = (0..count).map(|_| m.id()).collect();
    let accn: Vec<u32> = (0..count).map(|_| m.id()).collect();
    let lt = m.id();
    let kn = m.id();
    let c = &mut m.code;
    ins(c, op::LABEL, &[header]);
    ins(c, op::PHI, &[u32t, k, c0, entry, knext, cont]);
    for (a, n) in accs.iter().zip(&accn) {
        ins(c, op::PHI, &[cm_c, *a, zero_acc, entry, *n, cont]);
    }
    ins(c, op::LOOP_MERGE, &[merge, cont, 0]);
    ins(c, op::BRANCH, &[check_l]);
    ins(c, op::LABEL, &[check_l]);
    ins(c, op::ULESS_THAN, &[boolean, lt, k, kk]);
    ins(c, op::BRANCH_CONDITIONAL, &[lt, body, merge]);
    ins(c, op::LABEL, &[body]);
    let mut a_mats = vec![];
    for &offset in &step {
        let ids: Vec<u32> = (0..5).map(|_| m.id()).collect();
        let (r, rk, idx, ptr, mat) = (ids[0], ids[1], ids[2], ids[3], ids[4]);
        let c = &mut m.code;
        ins(c, op::IADD, &[u32t, r, row0, offset]);
        ins(c, op::IMUL, &[u32t, rk, r, kk]);
        ins(c, op::IADD, &[u32t, idx, rk, k]);
        ins(c, op::ACCESS_CHAIN, &[e_a, ptr, v_a, c0, idx]);
        ins(c, op::COOP_LOAD, &[cm_a, mat, ptr, c0, kk]); // RowMajor, stride K
        a_mats.push(mat);
    }
    ins(&mut m.code, op::IMUL, &[u32t, kn, k, nn]);
    let mut b_mats = vec![];
    for &offset in &step {
        let ids: Vec<u32> = (0..4).map(|_| m.id()).collect();
        let (col, idx, ptr, mat) = (ids[0], ids[1], ids[2], ids[3]);
        let c = &mut m.code;
        ins(c, op::IADD, &[u32t, col, col0, offset]);
        ins(c, op::IADD, &[u32t, idx, kn, col]);
        ins(c, op::ACCESS_CHAIN, &[e_a, ptr, v_b, c0, idx]);
        ins(c, op::COOP_LOAD, &[cm_b, mat, ptr, c0, nn]); // RowMajor, stride N
        b_mats.push(mat);
    }
    for i in 0..tiles {
        for j in 0..tiles {
            let q = i * tiles + j;
            // Operands 15 = A, B, C and result all signed; no saturation, so int32 wraps like NumPy.
            ins(&mut m.code, op::COOP_MUL_ADD, &[cm_c, accn[q], a_mats[i], b_mats[j], accs[q], 15]);
        }
    }
    let c = &mut m.code;
    ins(c, op::BRANCH, &[cont]);
    ins(c, op::LABEL, &[cont]);
    ins(c, op::IADD, &[u32t, knext, k, c32]);
    ins(c, op::BRANCH, &[header]);
    ins(c, op::LABEL, &[merge]);
    for i in 0..tiles {
        for j in 0..tiles {
            let ids: Vec<u32> = (0..5).map(|_| m.id()).collect();
            let (r, rn, col, idx, ptr) = (ids[0], ids[1], ids[2], ids[3], ids[4]);
            let c = &mut m.code;
            ins(c, op::IADD, &[u32t, r, row0, step[i]]);
            ins(c, op::IMUL, &[u32t, rn, r, nn]);
            ins(c, op::IADD, &[u32t, col, col0, step[j]]);
            ins(c, op::IADD, &[u32t, idx, rn, col]);
            ins(c, op::ACCESS_CHAIN, &[e_c, ptr, v_c, c0, idx]);
            ins(c, op::COOP_STORE, &[ptr, accs[i * tiles + j], c0, nn]);
        }
    }
    let c = &mut m.code;
    ins(c, op::RETURN, &[]);
    ins(c, op::FUNCTION_END, &[]);

    let mut out = vec![0x0723_0203, 0x0001_0500, 0, m.next + 1, 0];
    for part in [&m.caps, &m.exts, &m.mem, &m.entry, &m.mode, &m.dec, &m.decl, &m.code] {
        out.extend_from_slice(part);
    }
    out
}

// ---------- device ----------

struct Ctx {
    _entry: ash::Entry,
    _instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    memory: vk::PhysicalDeviceMemoryProperties,
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::CommandPool,
    descriptors: vk::DescriptorPool,
    name: String,
}

// Handles are plain integers or function tables; every use goes through the mutex below.
unsafe impl Send for Ctx {}

static CONTEXTS: Mutex<Vec<(i32, Result<Ctx>)>> = Mutex::new(Vec::new());

fn open(index: i32) -> Result<Ctx> {
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader not available: {e}"))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let instance = check(
        unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) },
        "instance creation",
    )?;
    let devices = check(unsafe { instance.enumerate_physical_devices() }, "listing devices")?;
    let candidates: Vec<(usize, vk::PhysicalDevice)> = if index < 0 {
        devices.iter().copied().enumerate().collect()
    } else {
        match devices.get(index as usize) {
            Some(&d) => vec![(index as usize, d)],
            None => return Err(format!("Vulkan device index {index} not found ({} available)", devices.len())),
        }
    };
    let mut why = String::from("no Vulkan device");
    for (_, physical) in candidates {
        match open_on(&entry, &instance, physical) {
            Ok((device, queue, memory, pipeline, layout, set_layout, pool, descriptors, name)) => {
                return Ok(Ctx {
                    _entry: entry,
                    _instance: instance,
                    device,
                    queue,
                    memory,
                    pipeline,
                    layout,
                    set_layout,
                    pool,
                    descriptors,
                    name,
                });
            }
            Err(e) => why = e,
        }
    }
    Err(why)
}

type Opened = (
    ash::Device,
    vk::Queue,
    vk::PhysicalDeviceMemoryProperties,
    vk::Pipeline,
    vk::PipelineLayout,
    vk::DescriptorSetLayout,
    vk::CommandPool,
    vk::DescriptorPool,
    String,
);

fn open_on(entry: &ash::Entry, instance: &ash::Instance, physical: vk::PhysicalDevice) -> Result<Opened> {
    let props = unsafe { instance.get_physical_device_properties(physical) };
    let name = props.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if props.api_version < vk::API_VERSION_1_2 {
        return Err(format!("{name}: Vulkan 1.2 needed"));
    }
    let exts = check(unsafe { instance.enumerate_device_extension_properties(physical) }, "listing extensions")?;
    if !exts.iter().any(|e| e.extension_name_as_c_str().is_ok_and(|n| n == ash::khr::cooperative_matrix::NAME)) {
        return Err(format!("{name}: no VK_KHR_cooperative_matrix"));
    }
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut cf = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut cf);
    unsafe { instance.get_physical_device_features2(physical, &mut f2) };
    if f12.shader_int8 == 0 || f12.storage_buffer8_bit_access == 0 || f12.vulkan_memory_model == 0 || cf.cooperative_matrix == 0 {
        return Err(format!("{name}: int8 storage, memory model or cooperative matrix feature missing"));
    }
    let coop = ash::khr::cooperative_matrix::Instance::new(entry, instance);
    let shapes = check(
        unsafe { coop.get_physical_device_cooperative_matrix_properties(physical) },
        "listing cooperative matrix shapes",
    )?;
    let has = shapes.iter().any(|s| {
        s.scope == vk::ScopeKHR::SUBGROUP
            && s.a_type == vk::ComponentTypeKHR::SINT8
            && s.b_type == vk::ComponentTypeKHR::SINT8
            && s.c_type == vk::ComponentTypeKHR::SINT32
            && s.result_type == vk::ComponentTypeKHR::SINT32
            && (s.m_size, s.n_size, s.k_size) == (16, 16, KSTEP as u32)
    });
    if !has {
        return Err(format!("{name}: no 16x16x32 int8 cooperative matrix shape"));
    }
    let mut sub = vk::PhysicalDeviceSubgroupProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sub);
    unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
    if !sub.supported_stages.contains(vk::ShaderStageFlags::COMPUTE) || sub.subgroup_size == 0 {
        return Err(format!("{name}: no compute subgroups"));
    }
    let family = unsafe { instance.get_physical_device_queue_family_properties(physical) }
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .ok_or_else(|| format!("{name}: no compute queue"))? as u32;

    let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
        .shader_int8(true)
        .storage_buffer8_bit_access(true)
        .vulkan_memory_model(true);
    let mut cf = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
    let priorities = [1.0];
    let queue_info = vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities);
    let names = [ash::khr::cooperative_matrix::NAME.as_ptr()];
    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(std::slice::from_ref(&queue_info))
        .enabled_extension_names(&names)
        .push_next(&mut f12)
        .push_next(&mut cf);
    let device = check(unsafe { instance.create_device(physical, &info, None) }, "device creation")?;
    let queue = unsafe { device.get_device_queue(family, 0) };
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };

    let words = kernel(sub.subgroup_size);
    let module = check(
        unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) },
        "shader module (the driver refused the cooperative matrix kernel)",
    )?;
    let bindings: Vec<_> = (0..4)
        .map(|i| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(i)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let set_layout = check(
        unsafe { device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None) },
        "descriptor layout",
    )?;
    let layout = check(
        unsafe {
            device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&set_layout)),
                None,
            )
        },
        "pipeline layout",
    )?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let pipeline = unsafe {
        device.create_compute_pipelines(
            vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
            None,
        )
    }
    .map_err(|(_, e)| format!("Vulkan pipeline creation failed: {e:?}"))?[0];
    unsafe { device.destroy_shader_module(module, None) };
    let pool = check(
        unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        },
        "command pool",
    )?;
    let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(4)];
    let descriptors = check(
        unsafe { device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None) },
        "descriptor pool",
    )?;
    Ok((device, queue, memory, pipeline, layout, set_layout, pool, descriptors, name))
}

/// Name of the device that runs the product, or why none can.
pub fn ready(device: i32) -> Result<String> {
    with_context(device, |ctx| Ok(ctx.name.clone()))
}

fn with_context<T>(device: i32, f: impl FnOnce(&Ctx) -> Result<T>) -> Result<T> {
    let mut all = CONTEXTS.lock().map_err(|_| "cooperative matrix context poisoned".to_string())?;
    if !all.iter().any(|(i, _)| *i == device) {
        all.push((device, open(device)));
    }
    match &all.iter().find(|(i, _)| *i == device).unwrap().1 {
        Ok(ctx) => f(ctx),
        Err(e) => Err(e.clone()),
    }
}

struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: usize,
}

impl Ctx {
    fn buffer(&self, size: usize, usage: vk::BufferUsageFlags, host: bool, readback: bool) -> Result<Buffer> {
        let size = size.max(16);
        let buffer = check(
            unsafe {
                self.device.create_buffer(
                    &vk::BufferCreateInfo::default().size(size as u64).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
            },
            "buffer creation",
        )?;
        let need = unsafe { self.device.get_buffer_memory_requirements(buffer) };
        // Host memory for reading back must be cached: reading write-combined memory is ~50x slower.
        let host_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let choices: Vec<vk::MemoryPropertyFlags> = if readback {
            vec![host_flags | vk::MemoryPropertyFlags::HOST_CACHED, host_flags]
        } else if host {
            vec![host_flags]
        } else {
            vec![vk::MemoryPropertyFlags::DEVICE_LOCAL]
        };
        let kind = choices
            .iter()
            .find_map(|&wanted| {
                (0..self.memory.memory_type_count).find(|&i| {
                    need.memory_type_bits & (1 << i) != 0
                        && self.memory.memory_types[i as usize].property_flags.contains(wanted)
                })
            })
            .ok_or("no suitable Vulkan memory type")?;
        let memory = check(
            unsafe {
                self.device.allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(kind),
                    None,
                )
            },
            "memory allocation",
        );
        let memory = match memory {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buffer, None) };
                return Err(e);
            }
        };
        if let Err(e) = check(unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }, "memory binding") {
            unsafe {
                self.device.free_memory(memory, None);
                self.device.destroy_buffer(buffer, None);
            }
            return Err(e);
        }
        Ok(Buffer { buffer, memory, size })
    }

    fn release(&self, b: &Buffer) {
        unsafe {
            self.device.destroy_buffer(b.buffer, None);
            self.device.free_memory(b.memory, None);
        }
    }

    fn map(&self, b: &Buffer) -> Result<*mut u8> {
        check(
            unsafe { self.device.map_memory(b.memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) },
            "memory mapping",
        )
        .map(|p| p as *mut u8)
    }
}

fn round_up(x: usize, to: usize) -> usize {
    x.div_ceil(to) * to
}

/// `c (m x n, int32) = a (m x k, int8) * b (k x n, int8)`, row-major. Err means "use another path";
/// nothing has been written to `c` in that case.
pub fn matmul_i8(device: i32, a: &[i8], b: &[i8], m: usize, n: usize, k: usize, c: &mut [i32]) -> Result<()> {
    if a.len() != m * k || b.len() != k * n || c.len() != m * n {
        return Err("matrix sizes do not match the lengths given".into());
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        c.fill(0);
        return Ok(());
    }
    let (mp, np, kp) = (round_up(m, BLOCK), round_up(n, BLOCK), round_up(k, KSTEP));
    if mp * kp >= MAX_BYTES || kp * np >= MAX_BYTES || mp * np * 4 >= MAX_BYTES || mp / BLOCK > 65535 {
        return Err("matrices too large for the cooperative matrix path".into());
    }
    with_context(device, |ctx| product(ctx, a, b, (m, n, k), (mp, np, kp), c))
}

fn product(ctx: &Ctx, a: &[i8], b: &[i8], dims: (usize, usize, usize), padded: (usize, usize, usize), c: &mut [i32]) -> Result<()> {
    let (m, n, k) = dims;
    let (mp, np, kp) = padded;
    let d = &ctx.device;
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let from = vk::BufferUsageFlags::TRANSFER_SRC;
    let to = vk::BufferUsageFlags::TRANSFER_DST;
    let made = std::cell::RefCell::new(Vec::<Buffer>::new());
    let make = |size: usize, usage: vk::BufferUsageFlags, host: bool, readback: bool| -> Result<usize> {
        let buf = ctx.buffer(size, usage, host, readback)?;
        let mut all = made.borrow_mut();
        all.push(buf);
        Ok(all.len() - 1)
    };
    let result = (|| -> Result<()> {
        let dev_a = make(mp * kp, storage | to, false, false)?;
        let dev_b = make(kp * np, storage | to, false, false)?;
        let dev_c = make(mp * np * 4, storage | from, false, false)?;
        let dev_p = make(16, storage | to, false, false)?;
        let host_a = make(mp * kp, from, true, false)?;
        let host_b = make(kp * np, from, true, false)?;
        let host_c = make(mp * np * 4, to, true, true)?;
        let made = made.borrow();
        // Fill the staging copies of A and B: rows copied, the padding is zero.
        for (index, src, rows, cols, width) in [(host_a, a, m, k, kp), (host_b, b, k, n, np)] {
            let ptr = ctx.map(&made[index])?;
            let whole = unsafe { std::slice::from_raw_parts_mut(ptr, made[index].size) };
            whole.fill(0);
            for r in 0..rows {
                let row = &src[r * cols..(r + 1) * cols];
                let bytes = unsafe { std::slice::from_raw_parts(row.as_ptr() as *const u8, cols) };
                whole[r * width..r * width + cols].copy_from_slice(bytes);
            }
            unsafe { d.unmap_memory(made[index].memory) };
        }
        let params = [mp as u32, np as u32, kp as u32, 0u32];
        let infos: Vec<vk::DescriptorBufferInfo> = [dev_a, dev_b, dev_c, dev_p]
            .iter()
            .map(|&i| vk::DescriptorBufferInfo::default().buffer(made[i].buffer).offset(0).range(made[i].size as u64))
            .collect();
        check(unsafe { d.reset_descriptor_pool(ctx.descriptors, vk::DescriptorPoolResetFlags::empty()) }, "descriptor reset")?;
        let set = check(
            unsafe {
                d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(ctx.descriptors)
                        .set_layouts(std::slice::from_ref(&ctx.set_layout)),
                )
            },
            "descriptor allocation",
        )?[0];
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { d.update_descriptor_sets(&writes, &[]) };

        let cb = check(
            unsafe {
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(ctx.pool)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
            },
            "command buffer",
        )?[0];
        let run = (|| -> Result<()> {
            check(unsafe { d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()) }, "begin")?;
            unsafe {
                for (src, dst) in [(host_a, dev_a), (host_b, dev_b)] {
                    d.cmd_copy_buffer(
                        cb,
                        made[src].buffer,
                        made[dst].buffer,
                        &[vk::BufferCopy::default().size(made[src].size as u64)],
                    );
                }
                let bytes: Vec<u8> = params.iter().flat_map(|w| w.to_le_bytes()).collect();
                d.cmd_update_buffer(cb, made[dev_p].buffer, 0, &bytes);
                let upload_done = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ);
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[upload_done],
                    &[],
                    &[],
                );
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, ctx.pipeline);
                d.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, ctx.layout, 0, &[set], &[]);
                d.cmd_dispatch(cb, (np / BLOCK) as u32, (mp / BLOCK) as u32, 1);
                let compute_done = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[compute_done],
                    &[],
                    &[],
                );
                d.cmd_copy_buffer(
                    cb,
                    made[dev_c].buffer,
                    made[host_c].buffer,
                    &[vk::BufferCopy::default().size(made[dev_c].size as u64)],
                );
            }
            check(unsafe { d.end_command_buffer(cb) }, "end")?;
            let fence = check(unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }, "fence")?;
            let submit = [vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cb))];
            let waited = check(unsafe { d.queue_submit(ctx.queue, &submit, fence) }, "submit")
                .and_then(|_| check(unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }, "waiting"));
            unsafe { d.destroy_fence(fence, None) };
            waited
        })();
        unsafe { d.free_command_buffers(ctx.pool, &[cb]) };
        run?;
        // Copy the m x n part out of the padded result.
        let ptr = ctx.map(&made[host_c])?;
        let whole = unsafe { std::slice::from_raw_parts(ptr as *const i32, mp * np) };
        for r in 0..m {
            c[r * n..(r + 1) * n].copy_from_slice(&whole[r * np..r * np + n]);
        }
        unsafe { d.unmap_memory(made[host_c].memory) };
        Ok(())
    })();
    for buf in made.borrow().iter() {
        ctx.release(buf);
    }
    result
}

// ---------- C interface ----------

fn message(text: String) -> *mut c_char {
    CString::new(text.replace('\0', " ")).unwrap().into_raw()
}

/// Name of the device that can run `synbit_coop_matmul_i8`, or an explanation. The result is a
/// C string (JSON-free, plain text) freed with `synbit_free`; `*ok` is 1 for a name, 0 for a reason.
///
/// # Safety
/// `ok` must point to a writable i32.
#[no_mangle]
pub unsafe extern "C" fn synbit_coop_ready(device: i32, ok: *mut i32) -> *mut c_char {
    let outcome = std::panic::catch_unwind(|| ready(device)).unwrap_or_else(|_| Err("Rust core panicked".into()));
    unsafe { *ok = i32::from(outcome.is_ok()) };
    message(outcome.unwrap_or_else(|e| e))
}

/// `c = a * b` for row-major int8 matrices (`a`: m x k, `b`: k x n) into int32 `c` (m x n).
/// Returns null on success, otherwise a message (free with `synbit_free`); on a message `c` is untouched.
///
/// # Safety
/// The pointers must be valid for `m*k`, `k*n` and `m*n` elements.
#[no_mangle]
pub unsafe extern "C" fn synbit_coop_matmul_i8(
    device: i32,
    a: *const i8,
    b: *const i8,
    m: usize,
    n: usize,
    k: usize,
    c: *mut i32,
) -> *mut c_char {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let empty = |p: *const i8, len: usize| if len == 0 { &[][..] } else { unsafe { std::slice::from_raw_parts(p, len) } };
        let a = empty(a, m * k);
        let b = empty(b, k * n);
        let c = if m * n == 0 { &mut [][..] } else { unsafe { std::slice::from_raw_parts_mut(c, m * n) } };
        matmul_i8(device, a, b, m, n, k, c)
    }))
    .unwrap_or_else(|_| Err("Rust core panicked".into()));
    match outcome {
        Ok(()) => std::ptr::null_mut(),
        Err(e) => message(e),
    }
}

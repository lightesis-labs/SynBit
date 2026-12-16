"""Thử nghiệm: nhân int8 bằng VK_KHR_cooperative_matrix trên Vulkan (tensor core qua Vulkan, không qua CUDA).

Tự lắp mã SPIR-V bằng tay (không cần trình biên dịch shader), chạy bằng gói `vulkan` (cffi) qua vulkan-1.dll.
Mỗi nhóm làm việc (1 subgroup = 32 luồng) tính một khối (16*tm)x(16*tn) của C = A(s8) * B(s8), kiểu 16x16x32 s8->s32
(kiểu này có trong danh sách của card: xem probe.py). Đây là bản thử gốc bằng Python; bản chính thức nằm trong
lõi: rust/src/coop.rs (4x4 ô, chọn qua đo ở results/int8_matmul.md).

Chạy: PYTHONPATH=<thư mục chứa gói vulkan> python experiments/coop_matrix/int8_coop.py [TMxTN] [cạnh ...]
Cài gói: pip install --target <thư mục> vulkan.   Kết quả: results/int8_matmul.md (mục Vulkan cooperative matrix).
"""
import statistics
import struct
import sys
import time

import numpy as np

# ---------- lắp SPIR-V ----------
OP = dict(Extension=10, MemoryModel=14, EntryPoint=15, ExecutionMode=16, Capability=17, TypeVoid=19, TypeBool=20, TypeInt=21,
          TypeVector=23, TypeRuntimeArray=29, TypeStruct=30, TypePointer=32, TypeFunction=33, Constant=43,
          ConstantNull=46, Function=54, FunctionEnd=56, Variable=59, Load=61, AccessChain=65, Decorate=71,
          MemberDecorate=72, CompositeExtract=81, IAdd=128, IMul=132, ULessThan=176, Phi=245, LoopMerge=246,
          Label=248, Branch=249, BranchConditional=250, Return=253, TypeCoopMat=4456, CoopLoad=4457,
          CoopStore=4458, CoopMulAdd=4459)


def word_string(s):
    b = s.encode() + b"\0"
    b += b"\0" * (-len(b) % 4)
    return list(struct.unpack(f"<{len(b) // 4}I", b))


class Module:
    def __init__(self):
        self.next = 1
        self.sections = {k: [] for k in ("cap", "ext", "mem", "entry", "mode", "dec", "decl", "code")}

    def id(self):
        self.next += 1
        return self.next - 1

    def emit(self, section, op, *operands):
        words = []
        for x in operands:
            words += word_string(x) if isinstance(x, str) else [x]
        self.sections[section].append([(len(words) + 1) << 16 | OP[op]] + words)

    def binary(self):
        out = [0x07230203, 0x00010500, 0, self.next, 0]
        for k in ("cap", "ext", "mem", "entry", "mode", "dec", "decl", "code"):
            for ins in self.sections[k]:
                out += ins
        return struct.pack(f"<{len(out)}I", *out)


def build_shader(tm=1, tn=1):
    """Mỗi nhóm (1 subgroup) tính khối (16*tm) x (16*tn) của C: nạp tm ô A và tn ô B rồi tm*tn lệnh MulAdd mỗi bước K."""
    m = Module()
    e = m.emit
    for cap in (1, 39, 4448, 5345, 6022):   # Shader, Int8, StorageBuffer8BitAccess, VulkanMemoryModel, CooperativeMatrixKHR
        e("cap", "Capability", cap)
    for name in ("SPV_KHR_8bit_storage", "SPV_KHR_vulkan_memory_model", "SPV_KHR_cooperative_matrix"):
        e("ext", "Extension", name)
    e("mem", "MemoryModel", 0, 3)   # Logical, Vulkan

    void, fnv, u32, i32, i8, v3 = (m.id() for _ in range(6))
    e("decl", "TypeVoid", void)
    e("decl", "TypeFunction", fnv, void)
    e("decl", "TypeInt", u32, 32, 0)
    e("decl", "TypeInt", i32, 32, 1)
    e("decl", "TypeInt", i8, 8, 1)
    e("decl", "TypeVector", v3, u32, 3)
    consts = {}

    def const(val):
        if val not in consts:
            consts[val] = m.id()
            e("decl", "Constant", u32, consts[val], val)
        return consts[val]
    c0, c1, c2, c3, c16, c32 = (const(v) for v in (0, 1, 2, 3, 16, 32))
    cmA, cmB, cmC = m.id(), m.id(), m.id()
    e("decl", "TypeCoopMat", cmA, i8, c3, c16, c32, c0)    # A: 16 x 32, dùng làm A
    e("decl", "TypeCoopMat", cmB, i8, c3, c32, c16, c1)    # B: 32 x 16, dùng làm B
    e("decl", "TypeCoopMat", cmC, i32, c3, c16, c16, c2)   # C: 16 x 16, tích lũy

    def buffer(elem, stride):
        rt, st, ptr_st, ptr_el = m.id(), m.id(), m.id(), m.id()
        e("decl", "TypeRuntimeArray", rt, elem)
        e("dec", "Decorate", rt, 6, stride)
        e("decl", "TypeStruct", st, rt)
        e("dec", "Decorate", st, 2)
        e("dec", "MemberDecorate", st, 0, 35, 0)
        e("decl", "TypePointer", ptr_st, 12, st)
        e("decl", "TypePointer", ptr_el, 12, elem)
        return ptr_st, ptr_el

    pA, eA = buffer(i8, 1)
    pB, _ = buffer(i8, 1)
    pC, eC = buffer(i32, 4)
    pP, eP = buffer(u32, 4)
    vA, vB, vC, vP = (m.id() for _ in range(4))
    for var, ptr, binding in ((vA, pA, 0), (vB, pB, 1), (vC, pC, 2), (vP, pP, 3)):
        e("decl", "Variable", ptr, var, 12)
        e("dec", "Decorate", var, 34, 0)
        e("dec", "Decorate", var, 33, binding)
    ptr_in, wg = m.id(), m.id()
    e("decl", "TypePointer", ptr_in, 1, v3)
    e("decl", "Variable", ptr_in, wg, 1)
    e("dec", "Decorate", wg, 11, 26)   # BuiltIn WorkgroupId
    zero_acc = m.id()
    e("decl", "ConstantNull", cmC, zero_acc)
    boolean = m.id()
    e("decl", "TypeBool", boolean)
    step_consts = [const(16 * i) for i in range(max(tm, tn))]
    main = m.id()
    e("entry", "EntryPoint", 5, main, "main", vA, vB, vC, vP, wg)
    e("mode", "ExecutionMode", main, 17, 32, 1, 1)

    (entry, header, check, body, cont, merge) = (m.id() for _ in range(6))
    e("code", "Function", void, main, 0, fnv)
    e("code", "Label", entry)
    wgv, tx, ty, pn_ptr, pk_ptr, nn, kk, row0, col0 = (m.id() for _ in range(9))
    e("code", "Load", v3, wgv, wg)
    e("code", "CompositeExtract", u32, tx, wgv, 0)
    e("code", "CompositeExtract", u32, ty, wgv, 1)
    e("code", "AccessChain", eP, pn_ptr, vP, c0, c1)   # N = P[1], K = P[2]
    e("code", "AccessChain", eP, pk_ptr, vP, c0, c2)
    e("code", "Load", u32, nn, pn_ptr)
    e("code", "Load", u32, kk, pk_ptr)
    sz_m, sz_n = const(16 * tm), const(16 * tn)
    e("code", "IMul", u32, row0, ty, sz_m)
    e("code", "IMul", u32, col0, tx, sz_n)
    e("code", "Branch", header)

    k, knext = m.id(), m.id()
    accs = [m.id() for _ in range(tm * tn)]
    accn = [m.id() for _ in range(tm * tn)]
    e("code", "Label", header)
    e("code", "Phi", u32, k, c0, entry, knext, cont)
    for a_, n_ in zip(accs, accn):
        e("code", "Phi", cmC, a_, zero_acc, entry, n_, cont)
    e("code", "LoopMerge", merge, cont, 0)
    e("code", "Branch", check)
    e("code", "Label", check)
    lt = m.id()
    e("code", "ULessThan", boolean, lt, k, kk)
    e("code", "BranchConditional", lt, body, merge)
    e("code", "Label", body)
    a_mats, b_mats = [], []
    for i in range(tm):
        r, rk, idx, ptr, mat = (m.id() for _ in range(5))
        e("code", "IAdd", u32, r, row0, step_consts[i])
        e("code", "IMul", u32, rk, r, kk)
        e("code", "IAdd", u32, idx, rk, k)
        e("code", "AccessChain", eA, ptr, vA, c0, idx)
        e("code", "CoopLoad", cmA, mat, ptr, c0, kk)      # RowMajorKHR = 0, bước nhảy = K
        a_mats.append(mat)
    kn = m.id()
    e("code", "IMul", u32, kn, k, nn)
    for j in range(tn):
        c, idx, ptr, mat = (m.id() for _ in range(4))
        e("code", "IAdd", u32, c, col0, step_consts[j])
        e("code", "IAdd", u32, idx, kn, c)
        e("code", "AccessChain", eA, ptr, vB, c0, idx)
        e("code", "CoopLoad", cmB, mat, ptr, c0, nn)      # bước nhảy = N
        b_mats.append(mat)
    for i in range(tm):
        for j in range(tn):
            q = i * tn + j
            e("code", "CoopMulAdd", cmC, accn[q], a_mats[i], b_mats[j], accs[q], 15)   # đều có dấu
    e("code", "Branch", cont)
    e("code", "Label", cont)
    e("code", "IAdd", u32, knext, k, c32)
    e("code", "Branch", header)
    e("code", "Label", merge)
    for i in range(tm):
        for j in range(tn):
            r, rn, c, idx, ptr = (m.id() for _ in range(5))
            e("code", "IAdd", u32, r, row0, step_consts[i])
            e("code", "IMul", u32, rn, r, nn)
            e("code", "IAdd", u32, c, col0, step_consts[j])
            e("code", "IAdd", u32, idx, rn, c)
            e("code", "AccessChain", eC, ptr, vC, c0, idx)
            e("code", "CoopStore", ptr, accs[i * tn + j], c0, nn)
    e("code", "Return")
    e("code", "FunctionEnd")
    return m.binary()


# ---------- máy chủ Vulkan ----------
class Vk:
    def __init__(self):
        import vulkan as v
        self.v = v
        app = v.VkApplicationInfo(sType=v.VK_STRUCTURE_TYPE_APPLICATION_INFO, pApplicationName="coop",
                                  applicationVersion=1, pEngineName="x", engineVersion=1,
                                  apiVersion=v.VK_MAKE_VERSION(1, 3, 0))
        self.inst = v.vkCreateInstance(v.VkInstanceCreateInfo(sType=v.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                                              pApplicationInfo=app), None)
        self.pd = v.vkEnumeratePhysicalDevices(self.inst)[0]
        self.props = v.vkGetPhysicalDeviceProperties(self.pd)
        fams = v.vkGetPhysicalDeviceQueueFamilyProperties(self.pd)
        self.family = next(i for i, f in enumerate(fams) if f.queueFlags & v.VK_QUEUE_COMPUTE_BIT)
        coop = v.VkPhysicalDeviceCooperativeMatrixFeaturesKHR(
            sType=v.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, cooperativeMatrix=True)
        f12 = v.VkPhysicalDeviceVulkan12Features(
            sType=v.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, pNext=coop, shaderInt8=True,
            storageBuffer8BitAccess=True, vulkanMemoryModel=True)
        q = v.VkDeviceQueueCreateInfo(sType=v.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                                      queueFamilyIndex=self.family, queueCount=1, pQueuePriorities=[1.0])
        info = v.VkDeviceCreateInfo(sType=v.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, pNext=f12, queueCreateInfoCount=1,
                                    pQueueCreateInfos=[q], enabledExtensionCount=1,
                                    ppEnabledExtensionNames=["VK_KHR_cooperative_matrix"])
        self.dev = v.vkCreateDevice(self.pd, info, None)
        self.queue = v.vkGetDeviceQueue(self.dev, self.family, 0)
        self.mem = v.vkGetPhysicalDeviceMemoryProperties(self.pd)
        pool = v.vkCreateCommandPool(self.dev, v.VkCommandPoolCreateInfo(
            sType=v.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, queueFamilyIndex=self.family), None)
        self.pool = pool

    def memory_type(self, bits, flags):
        for i in range(self.mem.memoryTypeCount):
            if bits & (1 << i) and (self.mem.memoryTypes[i].propertyFlags & flags) == flags:
                return i
        raise RuntimeError("không có loại bộ nhớ phù hợp")

    def buffer(self, size, usage, flags):
        v = self.v
        buf = v.vkCreateBuffer(self.dev, v.VkBufferCreateInfo(
            sType=v.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, size=size, usage=usage,
            sharingMode=v.VK_SHARING_MODE_EXCLUSIVE), None)
        req = v.vkGetBufferMemoryRequirements(self.dev, buf)
        mem = v.vkAllocateMemory(self.dev, v.VkMemoryAllocateInfo(
            sType=v.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, allocationSize=req.size,
            memoryTypeIndex=self.memory_type(req.memoryTypeBits, flags)), None)
        v.vkBindBufferMemory(self.dev, buf, mem, 0)
        return buf, mem

    def run_once(self, record):
        v = self.v
        cb = v.vkAllocateCommandBuffers(self.dev, v.VkCommandBufferAllocateInfo(
            sType=v.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, commandPool=self.pool,
            level=v.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=1))[0]
        v.vkBeginCommandBuffer(cb, v.VkCommandBufferBeginInfo(sType=v.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO))
        record(cb)
        v.vkEndCommandBuffer(cb)
        t = time.perf_counter()
        v.vkQueueSubmit(self.queue, 1, [v.VkSubmitInfo(sType=v.VK_STRUCTURE_TYPE_SUBMIT_INFO, commandBufferCount=1,
                                                        pCommandBuffers=[cb])], None)
        v.vkQueueWaitIdle(self.queue)
        return (time.perf_counter() - t) * 1000


def main(sizes, tm=1, tn=1):
    vk = Vk()
    v = vk.v
    print(vk.props.deviceName)
    spirv = build_shader(tm, tn)
    module = v.vkCreateShaderModule(vk.dev, v.VkShaderModuleCreateInfo(
        sType=v.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, codeSize=len(spirv), pCode=spirv), None)
    binds = [v.VkDescriptorSetLayoutBinding(binding=i, descriptorType=v.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                            descriptorCount=1, stageFlags=v.VK_SHADER_STAGE_COMPUTE_BIT)
             for i in range(4)]
    dsl = v.vkCreateDescriptorSetLayout(vk.dev, v.VkDescriptorSetLayoutCreateInfo(
        sType=v.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, bindingCount=4, pBindings=binds), None)
    layout = v.vkCreatePipelineLayout(vk.dev, v.VkPipelineLayoutCreateInfo(
        sType=v.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, setLayoutCount=1, pSetLayouts=[dsl]), None)
    stage = v.VkPipelineShaderStageCreateInfo(sType=v.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                              stage=v.VK_SHADER_STAGE_COMPUTE_BIT, module=module, pName="main")
    pipe = v.vkCreateComputePipelines(vk.dev, None, 1, [v.VkComputePipelineCreateInfo(
        sType=v.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, stage=stage, layout=layout)], None)[0]
    dpool = v.vkCreateDescriptorPool(vk.dev, v.VkDescriptorPoolCreateInfo(
        sType=v.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, maxSets=1, poolSizeCount=1,
        pPoolSizes=[v.VkDescriptorPoolSize(type=v.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount=4)]), None)
    dset = v.vkAllocateDescriptorSets(vk.dev, v.VkDescriptorSetAllocateInfo(
        sType=v.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, descriptorPool=dpool, descriptorSetCount=1,
        pSetLayouts=[dsl]))[0]
    rng = np.random.default_rng(2026)
    for s in sizes:
        mp = -(-s // (16 * tm)) * 16 * tm
        np_ = -(-s // (16 * tn)) * 16 * tn
        kp = -(-s // 32) * 32
        a = rng.integers(-128, 128, (s, s), dtype=np.int8)
        b = rng.integers(-128, 128, (s, s), dtype=np.int8)
        pa = np.zeros((mp, kp), np.int8); pa[:s, :s] = a
        pb = np.zeros((kp, np_), np.int8); pb[:s, :s] = b
        sizes_bytes = [pa.nbytes, pb.nbytes, mp * np_ * 4, 16]
        dev_local = v.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        host = v.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | v.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        use = v.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | v.VK_BUFFER_USAGE_TRANSFER_SRC_BIT | v.VK_BUFFER_USAGE_TRANSFER_DST_BIT
        bufs = [vk.buffer(n, use, dev_local) for n in sizes_bytes]
        stage_in, stage_mem = vk.buffer(max(sizes_bytes), use, host)
        writes = [v.VkWriteDescriptorSet(sType=v.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, dstSet=dset, dstBinding=i,
                                         descriptorCount=1, descriptorType=v.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                         pBufferInfo=[v.VkDescriptorBufferInfo(buffer=bufs[i][0], offset=0,
                                                                              range=sizes_bytes[i])])
                  for i in range(4)]
        v.vkUpdateDescriptorSets(vk.dev, 4, writes, 0, None)

        def upload(index, data):
            ptr = v.vkMapMemory(vk.dev, stage_mem, 0, data.nbytes, 0)
            v.ffi.memmove(ptr, v.ffi.from_buffer(data), data.nbytes)
            v.vkUnmapMemory(vk.dev, stage_mem)
            vk.run_once(lambda cb: v.vkCmdCopyBuffer(cb, stage_in, bufs[index][0], 1,
                                                    [v.VkBufferCopy(size=data.nbytes)]))
        upload(0, np.ascontiguousarray(pa))
        upload(1, np.ascontiguousarray(pb))
        upload(3, np.array([mp, np_, kp, 0], np.uint32))
        tiles_x, tiles_y = np_ // (16 * tn), mp // (16 * tm)

        def dispatch(cb, repeat=1):
            v.vkCmdBindPipeline(cb, v.VK_PIPELINE_BIND_POINT_COMPUTE, pipe)
            v.vkCmdBindDescriptorSets(cb, v.VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, [dset], 0, None)
            for _ in range(repeat):
                v.vkCmdDispatch(cb, tiles_x, tiles_y, 1)
        vk.run_once(dispatch)
        # tải kết quả về
        out_stage, out_mem = vk.buffer(sizes_bytes[2], use, host)
        vk.run_once(lambda cb: v.vkCmdCopyBuffer(cb, bufs[2][0], out_stage, 1, [v.VkBufferCopy(size=sizes_bytes[2])]))
        ptr = v.vkMapMemory(vk.dev, out_mem, 0, sizes_bytes[2], 0)
        got = np.frombuffer(ptr, np.int32, mp * np_).copy().reshape(mp, np_)[:s, :s]
        v.vkUnmapMemory(vk.dev, out_mem)
        ok = np.array_equal(got, a.astype(np.int32) @ b.astype(np.int32)) if s <= 1024 else \
            np.array_equal(got[:48], a[:48].astype(np.int32) @ b.astype(np.int32))
        reps = 20
        times = [vk.run_once(lambda cb: dispatch(cb, reps)) / reps for _ in range(7)]
        ms = statistics.median(times)
        print(f"{s} (khối {16 * tm}x{16 * tn}): khớp NumPy={ok}; chỉ nhân {ms:.3f} ms ({2 * s ** 3 / ms / 1e9:.1f} nghìn tỉ phép/giây)")


if __name__ == "__main__":
    # tuỳ chọn: TMxTN (số ô 16x16 mỗi nhóm theo hàng x cột), ví dụ 4x4; còn lại là các cạnh
    args = sys.argv[1:]
    tm_, tn_ = 1, 1
    if args and "x" in args[0]:
        tm_, tn_ = (int(x) for x in args.pop(0).split("x"))
    main([int(x) for x in args] or [64, 256, 1024, 2048], tm_, tn_)

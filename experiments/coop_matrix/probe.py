"""Hỏi driver Vulkan các kiểu/cỡ cooperative matrix (VK_KHR_cooperative_matrix) mà từng card hỗ trợ.
Chạy: python experiments/coop_matrix/probe.py   (chỉ dùng ctypes + vulkan-1.dll, không cần SDK)."""
import ctypes as C

VK_STRUCTURE_TYPE_APPLICATION_INFO = 0
VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1
VK_STRUCTURE_TYPE_COOP_MATRIX_PROPERTIES_KHR = 1000506001
TYPES = {0: "f16", 1: "f32", 2: "f64", 3: "s8", 4: "s16", 5: "s32", 6: "s64",
         7: "u8", 8: "u16", 9: "u32", 10: "u64"}


class AppInfo(C.Structure):
    _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("name", C.c_char_p), ("appVer", C.c_uint32),
                ("engine", C.c_char_p), ("engVer", C.c_uint32), ("api", C.c_uint32)]


class InstInfo(C.Structure):
    _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("flags", C.c_uint32), ("app", C.POINTER(AppInfo)),
                ("nl", C.c_uint32), ("l", C.c_void_p), ("ne", C.c_uint32), ("e", C.c_void_p)]


class CoopProps(C.Structure):
    _fields_ = [("sType", C.c_int), ("pNext", C.c_void_p), ("M", C.c_uint32), ("N", C.c_uint32), ("K", C.c_uint32),
                ("A", C.c_int), ("B", C.c_int), ("Cc", C.c_int), ("R", C.c_int), ("sat", C.c_uint32),
                ("scope", C.c_int)]


class DevProps(C.Structure):   # chỉ cần tên: bỏ qua phần còn lại bằng vùng đệm lớn
    _fields_ = [("api", C.c_uint32), ("drv", C.c_uint32), ("vendor", C.c_uint32), ("dev", C.c_uint32),
                ("type", C.c_int), ("name", C.c_char * 256), ("rest", C.c_char * 2000)]


def main():
    vk = C.WinDLL("vulkan-1.dll") if hasattr(C, "WinDLL") else C.CDLL("libvulkan.so.1")
    vk.vkEnumeratePhysicalDevices.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.c_void_p]
    vk.vkGetPhysicalDeviceProperties.argtypes = [C.c_void_p, C.c_void_p]
    vk.vkCreateInstance.argtypes = [C.c_void_p, C.c_void_p, C.c_void_p]
    app = AppInfo(VK_STRUCTURE_TYPE_APPLICATION_INFO, None, b"probe", 1, b"", 1, (1 << 22) | (3 << 12))
    info = InstInfo(VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, None, 0, C.pointer(app), 0, None, 0, None)
    inst = C.c_void_p()
    assert vk.vkCreateInstance(C.byref(info), None, C.byref(inst)) == 0, "không tạo được instance Vulkan"
    n = C.c_uint32()
    vk.vkEnumeratePhysicalDevices(inst, C.byref(n), None)
    devs = (C.c_void_p * n.value)()
    vk.vkEnumeratePhysicalDevices(inst, C.byref(n), devs)
    devs = list(devs)
    getprops = vk.vkGetInstanceProcAddr
    getprops.restype = C.c_void_p
    getprops.argtypes = [C.c_void_p, C.c_char_p]
    vk.vkGetInstanceProcAddr.argtypes = [C.c_void_p, C.c_char_p]
    addr = getprops(inst, b"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")
    for d in devs:
        p = DevProps()
        vk.vkGetPhysicalDeviceProperties(C.c_void_p(d), C.byref(p))
        print(p.name.decode(), "| vendor", hex(p.vendor))
        if not addr:
            print("  driver không có vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR")
            continue
        fn = C.WINFUNCTYPE(C.c_int, C.c_void_p, C.POINTER(C.c_uint32), C.c_void_p)(addr)
        k = C.c_uint32()
        if fn(C.c_void_p(d), C.byref(k), None) != 0 or not k.value:
            print("  không có kiểu nào")
            continue
        arr = (CoopProps * k.value)()
        for e in arr:
            e.sType = VK_STRUCTURE_TYPE_COOP_MATRIX_PROPERTIES_KHR
        fn(C.c_void_p(d), C.byref(k), arr)
        for e in arr:
            print(f"  {e.M}x{e.N}x{e.K}  A={TYPES.get(e.A)} B={TYPES.get(e.B)} C={TYPES.get(e.Cc)} "
                  f"kết quả={TYPES.get(e.R)} bão hòa={e.sat} phạm vi={e.scope}")


if __name__ == "__main__":
    main()

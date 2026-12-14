//! Zero-dependency Node-API (N-API) bridge to the synbit_core shared library.
//! Resolves napi_* symbols dynamically from the host Node.js process and loads
//! synbit_core at runtime via loadCore(path).

#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{null, null_mut};
use std::sync::Mutex;

type napi_env = *mut c_void;
type napi_value = *mut c_void;
type napi_callback_info = *mut c_void;
type napi_status = u32;
type napi_typedarray_type = i32;
type napi_valuetype = i32;
type napi_callback = unsafe extern "C" fn(napi_env, napi_callback_info) -> napi_value;

const NAPI_OK: napi_status = 0;
const NAPI_DEFAULT: u32 = 0;
const NAPI_UNDEFINED: napi_valuetype = 0;
const NAPI_NULL: napi_valuetype = 1;
const NAPI_INT32_ARRAY: napi_typedarray_type = 5;
const NAPI_UINT32_ARRAY: napi_typedarray_type = 6;
const NAPI_FLOAT32_ARRAY: napi_typedarray_type = 7;

#[repr(C)]
struct NapiPropertyDescriptor {
    utf8name: *const c_char,
    name: napi_value,
    method: Option<napi_callback>,
    getter: Option<napi_callback>,
    setter: Option<napi_callback>,
    value: napi_value,
    attributes: u32,
    data: *mut c_void,
}

type FnDefineProperties =
    unsafe extern "C" fn(napi_env, napi_value, usize, *const NapiPropertyDescriptor) -> napi_status;
type FnGetCbInfo = unsafe extern "C" fn(
    napi_env,
    napi_callback_info,
    *mut usize,
    *mut napi_value,
    *mut napi_value,
    *mut *mut c_void,
) -> napi_status;
type FnGetValueStringUtf8 =
    unsafe extern "C" fn(napi_env, napi_value, *mut c_char, usize, *mut usize) -> napi_status;
type FnCreateStringUtf8 =
    unsafe extern "C" fn(napi_env, *const c_char, usize, *mut napi_value) -> napi_status;
type FnGetBoolean = unsafe extern "C" fn(napi_env, bool, *mut napi_value) -> napi_status;
type FnIsArray = unsafe extern "C" fn(napi_env, napi_value, *mut bool) -> napi_status;
type FnGetArrayLength = unsafe extern "C" fn(napi_env, napi_value, *mut u32) -> napi_status;
type FnGetElement =
    unsafe extern "C" fn(napi_env, napi_value, u32, *mut napi_value) -> napi_status;
type FnIsTypedArray = unsafe extern "C" fn(napi_env, napi_value, *mut bool) -> napi_status;
type FnGetTypedArrayInfo = unsafe extern "C" fn(
    napi_env,
    napi_value,
    *mut napi_typedarray_type,
    *mut usize,
    *mut *mut c_void,
    *mut napi_value,
    *mut usize,
) -> napi_status;
type FnTypeof = unsafe extern "C" fn(napi_env, napi_value, *mut napi_valuetype) -> napi_status;
type FnThrowError =
    unsafe extern "C" fn(napi_env, *const c_char, *const c_char) -> napi_status;

struct NapiApi {
    define_properties: FnDefineProperties,
    get_cb_info: FnGetCbInfo,
    get_value_string_utf8: FnGetValueStringUtf8,
    create_string_utf8: FnCreateStringUtf8,
    get_boolean: FnGetBoolean,
    is_array: FnIsArray,
    get_array_length: FnGetArrayLength,
    get_element: FnGetElement,
    is_typedarray: FnIsTypedArray,
    get_typedarray_info: FnGetTypedArrayInfo,
    typeof_val: FnTypeof,
    throw_error: FnThrowError,
}

type FnSynbitRequest = unsafe extern "C" fn(*const c_char) -> *mut c_char;
type FnSynbitFree = unsafe extern "C" fn(*mut c_char);
type FnSynbitRun = unsafe extern "C" fn(
    *const c_char,
    *const *mut u32,
    *const usize,
    usize,
    *mut u32,
    usize,
) -> *mut c_char;
type FnSynbitVulkanSteps =
    unsafe extern "C" fn(*const c_char, *const *mut u32, *const usize, usize) -> *mut c_char;
type FnSynbitVulkanResident =
    unsafe extern "C" fn(*const c_char, *mut u32, usize) -> *mut c_char;

struct CoreApi {
    handle: *mut c_void,
    request: FnSynbitRequest,
    free: FnSynbitFree,
    run: Option<FnSynbitRun>,
    vulkan_steps: FnSynbitVulkanSteps,
    vulkan_resident: FnSynbitVulkanResident,
    cuda_resident: FnSynbitVulkanResident,
}

// Handles and function pointers from synbit_core are thread-safe to share.
unsafe impl Send for CoreApi {}
unsafe impl Sync for CoreApi {}
unsafe impl Send for NapiApi {}
unsafe impl Sync for NapiApi {}

static NAPI: Mutex<Option<NapiApi>> = Mutex::new(None);
static CORE: Mutex<Option<CoreApi>> = Mutex::new(None);

#[cfg(windows)]
mod os {
    use std::ffi::{c_char, c_int, c_void};

    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(lpModuleName: *const u16) -> *mut c_void;
        fn LoadLibraryW(lpLibFileName: *const u16) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> c_int;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
        fn MultiByteToWideChar(
            CodePage: u32,
            dwFlags: u32,
            lpMultiByteStr: *const c_char,
            cbMultiByte: c_int,
            lpWideCharStr: *mut u16,
            cchWideChar: c_int,
        ) -> c_int;
    }

    pub unsafe fn host_symbol(name: &[u8]) -> *mut c_void {
        let host = GetModuleHandleW(std::ptr::null());
        if host.is_null() {
            return std::ptr::null_mut();
        }
        GetProcAddress(host, name.as_ptr() as *const c_char)
    }

    pub unsafe fn open_library(path: &str) -> *mut c_void {
        let len = MultiByteToWideChar(
            65001,
            0,
            path.as_ptr() as *const c_char,
            path.len() as c_int,
            std::ptr::null_mut(),
            0,
        );
        if len <= 0 {
            return std::ptr::null_mut();
        }
        let mut wide = vec![0u16; len as usize + 1];
        MultiByteToWideChar(
            65001,
            0,
            path.as_ptr() as *const c_char,
            path.len() as c_int,
            wide.as_mut_ptr(),
            len,
        );
        LoadLibraryW(wide.as_ptr())
    }

    pub unsafe fn close_library(handle: *mut c_void) {
        if !handle.is_null() {
            FreeLibrary(handle);
        }
    }

    pub unsafe fn lib_symbol(handle: *mut c_void, name: &[u8]) -> *mut c_void {
        GetProcAddress(handle, name.as_ptr() as *const c_char)
    }
}

#[cfg(not(windows))]
mod os {
    use std::ffi::{c_char, c_int, c_void, CString};

    const RTLD_NOW: c_int = 2;
    #[cfg(target_os = "macos")]
    const RTLD_DEFAULT: *mut c_void = -2isize as *mut c_void;
    #[cfg(not(target_os = "macos"))]
    const RTLD_DEFAULT: *mut c_void = 0 as *mut c_void;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub unsafe fn host_symbol(name: &[u8]) -> *mut c_void {
        dlsym(RTLD_DEFAULT, name.as_ptr() as *const c_char)
    }

    pub unsafe fn open_library(path: &str) -> *mut c_void {
        let Ok(c) = CString::new(path) else {
            return std::ptr::null_mut();
        };
        dlopen(c.as_ptr(), RTLD_NOW)
    }

    pub unsafe fn close_library(handle: *mut c_void) {
        if !handle.is_null() {
            dlclose(handle);
        }
    }

    pub unsafe fn lib_symbol(handle: *mut c_void, name: &[u8]) -> *mut c_void {
        dlsym(handle, name.as_ptr() as *const c_char)
    }
}

unsafe fn load_napi_api() -> Option<NapiApi> {
    macro_rules! sym {
        ($name:literal, $t:ty) => {{
            let p = os::host_symbol(concat!($name, "\0").as_bytes());
            if p.is_null() {
                return None;
            }
            std::mem::transmute::<*mut c_void, $t>(p)
        }};
    }
    Some(NapiApi {
        define_properties: sym!("napi_define_properties", FnDefineProperties),
        get_cb_info: sym!("napi_get_cb_info", FnGetCbInfo),
        get_value_string_utf8: sym!("napi_get_value_string_utf8", FnGetValueStringUtf8),
        create_string_utf8: sym!("napi_create_string_utf8", FnCreateStringUtf8),
        get_boolean: sym!("napi_get_boolean", FnGetBoolean),
        is_array: sym!("napi_is_array", FnIsArray),
        get_array_length: sym!("napi_get_array_length", FnGetArrayLength),
        get_element: sym!("napi_get_element", FnGetElement),
        is_typedarray: sym!("napi_is_typedarray", FnIsTypedArray),
        get_typedarray_info: sym!("napi_get_typedarray_info", FnGetTypedArrayInfo),
        typeof_val: sym!("napi_typeof", FnTypeof),
        throw_error: sym!("napi_throw_error", FnThrowError),
    })
}

fn with_napi<T>(f: impl FnOnce(&NapiApi) -> T) -> T {
    let guard = NAPI.lock().unwrap();
    f(guard.as_ref().expect("napi initialized"))
}

unsafe fn fail(env: napi_env, msg: &str) -> napi_value {
    let c = CString::new(msg).unwrap_or_else(|_| CString::new("error").unwrap());
    with_napi(|n| (n.throw_error)(env, null(), c.as_ptr()));
    null_mut()
}

unsafe fn read_cstring(env: napi_env, val: napi_value) -> Option<CString> {
    let mut len: usize = 0;
    let status = with_napi(|n| (n.get_value_string_utf8)(env, val, null_mut(), 0, &mut len));
    if status != NAPI_OK {
        return None;
    }
    let mut buf = vec![0u8; len + 1];
    let status = with_napi(|n| {
        (n.get_value_string_utf8)(env, val, buf.as_mut_ptr() as *mut c_char, len + 1, &mut len)
    });
    if status != NAPI_OK {
        return None;
    }
    buf.truncate(len);
    CString::new(buf).ok()
}

unsafe fn extract_u32_view(env: napi_env, val: napi_value) -> Result<(*mut u32, usize), &'static str> {
    let mut is_ta = false;
    if with_napi(|n| (n.is_typedarray)(env, val, &mut is_ta)) != NAPI_OK || !is_ta {
        return Err("expected a 32-bit TypedArray (Uint32Array, Int32Array, or Float32Array)");
    }
    let mut ta_type: napi_typedarray_type = 0;
    let mut count: usize = 0;
    let mut data: *mut c_void = null_mut();
    let status = with_napi(|n| {
        (n.get_typedarray_info)(
            env,
            val,
            &mut ta_type,
            &mut count,
            &mut data,
            null_mut(),
            null_mut(),
        )
    });
    if status != NAPI_OK {
        return Err("failed to inspect TypedArray");
    }
    if !matches!(ta_type, NAPI_INT32_ARRAY | NAPI_UINT32_ARRAY | NAPI_FLOAT32_ARRAY) {
        return Err("TypedArray must be 32-bit (Int32Array, Uint32Array, or Float32Array)");
    }
    Ok((data as *mut u32, count))
}

unsafe fn consume_reply(env: napi_env, reply: *mut c_char, free_fn: FnSynbitFree) -> napi_value {
    if reply.is_null() {
        return fail(env, "synbit_core returned null");
    }
    let text = CStr::from_ptr(reply);
    let len = text.to_bytes().len();
    let mut out: napi_value = null_mut();
    let status = with_napi(|n| (n.create_string_utf8)(env, reply, len, &mut out));
    free_fn(reply);
    if status != NAPI_OK {
        return fail(env, "failed to create JS string");
    }
    out
}

unsafe fn core_fns() -> Option<(
    FnSynbitRequest,
    FnSynbitFree,
    Option<FnSynbitRun>,
    FnSynbitVulkanSteps,
    FnSynbitVulkanResident,
)> {
    let guard = CORE.lock().unwrap();
    guard
        .as_ref()
        .map(|c| (c.request, c.free, c.run, c.vulkan_steps, c.vulkan_resident))
}

unsafe fn extract_buffer_list(
    env: napi_env,
    arr_val: napi_value,
) -> Result<(Vec<*mut u32>, Vec<usize>), &'static str> {
    let mut is_arr = false;
    if with_napi(|n| (n.is_array)(env, arr_val, &mut is_arr)) != NAPI_OK || !is_arr {
        return Err("buffers must be an array of 32-bit TypedArrays");
    }
    let mut count = 0u32;
    if with_napi(|n| (n.get_array_length)(env, arr_val, &mut count)) != NAPI_OK {
        return Err("failed to read buffers length");
    }
    let mut ptrs = Vec::with_capacity(count as usize);
    let mut lens = Vec::with_capacity(count as usize);
    for i in 0..count {
        let mut elem: napi_value = null_mut();
        if with_napi(|n| (n.get_element)(env, arr_val, i, &mut elem)) != NAPI_OK {
            return Err("failed to read buffer element");
        }
        let (p, l) = extract_u32_view(env, elem)?;
        ptrs.push(p);
        lens.push(l);
    }
    Ok((ptrs, lens))
}

unsafe extern "C" fn js_load_core(env: napi_env, info: napi_callback_info) -> napi_value {
    let mut argc = 1usize;
    let mut argv = [null_mut(); 1];
    if with_napi(|n| (n.get_cb_info)(env, info, &mut argc, argv.as_mut_ptr(), null_mut(), null_mut()))
        != NAPI_OK
        || argc < 1
    {
        return fail(env, "loadCore(path) requires a library path");
    }
    let Some(cpath) = read_cstring(env, argv[0]) else {
        return fail(env, "loadCore(path) requires a valid string path");
    };
    let Ok(path) = cpath.into_string() else {
        return fail(env, "loadCore(path) must be valid UTF-8");
    };

    let handle = os::open_library(&path);
    if handle.is_null() {
        return fail(env, &format!("failed to load synbit_core library: {path}"));
    }

    macro_rules! core_sym {
        ($name:literal, $t:ty) => {{
            let p = os::lib_symbol(handle, concat!($name, "\0").as_bytes());
            if p.is_null() {
                os::close_library(handle);
                return fail(env, concat!("missing symbol ", $name));
            }
            std::mem::transmute::<*mut c_void, $t>(p)
        }};
    }

    let run_sym = {
        let p = os::lib_symbol(handle, b"synbit_run\0");
        if p.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*mut c_void, FnSynbitRun>(p))
        }
    };

    let core = CoreApi {
        handle,
        request: core_sym!("synbit_request", FnSynbitRequest),
        free: core_sym!("synbit_free", FnSynbitFree),
        run: run_sym,
        vulkan_steps: core_sym!("synbit_vulkan_steps", FnSynbitVulkanSteps),
        vulkan_resident: core_sym!("synbit_vulkan_resident", FnSynbitVulkanResident),
        cuda_resident: core_sym!("synbit_cuda_resident", FnSynbitVulkanResident),
    };

    {
        let mut guard = CORE.lock().unwrap();
        if let Some(prev) = guard.take() {
            os::close_library(prev.handle);
        }
        *guard = Some(core);
    }

    let mut ok: napi_value = null_mut();
    with_napi(|n| (n.get_boolean)(env, true, &mut ok));
    ok
}

unsafe extern "C" fn js_request(env: napi_env, info: napi_callback_info) -> napi_value {
    let Some((req_fn, free_fn, _, _, _)) = core_fns() else {
        return fail(env, "synbit_core is not loaded; call loadCore(path) first");
    };
    let mut argc = 1usize;
    let mut argv = [null_mut(); 1];
    if with_napi(|n| (n.get_cb_info)(env, info, &mut argc, argv.as_mut_ptr(), null_mut(), null_mut()))
        != NAPI_OK
        || argc < 1
    {
        return fail(env, "request(json) requires 1 argument");
    }
    let Some(input) = read_cstring(env, argv[0]) else {
        return fail(env, "expected JSON string");
    };
    let reply = req_fn(input.as_ptr());
    consume_reply(env, reply, free_fn)
}

unsafe extern "C" fn js_has_run_direct(env: napi_env, _info: napi_callback_info) -> napi_value {
    let has = core_fns().is_some_and(|(_, _, run_fn, _, _)| run_fn.is_some());
    let mut out: napi_value = null_mut();
    with_napi(|n| (n.get_boolean)(env, has, &mut out));
    out
}

unsafe extern "C" fn js_run_direct(env: napi_env, info: napi_callback_info) -> napi_value {
    let Some((_, free_fn, Some(run_fn), _, _)) = core_fns() else {
        return fail(env, "synbit_run is not available in loaded synbit_core");
    };
    let mut argc = 3usize;
    let mut argv = [null_mut(); 3];
    if with_napi(|n| (n.get_cb_info)(env, info, &mut argc, argv.as_mut_ptr(), null_mut(), null_mut()))
        != NAPI_OK
        || argc < 3
    {
        return fail(env, "runDirect(json, buffers, out) requires 3 arguments");
    }
    let Some(input) = read_cstring(env, argv[0]) else {
        return fail(env, "expected JSON string");
    };
    let (ptrs, lens) = match extract_buffer_list(env, argv[1]) {
        Ok(pair) => pair,
        Err(msg) => return fail(env, msg),
    };
    let (out_ptr, out_len) = match extract_u32_view(env, argv[2]) {
        Ok(pair) => pair,
        Err(msg) => return fail(env, msg),
    };
    let reply = run_fn(
        input.as_ptr(),
        if ptrs.is_empty() { null() } else { ptrs.as_ptr() },
        if lens.is_empty() { null() } else { lens.as_ptr() },
        ptrs.len(),
        out_ptr,
        out_len,
    );
    consume_reply(env, reply, free_fn)
}

unsafe extern "C" fn js_vulkan_steps(env: napi_env, info: napi_callback_info) -> napi_value {
    let Some((_, free_fn, _, steps_fn, _)) = core_fns() else {
        return fail(env, "synbit_core is not loaded; call loadCore(path) first");
    };
    let mut argc = 2usize;
    let mut argv = [null_mut(); 2];
    if with_napi(|n| (n.get_cb_info)(env, info, &mut argc, argv.as_mut_ptr(), null_mut(), null_mut()))
        != NAPI_OK
        || argc < 2
    {
        return fail(env, "vulkanSteps(json, buffers) requires 2 arguments");
    }
    let Some(input) = read_cstring(env, argv[0]) else {
        return fail(env, "expected JSON string");
    };
    let (ptrs, lens) = match extract_buffer_list(env, argv[1]) {
        Ok(pair) => pair,
        Err(msg) => return fail(env, msg),
    };
    let reply = steps_fn(
        input.as_ptr(),
        if ptrs.is_empty() { null() } else { ptrs.as_ptr() },
        if lens.is_empty() { null() } else { lens.as_ptr() },
        ptrs.len(),
    );
    consume_reply(env, reply, free_fn)
}

unsafe extern "C" fn js_vulkan_resident(env: napi_env, info: napi_callback_info) -> napi_value {
    let Some((_, free_fn, _, _, resident_fn)) = core_fns() else {
        return fail(env, "synbit_core is not loaded; call loadCore(path) first");
    };
    resident(env, info, free_fn, resident_fn)
}

unsafe extern "C" fn js_cuda_resident(env: napi_env, info: napi_callback_info) -> napi_value {
    let found = CORE.lock().unwrap().as_ref().map(|c| (c.free, c.cuda_resident));
    let Some((free_fn, resident_fn)) = found else {
        return fail(env, "synbit_core is not loaded; call loadCore(path) first");
    };
    resident(env, info, free_fn, resident_fn)
}

/// `(json, data?)` passed to one of the core's kept contexts.
unsafe fn resident(
    env: napi_env,
    info: napi_callback_info,
    free_fn: FnSynbitFree,
    resident_fn: FnSynbitVulkanResident,
) -> napi_value {
    let mut argc = 2usize;
    let mut argv = [null_mut(); 2];
    if with_napi(|n| (n.get_cb_info)(env, info, &mut argc, argv.as_mut_ptr(), null_mut(), null_mut()))
        != NAPI_OK
        || argc < 1
    {
        return fail(env, "resident(json, data?) requires at least 1 argument");
    }
    let mut ptr: *mut u32 = null_mut();
    let mut len: usize = 0;
    if argc >= 2 {
        let mut vt: napi_valuetype = 0;
        if with_napi(|n| (n.typeof_val)(env, argv[1], &mut vt)) != NAPI_OK {
            return fail(env, "failed to inspect data argument");
        }
        if vt != NAPI_UNDEFINED && vt != NAPI_NULL {
            match extract_u32_view(env, argv[1]) {
                Ok((p, l)) => {
                    ptr = p;
                    len = l;
                }
                Err(msg) => return fail(env, msg),
            }
        }
    }
    let Some(input) = read_cstring(env, argv[0]) else {
        return fail(env, "expected JSON string");
    };
    let reply = resident_fn(input.as_ptr(), ptr, len);
    consume_reply(env, reply, free_fn)
}

#[no_mangle]
pub unsafe extern "C" fn napi_register_module_v1(
    env: napi_env,
    exports: napi_value,
) -> napi_value {
    let Some(api) = load_napi_api() else {
        return null_mut();
    };
    {
        let mut guard = NAPI.lock().unwrap();
        *guard = Some(api);
    }
    let prop = |name: &'static [u8], method: napi_callback| NapiPropertyDescriptor {
        utf8name: name.as_ptr() as *const c_char,
        name: null_mut(),
        method: Some(method),
        getter: None,
        setter: None,
        value: null_mut(),
        attributes: NAPI_DEFAULT,
        data: null_mut(),
    };
    let props = [
        prop(b"loadCore\0", js_load_core),
        prop(b"request\0", js_request),
        prop(b"hasRunDirect\0", js_has_run_direct),
        prop(b"runDirect\0", js_run_direct),
        prop(b"vulkanSteps\0", js_vulkan_steps),
        prop(b"vulkanResident\0", js_vulkan_resident),
        prop(b"cudaResident\0", js_cuda_resident),
    ];
    if with_napi(|n| (n.define_properties)(env, exports, props.len(), props.as_ptr())) != NAPI_OK {
        return null_mut();
    }
    exports
}

//! Optional CPU compiler for independent, verified programs. Only installed tools are used.
//! The cache contains executable code and must be private to the account running SynBit.
use crate::{cpu, ispc_translate, Program};
use libloading::Library;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::env;
use std::ffi::OsString;
use std::fs;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};
use std::time::{Duration, Instant};

type Span = unsafe extern "C" fn(u32, u32, *const u32, *const *mut u32, *const u32, *mut u32) -> i32;

pub(crate) struct Kernel {
    _library: Library,
    span: Span,
}

impl Kernel {
    fn load(path: &Path) -> io::Result<Self> {
        // SAFETY: the generated export has exactly the Span ABI (ispc_translate::SPAN).
        // Hold the library until all concurrent calls have returned.
        unsafe {
            let library = Library::new(path).map_err(io::Error::other)?;
            let span = *library.get::<Span>(b"span\0").map_err(io::Error::other)?;
            Ok(Self { _library: library, span })
        }
    }

    pub(crate) fn run(&self, scalars: &[u32], arrays: &mut [&mut [u32]], out: &mut [u32], workers: usize) -> bool {
        struct Buffers {
            mem: Vec<*mut u32>,
            out: *mut u32,
        }
        // SAFETY: only used inside this call, over disjoint ranges. The caller checked
        // independence: all writes and all reads of writable arrays use the thread id.
        unsafe impl Sync for Buffers {}
        let len: Vec<u32> = arrays.iter().map(|a| a.len() as u32).collect();
        let buffers = Buffers {
            mem: arrays.iter_mut().map(|a| a.as_mut_ptr()).collect(),
            out: out.as_mut_ptr(),
        };
        let shared = &buffers;
        let span = |first: usize, end: usize| unsafe {
            (self.span)(first as u32, end as u32, scalars.as_ptr(), shared.mem.as_ptr(), len.as_ptr(), shared.out) == 0
        };
        let n = out.len();
        if workers == 1 {
            return span(0, n);
        }
        // Start on the calling thread. Short calls avoid OS threads and atomics altogether.
        let chunk = (n / workers.saturating_mul(64)).max(8).next_multiple_of(8);
        let mut step = chunk;
        let mut done = 0;
        let begin = Instant::now();
        while done < n {
            let end = n.min(done + step);
            if !span(done, end) {
                return false;
            }
            done = end;
            if done == n {
                return true;
            }
            let elapsed = begin.elapsed().as_secs_f64();
            if elapsed > 0.002 || (elapsed > 0.0002 && elapsed * (n - done) as f64 > 0.002 * done as f64) {
                break;
            }
            step = (step * 2).min((chunk * 16).max(1024));
        }
        let next = AtomicUsize::new(done);
        let failed = AtomicBool::new(false);
        cpu::run_workers(workers.min((n - done).div_ceil(chunk)), || {
            while !failed.load(Ordering::Relaxed) {
                let first = next.fetch_add(chunk, Ordering::Relaxed);
                if first >= n {
                    break;
                }
                if !span(first, n.min(first + chunk)) {
                    failed.store(true, Ordering::Relaxed);
                }
            }
        });
        !failed.into_inner()
    }
}

fn target() -> Option<[&'static str; 3]> {
    #[cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]
    if std::is_x86_feature_detected!("avx2") {
        return Some(["--cpu=haswell", "--target=avx2-i32x8", if cfg!(windows) { "--dllexport" } else { "--pic" }]);
    }
    #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return Some(["--cpu=cortex-a53", "--target=neon-i32x4", "--pic"]);
    }
    None
}

fn setting(name: &str) -> Option<OsString> {
    env::var_os(name).filter(|v| !v.is_empty())
}

fn data_dir() -> Option<PathBuf> {
    let base = if cfg!(windows) {
        setting("LOCALAPPDATA").map(PathBuf::from).or_else(|| Some(env::home_dir()?.join("AppData/Local")))
    } else {
        setting("XDG_CACHE_HOME").map(PathBuf::from).or_else(|| Some(env::home_dir()?.join(".cache")))
    };
    Some(base?.join("synbit"))
}

fn executable(name: &Path) -> Option<PathBuf> {
    let mut file = name.to_path_buf();
    if cfg!(windows) && file.extension().is_none() {
        file.set_extension("exe");
    }
    if file.components().count() > 1 {
        return file.is_file().then_some(file);
    }
    env::split_paths(&env::var_os("PATH")?).map(|dir| dir.join(&file)).find(|p| p.is_file())
}

fn compiler() -> Option<PathBuf> {
    if let Some(path) = setting("SYNBIT_ISPC") {
        return executable(Path::new(&path));
    }
    executable(Path::new("ispc")).or_else(|| {
        let dir = data_dir()?.join("ispc");
        executable(&dir.join("ispc")).or_else(|| executable(&dir.join("1.32.0/bin/ispc")))
    })
}

fn linker() -> Option<PathBuf> {
    if let Some(path) = setting("SYNBIT_LINKER") {
        return executable(Path::new(&path));
    }
    if !cfg!(windows) {
        return executable(Path::new("cc")).or_else(|| executable(Path::new("ld")));
    }
    executable(Path::new("lld-link")).or_else(|| executable(Path::new("rust-lld"))).or_else(|| {
        let root = setting("RUSTUP_HOME").map(PathBuf::from).or_else(|| Some(env::home_dir()?.join(".rustup")))?;
        for tc in fs::read_dir(root.join("toolchains")).ok()?.flatten() {
            if let Ok(targets) = fs::read_dir(tc.path().join("lib/rustlib")) {
                for dir in targets.flatten() {
                    if let Some(path) = executable(&dir.path().join("bin/rust-lld")) {
                        return Some(path);
                    }
                }
            }
        }
        None
    })
}

fn invoke(cmd: &mut Command) -> io::Result<()> {
    let mut log = tempfile::tempfile()?;
    let mut child = cmd.stdin(Stdio::null()).stderr(log.try_clone()?).stdout(log.try_clone()?).spawn()?;
    let start = Instant::now();
    loop {
        if let Some(status) = child.try_wait()? {
            if status.success() {
                return Ok(());
            }
            let mut bytes = Vec::new();
            log.seek(SeekFrom::Start(log.metadata()?.len().saturating_sub(1024)))?;
            log.read_to_end(&mut bytes)?;
            return Err(io::Error::other(format!("{cmd:?}: {status} {}", String::from_utf8_lossy(&bytes))));
        }
        if start.elapsed() > Duration::from_secs(300) {
            child.kill()?;
            child.wait()?;
            return Err(io::Error::new(io::ErrorKind::TimedOut, format!("{cmd:?}")));
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn link(tool: &Path, dir: &Path, obj: &Path, built: &Path) -> io::Result<()> {
    let stem = tool.file_stem().unwrap_or_default().to_string_lossy().to_ascii_lowercase();
    if !cfg!(windows) {
        let mut cmd = Command::new(tool);
        if !stem.ends_with("ld") {
            cmd.arg("-nostdlib");
        }
        return invoke(cmd.arg("-shared").arg(obj).arg("-o").arg(built));
    }
    let command = || {
        let mut cmd = Command::new(tool);
        if stem == "rust-lld" {
            cmd.args(["-flavor", "link"]);
        }
        cmd.current_dir(dir);
        cmd
    };
    fs::write(dir.join("ntdll.def"), "LIBRARY ntdll.dll\nEXPORTS\n__chkstk\nmemcpy\nmemmove\nmemset\n")?;
    invoke(command().args(["-lib", "-def:ntdll.def", "-machine:x64", "-out:ntdll.lib"]))?;
    invoke(command().args(["-dll", "-noentry", "-out:k.dll"]).arg(obj).arg("ntdll.lib"))
}

fn build(p: &Program, target: [&str; 3]) -> io::Result<Option<Kernel>> {
    let Some(ispc) = compiler() else { return Ok(None) };
    let Some(linker) = linker() else { return Ok(None) };
    let linker = std::path::absolute(linker)?;
    let Some(mut source) = ispc_translate::translate(p) else { return Ok(None) };
    if cfg!(windows) {
        source.push_str("\nuniform int32 _fltused = 0;\n");
    }
    let flags = ispc_translate::FLAGS.into_iter().chain(target).collect::<Vec<_>>();
    let mut hash = Sha256::new();
    hash.update(source.as_bytes());
    hash.update(format!("{flags:?}"));
    for tool in [&ispc, &linker] {
        let info = tool.metadata()?;
        hash.update(format!("{tool:?} {} {:?}", info.len(), info.modified()?));
    }
    let cache = setting("SYNBIT_CACHE_DIR").map(PathBuf::from).or_else(|| Some(data_dir()?.join("cpu")))
        .ok_or_else(|| io::Error::other("missing cache directory"))?;
    let cache = std::path::absolute(cache)?;
    let mut dirs = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        dirs.mode(0o700);
    }
    dirs.recursive(true).create(&cache)?;
    let ext = env::consts::DLL_EXTENSION;
    let library = cache.join(format!("rust-{:x}.{ext}", hash.finalize()));
    if library.is_file() {
        if let Ok(kernel) = Kernel::load(&library) {
            return Ok(Some(kernel));
        }
    }
    // Publish only complete libraries. On Windows another caller can already have it open.
    let work = tempfile::tempdir_in(&cache)?;
    let dir = work.path();
    let text = dir.join("k.ispc");
    let obj = dir.join("k.o");
    let built = dir.join(format!("k.{ext}"));
    fs::write(&text, source)?;
    invoke(Command::new(ispc).args(flags).arg(text).arg("-o").arg(&obj))?;
    link(&linker, dir, &obj, &built)?;
    if let Err(e) = fs::rename(built, &library) {
        if !library.is_file() {
            return Err(e);
        }
    }
    Kernel::load(&library).map(Some)
}

// One build per program, without holding a global lock while compiling or executing.
type Entry = Arc<OnceLock<Option<Arc<Kernel>>>>;
type Key = (Vec<u8>, [Option<OsString>; 3]);
static CACHE: LazyLock<Mutex<HashMap<Key, Entry>>> = LazyLock::new(Default::default);

pub(crate) fn kernel(p: &Program, arrays: &[&mut [u32]], n: usize) -> Option<Arc<Kernel>> {
    // ISPC addresses elements using signed 32-bit byte offsets, including out[tid].
    if !(1024..=1 << 29).contains(&n) || arrays.iter().any(|a| a.len() > 1 << 29)
        || setting("SYNBIT_CPU_ISPC").as_deref() == Some("0".as_ref()) {
        return None;
    }
    let target = target()?;
    let program = serde_json::to_vec(&(&p.code, &p.consts, p.n_regs, &p.scalars, &p.arrays, p.budget)).ok()?;
    let key = (program, ["SYNBIT_ISPC", "SYNBIT_LINKER", "SYNBIT_CACHE_DIR"].map(setting));
    let entry = {
        let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= 256 && !cache.contains_key(&key) {
            cache.clear();
        }
        cache.entry(key).or_default().clone()
    };
    entry.get_or_init(|| match build(p, target) {
        Ok(kernel) => kernel.map(Arc::new),
        Err(error) => {
            eprintln!("SynBit: ISPC unavailable, interpreting instead: {error}");
            None
        }
    }).clone()
}

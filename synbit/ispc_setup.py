"""Get ISPC, the compiler behind the fast CPU path (ispc_cpu.py), from its official releases.

ispc_cpu calls install() on the first run that could use it and finds no ISPC; `synbit
setup-cpu` does it ahead of time, and `python ispc_setup.py DIRECTORY` puts it in a given
place (Docker images). One version, each archive checked against its SHA-256 before anything
in it is used. ISPC is BSD-3-Clause; its license is kept beside it. SYNBIT_ISPC_DOWNLOAD=0
turns the automatic download off.

Standard library only: it also runs on its own.
"""
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import sys
import sysconfig
import tarfile
import tempfile
import urllib.request
import zipfile

VERSION = "1.32.0"
SOURCE = "https://github.com/ispc/ispc/releases/download/v{version}/{name}"
# (os.name, machine()): archive and the SHA-256 GitHub gives for it.
ARCHIVES = {
    ("nt", "x86-64"): ("ispc-v1.32.0-windows.zip",
                       "148d5cd96abe7501c730d5fbd00f1f0c893b96bfeada38d1811c9b6251e86a5c"),
    ("posix", "x86-64"): ("ispc-v1.32.0-linux.tar.gz",
                          "faf266bda2b702d68976ffd26bbd36c1ddba43424cc3c44f25b092cd1aa1f64a"),
    ("posix", "aarch64"): ("ispc-v1.32.0-linux.aarch64.tar.gz",
                           "ddb892a25ffb2f212a63c59540262556e50cc72b1b0c89bed7735d66da69626d"),
}
EXECUTABLE = "ispc.exe" if os.name == "nt" else "ispc"


def machine():
    """The instruction set CPU kernels can be compiled for here: "x86-64" (with AVX2),
    "aarch64" (Linux only) or None."""
    if os.name == "nt":
        # Not platform.machine(): from Python 3.12 it asks WMI, 35-110 ms in every process.
        avx2 = sysconfig.get_platform() == "win-amd64" and ctypes.windll.kernel32.IsProcessorFeaturePresent(40)
        return "x86-64" if avx2 else None
    if sys.platform != "linux":
        return None
    name = platform.machine().lower()
    if name in ("aarch64", "arm64"):
        return "aarch64"
    if name not in ("amd64", "x86_64"):
        return None
    try:
        with open("/proc/cpuinfo") as f:
            return "x86-64" if any("avx2" in line.split() for line in f if line.startswith("flags")) else None
    except OSError:
        return None


def data_dir():
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
    else:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "synbit"


def default_directory():
    return data_dir() / "ispc" / VERSION


def automatic():
    """Whether a missing ISPC may be downloaded without being asked for. A named one
    (SYNBIT_ISPC) is never replaced."""
    return os.environ.get("SYNBIT_ISPC_DOWNLOAD") != "0" and not os.environ.get("SYNBIT_ISPC")


def _wanted(name):
    """The compiler and the license. The program stands on its own: the library of the same
    size beside it in the release is for programs that embed ISPC."""
    return name in ("LICENSE.txt", "bin/" + EXECUTABLE)


def _unpack(archive, directory):
    """The wanted files of `archive`, without its top folder, into `directory`."""
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as files:
            for entry in files.infolist():
                entry.filename = entry.filename.partition("/")[2]
                if _wanted(entry.filename):
                    files.extract(entry, directory)
        return
    with tarfile.open(archive) as files:
        members = []
        for member in files.getmembers():
            member.name = member.name.partition("/")[2]
            if _wanted(member.name):
                members.append(member)
        safe = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        files.extractall(directory, members, **safe)


def install(directory=None):
    """Path of the compiler in `directory`, downloading it there first if it is not."""
    found = ARCHIVES.get((os.name, machine()))
    if found is None:
        raise OSError("there is no ISPC download for this machine")
    name, digest = found
    final = Path(directory) if directory else default_directory()
    executable = final / "bin" / EXECUTABLE
    if executable.is_file():
        return str(executable)
    final.parent.mkdir(parents=True, exist_ok=True)
    # Built aside and moved in place, so other processes never see half of it.
    with tempfile.TemporaryDirectory(dir=final.parent, ignore_cleanup_errors=True) as work:
        archive, unpacked = Path(work) / name, Path(work) / "ispc"
        seen = hashlib.sha256()
        address = SOURCE.format(version=VERSION, name=name)
        with urllib.request.urlopen(address, timeout=60) as reply, open(archive, "wb") as f:
            while block := reply.read(1 << 20):
                seen.update(block)
                f.write(block)
        if seen.hexdigest() != digest:
            raise OSError(f"{name} does not have the expected SHA-256, nothing installed")
        _unpack(archive, unpacked)
        if os.name != "nt":
            os.chmod(unpacked / "bin" / EXECUTABLE, 0o755)  # zip and old tarfile may drop it
        try:
            os.replace(unpacked, final)
        except OSError:
            if not executable.is_file():  # else another process got there first
                raise
    return str(executable)


if __name__ == "__main__":
    print(install(*sys.argv[1:2]))

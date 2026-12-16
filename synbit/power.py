"""Keep Windows from slowing the CPU runs of a program it treats as background.

After a few seconds a process without a window is put on low power (EcoQoS), which made long
CPU runs about 4 times slower (results/ispc_vs_rust.md). While a CPU run is in progress this
refuses that for the process, then puts things back. A program that has made this choice
itself keeps it. SYNBIT_CPU_FULL_SPEED=0 leaves it all to Windows. Elsewhere nothing happens.
"""
import contextlib
import ctypes
import functools
import os
import threading

_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS ProcessPowerThrottling
_EXECUTION_SPEED = 1
_lock = threading.Lock()
_runs = 0
_before = None  # the setting to put back when the last run ends


class State(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("control", ctypes.c_uint32), ("state", ctypes.c_uint32)]


@functools.cache
def _kernel32():
    """(read, write) of this process' setting."""
    from ctypes import wintypes
    library = ctypes.WinDLL("kernel32")
    library.GetCurrentProcess.restype = wintypes.HANDLE
    process = library.GetCurrentProcess()
    calls = []
    for function in (library.GetProcessInformation, library.SetProcessInformation):
        function.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        calls.append(lambda state, call=function: bool(
            call(process, _POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state))))
    return calls


def current():
    """The process' setting, or None where Windows cannot tell (or this is not Windows)."""
    if os.name != "nt":
        return None
    state = State(1, 0, 0)
    return state if _kernel32()[0](state) else None


@contextlib.contextmanager
def full_speed():
    """Run the block without Windows' power saving slowing this process."""
    global _runs, _before
    if os.name != "nt" or os.environ.get("SYNBIT_CPU_FULL_SPEED") == "0":
        yield
        return
    with _lock:
        if _runs == 0:
            found = current()
            if found is not None and not found.control & _EXECUTION_SPEED:
                wanted = State(1, found.control | _EXECUTION_SPEED, found.state & ~_EXECUTION_SPEED)
                if _kernel32()[1](wanted):
                    _before = found
        _runs += 1
    try:
        yield
    finally:
        with _lock:
            _runs -= 1
            if _runs == 0 and _before is not None:
                _kernel32()[1](_before)
                _before = None

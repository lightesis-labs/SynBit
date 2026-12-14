"""sort / argsort of a Session handle that leaves the values on the card.

synbit/tables.py takes and returns arrays; a Session keeps its own copies on the card. Going
through NumPy between the two copies the values to the host and back, so this module hands the
Session's buffer to the table kernels and gives the result buffer back to the Session.

CUDA: both use the primary context of the card, so a buffer of one is valid in the other.
Vulkan: the Session's device is a context of the Rust core, which runs the table operation itself
(rust/src/tables.rs).
"""

from . import blocks, rust_core, tables
from .agent import Failure, _derived_handle, _Device, _VulkanDevice
from .cuda import CudaError


def order(session, handle, backend, descending=False, positions=False):
    """{"h", "n"} of the values of `handle` in order (stable), or with `positions` of the i32
    positions that put them in order. `backend` is "gpu" or "vulkan"."""
    session._live()
    with session._lock:
        remote = session._remote.get(handle)
    if remote is None:
        bits, dtype = session._array(handle)
        size = int(bits.size)
    else:
        dtype, size = remote.dtype, remote.size
    name = _derived_handle(("order", handle, bool(positions), bool(descending)), 0)
    if not session._known(name):      # the same call on the same values gives the same bits
        kept = "i32" if positions else dtype
        try:
            if backend == "gpu":
                _on_cuda(session, handle, dtype, size, name, kept, bool(descending), positions)
            else:
                _on_vulkan(session, handle, dtype, size, name, kept, bool(descending), positions)
        except (ValueError, OSError, CudaError, rust_core.RustError) as error:
            raise Failure("run", f"{backend} unavailable or rejected the call: {error}") from error
    with session._lock:
        session._public.add(name)
    return {"h": name, "n": size}


def _device(session, attribute, make):
    if getattr(session, attribute) is None:
        with session._lock:
            if getattr(session, attribute) is None:
                setattr(session, attribute, make())
    return getattr(session, attribute)


def _on_cuda(session, handle, dtype, size, name, kept, descending, positions):
    dev = _device(session, "_device", lambda: _Device(
        session.resident_bytes, session.device_share, session._fetch, index=session.device, stream=True))
    card = blocks._device("gpu", session.device)
    with dev.lock:
        dev.bind()
        buf = dev.resident(handle, 4 * size, lambda: session._array(handle)[0], {handle})
        dev.gpu.sync_stream(dev.stream)   # the table kernels run on the default queue
        source = blocks.DeviceArray(card, dtype, tables._Borrowed(buf, size))
        out, done = dev.take(4 * size, {handle}), False
        try:
            tables._order_into(source, tables._Borrowed(out, size), descending, positions)
            dev.bind()
            session._leave_on_card(dev, name, out, kept, size)
            done = True
        finally:
            if not done:
                dev.bind()
                dev.release(out)


def _on_vulkan(session, handle, dtype, size, name, kept, descending, positions):
    dev = _device(session, "_vulkan", lambda: _VulkanDevice(
        session.resident_bytes // 2, session.device_share, session._fetch, index=session.device))
    with dev.lock:
        source = dev.resident(handle, 4 * size, lambda: session._array(handle)[0], {handle})
        out, done = dev.take(4 * size, {handle}), False
        try:
            column = {"keys" if positions else "values": source}
            dev.call("argsort" if positions else "sort", kind=dtype, descending=descending, out=out, **column)
            session._leave_on_card(dev, name, out, kept, size)
            done = True
        finally:
            if not done:
                dev.release(out)

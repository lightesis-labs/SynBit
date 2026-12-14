"""What this machine can run, so that tests of a missing backend are skipped instead of failing.

A backend is missing only when its driver lists no device. Set SYNBIT_REQUIRE_BACKENDS (for
example "gpu,vulkan") on a machine that must have them: a missing one is then an error.
"""
import os
import unittest

from synbit.multi import listed_devices


def _probe(backend):
    try:
        return bool(listed_devices(backend))
    except Exception as error:  # driver library absent, or no usable device
        print(f"{backend} tests skipped: {error}")
        return False


CARDS = tuple(backend for backend in ("gpu", "vulkan") if _probe(backend))
BACKENDS = ("cpu",) + CARDS
# synbit.backends.Runner drives CUDA only.
CUDA_MODES = ("rust", "native", "interp") if "gpu" in CARDS else ()
# Every way of running one program, the Python reference first.
MODES = ("python",) + BACKENDS + CUDA_MODES

_required = {name for name in os.environ.get("SYNBIT_REQUIRE_BACKENDS", "").split(",") if name}
if _required - set(BACKENDS):
    raise RuntimeError(f"required backends are missing: {sorted(_required - set(BACKENDS))}")


needs_a_card = unittest.skipIf(not CARDS, "no GPU on this machine")


def needs(*backends):
    """Skip the test or class unless every one of these backends is present."""
    missing = [backend for backend in backends if backend not in BACKENDS]
    return unittest.skipIf(missing, f"no {' / '.join(missing)} device on this machine")

"""SynBit public compiler and program format API, powered by Rust.

Python implementations remain in compiler/progfile/cpu_ref for independent checks.
"""
__all__ = ["compile_kernel", "compile_source", "decode", "encode", "run"]


def __getattr__(name):
    if name in __all__:
        from . import rust_core
        return getattr(rust_core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

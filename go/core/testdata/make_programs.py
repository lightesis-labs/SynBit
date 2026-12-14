"""Write the program files used by the Go core tests (program format v2).

Run from the repository root with the synbit package importable, for example
in PowerShell:  $env:PYTHONPATH = "."; python go/core/testdata/make_programs.py
"""
import pathlib

from synbit import compile_source, encode

HERE = pathlib.Path(__file__).parent

KERNELS = {
    # out[t] = a[t] * scale + offset (f32 scalars and return value)
    "scale_offset": """
def k(t: index, a: f32s, scale: f32, offset: f32) -> f32:
    return a[t] * scale + offset
""",
    # Reads a[idx[t]]: an idx value outside a faults (bounds check).
    "gather": """
def k(t: index, a: i32s, idx: i32s) -> i32:
    return a[idx[t]] * 3 + t
""",
    # No return value; writes b in place.
    "double_into": """
def k(t: index, a: i32s, b: i32s):
    b[t] = a[t] * 2
""",
}

for name, source in KERNELS.items():
    (HERE / f"{name}.synbit").write_bytes(encode(compile_source(source)))
    print("wrote", name)

#!/usr/bin/env python3
"""Compile a kernel file into the program.json that synbit-server loads."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

from synbit import rust_core

if len(sys.argv) != 3:
    raise SystemExit("usage: synbit-compile KERNEL.py PROGRAM.json")
try:
    program = rust_core.compile_source(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Path(sys.argv[2]).write_text(json.dumps(asdict(program)), encoding="utf-8")
except (OSError, SyntaxError, rust_core.RustError) as error:
    raise SystemExit(f"synbit-compile: {error}")

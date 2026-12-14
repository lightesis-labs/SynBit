"""Write the example program.json and table.bin (squares of 0..1023) to a folder."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

from synbit import rust_core

folder = Path(sys.argv[1])
kernel = Path(__file__).with_name("kernel.py").read_text(encoding="utf-8")
(folder / "program.json").write_text(json.dumps(asdict(rust_core.compile_source(kernel))), encoding="utf-8")
(np.arange(1024, dtype="<i4") ** 2).astype("<i4").tofile(folder / "table.bin")

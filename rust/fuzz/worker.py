"""Run the independent Python interpreter in a fresh state for each request."""
import collections
import json
import os
from pathlib import Path
import sys

import numpy as np

from synbit import cpu_ref
from synbit.isa import Program


def compare(case):
    arrays = [np.array(a, dtype=np.uint32) for a in case["arrays"]]
    p = Program(**case["program"])
    out = fault = None
    try:
        out = cpu_ref.run(p, case["n"], arrays=arrays).tolist()
    except cpu_ref.Fault as exc:
        fault = {"kind": str(exc).split(" at pc ")[0], "tid": exc.thread, "pc": exc.pc}
    py = {"out": out, "fault": fault, "arrays": [a.tolist() for a in arrays]}
    rust = case["rust"]
    issues = []
    if rust["out"] != py["out"]:
        issues.append("output")
    if rust["arrays"] != py["arrays"]:
        issues.append("array_difference")
    rf = rust["fault"]
    if (rf is None) != (fault is None):
        issues.append("fault_presence")
    if rf is not None and fault is not None:
        for field in ("kind", "pc", "tid"):
            if rf[field] != fault[field]:
                issues.append(("missing_" if rf[field] is None else "different_") + field)
    for name, result in (("rust", rust), ("python", py)):
        actual = result["fault"]
        if actual is not None and result["arrays"] != case["arrays"]:
            issues.append(name + "_rollback")
        expected = case["expected_fault"]
        if expected is not None:
            if actual is None:
                issues.append(name + "_no_fault")
            elif actual != expected:
                # Missing fields are failures, never filled in from the other runner.
                if any(actual[k] is not None and actual[k] != v for k, v in expected.items()):
                    issues.append(name + "_priority")
                if name == "python" and any(v is None for v in actual.values()):
                    issues.append("python_missing_field")
    return {**case, "python": py, "issues": issues}


def serve():
    target = sys.argv[1]
    directory = os.environ.get("SYNBIT_FINDINGS")
    counts = collections.Counter()
    if directory:
        root = Path(directory)
        root.mkdir(exist_ok=True, parents=True)
        path = root / (target + "-counts.json")

    def save_counts():
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(counts, sort_keys=True) + "\n")
        tmp.replace(path)

    try:
        for line in sys.stdin:
            evidence = compare(json.loads(line))
            issues = evidence["issues"]
            if directory:
                counts["inputs"] += 1
                counts["mismatches"] += bool(issues)
                counts["rust_faults"] += evidence["rust"]["fault"] is not None
                counts["python_faults"] += evidence["python"]["fault"] is not None
                for key in issues:
                    counts[key] += 1
                    if counts[key] == 1:
                        witness = root / (target + "-" + key)
                        witness.with_suffix(".bin").write_bytes(bytes(evidence["input"]))
                        witness.with_suffix(".json").write_text(json.dumps(evidence) + "\n")
                        print("FINDING", target, key, file=sys.stderr)
                        save_counts()
                if counts["inputs"] % 1024 == 0:
                    save_counts()
            print(json.dumps(evidence if target == "replay" else issues), flush=True)
    finally:
        if directory:
            save_counts()


serve()

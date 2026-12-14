"""Before/after of two copy costs, old and new measured in alternation on the same machine.

    python bench/transfer_ab.py OLD_CORE_LIBRARY [--rounds 5]

OLD_CORE_LIBRARY is a synbit_core build that downloads every array after a run (the code before
rust/src/lib.rs gained `written_arrays`). The old side also returns a freed handle's buffer to
the driver, as the session did before. Each side runs in a process of its own.
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]

from duel_bench import A, LONG, QUERIES, SAXPY, TABLE, inputs  # noqa: E402


def median_ms(run, repeats=15):
    run()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def release_on_forget(pool, handles):
    """_Pool.forget as it was: the buffer goes back to the driver."""
    with pool.lock:
        pool._prepare()
        for handle in handles:
            if handle in pool._held:
                pool._drop_held(handle)


def measure_side(old):
    import kernels
    from synbit import agent, rust_core

    if old:
        agent._Pool.forget = release_on_forget
    data, found = inputs(), {}
    saxpy = rust_core.compile_source(SAXPY)
    lookup = rust_core.compile_source(__import__("inspect").getsource(kernels.lookup))
    x, y = data["x"].view(np.uint32), data["y"].view(np.uint32)
    table, queries = data["table"].view(np.uint32), data["queries"].view(np.uint32)
    assert (x.size, table.size) == (LONG, TABLE)
    for backend in ("gpu", "vulkan"):
        found[f"{backend} call saxpy"] = median_ms(
            lambda: rust_core.run(saxpy, LONG, [A], [x, y], backend=backend))
        found[f"{backend} call lookup"] = median_ms(
            lambda: rust_core.run(lookup, QUERIES, [], [table, queries], backend=backend))
        for label, n in (("16M", LONG), ("1K", 1024)):
            with agent.Session(resident_bytes=2 << 30) as session:
                held = [session.put(a[:n], "f32")["h"] for a in (data["x"], data["y"])]
                last = []

                def again():
                    if last:
                        session.free([last.pop()])    # also forgets the cached answer
                    reply = session.run(SAXPY, n, held + [A], backend, verify=False, stats=False)
                    if not reply["ok"] or reply["cached"]:
                        raise RuntimeError(f"not a real run: {reply}")
                    last.append(reply["out"])

                found[f"{backend} session saxpy {label}"] = median_ms(again, 100 if n == 1024 else 15)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("library", help="core library built before the change")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--side", choices=("old", "new"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.side:
        print(json.dumps(measure_side(args.side == "old")))
        return
    library = os.path.abspath(args.library)
    if not os.path.isfile(library):
        parser.error(f"no such library: {library}")
    found = {"old": [], "new": []}
    for turn in range(args.rounds):
        for side in (("old", "new") if turn % 2 == 0 else ("new", "old")):
            env = dict(os.environ)
            env.pop("SYNBIT_CORE_LIBRARY", None)
            if side == "old":
                env["SYNBIT_CORE_LIBRARY"] = library
            done = subprocess.run([sys.executable, os.path.abspath(__file__), library, "--side", side],
                                  stdout=subprocess.PIPE, text=True, env=env, check=True)
            found[side].append(json.loads(done.stdout.splitlines()[-1]))
    print(f"{'job':28s} {'old ms':>9s} {'new ms':>9s}   (median of {args.rounds} rounds)")
    for name in found["new"][0]:
        old, new = (float(np.median([r[name] for r in found[side]])) for side in ("old", "new"))
        print(f"{name:28s} {old:9.3f} {new:9.3f}")


if __name__ == "__main__":
    main()

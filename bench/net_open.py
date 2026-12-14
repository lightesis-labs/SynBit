"""Open-loop HTTP test: requests arrive at a fixed rate, like many independent users.

    cd server && cargo build --release
    python bench/net_open.py

`bench/net_bench.py` is closed loop (a connection waits for its answer before the
next request), which hides queueing: when the server slows down, the clients slow
down too. Here `load --rate R` sends R requests per second whatever happens and
counts latency from the moment each request was due. Same machine, same inputs
(seed 2024) and NumPy check of every answer as net_bench.py."""
import argparse
import json
import os
import statistics
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "bench")]
import net_bench  # noqa: E402
from bandwidth import cpu_busy  # noqa: E402

# workload -> offered requests per second
RATES = {
    "lookup": [1000, 5000, 20000, 50000, 100000],
    "nearest_split": [500, 2000, 5000, 10000, 20000, 40000],
}


def load(address, paths, connections, rate, seconds):
    import subprocess
    out = subprocess.run([net_bench.LOAD, "--addr", address, "--queries", paths["queries.bin"],
                          "--expected", paths["expected.bin"], "--connections", str(connections),
                          "--warmup", "1", "--seconds", str(seconds), "--rate", str(rate)],
                         capture_output=True, text=True, timeout=seconds + 300)
    if out.returncode:
        raise RuntimeError(out.stderr)
    return json.loads(out.stdout)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workloads", nargs="+", choices=list(RATES), default=list(RATES))
    ap.add_argument("--connections", type=int, default=1024, help="open connections (pool size)")
    ap.add_argument("--seconds", type=int, default=3)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--max-wait-us", nargs="+", default=["200"], help="synbit-server batching wait(s)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "net_open.json"))
    args = ap.parse_args()

    cores = os.cpu_count()
    node = os.path.join(ROOT, "bench", "net_node.js")
    report = {"cpu_count": cores, "connections": args.connections, "seconds": args.seconds,
              "repeat": args.repeat, "cpu_busy_before_pct": cpu_busy(), "rows": []}
    # Keep finished points of an earlier, interrupted run with the same file.
    if os.path.exists(args.out):
        with open(args.out, encoding="utf8") as f:
            report["rows"] = [r for r in json.load(f)["rows"] if "error" not in r]
    done = {(r["workload"], r["server"], r["offered_per_s"]) for r in report["rows"]}

    def save():
        with open(args.out, "w", encoding="utf8") as f:
            json.dump(report, f, indent=1, ensure_ascii=False)

    with tempfile.TemporaryDirectory() as folder:
        for name in args.workloads:
            kernel = net_bench.WORKLOADS[name][0]
            paths = net_bench.write_inputs(folder, name)
            servers = {f"synbit_gpu_wait{w}us": net_bench.rust_command(paths, "gpu", "--max-wait-us", w)
                       for w in args.max_wait_us}
            servers[f"node_{cores}"] = ["node", node, kernel.__name__, paths["table.bin"], str(cores)]
            for label, command in servers.items():
                with net_bench.server(command) as address:
                    for rate in RATES[name]:
                        if (name, label, rate) in done:
                            continue
                        row = {"workload": name, "server": label, "offered_per_s": rate}
                        try:
                            runs = [load(address, paths, args.connections, rate, args.seconds)
                                    for _ in range(args.repeat)]
                            row.update({k: statistics.median(r[k] for r in runs)
                                        for k in runs[0] if k != "offered_per_s"})
                        except RuntimeError as error:
                            # Windows sometimes runs out of socket buffers (10055)
                            # when the machine is busy: keep the point as failed.
                            row["error"] = str(error).strip()[-300:]
                        report["rows"].append(row)
                        print(json.dumps(row), flush=True)
                        save()
    report["cpu_busy_after_pct"] = cpu_busy()
    save()


if __name__ == "__main__":
    main()

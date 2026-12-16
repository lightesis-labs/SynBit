"""Many callers at once against synbit-server with its key on: from this machine, from a
container on the Docker virtual network, or from a second machine over a real one.

    cd server && cargo build --release
    python bench/net_load.py local [--linux-load PATH]          # measure here
    python bench/net_load.py serve --address IP --kit FOLDER    # then copy FOLDER to the other machine

PATH is a load generator built for Linux (musl), run inside --image. Every answer is checked
against NumPy by the load generator itself.
"""
import argparse
import ipaddress
import json
import os
import platform
import secrets
import shutil
import statistics
import tempfile

import net_bench
from bandwidth import cpu_busy

CONNECTIONS = [1, 64, 1024]
INPUTS = ("queries.bin", "expected.bin")


def copy_inputs(paths, folder):
    """The inputs of one workload, under the names every client knows them by."""
    return {name: shutil.copyfile(paths[name], os.path.join(folder, name)) for name in INPUTS}


def write_kit(folder, address, token, paths, linux_load=None):
    """Everything the other machine needs: the load generator, its inputs and a script."""
    os.makedirs(folder, exist_ok=True)
    copy_inputs(paths, folder)
    windows = os.name == "nt"
    binaries = [("load.exe" if windows else "load", net_bench.LOAD)]
    if linux_load:
        binaries.append(("load-linux", linux_load))
    for name, source in binaries:
        shutil.copy(source, os.path.join(folder, name))
    for name, _ in binaries:
        common = f"--addr {address} --queries queries.bin --expected expected.bin --seconds 10"
        if name == "load.exe":
            lines = ["@echo off", 'cd /d "%~dp0"', f"set SYNBIT_TOKEN={token}",
                     f"for %%c in ({' '.join(map(str, CONNECTIONS))}) do (",
                     f'  echo connections %%c && "%~dp0load.exe" {common} --connections %%c',
                     ")", "pause"]
            script, ending = "run.cmd", "\r\n"
        else:
            lines = ["#!/bin/sh", 'cd "$(dirname "$0")" || exit 1', f"export SYNBIT_TOKEN={token}",
                     f"for c in {' '.join(map(str, CONNECTIONS))}; do",
                     f'  echo "connections $c"; ./{name} {common} --connections "$c" || exit 1',
                     "done"]
            script, ending = "run.sh", "\n"
        with open(os.path.join(folder, script), "w", encoding="ascii", newline=ending) as f:
            f.write("\n".join(lines) + "\n")


def serve(args, folder):
    if ipaddress.ip_address(args.address).is_unspecified:
        raise SystemExit("--address must be the address the other machine will call, not 'any'")
    paths = net_bench.write_inputs(folder, args.workload)
    token = secrets.token_urlsafe(24)
    os.environ["SYNBIT_TOKEN"] = token
    command = net_bench.rust_command(paths, args.backend)
    command[command.index("--listen") + 1] = f"{args.address}:{args.port}"
    with net_bench.server(command) as address:
        write_kit(args.kit, address, token, paths, args.linux_load)
        print(f"Serving on {address} (allow it if the firewall asks).\n"
              f"Copy {os.path.abspath(args.kit)} to the other machine and start run.cmd (run.sh on Linux).")
        input("Press Enter here to stop the server. ")


def local(args, folder):
    os.environ["SYNBIT_TOKEN"] = secrets.token_urlsafe(24)
    report = {"machine": platform.platform(), "cpu_count": os.cpu_count(), "backend": args.backend,
              "seconds": args.seconds, "repeat": args.repeat, "cpu_busy_before_pct": cpu_busy(), "rows": []}
    for workload in args.workloads:
        paths = net_bench.write_inputs(folder, workload)
        kit = os.path.join(folder, workload + "_kit")
        os.makedirs(kit)
        copy_inputs(paths, kit)
        clients = {"same machine": ((net_bench.LOAD,), paths, None)}
        if args.linux_load:
            shutil.copy(args.linux_load, os.path.join(kit, "load-linux"))
            inside = ("docker", "run", "--rm", "-e", "SYNBIT_TOKEN", "-v", f"{kit}:/kit:ro",
                      args.image, "/kit/load-linux")
            # Docker Desktop carries this name to the host's loopback, over its virtual network.
            clients["container"] = (inside, {name: "/kit/" + name for name in INPUTS}, "host.docker.internal")
        with net_bench.server(net_bench.rust_command(paths, args.backend)) as address:
            for client, (command, files, host) in clients.items():
                target = f"{host}:{address.rsplit(':', 1)[1]}" if host else address
                for connections in args.connections:
                    row = {"workload": workload, "client": client, "connections": connections}
                    try:
                        runs = [net_bench.load(target, files, connections, seconds=args.seconds, client=command)
                                for _ in range(args.repeat)]
                    except RuntimeError as error:  # recorded: the other levels still count
                        row["error"] = str(error).strip()
                    else:
                        row.update({key: statistics.median(run[key] for run in runs) for key in runs[0]},
                                   requests_per_s_runs=[round(run["requests_per_s"]) for run in runs])
                    report["rows"].append(row)
                    print(json.dumps(row), flush=True)
    report["cpu_busy_after_pct"] = cpu_busy()
    with open(args.out, "w", encoding="utf8") as f:
        json.dump(report, f, indent=1)
    failed = sum("error" in row for row in report["rows"])
    if failed:
        raise SystemExit(f"{failed} of {len(report['rows'])} measurements failed; see {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    here = commands.add_parser("local", help="measure on this machine")
    here.add_argument("--workloads", nargs="+", choices=list(net_bench.WORKLOADS), default=["lookup", "nearest"])
    here.add_argument("--connections", type=int, nargs="+", default=CONNECTIONS)
    here.add_argument("--seconds", type=int, default=3)
    here.add_argument("--repeat", type=int, default=3)
    here.add_argument("--image", default="rust:alpine", help="container that runs --linux-load")
    here.add_argument("--out", default=os.path.join(net_bench.ROOT, "results", "net_load.json"))
    away = commands.add_parser("serve", help="serve a second machine")
    away.add_argument("--address", required=True, help="this machine's address on the network")
    away.add_argument("--port", type=int, default=8080)
    away.add_argument("--kit", required=True, help="folder to fill for the other machine")
    away.add_argument("--workload", choices=list(net_bench.WORKLOADS), default="lookup")
    for command in (here, away):
        command.add_argument("--backend", choices=["gpu", "vulkan", "cpu"], default="gpu")
        command.add_argument("--linux-load", help="load generator built for Linux")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as folder:
        (local if args.command == "local" else serve)(args, folder)


if __name__ == "__main__":
    main()

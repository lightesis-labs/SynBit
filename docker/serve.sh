#!/bin/sh
# Start synbit-server from environment settings; extra arguments go to the server.
set -eu
backend=${SYNBIT_BACKEND:-gpu}
if [ "$backend" = gpu ] && ! ldconfig -p | grep -q 'libcuda\.so\.1'; then
    echo "synbit: no NVIDIA driver in this container; start it with --gpus all, or set SYNBIT_BACKEND=cpu" >&2
    exit 1
fi
exec synbit-server \
    --program "${SYNBIT_PROGRAM:-/data/program.json}" \
    --table "${SYNBIT_TABLE:-/data/table.bin}" \
    --listen "0.0.0.0:8080" \
    --backend "$backend" \
    "$@"

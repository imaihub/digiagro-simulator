#!/bin/bash

# The PID file next to this script, wherever it is run from.
PID_FILE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/.services.pid"

if [ ! -f "$PID_FILE" ]; then
    echo "No .services.pid file found."
    exit 1
fi

echo "Stopping background processes..."

while read -r pid; do
    if kill -0 "$pid" 2>/dev/null; then
        # Kill any child processes spawned by this PID (e.g. child threads in main.py)
        pkill -P "$pid" 2>/dev/null || true

        # Kill the process itself
        kill -9 "$pid" 2>/dev/null || true
        echo "Killed PID $pid"
    fi
done < "$PID_FILE"

rm -f "$PID_FILE"
echo "All processes stopped."
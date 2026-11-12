#!/bin/bash
#
# Starts every simulator process (DatasetProvider, Controller, Device, Analyzer,
# then the client GUI), waits for each backend to actually be listening on its
# port before starting the next one, and fails loudly (with the offending
# process's own output) instead of silently continuing if something crashes
# during startup -- for example an invalid dataset/model path in a config.yaml.
#
# Every process's raw stdout/stderr is captured under logs/startup/ in addition
# to each component's own logs/ directory (which only contains messages that
# went through the app's logger, not uncaught startup exceptions).

set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# Kill any leftover simulator processes from a previous run that .services.pid
# doesn't know about -- for example ones started manually rather than through
# this script, or left behind after a crash. Targeted specifically at THIS
# repo's own processes: a python process is only killed if its working
# directory is exactly one of this repo's 5 component directories AND its
# command line runs server.py/main.py, so unrelated python processes
# elsewhere on the machine (even ones also named server.py/main.py) are left
# alone.
kill_stale_simulator_processes() {
    local component
    local killed_any=0

    for pid_dir in /proc/[0-9]*; do
        local pid="${pid_dir#/proc/}"
        [ -r "$pid_dir/cwd" ] || continue

        local cwd
        cwd="$(readlink -f "$pid_dir/cwd" 2>/dev/null)" || continue

        for component in datasetprovider device controller analyzer client; do
            if [ "$cwd" = "$ROOT_DIR/$component" ]; then
                local cmd
                cmd="$(tr '\0' ' ' < "$pid_dir/cmdline" 2>/dev/null)"
                case "$cmd" in
                    *server.py*|*main.py*)
                        echo "Killing stale $component process from a previous run (pid $pid): $cmd"
                        kill -9 "$pid" 2>/dev/null
                        killed_any=1
                        ;;
                esac
                break
            fi
        done
    done

    if [ "$killed_any" = 1 ]; then
        sleep 1
    fi
}

kill_stale_simulator_processes

PID_FILE="$ROOT_DIR/.services.pid"
STARTUP_LOG_DIR="$ROOT_DIR/logs/startup"
mkdir -p "$STARTUP_LOG_DIR"
> "$PID_FILE"

if [ ! -f "$ROOT_DIR/.venv/bin/activate" ]; then
    echo "FATAL: $ROOT_DIR/.venv does not exist or has no activate script."
    echo "Create the virtualenv first (e.g. 'uv sync' or 'python -m venv .venv && pip install ...')."
    exit 1
fi

source .venv/bin/activate
export PYTHONPATH="$ROOT_DIR"
# Make sure python's stdout/stderr reach our log files/console immediately
# instead of sitting in a buffer because they're no longer attached to a TTY.
export PYTHONUNBUFFERED=1

# The gRPC files are generated from proto/*.proto (not kept in git). Generate
# them when they are missing or older than a .proto file, e.g. after a pull.
if ! python "$ROOT_DIR/create_grpc_files.py" --if-needed; then
    echo "FATAL: generating the gRPC files failed (see above)."
    exit 1
fi

# Ports, kept in sync with elements/ports.py.
PORT_DATASETPROVIDER=6669
PORT_DEVICE=6666
PORT_CONTROLLER=6667
PORT_ANALYZER=6668

STARTED_PIDS=()

cleanup_and_exit() {
    if [ "${#STARTED_PIDS[@]}" -gt 0 ]; then
        echo "Stopping already-started processes: ${STARTED_PIDS[*]}"
        kill -9 "${STARTED_PIDS[@]}" 2>/dev/null || true
    fi
    exit 1
}

# Wait for a TCP port on localhost to accept connections, using bash's builtin
# /dev/tcp so this doesn't depend on nc/curl being installed.
wait_for_port() {
    local name="$1"
    local port="$2"
    local pid="$3"
    local timeout_seconds="${4:-30}"
    local waited=0

    while (( waited < timeout_seconds )); do
        if ! kill -0 "$pid" 2>/dev/null; then
            return 1
        fi

        if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
            return 0
        fi

        sleep 0.5
        waited=$((waited + 1))
    done

    return 1
}

# Start one backend server, stream its output live (prefixed) to the terminal
# and to a startup log file, and wait until it's actually accepting
# connections before returning -- so a component that dies (or hangs) during
# startup is caught here instead of silently letting the rest of the stack
# start on top of a broken dependency.
start_backend() {
    local name="$1"
    local dir="$2"
    local port="$3"
    local log_file="$STARTUP_LOG_DIR/$name.log"

    echo "Starting $name..."

    (
        cd "$dir" && exec python server.py
    ) > >(stdbuf -oL sed "s/^/[$name] /" | tee "$log_file") 2>&1 &

    local pid=$!
    STARTED_PIDS+=("$pid")
    echo "$pid" >> "$PID_FILE"

    if wait_for_port "$name" "$port" "$pid" 60; then
        echo "$name is up (pid $pid, port $port)."
    else
        echo
        echo "==================================================================="
        echo " FAILED to start $name -- it exited or never opened port $port."
        echo " Full output is in: $log_file"
        echo " That component's own logger output (if it got that far) is in:"
        echo "   $dir/logs/"
        echo "==================================================================="
        echo " Last lines of its output:"
        tail -n 30 "$log_file" 2>/dev/null
        echo "==================================================================="
        cleanup_and_exit
    fi
}

#
# Dependency order matters here: Device connects to DatasetProvider at
# startup, and Controller connects to both Device and Analyzer at startup
# (elements/client_base.py retries for up to 50s, but there's no point
# starting a component before what it depends on even has a chance to be up).
start_backend "datasetprovider" "$ROOT_DIR/datasetprovider" "$PORT_DATASETPROVIDER"
start_backend "device" "$ROOT_DIR/device" "$PORT_DEVICE"
start_backend "analyzer" "$ROOT_DIR/analyzer" "$PORT_ANALYZER"
start_backend "controller" "$ROOT_DIR/controller" "$PORT_CONTROLLER"

echo "All backend services are up. Starting client..."

CLIENT_LOG="$STARTUP_LOG_DIR/client.log"
(
    cd "$ROOT_DIR/client" && exec python main.py
) > >(stdbuf -oL sed "s/^/[client] /" | tee "$CLIENT_LOG") 2>&1 &
CLIENT_PID=$!
STARTED_PIDS+=("$CLIENT_PID")
echo "$CLIENT_PID" >> "$PID_FILE"

sleep 2
if ! kill -0 "$CLIENT_PID" 2>/dev/null; then
    echo
    echo "==================================================================="
    echo " FAILED to start client -- it exited immediately."
    echo " Full output is in: $CLIENT_LOG"
    echo "==================================================================="
    tail -n 30 "$CLIENT_LOG" 2>/dev/null
    echo "==================================================================="
    cleanup_and_exit
fi

# Closing the GUI (or the GUI crashing) stops the backends too, the same way
# stop_simulator.sh does, so no simulator processes are left running. The
# watcher is detached, because this script itself returns right away.
CLIENT_WATCH_PID="$CLIENT_PID" nohup bash -c '
    while kill -0 "$CLIENT_WATCH_PID" 2>/dev/null; do sleep 1; done
    "$0"/stop_simulator.sh
' "$ROOT_DIR" > "$STARTUP_LOG_DIR/stop_on_exit.log" 2>&1 < /dev/null &
disown

echo "All services started. PIDs saved to $PID_FILE"
echo "Live output is being written to $STARTUP_LOG_DIR/*.log"
echo "Closing the simulator window stops all services (or run stop_simulator.sh)."

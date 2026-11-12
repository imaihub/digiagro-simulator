"""
System test: closing the simulator leaves no processes running.

1. Closing the GUI window ends the client process (no thread keeps it alive).
2. When the client started by start_simulator.sh ends, the script's watcher
   stops every backend, like stop_simulator.sh does.

Run with `pytest -m system` or `pytest tests/system`.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tests.system._stack import BACKENDS, busy_ports, component_env, log_tail, port_open, start_backends, stop_processes

pytestmark = pytest.mark.system

CLOSE_AFTER_SECONDS = 10


@pytest.fixture(autouse=True)
def free_ports():
    busy = busy_ports()
    if busy:
        pytest.skip(f"Simulator ports already in use: {', '.join(busy)}")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); it has exited all the same.
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except OSError:
        return False


def test_closing_the_window_exits_the_client(repo_root: Path, venv_python: Path, tmp_path: Path):
    processes = start_backends(repo_root, venv_python, tmp_path)
    try:
        log_path = tmp_path / "client.log"
        with open(log_path, "w") as log:
            client = subprocess.run(
                [str(venv_python), str(Path(__file__).with_name("close_client_after.py"))],
                cwd=repo_root / "client",
                env=component_env(repo_root, QT_QPA_PLATFORM="offscreen", CLOSE_AFTER=str(CLOSE_AFTER_SECONDS)),
                stdout=log, stderr=subprocess.STDOUT, timeout=CLOSE_AFTER_SECONDS + 90,
            )
        output = log_tail(log_path, 60)
        assert "closing window" in output, output
        assert client.returncode == 0, f"client exited with {client.returncode}:\n{output}"
    finally:
        stop_processes(processes)


@pytest.mark.skipif(sys.platform == "win32", reason="start_simulator.sh is the Linux start script")
def test_start_script_stops_everything_when_the_client_exits(repo_root: Path, tmp_path: Path):
    pid_file = repo_root / ".services.pid"
    # Output to a file, not a pipe: the started processes keep a pipe open
    # after the script itself has returned.
    log_path = tmp_path / "start_simulator.log"
    with open(log_path, "w") as log:
        script = subprocess.run(
            ["bash", str(repo_root / "start_simulator.sh")],
            cwd=repo_root, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
            stdout=log, stderr=subprocess.STDOUT, timeout=400,
        )
    pids = [int(line) for line in pid_file.read_text().split()] if pid_file.exists() else []
    try:
        assert script.returncode == 0, log_tail(log_path, 60)
        assert len(pids) == len(BACKENDS) + 1, log_tail(log_path, 60)
        assert all(port_open(port) for _, port in BACKENDS)

        # The client is started last. Ending it stands in for closing the
        # window (that part is covered by the test above).
        os.kill(pids[-1], signal.SIGTERM)

        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and any(alive(pid) for pid in pids):
            time.sleep(0.5)
        still_running = [pid for pid in pids if alive(pid)]
        assert not still_running, f"still running after the client exited: {still_running}"
        assert not any(port_open(port) for _, port in BACKENDS)
        assert not pid_file.exists()
    finally:
        for pid in pids:
            if alive(pid):
                os.kill(pid, signal.SIGKILL)

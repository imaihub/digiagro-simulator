"""
System test: the full component stack, started as real subprocesses (the
same way `start_simulator.sh`/`.ps1` do), with an empty DatasetProvider
config (no datasets configured, `--template` omitted everywhere).

This is the end-to-end regression test for the actual bug report this whole
session was about: "the client doesn't start without a dataset preset."
Three separate bugs combined to cause that:

1. `Controller.load_minimap` (client) blocked forever, before the GUI window
   was ever shown, retrying every 3s with no upper bound whenever no dataset
   was active.
2. `ClientBase._connect_to_server` rebuilt the entire gRPC channel from
   scratch on every single failed call (including the expected
   `FAILED_PRECONDITION` for "no dataset"), which -- once (1) was fixed and
   the background polling loop started running -- was severe enough on its
   own to starve the whole process.
3. `Timer` was reconstructed (creating two `multiprocessing.Event()` objects)
   on every polling-loop iteration, which was *also* severe enough on its
   own to starve the process even after (2) was fixed.

This test marks the stack "started successfully" via the client's own log
output rather than inspecting a real GUI window (there's no portable way to
assert "a window is visible" in a headless/CI environment) -- run with
`QT_QPA_PLATFORM=offscreen` so PyQt6 doesn't need a real display either.

Slow (loads real models) and uses the project's real, hardcoded backend ports
(`elements.ports.PortConfig` has no test-port override), so it's skipped by
default -- run explicitly with `pytest -m system` or `pytest tests/system`.
"""

import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path

import pytest

from elements.ports import PortConfig
from tests.conftest import wait_for_port

pytestmark = pytest.mark.system

PORTS = {
    "datasetprovider": int(PortConfig.PORT_DATASET_PROVIDER),
    "device": int(PortConfig.PORT_DEVICE),
    "analyzer": int(PortConfig.PORT_ANALYZER),
    "controller": int(PortConfig.PORT_CONTROLLER),
}

# A CPU model, so this test doesn't require a CUDA GPU to be present.
ANALYZER_TEST_MODEL = "ALVQ-Discolored-Plants-CPU"

STARTUP_TIMEOUT_SECONDS = 60
CLIENT_SETTLE_SECONDS = 30


@pytest.fixture(autouse=True)
def skip_if_real_ports_are_already_in_use():
    """
    This test uses the project's real, hardcoded component ports -- there's
    no override mechanism (`elements.ports.PortConfig` is a fixed set of
    constants). Skip cleanly instead of clobbering (or being confused by) an
    already-running simulator instance on this machine.
    """
    for name, port in PORTS.items():
        if wait_for_port("127.0.0.1", port, timeout=0.5):
            pytest.skip(f"Port {port} ({name}) is already in use -- is a real instance already running?")


def spawn(
    name: str,
    work_dir: Path,
    script: str,
    args: list[str],
    repo_root: Path,
    venv_python: Path,
    log_dir: Path,
) -> subprocess.Popen:
    """
    Start one component the same way start_simulator.sh/.ps1 does: cwd set to
    its own directory, PYTHONPATH set to the repo root, output captured to a
    real log file under `log_dir` (not a pipe: these backends log constantly
    while no dataset is active, and nothing here reads a `subprocess.PIPE`
    continuously, so the pipe's OS buffer would fill and block the child's
    next write -- silently stalling it forever, which looks exactly like a
    slow/hung startup from the test's side).
    """
    env = {**os.environ, "PYTHONPATH": str(repo_root), "PYTHONUNBUFFERED": "1"}
    log_file = open(log_dir / f"{name}.log", "w", encoding="utf-8")

    process = subprocess.Popen(
        [str(venv_python), script, *args],
        cwd=str(work_dir),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    process._test_log_file = log_file  # Closed alongside the process in teardown.
    return process


def _read_log_tail(log_dir: Path, name: str, max_lines: int = 40) -> str:
    log_path = log_dir / f"{name}.log"
    if not log_path.exists():
        return f"(no {log_path.name})"
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


@pytest.fixture
def running_stack(repo_root: Path, venv_python: Path, tmp_path: Path):
    """
    Start datasetprovider, device, analyzer, and controller (in that
    dependency order, waiting for each to open its port before starting the
    next -- mirroring `start_simulator.sh`/`.ps1`), with no dataset
    configured. Tears every process down afterward.
    """
    processes: list[subprocess.Popen] = []
    log_dir = tmp_path

    # DatasetProvider falls back to the first configured dataset when no
    # `--template` is given, so run it from a scratch directory whose
    # `config/config.yaml` is empty -- the "fresh setup, nothing configured
    # yet" case this test covers.
    datasetprovider_work_dir = tmp_path / "datasetprovider"
    (datasetprovider_work_dir / "config").mkdir(parents=True)
    (datasetprovider_work_dir / "config" / "config.yaml").write_text("", encoding="utf-8")
    datasetprovider_script = str(repo_root / "datasetprovider" / "server.py")

    try:
        processes.append(
            spawn("datasetprovider", datasetprovider_work_dir, datasetprovider_script, [], repo_root, venv_python, log_dir)
        )
        assert wait_for_port("127.0.0.1", PORTS["datasetprovider"], STARTUP_TIMEOUT_SECONDS), (
            f"datasetprovider never opened its port. Log tail:\n{_read_log_tail(log_dir, 'datasetprovider')}"
        )

        processes.append(spawn("device", repo_root / "device", "server.py", [], repo_root, venv_python, log_dir))
        assert wait_for_port("127.0.0.1", PORTS["device"], STARTUP_TIMEOUT_SECONDS), (
            f"device never opened its port. Log tail:\n{_read_log_tail(log_dir, 'device')}"
        )

        processes.append(
            spawn(
                "analyzer",
                repo_root / "analyzer",
                "server.py",
                ["--model", ANALYZER_TEST_MODEL],
                repo_root,
                venv_python,
                log_dir,
            )
        )
        assert wait_for_port("127.0.0.1", PORTS["analyzer"], STARTUP_TIMEOUT_SECONDS), (
            f"analyzer never opened its port. Log tail:\n{_read_log_tail(log_dir, 'analyzer')}"
        )

        processes.append(spawn("controller", repo_root / "controller", "server.py", [], repo_root, venv_python, log_dir))
        assert wait_for_port("127.0.0.1", PORTS["controller"], STARTUP_TIMEOUT_SECONDS), (
            f"controller never opened its port. Log tail:\n{_read_log_tail(log_dir, 'controller')}"
        )

        yield processes

    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            process._test_log_file.close()


class TestClientStartsWithNoActiveDataset:
    def test_client_survives_and_reports_no_dataset_within_startup_timeout(self, running_stack, repo_root, venv_python):
        env = {
            **os.environ,
            "PYTHONPATH": str(repo_root),
            "PYTHONUNBUFFERED": "1",
            "QT_QPA_PLATFORM": "offscreen",
        }

        client_process = subprocess.Popen(
            [str(venv_python), "main.py"],
            cwd=str(repo_root / "client"),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

        # Read output on a background thread: a blocking `readline()` in the
        # test loop would hang forever once the client goes quiet (which a
        # healthy idle client does), and the deadlines below would never fire.
        output_queue: queue.Queue[str] = queue.Queue()

        def pump_output() -> None:
            for output_line in client_process.stdout:
                output_queue.put(output_line)

        threading.Thread(target=pump_output, daemon=True).start()

        def read_line(timeout: float) -> str | None:
            try:
                return output_queue.get(timeout=timeout)
            except queue.Empty:
                return None

        try:
            output_lines: list[str] = []
            saw_no_dataset_message = False
            deadline = time.monotonic() + CLIENT_SETTLE_SECONDS

            while time.monotonic() < deadline:
                if client_process.poll() is not None:
                    pytest.fail(
                        f"Client process exited early (code {client_process.returncode}). "
                        f"Output:\n{''.join(output_lines)}"
                    )

                line = read_line(timeout=0.1)
                if line is None:
                    continue

                output_lines.append(line)
                if "No dataset is active" in line:
                    saw_no_dataset_message = True
                    break

            assert saw_no_dataset_message, (
                f"Client never reported starting without a dataset within "
                f"{CLIENT_SETTLE_SECONDS}s. Output so far:\n{''.join(output_lines)}"
            )

            # The regression this guards against: a bounded-but-then-broken
            # fix could still leave the reconnect-log spam bug (see module
            # docstring, bug 2) intact even though load_minimap itself no
            # longer hangs. Drain a couple more seconds of output and make
            # sure "Connected to gRPC server successfully" isn't flooding it.
            drain_until = time.monotonic() + 3
            while time.monotonic() < drain_until:
                line = read_line(timeout=0.1)
                if line is not None:
                    output_lines.append(line)

            reconnect_count = sum(
                1 for line in output_lines if "Connected to gRPC server successfully" in line
            )
            assert reconnect_count <= 5, (
                f"Expected only a handful of one-time connection log lines, got "
                f"{reconnect_count} in the captured output -- looks like the "
                f"reconnect-spam regression is back:\n{''.join(output_lines)}"
            )

            assert client_process.poll() is None, "Client process crashed after reporting startup"

        finally:
            if client_process.poll() is None:
                client_process.terminate()
            try:
                client_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                client_process.kill()
                client_process.wait(timeout=10)

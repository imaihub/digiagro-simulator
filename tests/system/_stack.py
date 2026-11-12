"""Helpers for the system tests that start the real simulator processes."""

import os
import socket
import subprocess
import time
from pathlib import Path

from elements.ports import PortConfig

# Start order matters: Device needs DatasetProvider, Controller needs Device and Analyzer.
BACKENDS = [
    ("datasetprovider", int(PortConfig.PORT_DATASET_PROVIDER)),
    ("device", int(PortConfig.PORT_DEVICE)),
    ("analyzer", int(PortConfig.PORT_ANALYZER)),
    ("controller", int(PortConfig.PORT_CONTROLLER)),
]

# A CPU model, so these tests don't need a working GPU.
ANALYZER_TEST_MODEL = "ALVQ-Discolored-Plants-CPU"


def port_open(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(0.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def busy_ports() -> list[str]:
    return [f"{name} ({port})" for name, port in BACKENDS if port_open(port)]


def component_env(repo_root: Path, **extra: str) -> dict:
    return {**os.environ, "PYTHONPATH": str(repo_root), "PYTHONUNBUFFERED": "1", **extra}


def log_tail(path: Path, lines: int = 40) -> str:
    if not path.exists():
        return f"(no {path.name})"
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def start_backends(repo_root: Path, venv_python: Path, log_dir: Path, datasetprovider_dir: Path | None = None,
                   timeout: float = 120) -> list[subprocess.Popen]:
    """
    Start the four backends like start_simulator.sh does, each waiting for the
    previous one's port. `datasetprovider_dir` runs DatasetProvider from
    another folder, so it reads that folder's `config/config.yaml`.
    """
    processes: list[subprocess.Popen] = []
    try:
        for name, port in BACKENDS:
            work_dir = repo_root / name
            script = "server.py"
            args: list[str] = []
            if name == "datasetprovider" and datasetprovider_dir is not None:
                work_dir, script = datasetprovider_dir, str(repo_root / name / "server.py")
            if name == "analyzer":
                args = ["--model", ANALYZER_TEST_MODEL]
            log = open(log_dir / f"{name}.log", "w")
            process = subprocess.Popen(
                [str(venv_python), script, *args], cwd=work_dir, env=component_env(repo_root),
                stdout=log, stderr=subprocess.STDOUT,
            )
            process._test_log = log
            processes.append(process)
            deadline = time.monotonic() + timeout
            while not port_open(port):
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"{name} did not start:\n{log_tail(log_dir / f'{name}.log')}")
                time.sleep(0.3)
        return processes
    except BaseException:
        stop_processes(processes)
        raise


def stop_processes(processes: list[subprocess.Popen]) -> None:
    for process in reversed(processes):
        if process.poll() is None:
            process.terminate()
    for process in processes:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=10)
        log = getattr(process, "_test_log", None)
        if log is not None:
            log.close()

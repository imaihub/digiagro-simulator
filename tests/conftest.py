import socket
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

# So tests can `import elements.x`, `import client.y`, etc. the same way the
# application's own entry points do (each of them appends the repo root to
# sys.path themselves at import time; tests need the same thing since pytest
# doesn't run through any of those entry points).
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# The gRPC files aren't kept in git; generate them (only when missing or
# outdated) so the tests also run on a fresh clone.
import create_grpc_files  # noqa: E402

if not create_grpc_files.is_up_to_date():
    create_grpc_files.generate()
    create_grpc_files.distribute()


# Top-level names every component's own directory can contain (matching the
# `config`/`core`/`proto`/etc. subpackages each of datasetprovider/, device/,
# controller/, analyzer/, and client/ has). Used by `use_component_sys_path`
# to evict a same-named module cached in `sys.modules` from a *different*
# component that got imported earlier in the same test session.
_BARE_MODULE_NAMES_THAT_COLLIDE_ACROSS_COMPONENTS = frozenset(
    {"config", "core", "proto", "clients", "commands"}
)

_ALL_COMPONENTS = ("datasetprovider", "device", "controller", "analyzer", "client")


def use_component_sys_path(component: str) -> None:
    """
    Put `<repo_root>/<component>`'s own directory on `sys.path`, and every
    *other* component's directory off it, matching how that component is
    normally started (`cd <component> && python server.py`, which implicitly
    puts only its own directory on `sys.path[0]` -- never any sibling
    component's).

    Needed before importing a component's internals directly in a test (for
    example `datasetprovider.controller`, which does `from config.config
    import Config` rather than `from datasetprovider.config.config import
    Config`): those plain, non-package-qualified imports only resolve
    correctly with that component's directory on `sys.path` -- and, critically,
    *without* any other component's directory also on it.

    Simply putting `component_dir` first is not enough on its own: Python's
    import system prefers a regular package (one with `__init__.py`) over a
    namespace-package portion (a directory of the same name without one)
    *regardless of which comes first on sys.path*. `datasetprovider/config/`
    has no `__init__.py`, while e.g. `analyzer/config/` does -- so with both
    directories on sys.path, `import config` silently resolves to
    `analyzer/config/` even with `datasetprovider/` searched first, and
    `datasetprovider.controller`'s `from config.config import Config` then
    fails outright (`analyzer/config/` has no `config.py`). So this:

    1. Removes every *other* component's directory from `sys.path` (adding
       them back is exactly what a subsequent `use_component_sys_path` call
       for that component would do anyway).
    2. Evicts any of `_BARE_MODULE_NAMES_THAT_COLLIDE_ACROSS_COMPONENTS`
       already cached in `sys.modules` from an earlier component, so the
       imports that follow re-resolve from scratch.
    3. Ensures `component_dir` is on `sys.path`.

    :param component: One of `datasetprovider`, `device`, `controller`,
        `analyzer`, `client`.
    :return: None.
    """
    for other in _ALL_COMPONENTS:
        if other == component:
            continue
        other_dir = str(REPO_ROOT / other)
        while other_dir in sys.path:
            sys.path.remove(other_dir)

    for name in list(sys.modules):
        top_level = name.split(".", 1)[0]
        if top_level in _BARE_MODULE_NAMES_THAT_COLLIDE_ACROSS_COMPONENTS:
            del sys.modules[name]

    component_dir = str(REPO_ROOT / component)
    if component_dir in sys.path:
        sys.path.remove(component_dir)
    sys.path.insert(0, component_dir)


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Absolute path to the repository root."""
    return REPO_ROOT


@pytest.fixture(scope="session")
def venv_python(repo_root: Path) -> Path:
    """
    Path to the project's own virtual environment Python interpreter.

    Used by system tests to spawn real component subprocesses the same way
    `start_simulator.sh`/`.ps1` do, rather than `sys.executable` (which is
    correct today since tests run inside that same venv, but this is more
    explicit about *why* a particular interpreter is required: the target
    process needs every project dependency installed).
    """
    candidates = [
        repo_root / ".venv" / "Scripts" / "python.exe",  # Windows
        repo_root / ".venv" / "bin" / "python",  # Linux/macOS
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    pytest.skip(f"No virtualenv interpreter found at {candidates[0]} or {candidates[1]}")


def free_tcp_port() -> int:
    """
    Return a currently-unused local TCP port.

    Not fully race-free (another process could bind it between this call and
    the caller actually using it), but is the standard, good-enough approach
    for picking a test-local port that won't collide with the real
    `elements.ports.PortConfig` ports a developer might have running locally.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for_port(host: str, port: int, timeout: float = 20.0) -> bool:
    """Poll until something accepts TCP connections on `host:port`, or `timeout` elapses."""
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.2)

    return False

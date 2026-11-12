# Tests

Three tiers, matching `[tool.pytest.ini_options]` in `pyproject.toml`:

| Tier | What it exercises | Speed |
|---|---|---|
| `tests/unit/` | Pure logic, no real network/process/filesystem I/O (mocked where needed) | Fast (ms) |
| `tests/integration/` | A real component's server + a real gRPC client, both in-process (in-memory sockets on a random local port) | Fast-ish (seconds) |
| `tests/system/` | The real component subprocesses, spawned and torn down exactly like `start_simulator.sh`/`.ps1` do | Slow (tens of seconds; loads real models) |

## Running

```bash
# Default: unit + integration only (system tests are excluded by addopts)
uv run pytest

# Everything, including the slow system tests
uv run pytest -m "unit or integration or system"

# Just one tier
uv run pytest tests/unit
uv run pytest -m system
```

System tests use the project's real, hardcoded backend ports
(`elements.ports.PortConfig` has no test-port override) and are skipped
automatically if something is already listening on one of them -- they won't
clobber a simulator instance you already have running.

## Adding a component's internals to a test

Some backend modules use plain, non-package-qualified imports that only
resolve correctly with that component's own directory on `sys.path` (for
example `datasetprovider/controller.py` does `from config.config import
Config`, not `from datasetprovider.config.config import Config` -- matching
how it's normally run, `cd datasetprovider && python server.py`).

Since every component has its own same-named `config`/`core`/`proto`/etc.
subpackage, having more than one component's directory on `sys.path` at once
makes those bare imports ambiguous. Call `use_component_sys_path(name)` from
`tests/conftest.py` right before importing that component's internals -- it
also evicts anything an earlier test in the same session already cached under
a colliding name. See its docstring, and
`tests/integration/test_datasetprovider_no_dataset.py`, for the pattern.

## Coverage notes

This suite is not exhaustive -- it's weighted toward the areas that were
fragile enough to actually cause the bugs fixed alongside it this session
(see each test module's docstring for which bug it regression-tests), plus a
sample of other pure/isolated logic. Known gaps for future work:

- No GUI/widget-level tests (would need `pytest-qt` and a virtual display in
  CI); GUI code is currently only exercised indirectly via manual testing and
  the `system` tier's process-liveness checks.
- Only `datasetprovider` has an integration test; `device`, `controller`, and
  `analyzer` would benefit from the same treatment.

## What the system tier covers

- `test_full_stack_no_dataset.py`: the client starts with no dataset configured.
- `test_datasets_fly.py`: every dataset in the shipped config (the included
  sample, plus the commented-out downloadable ones when they are downloaded
  into `datasetprovider/Datasets/`) is switched to, gets a starting height
  that fits, moves and returns a camera view; every model that can run here
  analyses a view; every blur setting travels Controller -> Device ->
  DatasetProvider and back. Downloaded photo grids are skipped until their
  cache has been built once in the app.
- `test_shutdown.py`: closing the GUI window ends the client process, and
  when the client started by `start_simulator.sh` ends, every backend is
  stopped too (Linux).

The guide examples in `analyzer/docs/ADDING_MODELS.md` and the blur example
in `datasetprovider/README.md` are run by unit tests
(`test_adding_models_guide.py`, `test_blur_guide.py`), so those docs fail the
tests when they stop matching the code.

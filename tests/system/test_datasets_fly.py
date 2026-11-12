"""
System test: fly every dataset the repository ships with, through the real
backend processes, the way the GUI does it.

For each dataset: switch to it, send the camera settings from its config
entry (what the GUI does after a switch), and check that the drone starts at
a height that fits, can actually move, and that a camera view comes back.

The included Croptimal sample always runs. The downloadable datasets (the
commented-out entries in `datasetprovider/config/config.yaml`) run when they
were downloaded into `datasetprovider/Datasets/`; the photo grids also need
their cache built once (the first flight over them in the app), which takes
too long for a test (about 23 GB for the 17 July photos).

Run with `pytest -m system` or `pytest tests/system`.
"""

import time
from pathlib import Path

import pytest
import yaml

from tests.conftest import REPO_ROOT, use_component_sys_path
from tests.system._stack import busy_ports, log_tail, start_backends, stop_processes
from tests.unit.test_shipped_dataset_config import SHIPPED_CONFIG, uncomment_all

pytestmark = pytest.mark.system

DATASETPROVIDER = REPO_ROOT / "datasetprovider"
DATASETS = yaml.safe_load(uncomment_all(SHIPPED_CONFIG.read_text()))["datasets"]


def not_ready_reason(entry: dict) -> str | None:
    path = DATASETPROVIDER / entry["path"]
    if not path.exists():
        return f"{entry['path']} is not downloaded"
    if entry.get("type", "basic") == "basic" and not (path / "dataset.bin").exists():
        return f"{entry['path']} has no cache yet (fly over it once in the app)"
    return None


@pytest.fixture(scope="module")
def controller_client(repo_root: Path, venv_python: Path, tmp_path_factory):
    busy = busy_ports()
    if busy:
        pytest.skip(f"Simulator ports already in use: {', '.join(busy)}")

    # DatasetProvider with every dataset enabled, paths made absolute so it
    # can run from a scratch folder without touching the repository's config.
    work_dir = tmp_path_factory.mktemp("datasetprovider")
    (work_dir / "config").mkdir()
    config = yaml.safe_load(uncomment_all(SHIPPED_CONFIG.read_text()))
    for entry in config["datasets"].values():
        entry["path"] = str(DATASETPROVIDER / entry["path"])
    (work_dir / "config" / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))

    log_dir = tmp_path_factory.mktemp("logs")
    processes = start_backends(repo_root, venv_python, log_dir, datasetprovider_dir=work_dir)
    try:
        use_component_sys_path("client")
        from core.clients.controller_client import ControllerClient

        client = ControllerClient(max_retries=5)
        client.log_dir = log_dir
        yield client
    finally:
        stop_processes(processes)


def wait_for_view(client, timeout: float = 30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get_image_bytes(inference=False, is_mask=False, resize_width=640, resize_height=360)
        if response is not None and (response.image_data or response.shm_handle.shm_name):
            return response
        time.sleep(0.5)
    return None


@pytest.mark.parametrize("name", list(DATASETS))
def test_dataset_flies(controller_client, name):
    entry = DATASETS[name]
    reason = not_ready_reason(entry)
    if reason:
        pytest.skip(reason)
    client = controller_client

    # What the GUI does on a dataset switch (client.core.controller.set_dataset).
    client.change_dataset(dataset=name)
    client.reload_settings_command()
    info = client.get_dataset_info()
    assert info[0] == name
    client.change_camera_parameters(
        fov=float(info[2]), focal_length=float(info[3]),
        sensor_width_metric=float(info[4]), sensor_height_metric=float(info[5]),
        sensor_width_pixels=int(info[6]), sensor_height_pixels=int(info[7]),
    )

    height = client.get_height()
    print(f"\n{name}: starts at {height} m (config {entry['height']} m)")
    assert 0 < height <= float(entry["height"]), f"start height {height} m"
    assert client.get_camera_parameters()[6] == pytest.approx(height)

    assert wait_for_view(client) is not None, "no camera view"

    # Steer right until the drone has clearly moved (the first reads of a
    # large map can be slow), for at most 10 s.
    start = client.get_drone_info().current_x
    moved = 0.0
    deadline = time.monotonic() + 10
    while moved <= 50 and time.monotonic() < deadline:
        client.send_setpoint_command(degrees=0, amplitude=1.0)
        time.sleep(0.1)
        moved = client.get_drone_info().current_x - start
    assert moved > 50, (
        f"drone moved only {moved:.1f} px to the right in 10 s at {height} m. Controller log:\n"
        + log_tail(client.log_dir / "controller.log")
    )

    assert wait_for_view(client) is not None, "no camera view after moving"


ANALYZER_MODELS = list(yaml.safe_load((REPO_ROOT / "analyzer" / "config" / "config.yaml").read_text())["models"])


@pytest.mark.parametrize("model", ANALYZER_MODELS)
def test_model_analyses_the_camera_view(controller_client, model):
    """Every model that can run here returns an analysed view (the CUDA ones need a working GPU)."""
    client = controller_client
    available, _active = client.get_model_options()
    if model not in available:
        pytest.skip(f"{model} can't run here (no working GPU?)")

    client.change_dataset(dataset="Croptimal-Potato-Sample")
    client.reload_settings_command()
    _options, model_type = client.set_model(model)
    assert model_type == "segmentation"

    response = None
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        response = client.get_image_bytes(inference=True, is_mask=True, resize_width=640, resize_height=360)
        if response is not None and response.model_name and (response.image_data or response.shm_handle.shm_name):
            break
        time.sleep(0.5)
    assert response is not None and response.model_name, f"{model} returned no analysed view"
    assert response.model_type == "segmentation"


def test_blur_settings_reach_the_dataset_provider(controller_client):
    """GUI -> Controller -> Device -> DatasetProvider and back, for every configured blur."""
    client = controller_client
    configured = yaml.safe_load(SHIPPED_CONFIG.read_text())["blurs"]
    options = {option.parameter: option for option in client.get_blur_options()}
    assert set(options) == set(configured)

    for name, cfg in configured.items():
        amount = cfg["minimum"] + cfg["step"] * 2
        assert client.set_blur_parameter(key=name, value=amount)
        live = {option.parameter: option.value for option in client.get_blur_options()}
        assert live[name] == pytest.approx(amount)
        assert wait_for_view(client) is not None, f"no camera view with {name} on"
        client.set_blur_parameter(key=name, value=cfg["value"])

"""
The dataset config that ships with the repository.

Only the small Croptimal sample is active; the downloadable datasets are
included as commented-out entries that the user enables by removing the
leading "# " (see the comment at the top of the file). These tests make sure
that doing exactly that gives a valid config, and that the active sample
dataset is actually in the repository.
"""

import re
from pathlib import Path

import pytest
import yaml

from tests.conftest import REPO_ROOT

pytestmark = pytest.mark.unit

DATASETPROVIDER = REPO_ROOT / "datasetprovider"
SHIPPED_CONFIG = DATASETPROVIDER / "config" / "config.yaml"

# An entry name (`  # Name:`) or one of its fields (`  #   key: value`); prose
# comments are left alone. The same rule the demo-video tooling uses.
COMMENTED_ENTRY_LINE = re.compile(r"^  # ([A-Za-z0-9-]+:|  [a-z_]+: .*)$")

DOWNLOADABLE = {
    "Croptimal-Potato": ("basic", "Datasets/Croptimal-PotatoPlants"),
    "Track32-Lettuce": ("basic", "Datasets/Track32-Lettuce"),
    "Beetroot-Map-17-July-2024": ("geotiff", "Datasets/ABdrone-Beets/result_17_juli_2025.tif"),
    "Beetroot-Map-24-September-2024": ("geotiff", "Datasets/ABdrone-Beets/result_24_september_2025.tif"),
    "Beetroot-Photos-17-July-2024": ("basic", "Datasets/ABdrone-Beets/RGB_17_juli_2025"),
    "Beetroot-Photos-24-September-2024": ("basic", "Datasets/ABdrone-Beets/RGB_24_september_2025"),
}

CAMERA_FIELDS = (
    "focal_length", "sensor_width_metric", "sensor_height_metric",
    "sensor_width_pixels", "sensor_height_pixels", "height",
)


def uncomment_all(text: str) -> str:
    """Enable every commented-out dataset entry the way a user would."""
    return "\n".join(
        "  " + match.group(1) if (match := COMMENTED_ENTRY_LINE.match(line)) else line
        for line in text.splitlines()
    ) + "\n"


@pytest.fixture
def dataset_config(monkeypatch, tmp_path):
    """`datasetprovider.config.config`, reading `config/config.yaml` from `tmp_path`."""
    (tmp_path / "config").mkdir()
    monkeypatch.chdir(tmp_path)

    import importlib

    import datasetprovider.config.config as config_module

    importlib.reload(config_module)
    return config_module


class TestAsShipped:
    def test_only_the_included_sample_is_active(self):
        datasets = yaml.safe_load(SHIPPED_CONFIG.read_text())["datasets"]
        assert list(datasets) == ["Croptimal-Potato-Sample"]

    def test_sample_images_are_in_the_repository(self):
        datasets = yaml.safe_load(SHIPPED_CONFIG.read_text())["datasets"]
        folder = DATASETPROVIDER / datasets["Croptimal-Potato-Sample"]["path"]
        assert len(sorted(folder.glob("*.jpg"))) == 9

    def test_download_link_is_in_the_file(self):
        assert "https://nhlstenden.data.surf.nl/s/K38kdMMtRT7bP8i" in SHIPPED_CONFIG.read_text()


class TestUncommented:
    def test_every_downloadable_dataset_becomes_an_entry(self):
        datasets = yaml.safe_load(uncomment_all(SHIPPED_CONFIG.read_text()))["datasets"]
        assert set(datasets) == set(DOWNLOADABLE) | {"Croptimal-Potato-Sample"}
        for name, (kind, path) in DOWNLOADABLE.items():
            assert datasets[name]["type"] == kind
            assert datasets[name]["path"] == path
            for field in CAMERA_FIELDS:
                assert float(datasets[name][field]) > 0, (name, field)

    def test_blurs_are_unchanged(self):
        before = yaml.safe_load(SHIPPED_CONFIG.read_text())["blurs"]
        after = yaml.safe_load(uncomment_all(SHIPPED_CONFIG.read_text()))["blurs"]
        assert before == after

    @pytest.mark.parametrize("name", sorted(DOWNLOADABLE))
    def test_entry_loads_in_the_dataset_provider_config(self, dataset_config, tmp_path, name):
        (tmp_path / "config" / "config.yaml").write_text(uncomment_all(SHIPPED_CONFIG.read_text()))
        config = dataset_config.Config(dataset=name)
        kind, path = DOWNLOADABLE[name]
        assert config.dataset.path == path
        assert config.dataset.creator in {"Croptimal", "Track32", "ABDrone"}

    def test_editing_in_the_app_keeps_the_comments(self, dataset_config, tmp_path):
        path = tmp_path / "config" / "config.yaml"
        path.write_text(uncomment_all(SHIPPED_CONFIG.read_text()))
        config = dataset_config.read_config_file(str(path))
        config["datasets"]["Track32-Lettuce"]["height"] = 3.0
        dataset_config.write_config_file(str(path), config)

        text = path.read_text()
        assert "Lettuce field filmed by Track32" in text
        assert "These are NOT merged" in text
        assert yaml.safe_load(text)["datasets"]["Track32-Lettuce"]["height"] == 3.0


@pytest.mark.parametrize("name", sorted(DOWNLOADABLE))
def test_downloaded_dataset_is_where_the_config_expects(name):
    """Skipped unless the dataset was downloaded; then its path must be right."""
    path = DATASETPROVIDER / DOWNLOADABLE[name][1]
    if not path.parent.exists():
        pytest.skip(f"{name} is not downloaded")
    assert path.exists(), f"{path} is missing; the zip layout may have changed"
    if path.is_dir():
        assert any(p.suffix.lower() in {".jpg", ".jpeg", ".png"} for p in Path(path).rglob("*"))

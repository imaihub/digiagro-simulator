"""
Unit tests for `datasetprovider.config.config.Config`.

Regression coverage for a fix in an earlier session: only `path` is actually
required for a dataset entry in `config/config.yaml`; every other field
(`creator`, `name`, `type`, and all camera/sensor parameters) must fall back
to a sane default instead of raising, so a new dataset can be added with a
single line.
"""

import pytest
import yaml

from elements.datatypes.data_type import DataType

pytestmark = pytest.mark.unit


@pytest.fixture
def dataset_config_module(monkeypatch, tmp_path):
    """
    Import `datasetprovider.config.config.Config`, with the working directory
    switched to a temp dir -- `Config` reads `config/config.yaml` relative to
    the current working directory rather than accepting a path, so tests
    must supply that file the same way.
    """
    (tmp_path / "config").mkdir()
    monkeypatch.chdir(tmp_path)

    import importlib

    import datasetprovider.config.config as config_module

    importlib.reload(config_module)
    return config_module


def write_config(tmp_path, datasets: dict) -> None:
    config_path = tmp_path / "config" / "config.yaml"
    config_path.write_text(yaml.safe_dump({"datasets": datasets}), encoding="utf-8")


class TestMinimalDatasetEntry:
    def test_path_only_entry_loads_successfully(self, dataset_config_module, tmp_path):
        write_config(tmp_path, {"My-Dataset": {"path": "some/path"}})

        config = dataset_config_module.Config(dataset="My-Dataset")

        assert config.dataset.path == "some/path"

    def test_missing_creator_defaults_to_unknown(self, dataset_config_module, tmp_path):
        write_config(tmp_path, {"My-Dataset": {"path": "some/path"}})

        config = dataset_config_module.Config(dataset="My-Dataset")

        assert config.dataset.creator == "Unknown"

    def test_missing_name_defaults_to_the_dataset_key(self, dataset_config_module, tmp_path):
        write_config(tmp_path, {"My-Dataset": {"path": "some/path"}})

        config = dataset_config_module.Config(dataset="My-Dataset")

        assert config.dataset.name == "My-Dataset"

    def test_missing_type_defaults_to_basic(self, dataset_config_module, tmp_path):
        write_config(tmp_path, {"My-Dataset": {"path": "some/path"}})

        config = dataset_config_module.Config(dataset="My-Dataset")

        assert config.dataset.data_type == DataType.BASIC

    def test_missing_camera_parameters_get_defaults(self, dataset_config_module, tmp_path):
        write_config(tmp_path, {"My-Dataset": {"path": "some/path"}})

        config = dataset_config_module.Config(dataset="My-Dataset")

        camera = config.dataset.camera_parameters
        assert camera.focal_length == 16
        assert camera.sensor_width_metric == 35
        assert camera.sensor_height_metric == 35
        assert camera.sensor_width_pixels == 4000
        assert camera.sensor_height_pixels == 4000
        assert camera.height == 1


class TestFullySpecifiedDatasetEntry:
    def test_explicit_values_are_used_instead_of_defaults(self, dataset_config_module, tmp_path):
        write_config(
            tmp_path,
            {
                "My-Dataset": {
                    "path": "some/path",
                    "creator": "My Organization",
                    "name": "My Dataset Display Name",
                    "type": "geotiff",
                    "fov": 60,
                    "focal_length": 21,
                    "sensor_width_metric": 24,
                    "sensor_height_metric": 24,
                    "sensor_width_pixels": 1920,
                    "sensor_height_pixels": 1080,
                    "height": 16,
                }
            },
        )

        config = dataset_config_module.Config(dataset="My-Dataset")

        assert config.dataset.creator == "My Organization"
        assert config.dataset.name == "My Dataset Display Name"
        assert config.dataset.data_type == DataType.GEOTIFF
        assert config.dataset.camera_parameters.focal_length == 21
        assert config.dataset.camera_parameters.height == 16


class TestMissingRequiredPath:
    def test_missing_path_raises_key_error(self, dataset_config_module, tmp_path):
        write_config(tmp_path, {"My-Dataset": {"creator": "Someone"}})

        with pytest.raises(KeyError, match="path"):
            dataset_config_module.Config(dataset="My-Dataset")


class TestUnknownDatasetKey:
    def test_unknown_dataset_key_raises_key_error(self, dataset_config_module, tmp_path):
        write_config(tmp_path, {"Some-Other-Dataset": {"path": "some/path"}})

        with pytest.raises(KeyError, match="My-Dataset"):
            dataset_config_module.Config(dataset="My-Dataset")

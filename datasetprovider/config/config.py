import os

import yaml
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

from elements.camera_parameters import CameraParameters
from elements.dataset_config import DatasetConfig


def read_config_file(path: str) -> dict:
    """Read a YAML config file, treating a missing or empty file as an empty config."""
    if not os.path.exists(path):
        return {}

    with open(path, "r") as file:
        return yaml.safe_load(file) or {}


def write_config_file(path: str, config: dict) -> None:
    """
    Write `config` to the YAML file at `path`, keeping the file's comments.

    config.yaml ships with commented-out entries for the datasets people can
    download; a plain `yaml.safe_dump` would delete those the first time a
    dataset is added, renamed or removed in the GUI. So the existing file is
    loaded with ruamel's round-trip loader and updated in place to match
    `config`: keys that are gone are removed, changed values replaced and new
    keys appended, and comments stay where they were.

    :param path: Config file to write (created if missing).
    :param config: The complete new configuration.
    """
    round_trip = YAML()
    round_trip.indent(mapping=2, sequence=4, offset=2)
    round_trip.width = 4096  # Never wrap long dataset paths.

    document = None
    if os.path.exists(path):
        with open(path, "r") as file:
            document = round_trip.load(file)
    if not isinstance(document, CommentedMap):
        document = CommentedMap()

    _sync_mapping(document, config)

    with open(ensure_config_dir(path), "w") as file:
        round_trip.dump(document, file)


def _sync_mapping(target: CommentedMap, source: dict) -> None:
    """Make `target` equal to `source`, editing it in place so its comments survive."""
    for key in list(target):
        if key not in source:
            del target[key]
    for index, (key, value) in enumerate(source.items()):
        if key not in target:
            # At its position in `source`, so a renamed dataset keeps its place.
            target.insert(index, key, value)
        elif isinstance(value, dict) and isinstance(target[key], CommentedMap):
            _sync_mapping(target[key], value)
        elif target[key] != value:
            target[key] = value


def ensure_config_dir(path: str) -> str:
    """Create the parent directory of `path` if needed and return `path` (for writing a config that may not exist yet)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    return path


class Config:
    """
    Load DatasetProvider configuration for one selected dataset.

    The configuration file defines all available datasets and their metadata,
    including path, creator, data type, and optional camera parameters. This
    class exposes the selected dataset as a `DatasetConfig` object.

    Only `path` is required. `creator`, `name`, and `type` fall back to sane
    defaults (`type` defaults to `"basic"`, i.e. a plain image/folder dataset,
    as opposed to `"geotiff"`), and every camera/sensor field already had a
    default before this docstring was written. This means a new dataset can be
    added to `config.yaml` with nothing more than:

        My-New-Dataset:
          path: Datasets/my_new_dataset

    The camera/sensor defaults (35mm sensor, 4000x4000px, 16mm focal length,
    16m height) don't correspond to any real camera -- for a `basic` dataset
    with no real-world ground sampling distance, they just define an arbitrary
    but internally-consistent zoom level, which is all a plain image dataset
    needs.
    """

    def __init__(self, dataset: str) -> None:
        """
        Load configuration for a dataset key.

        :param dataset: Dataset key as defined in `config/config.yaml`.
        :raises KeyError: If the dataset key is not present in the config file,
            or its entry has no `path` field.
        """
        self.INFO = read_config_file(os.path.join("config", "config.yaml"))

        datasets = self.INFO.get("datasets") or {}
        if dataset not in datasets:
            raise KeyError(f"Dataset '{dataset}' not found in config/config.yaml")

        dataset_cfg = datasets[dataset]

        if "path" not in dataset_cfg:
            raise KeyError(
                f"Dataset '{dataset}' in config/config.yaml is missing a "
                f"required 'path' field."
            )

        camera_parameters = CameraParameters(
            fov=dataset_cfg.get("fov", -1),
            focal_length=dataset_cfg.get("focal_length", 16),
            sensor_width_metric=dataset_cfg.get("sensor_width_metric", 35),
            sensor_height_metric=dataset_cfg.get("sensor_height_metric", 35),
            sensor_width_pixels=dataset_cfg.get("sensor_width_pixels", 4000),
            sensor_height_pixels=dataset_cfg.get("sensor_height_pixels", 4000),
            height=dataset_cfg.get("height", 1),
        )

        self.dataset = DatasetConfig(
            config_name=dataset,
            creator=dataset_cfg.get("creator", "Unknown"),
            name=dataset_cfg.get("name", dataset),
            path=dataset_cfg["path"],
            data_type=dataset_cfg.get("type", "basic"),
            camera_parameters=camera_parameters,
        )
import importlib
import math
import os.path
import queue
import threading
from typing import Callable, Iterator

import numpy as np
from numpy import ndarray
from rasterio.transform import xy
from rasterio.warp import transform

from config.config import Config, read_config_file, write_config_file
from datasetprovider.blurs.base import BaseBlur
from datasetprovider.core.loaders.base.dataset_loader import DatasetBuildCancelled
from datasetprovider.core.loaders.dataset_loaders.dataset_loader_image import DatasetLoaderImage
from datasetprovider.core.loaders.dataset_loaders.dataset_loader_tiff import DatasetLoaderTIFF
from datasetprovider.core.loaders.image_loaders.image_loader_image import ImageLoaderImage
from datasetprovider.core.loaders.image_loaders.image_loader_tiff import ImageLoaderTIFF

CAMERA_PARAM_FIELDS = (
    "fov",
    "focal_length",
    "sensor_width_metric",
    "sensor_height_metric",
    "sensor_width_pixels",
    "sensor_height_pixels",
    "height",
)

_CAMERA_PARAM_PAIRS = (
    ("sensor_width_pixels", "sensor_height_pixels"),
    ("sensor_width_metric", "sensor_height_metric"),
)


def validate_camera_parameter_groups(camera_params: dict) -> None:
    """Each pair in `_CAMERA_PARAM_PAIRS` must be given together or not at all."""
    for field_a, field_b in _CAMERA_PARAM_PAIRS:
        has_a, has_b = field_a in camera_params, field_b in camera_params
        if has_a != has_b:
            given, missing = (field_a, field_b) if has_a else (field_b, field_a)
            raise ValueError(
                f"'{given}' was given without '{missing}' -- these must be "
                f"specified together, or both left out to use the defaults."
            )


class Controller:
    """
    DatasetProvider controller.

    This class owns the active dataset configuration, dataset loader, image
    loader, and runtime blur settings. It exposes high-level operations used by
    the DatasetProvider service, such as loading a dataset, retrieving minimap
    data, cropping the current drone view, applying blur effects, and converting
    dataset coordinates.
    """
    template: object

    def __init__(self, minimap_save_scale: float = 0.1) -> None:
        """Initialize with no active dataset -- call `load_dataset` or `add_dataset`/`update_dataset` to activate one."""
        self.lock = threading.Lock()
        self.minimap_save_scale = minimap_save_scale
        self.image_loader = None
        self.dataset_loader = None
        self.config = None
        self.blur_config: dict = {}
        self.blurs: dict[str, BaseBlur] = {}
        self._load_blurs()

    def is_ready(self) -> bool:
        """
        Return whether a dataset is loaded and ready.

        :return: True when both dataset and image loaders are available.
        """
        return (
                self.dataset_loader is not None
                and self.image_loader is not None
                and self.dataset_loader.is_ready()
        )

    def _load_blurs(self) -> None:
        """
        (Re)build `self.blurs` from `config/config.yaml`'s `blurs:` section.

        Each entry's `handler` (a dotted `module.path.ClassName` string,
        resolved the same way Analyzer resolves a model's `handler:`) is
        imported and instantiated with its configured starting `amount`.
        Blurs are applied in the order they appear in the YAML file (dicts
        preserve insertion order).
        """
        full_config = self._read_config()

        self.blur_config = full_config.get("blurs") or {}
        self.blurs = {}

        for name, cfg in self.blur_config.items():
            module_path, _, class_name = cfg["handler"].rpartition(".")
            blur_class = getattr(importlib.import_module(module_path), class_name)
            self.blurs[name] = blur_class(amount=float(cfg.get("value", 0)))

    def _crop_padding(self) -> int:
        """Total extra source-crop margin needed by the currently active blurs."""
        return sum(blur.required_padding() for blur in self.blurs.values())

    def get_blur_options(self) -> list[dict]:
        """
        Return runtime-adjustable blur options.

        :return: One dict per configured blur: `{"parameter", "minimum",
            "maximum", "step", "value"}`, mirroring Analyzer's
            `ConfigLoader.get_options()`.
        """
        return [
            {
                "parameter": name,
                "minimum": float(cfg["minimum"]),
                "maximum": float(cfg["maximum"]),
                "step": float(cfg["step"]),
                "value": float(self.blurs[name].amount),
            }
            for name, cfg in self.blur_config.items()
        ]

    def set_blur_parameter(self, key: str, value: float) -> None:
        """
        Update one blur's `amount`.

        :param key: Blur name, as configured in `config.yaml`'s `blurs:` section.
        :param value: New amount.
        :raises KeyError: If `key` doesn't match a configured blur.
        :return: None.
        """
        if key not in self.blurs:
            raise KeyError(f"Unknown blur '{key}'.")

        self.blurs[key].amount = float(value)
        self.blur_config[key]["value"] = float(value)

    def get_minimap(self) -> tuple[np.ndarray, int, int]:
        """Return `(minimap image, dataset width, dataset height)` for the active dataset."""
        if isinstance(self.dataset_loader, DatasetLoaderImage):
            return self.dataset_loader.minimap, self.dataset_loader.bounds[0], self.dataset_loader.bounds[1]
        self.dataset_loader: DatasetLoaderTIFF
        return self.dataset_loader.minimap, self.dataset_loader.dataset.width, self.dataset_loader.dataset.height

    def get_dataset_options(self) -> list[str]:
        # Reads config.yaml directly (not self.config.INFO) so it works with no active dataset.
        return list((self._read_config().get("datasets") or {}).keys())

    def get_dataset_info(self) -> tuple[str, str, float, float, float, float, float, float, float, float, float]:
        """Return active dataset metadata and camera parameters for `GetDatasetInfoResponse`."""
        meters_per_pixel_x, meters_per_pixel_y = self._get_meters_per_pixel()
        return (
            self.config.dataset.name,
            self.config.dataset.creator,
            self.config.dataset.camera_parameters.fov,
            self.config.dataset.camera_parameters.focal_length,
            self.config.dataset.camera_parameters.sensor_width_metric,
            self.config.dataset.camera_parameters.sensor_height_metric,
            self.config.dataset.camera_parameters.sensor_width_pixels,
            self.config.dataset.camera_parameters.sensor_height_pixels,
            self.config.dataset.camera_parameters.height,
            meters_per_pixel_x,
            meters_per_pixel_y,
        )

    # Meters per degree of latitude on the WGS84 ellipsoid, to within ~0.1%
    # anywhere on Earth -- used to approximate real-world scale for the very
    # common case of a geographic (lon/lat) GeoTIFF, e.g. drone survey
    # exports in WGS84 (EPSG:4326) that were never reprojected to a metric
    # UTM zone.
    _METERS_PER_DEGREE_LATITUDE = 111_320.0

    def _get_meters_per_pixel(self) -> tuple[float, float]:
        """
        Return real-world meters represented by one dataset pixel, if known.

        Only available for a GeoTIFF dataset with a CRS. Handles both:
          - a projected/metric CRS (e.g. UTM): resolution is already meters.
          - a geographic CRS (e.g. WGS84/EPSG:4326, lon/lat in degrees): very
            common for drone survey exports, converted using the standard
            meters-per-degree approximation at the dataset's center latitude
            (longitude degrees shrink towards the poles by cos(latitude);
            latitude degrees are ~constant).

        A plain image-tile ("basic") dataset has no real-world scale at all.

        :return: `(meters_per_pixel_x, meters_per_pixel_y)`, or `(0.0, 0.0)`
            when not available.
        """
        if not isinstance(self.dataset_loader, DatasetLoaderTIFF):
            return 0.0, 0.0

        try:
            dataset = self.dataset_loader.dataset
            if dataset.crs is None:
                return 0.0, 0.0

            res_x, res_y = dataset.res

            if dataset.crs.is_projected:
                return float(res_x), float(res_y)

            if dataset.crs.is_geographic:
                bounds = dataset.bounds
                center_latitude_deg = (bounds.top + bounds.bottom) / 2
                longitude_scale = math.cos(math.radians(center_latitude_deg))

                meters_per_pixel_x = res_x * self._METERS_PER_DEGREE_LATITUDE * longitude_scale
                meters_per_pixel_y = res_y * self._METERS_PER_DEGREE_LATITUDE

                return float(meters_per_pixel_x), float(meters_per_pixel_y)

            return 0.0, 0.0
        except Exception:
            return 0.0, 0.0

    def load_dataset(self, dataset: str) -> None:
        """Load and activate a dataset by config key, replacing any currently active one."""
        self.config = Config(dataset=dataset)

        if os.path.splitext(self.config.dataset.path)[1] == ".tif":
            self.dataset_loader = DatasetLoaderTIFF(dataset=self.config.dataset, minimap_save_scale=self.minimap_save_scale)
            self.image_loader = ImageLoaderTIFF(dataset_loader=self.dataset_loader)
        else:
            self.dataset_loader = DatasetLoaderImage(dataset_config=self.config.dataset, minimap_save_scale=self.minimap_save_scale)
            self.image_loader = ImageLoaderImage(dataset_loader=self.dataset_loader)

    @staticmethod
    def _dataset_config_path() -> str:
        return os.path.join("config", "config.yaml")

    @classmethod
    def _read_config(cls) -> dict:
        """Read config.yaml, treating a missing or empty file as an empty config."""
        return read_config_file(cls._dataset_config_path())

    def add_dataset(
        self,
        key: str,
        path: str,
        creator: str,
        data_type: str,
        camera_params: dict | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict]:
        """
        Register, build, and verify a new dataset; doesn't switch to it. Raises if `key` exists.

        :param cancel_event: Set it to abort the build; the new entry is then removed again.
        """
        validate_camera_parameter_groups(camera_params or {})

        with self.lock:
            full_config, datasets = self._read_datasets_yaml()
            if key in datasets:
                raise ValueError(f"A dataset named '{key}' already exists.")
            previous_datasets = dict(datasets)
            self._write_dataset_entry(full_config, datasets, key, path, creator, data_type, camera_params)

        yield from self._verify_and_finalize_dataset(key, full_config, previous_datasets, cancel_event)

    def update_dataset(
        self,
        key: str,
        path: str,
        creator: str,
        data_type: str,
        camera_params: dict | None = None,
        new_key: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Iterator[dict]:
        """
        Edit a dataset's config entry, optionally renaming it to `new_key`.

        Rebuilds/re-verifies when `path` changed (blocked for the active
        dataset) or when the dataset's cache (minimap, and the memmap for
        image folders) is missing -- e.g. after deleting a broken minimap, so
        saving the entry again regenerates it. `camera_params` replaces the
        entry's camera fields entirely -- omitted ones fall back to defaults.

        :param cancel_event: Set it to abort a rebuild; the previous entry is then restored.
        """
        validate_camera_parameter_groups(camera_params or {})
        new_key = (new_key or "").strip() or key

        with self.lock:
            full_config, datasets = self._read_datasets_yaml()
            if key not in datasets:
                raise KeyError(f"Dataset '{key}' not found.")
            if new_key != key and new_key in datasets:
                raise ValueError(f"A dataset named '{new_key}' already exists.")

            previous_datasets = dict(datasets)
            path_changed = datasets[key].get("path") != path
            is_active = self.config is not None and self.config.dataset.config_name == key

            if path_changed and is_active:
                raise ValueError(
                    "Can't change the path of the currently active dataset. "
                    "Switch to a different one first, or only edit its "
                    "name/creator/type."
                )

            if new_key != key:
                # Rebuild the dict rather than pop+insert, so the renamed entry
                # keeps its position (and the dataset dropdown its order).
                renamed = {(new_key if name == key else name): entry for name, entry in datasets.items()}
                datasets.clear()
                datasets.update(renamed)
                if is_active:
                    self.config.dataset.config_name = new_key

            self._write_dataset_entry(full_config, datasets, new_key, path, creator, data_type, camera_params)

            if not path_changed and self._cache_exists(path):
                # No rebuild needed -- just the metadata changed.
                if self.config is not None:
                    self.config.INFO = full_config
                yield {"stage": "done", "current": 0, "total": 0, "done": True, "image_count": 0, "bound_width": 0, "bound_height": 0}
                return

        def undo_active_rename() -> None:
            if new_key != key and self.config is not None and self.config.dataset.config_name == new_key:
                self.config.dataset.config_name = key

        yield from self._verify_and_finalize_dataset(
            new_key, full_config, previous_datasets, cancel_event, on_rollback=undo_active_rename,
        )

    @staticmethod
    def _cache_exists(path: str) -> bool:
        """Whether the dataset at `path` (a `.tif` or an image folder) has its cache files built."""
        if os.path.splitext(path)[1] == ".tif":
            return DatasetLoaderTIFF.cache_exists(path)
        return DatasetLoaderImage.cache_exists(path)

    def _read_datasets_yaml(self) -> tuple[dict, dict]:
        """Read config.yaml. Caller must hold `self.lock`. Returns `(full_config, full_config["datasets"])`."""
        full_config = self._read_config()
        if not full_config.get("datasets"):
            full_config["datasets"] = {}
        datasets = full_config["datasets"]
        return full_config, datasets

    def _write_dataset_entry(
        self, full_config: dict, datasets: dict, key: str, path: str, creator: str, data_type: str, camera_params: dict | None = None
    ) -> None:
        """Set a dataset's config entry and persist the file. Caller must hold `self.lock`."""
        datasets[key] = {"path": path, "type": data_type, "creator": creator, **(camera_params or {})}
        self._write_config(full_config)

    def _write_config(self, full_config: dict) -> None:
        """Persist `full_config` to config.yaml. Caller must hold `self.lock`."""
        write_config_file(self._dataset_config_path(), full_config)

    def _verify_and_finalize_dataset(
        self,
        key: str,
        full_config: dict,
        previous_datasets: dict,
        cancel_event: threading.Event | None,
        on_rollback: Callable[[], None] | None = None,
    ) -> Iterator[dict]:
        """
        Build/verify `key`, streaming progress. On failure or cancellation,
        restore the `datasets:` section to `previous_datasets` (which undoes
        an add, an edit and a rename alike), call `on_rollback`, and raise.
        """
        progress_queue: queue.Queue = queue.Queue()
        result: dict = {}
        should_cancel = cancel_event.is_set if cancel_event is not None else None

        def build() -> None:
            try:
                dataset_config = Config(dataset=key).dataset

                if os.path.splitext(dataset_config.path)[1] == ".tif":
                    progress_queue.put(("opening GeoTIFF", 0, 0))

                    def on_minimap_progress(current: int, total: int) -> None:
                        progress_queue.put(("building minimap", current, total))

                    loader = DatasetLoaderTIFF(
                        dataset=dataset_config,
                        minimap_save_scale=self.minimap_save_scale,
                        progress_callback=on_minimap_progress,
                        should_cancel=should_cancel,
                    )
                    result["image_count"] = 1
                    result["bound_width"] = int(loader.dataset.width)
                    result["bound_height"] = int(loader.dataset.height)
                    loader.close()
                else:
                    def on_progress(current: int, total: int) -> None:
                        progress_queue.put(("building", current, total))

                    loader = DatasetLoaderImage(
                        dataset_config=dataset_config,
                        minimap_save_scale=self.minimap_save_scale,
                        progress_callback=on_progress,
                        should_cancel=should_cancel,
                    )
                    result["image_count"] = len(loader.files)
                    result["bound_width"] = int(loader.bounds[0])
                    result["bound_height"] = int(loader.bounds[1])

                result["success"] = True
            except DatasetBuildCancelled:
                result["success"] = False
                result["error"] = "Cancelled."
            except Exception as e:
                result["success"] = False
                result["error"] = str(e)
            finally:
                # Finalized here rather than after the streaming loop below: a
                # cancelled RPC stops consuming this generator, so code after
                # the loop would never run and the rollback would be skipped.
                finalize()
                progress_queue.put(None)  # Sentinel: build finished.

        def finalize() -> None:
            with self.lock:
                if not result.get("success"):
                    full_config["datasets"] = previous_datasets
                    self._write_config(full_config)
                    if on_rollback is not None:
                        on_rollback()

                # Refresh the in-memory view the active Config holds, so
                # `get_dataset_options()` reflects the change immediately
                # instead of only after the next dataset switch.
                if self.config is not None:
                    self.config.INFO = full_config

        thread = threading.Thread(target=build, daemon=True)
        thread.start()

        while True:
            item = progress_queue.get()
            if item is None:
                break
            stage, current, total = item
            yield {"stage": stage, "current": current, "total": total, "done": False}

        thread.join()

        if not result.get("success"):
            raise RuntimeError(result.get("error", "Unknown error while writing the dataset."))

        yield {
            "stage": "done",
            "current": 0,
            "total": 0,
            "done": True,
            "image_count": result.get("image_count", 0),
            "bound_width": result.get("bound_width", 0),
            "bound_height": result.get("bound_height", 0),
        }

    def remove_dataset(self, key: str) -> None:
        """Remove a dataset's config entry (source/cache files stay on disk). Raises if `key` is active."""
        config_path = self._dataset_config_path()

        with self.lock:
            full_config = self._read_config()

            datasets = full_config.get("datasets") or {}
            if key not in datasets:
                raise KeyError(f"Dataset '{key}' not found.")

            if self.config is not None and self.config.dataset.config_name == key:
                raise ValueError(
                    "Can't remove the currently active dataset. Switch to a different one first."
                )

            del datasets[key]

            write_config_file(config_path, full_config)

            if self.config is not None:
                self.config.INFO = full_config

    def get_dataset_details(self, key: str) -> dict:
        """Return {"path", "creator", "data_type", "camera_params"}; camera_params only has fields set on the entry."""
        datasets = self._read_config().get("datasets") or {}
        if key not in datasets:
            raise KeyError(f"Dataset '{key}' not found.")

        entry = datasets[key]
        return {
            "path": entry.get("path", ""),
            "creator": entry.get("creator", "Unknown"),
            "data_type": entry.get("type", "basic"),
            "camera_params": {field: entry[field] for field in CAMERA_PARAM_FIELDS if field in entry},
        }

    def get_image(self, current_x: float, current_y: float, pixel_width: int, pixel_height: int) -> np.ndarray:
        """Crop the raw dataset view around `(current_x, current_y)`, padded for any active blur that needs it."""
        padding = self._crop_padding()
        image = self.image_loader.crop_image(
            current_x=current_x,
            current_y=current_y,
            res_x=int(pixel_width + padding),
            res_y=int(pixel_height + padding),
        )
        return image

    def get_processed_image(self, image: np.ndarray, current_x: float, current_y: float, pixel_width: int, pixel_height: int, velocity_x: float, velocity_y: float, velocity_z: float) -> ndarray:
        """
        Apply every active blur effect (in config order) to `image`, the crop `get_image` already returned.

        `image` only needs re-cropping down to the exact requested viewport
        here when no active blur asked for extra padding (`get_image` already
        returned it at the exact target size in that case, so this is a no-op).

        :return: Processed image, trimmed back to the requested viewport
            after any padding the active blurs (e.g. shake) needed.
        """
        if self._crop_padding() == 0:
            image = self.image_loader.crop_image(current_x=current_x, current_y=current_y, res_x=pixel_width, res_y=pixel_height)

        for blur in self.blurs.values():
            if blur.amount > 0:
                image = blur.apply(image=image, velocity_x=velocity_x, velocity_y=velocity_y, velocity_z=velocity_z)

        return self._trim_padding(image, pixel_width, pixel_height)

    @staticmethod
    def _trim_padding(image: np.ndarray, pixel_width: int, pixel_height: int) -> np.ndarray:
        """
        Center-crop a padded, processed crop back to the requested viewport.

        The padding only exists so effects like shake have real pixels to
        shift in; left in, it shows as black edges and zooms the view out.
        Near the dataset border the crop can come back smaller than padded,
        so this never crops below what is there.
        """
        h, w = image.shape[:2]
        target_w, target_h = min(int(pixel_width), w), min(int(pixel_height), h)
        if (w, h) == (target_w, target_h):
            return image
        x0, y0 = (w - target_w) // 2, (h - target_h) // 2
        return image[y0:y0 + target_h, x0:x0 + target_w]

    def get_coordinates(self, x: int, y: int) -> tuple[str, str]:
        """
        Convert dataset pixel coordinates to display coordinates.

        For GeoTIFF datasets, pixel coordinates are transformed to EPSG:4326
        longitude/latitude. For image-grid datasets, raw pixel coordinates are
        returned as strings.

        :param x: Dataset X pixel coordinate.
        :param y: Dataset Y pixel coordinate.
        :return: Tuple `(longitude, latitude)` as display strings.
        """
        if isinstance(self.dataset_loader, DatasetLoaderTIFF):
            world_x, world_y = xy(self.dataset_loader.dataset.transform, y, x)
            lon, lat = transform(
                self.dataset_loader.dataset.crs,
                "EPSG:4326",
                [world_x],
                [world_y],
            )

            ns = "N" if lat[0] >= 0 else "S"
            ew = "E" if lon[0] >= 0 else "W"

            longitude = f"{abs(lon[0])} deg {ew}"
            latitude = f"{abs(lat[0])} deg {ns}"

            return longitude, latitude

        return str(x), str(y)
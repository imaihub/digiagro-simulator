import os
from abc import ABC, abstractmethod
from typing import Any, Callable

import cv2
import numpy as np

from elements.dataset_config import DatasetConfig


ProgressCallback = Callable[[int, int], None]
CancelCheck = Callable[[], bool]


class DatasetBuildCancelled(Exception):
    """Raised by a loader when its cache build is cancelled via `should_cancel`."""


def temp_path_for(path: str) -> str:
    """
    Return the in-progress path a cache file is built at before being moved
    into place. Keeps the extension, since `cv2.imwrite` picks the format from it.
    """
    root, ext = os.path.splitext(path)
    return f"{root}.partial{ext}"


def write_image_atomically(path: str, image: np.ndarray) -> None:
    """
    Write `image` to `path` via a temporary file and an atomic rename.

    An interrupted write (crash, kill, cancelled build) then leaves at most a
    stray `.partial` file, never a truncated file at `path` that later loads
    would mistake for a finished cache.
    """
    partial = temp_path_for(path)
    if not cv2.imwrite(partial, image):
        raise RuntimeError(f"Failed to write {partial}")
    os.replace(partial, path)


def remove_if_exists(*paths: str) -> None:
    """Delete each of `paths` that exists."""
    for path in paths:
        if os.path.exists(path):
            os.remove(path)


class BaseDatasetLoader(ABC):
    """
    Abstract base class for DatasetProvider dataset loaders.

    Dataset loaders are responsible for opening or preparing a dataset source,
    creating/loading a minimap representation, exposing dataset bounds, and
    cleaning up any underlying resources.

    Concrete implementations may load datasets from tiled image folders,
    GeoTIFF files, memory-mapped arrays, or other large image sources.
    """

    def __init__(self, dataset_config: DatasetConfig, minimap_save_scale: float) -> None:
        """
        Initialize the dataset loader.

        :param dataset_config: Dataset configuration containing path, name,
            creator, type, and camera metadata.
        :param minimap_save_scale: Scale factor used when creating minimaps.
        """
        self.dataset_config = dataset_config
        self.minimap_save_scale = minimap_save_scale

        self.dataset: Any | None = None
        self.minimap: np.ndarray | None = None
        self.bounds: tuple[int, int] | Any | None = None

    @abstractmethod
    def is_ready(self) -> bool:
        """
        Return whether the dataset loader is ready for use.

        :return: True when the dataset and minimap are available.
        """
        pass

    @abstractmethod
    def compute_bounds(self) -> Any:
        """
        Compute or return dataset bounds.

        Implementations may return pixel bounds, raster bounds, or another
        dataset-specific bounds object.

        :return: Dataset bounds.
        """
        pass

    @abstractmethod
    def close(self) -> None:
        """Release dataset resources."""
        pass
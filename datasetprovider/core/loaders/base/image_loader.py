from abc import ABC, abstractmethod

import numpy as np

from datasetprovider.core.loaders.base.dataset_loader import BaseDatasetLoader


class BaseImageLoader(ABC):
    """
    Abstract base class for DatasetProvider image croppers.

    Image loaders receive an initialized dataset loader and extract a viewport
    around the current drone position. The returned image is used as the current
    simulated camera view.
    """

    def __init__(self, dataset_loader: BaseDatasetLoader) -> None:
        """
        Initialize the image loader.

        :param dataset_loader: Dataset loader used as the image source.
        """
        self.dataset_loader = dataset_loader

    @abstractmethod
    def crop_image(
        self,
        current_x: float,
        current_y: float,
        res_x: int,
        res_y: int,
        *args,
        **kwargs,
    ) -> np.ndarray:
        """
        Crop the current drone view from the dataset.

        :param current_x: Current X coordinate of the drone.
        :param current_y: Current Y coordinate of the drone.
        :param res_x: Width of the requested view in pixels.
        :param res_y: Height of the requested view in pixels.
        :param args: Optional implementation-specific arguments.
        :param kwargs: Optional implementation-specific keyword arguments.
        :return: Cropped image as a NumPy array.
        """
        pass

    @abstractmethod
    def calculate_border_coordinates(
        self,
        current_x: float,
        current_y: float,
        res_x: int,
        res_y: int,
    ) -> tuple[int, int, int, int]:
        """
        Calculate crop/window coordinates for the current drone view.

        :param current_x: Current X coordinate of the drone.
        :param current_y: Current Y coordinate of the drone.
        :param res_x: Width of the requested view in pixels.
        :param res_y: Height of the requested view in pixels.
        :return: Coordinates `(x_start, y_start, x_end, y_end)`.
        """
        pass
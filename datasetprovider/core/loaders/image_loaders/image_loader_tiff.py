import numpy as np
from rasterio.windows import Window

from datasetprovider.core.loaders.base.image_loader import BaseImageLoader
from datasetprovider.core.loaders.dataset_loaders.dataset_loader_tiff import DatasetLoaderTIFF
from elements.utils.logger import Logger
from elements.utils.timer import Timer


class ImageLoaderTIFF(BaseImageLoader):
    """
    Crop view images from a TIFF/GeoTIFF dataset.

    The loader receives an initialized TIFF dataset loader and extracts a
    rectangular raster window around the current drone position. The crop is
    returned as a NumPy array and can optionally be converted from the first
    three raster bands into an RGB image.

    This class is intended for large raster datasets where loading the entire
    image into memory would be impractical.
    """

    def __init__(self, dataset_loader: DatasetLoaderTIFF) -> None:
        """
        Initialize the TIFF image loader.

        :param dataset_loader: Dataset loader containing an open rasterio
            dataset reader.
        """
        super().__init__(dataset_loader=dataset_loader)

        self.logger = Logger.setup_logger()

    def crop_image(
            self,
            current_x: float,
            current_y: float,
            res_x: int,
            res_y: int,
            rgb: bool = True,
            **args
    ) -> np.ndarray:
        """
        Crop the current drone view from the TIFF dataset.

        The crop is centered around `(current_x, current_y)` and has the
        requested pixel dimensions `(res_x, res_y)`. Coordinates are clamped to
        the dataset bounds before reading.

        When `rgb=True`, the first three raster bands are stacked into an RGB
        image. If the dataset does not contain at least three readable bands, the
        method falls back to reading only the first band.

        :param current_x: Current X coordinate of the drone in raster pixels.
        :param current_y: Current Y coordinate of the drone in raster pixels.
        :param res_x: Width of the requested view in pixels.
        :param res_y: Height of the requested view in pixels.
        :param rgb: Whether to read and stack the first three bands as RGB.
        :return: Cropped raster image as a NumPy array.
        """
        with Timer(name="Cropping TIFF image", print_time=False):
            x_start, y_start, x_end, y_end = self.calculate_border_coordinates(
                current_x=current_x,
                current_y=current_y,
                res_x=res_x,
                res_y=res_y,
            )

            width = max(1, int(x_end - x_start))
            height = max(1, int(y_end - y_start))

            window = Window(
                col_off=x_start,
                row_off=y_start,
                width=width,
                height=height,
            )

            if rgb:
                try:
                    r = self.dataset_loader.dataset.read(1, window=window)
                    g = self.dataset_loader.dataset.read(2, window=window)
                    b = self.dataset_loader.dataset.read(3, window=window)
                    return np.dstack((r, g, b))
                except Exception:
                    self.logger.exception(
                        "Failed to read TIFF as RGB. Falling back to first band.",
                        exc_info=True,
                    )

            return self.dataset_loader.dataset.read(1, window=window)

    def calculate_border_coordinates(
            self,
            current_x: float,
            current_y: float,
            res_x: int,
            res_y: int,
    ) -> tuple[int, int, int, int]:
        """
        Calculate clamped raster window borders for the current drone view.

        :param current_x: Current X coordinate of the drone in raster pixels.
        :param current_y: Current Y coordinate of the drone in raster pixels.
        :param res_x: Width of the requested view in pixels.
        :param res_y: Height of the requested view in pixels.
        :return: Window coordinates `(x_start, y_start, x_end, y_end)`.
        """
        dataset = self.dataset_loader.dataset

        x_start = int(current_x - res_x / 2)
        y_start = int(current_y - res_y / 2)
        x_end = int(current_x + res_x / 2)
        y_end = int(current_y + res_y / 2)

        x_start = max(0, min(x_start, dataset.width))
        x_end = max(0, min(x_end, dataset.width))
        y_start = max(0, min(y_start, dataset.height))
        y_end = max(0, min(y_end, dataset.height))

        return x_start, y_start, x_end, y_end

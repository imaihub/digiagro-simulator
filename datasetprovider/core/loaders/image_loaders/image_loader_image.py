import numpy as np

from datasetprovider.core.loaders.dataset_loaders.dataset_loader_image import DatasetLoaderImage
from elements.utils.logger import Logger
from elements.utils.timer import Timer


class ImageLoaderImage:
    """
    Crop view images from an image-grid dataset.

    The dataset loader exposes the complete generated memmap dataset as one
    large image. This loader extracts the current viewport around the simulated
    drone position.
    """
    def __init__(
        self,
        dataset_loader: DatasetLoaderImage,
    ) -> None:
        self.logger = Logger.setup_logger()
        self.dataset_loader = dataset_loader
        self.width_img, self.height_img = (self.dataset_loader.width_img, self.dataset_loader.height_img)

    def crop_image(self, current_x: float, current_y: float, res_x: int, res_y: int) -> np.ndarray:
        """
        Main function stitching images into one.

        :param current_x: Current x coordinate of the drone
        :param current_y: Current y coordinate of the drone
        :param res_x: Current x view span of the drone
        :param res_y: Current y view span of the drone

        :return: Full dataset as one stitched image
        """
        # self.logger.info(f"Cropping image with parameters:\n current_x: {current_x}\ncurrent_y: {current_y}\nres_x: {res_x}\nres_y: {res_y}")

        with Timer(name="Cropping image", print_time=False):
            # Calculate the top-left and bottom-right coordinates of the screen view
            x_start, y_start, x_end, y_end = self.calculate_border_coordinates(current_x=current_x, current_y=current_y, res_x=res_x, res_y=res_y)

            final_image = self.dataset_loader.dataset[y_start:y_end, x_start:x_end, :]
            return final_image

    def calculate_border_coordinates(
            self,
            current_x: float,
            current_y: float,
            res_x: int,
            res_y: int,
    ) -> tuple[int, int, int, int]:
        """
        Calculate clamped crop borders for the current drone view.

        :param current_x: Current X coordinate of the drone.
        :param current_y: Current Y coordinate of the drone.
        :param res_x: Width of the requested view in pixels.
        :param res_y: Height of the requested view in pixels.
        :return: Crop coordinates `(x_start, y_start, x_end, y_end)`.
        """
        dataset_height, dataset_width = self.dataset_loader.dataset.shape[:2]

        x_start = int(current_x - res_x / 2)
        y_start = int(current_y - res_y / 2)
        x_end = int(current_x + res_x / 2)
        y_end = int(current_y + res_y / 2)

        x_start = max(0, min(x_start, dataset_width))
        x_end = max(0, min(x_end, dataset_width))
        y_start = max(0, min(y_start, dataset_height))
        y_end = max(0, min(y_end, dataset_height))

        return x_start, y_start, x_end, y_end
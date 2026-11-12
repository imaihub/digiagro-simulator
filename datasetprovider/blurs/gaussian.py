import cv2
import numpy as np

from datasetprovider.blurs.base import BaseBlur


class GaussianBlur(BaseBlur):
    """
    Gaussian blur effect.

    `amount` is the Gaussian kernel size. OpenCV requires the kernel size to
    be positive and odd, so even values are rounded up to the next odd value.
    """

    def apply(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """
        Apply Gaussian blur to an image.

        :param image: Input image.
        :param kwargs: Ignored. Present for compatibility with `BaseBlur`.
        :return: Blurred image, or the original image when disabled.
        """
        if self.amount <= 0:
            return image

        kernel_size = int(round(self.amount))
        kernel_size = max(1, kernel_size)
        if kernel_size % 2 == 0:
            kernel_size += 1

        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
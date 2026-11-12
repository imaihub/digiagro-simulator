import cv2
import numpy as np

from datasetprovider.blurs.base import BaseBlur


class MotionBlur(BaseBlur):
    """
    Directional motion blur effect.

    `amount` is the length of the motion blur kernel. The blur kernel is
    aligned with the current XY velocity direction. Z velocity can optionally
    increase the blur intensity slightly.
    """

    def apply(
        self,
        image: np.ndarray,
        velocity_x: float = 1.0,
        velocity_y: float = 0.0,
        velocity_z: float = 0.0,
        **kwargs,
    ) -> np.ndarray:
        """
        Apply directional motion blur.

        :param image: Input image.
        :param velocity_x: X velocity used to determine blur direction.
        :param velocity_y: Y velocity used to determine blur direction.
        :param velocity_z: Z velocity used to slightly scale blur intensity.
        :param kwargs: Ignored. Present for compatibility with `BaseBlur`.
        :return: Motion-blurred image, or the original image when disabled.
        """
        if self.amount <= 0:
            return image

        direction = np.array([velocity_x, velocity_y], dtype=np.float32)
        norm = np.linalg.norm(direction)

        if norm == 0:
            return image.copy()

        direction /= norm

        k = max(1, int(self.amount))
        if k % 2 == 0:
            k += 1

        kernel = np.zeros((k, k), dtype=np.float32)
        center = k // 2

        for i in range(k):
            x = int(center + direction[0] * (i - center))
            y = int(center + direction[1] * (i - center))

            if 0 <= x < k and 0 <= y < k:
                kernel[y, x] = 1

        kernel_sum = kernel.sum()
        if kernel_sum == 0:
            return image.copy()

        kernel /= kernel_sum

        scale = 1.0 + abs(velocity_z) * 0.1
        return cv2.filter2D(image, -1, kernel * scale)
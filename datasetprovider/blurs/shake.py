import random

import numpy as np

from datasetprovider.blurs.base import BaseBlur


class ShakeBlur(BaseBlur):
    """
    Random image translation effect used to simulate camera shake.

    `amount` is the maximum absolute shift in pixels. The effect shifts the
    image by a random number of pixels in X and Y. Pixels shifted outside the
    image are discarded and newly exposed pixels are filled with zero -- to
    avoid that, callers should over-crop the source image by
    `required_padding()` before calling `apply`.
    """

    def required_padding(self) -> int:
        """
        Extra source-crop margin needed so a random +/-`amount` shift never
        exposes zero-filled edges within the originally requested viewport.

        :return: `2 * amount` pixels, or 0 when disabled.
        """
        return int(max(0, self.amount) * 2)

    def apply(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """
        Apply random camera shake to an image.

        :param image: Input image.
        :param kwargs: Ignored. Present for compatibility with `BaseBlur`.
        :return: Shifted image.
        """
        max_amplitude = int(max(0, self.amount))
        if max_amplitude <= 0:
            return image

        dx = random.randint(-max_amplitude, max_amplitude)
        dy = random.randint(-max_amplitude, max_amplitude)

        h, w = image.shape[:2]
        shifted = np.zeros_like(image)

        x_start_src = max(0, -dx)
        x_end_src = min(w, w - dx)
        y_start_src = max(0, -dy)
        y_end_src = min(h, h - dy)

        x_start_dst = max(0, dx)
        x_end_dst = min(w, w + dx)
        y_start_dst = max(0, dy)
        y_end_dst = min(h, h + dy)

        shifted[y_start_dst:y_end_dst, x_start_dst:x_end_dst] = image[
            y_start_src:y_end_src,
            x_start_src:x_end_src,
        ]

        return shifted
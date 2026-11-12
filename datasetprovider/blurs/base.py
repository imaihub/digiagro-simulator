from abc import ABC, abstractmethod

import numpy as np


class BaseBlur(ABC):
    """
    Abstract base class for image blur/postprocessing effects.

    Blur classes receive an image as a NumPy array and return the processed
    image. Implementations may use additional keyword arguments when needed,
    for example velocity values for motion blur.

    A concrete blur is a single runtime-adjustable effect, controlled by one
    `amount` (its strength/intensity, whatever that means for the effect --
    kernel size, pixel offset, etc.). `amount <= 0` must disable the effect
    (`apply` returns the image unchanged). This one-attribute contract, plus
    `datasetprovider/config/config.yaml`'s `blurs:` section (name, handler
    class, and `amount` range), is what makes a new blur effect "dynamically
    addable": write a `BaseBlur` subclass, add one config entry, and it's
    picked up end-to-end (backend pipeline, RPC surface, GUI slider) with no
    other code changes -- see `datasetprovider/README.md`.
    """

    def __init__(self, amount: float = 0):
        """
        Initialize the blur effect.

        :param amount: Initial strength/intensity. `<= 0` disables the effect.
        """
        self.amount = float(amount)

    @abstractmethod
    def apply(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """
        Apply the blur effect to an image.

        :param image: Input image as a NumPy array.
        :param kwargs: Optional effect-specific parameters.
        :return: Processed image.
        """
        pass

    def required_padding(self) -> int:
        """
        Extra source-crop margin (in pixels) this effect needs to avoid empty
        edges after processing, at the current `amount`.

        The default is 0 (most effects, like Gaussian/motion blur, don't grow
        or shift the image beyond its own bounds). An effect that does --
        `ShakeBlur`'s translation being the current example -- overrides this.

        :return: Extra pixels of source crop margin needed on top of the
            requested viewport size.
        """
        return 0

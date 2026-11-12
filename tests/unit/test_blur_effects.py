"""
Unit tests for `datasetprovider/blurs/` -- the `BaseBlur` contract
(`amount` disables at <= 0, `required_padding`) each concrete effect must
follow for the "dynamically addable blurs" design (see
`datasetprovider/blurs/base.py` and `datasetprovider/README.md`'s
"Blur Effects" section) to work: a new effect only needs to honor this
contract to be picked up end-to-end with no other code changes.
"""

import numpy as np
import pytest

from tests.conftest import use_component_sys_path

use_component_sys_path("datasetprovider")

from datasetprovider.blurs.gaussian import GaussianBlur  # noqa: E402
from datasetprovider.blurs.motion import MotionBlur  # noqa: E402
from datasetprovider.blurs.shake import ShakeBlur  # noqa: E402

pytestmark = pytest.mark.unit


def make_image() -> np.ndarray:
    rng = np.random.default_rng(seed=0)
    return rng.integers(0, 255, size=(40, 40, 3), dtype=np.uint8)


class TestGaussianBlur:
    def test_disabled_at_zero_amount_returns_image_unchanged(self):
        image = make_image()
        blur = GaussianBlur(amount=0)
        assert np.array_equal(blur.apply(image=image), image)

    def test_positive_amount_changes_the_image(self):
        image = make_image()
        blur = GaussianBlur(amount=5)
        assert not np.array_equal(blur.apply(image=image), image)

    def test_even_amount_still_produces_a_same_shaped_image(self):
        # OpenCV requires an odd kernel size -- GaussianBlur must round up
        # internally rather than erroring on an even `amount`.
        image = make_image()
        blur = GaussianBlur(amount=4)
        result = blur.apply(image=image)
        assert result.shape == image.shape

    def test_required_padding_defaults_to_zero(self):
        assert GaussianBlur(amount=10).required_padding() == 0


class TestMotionBlur:
    def test_disabled_at_zero_amount_returns_image_unchanged(self):
        image = make_image()
        blur = MotionBlur(amount=0)
        assert np.array_equal(blur.apply(image=image, velocity_x=1, velocity_y=0, velocity_z=0), image)

    def test_positive_amount_with_velocity_changes_the_image(self):
        image = make_image()
        blur = MotionBlur(amount=5)
        result = blur.apply(image=image, velocity_x=1, velocity_y=0, velocity_z=0)
        assert not np.array_equal(result, image)

    def test_zero_velocity_returns_a_copy_not_the_same_object(self):
        image = make_image()
        blur = MotionBlur(amount=5)
        result = blur.apply(image=image, velocity_x=0, velocity_y=0, velocity_z=0)
        assert np.array_equal(result, image)
        assert result is not image


class TestShakeBlur:
    def test_disabled_at_zero_amount_returns_image_unchanged(self):
        image = make_image()
        blur = ShakeBlur(amount=0)
        assert np.array_equal(blur.apply(image=image), image)
        assert blur.required_padding() == 0

    def test_required_padding_is_twice_the_amount(self):
        blur = ShakeBlur(amount=7)
        assert blur.required_padding() == 14

    def test_positive_amount_keeps_image_shape(self):
        image = make_image()
        blur = ShakeBlur(amount=5)
        result = blur.apply(image=image)
        assert result.shape == image.shape

"""
Does the display resolution (e.g. a 4K screen) change the simulated camera
image or its effects? It must not: DatasetProvider applies the blur effects to
the dataset crop, normalizes the result to the camera's *sensor* resolution,
and only then scales that frame to the requested display size, so the display
size can only change how many pixels the same picture is shown with.

These tests call DatasetProvider's real `GetImageBytes` handler for the same
camera view at several display sizes, with every effect switched on, and
check that:

- the sensor-resolution frame (what "save image" writes, and what batch
  analysis runs on) is identical, pixel for pixel, at every display size;
- the displayed frame keeps the sensor's aspect ratio instead of being
  stretched to the display's 16:9;
- each displayed frame is nothing but that sensor frame rescaled, so every
  effect looks equally strong at 720p, 1080p and 4K;
- the effects are actually visible in that picture (so the comparison above
  isn't trivially passing on unblurred images).
"""

import random
from unittest.mock import MagicMock

import cv2
import numpy as np
import pytest

from tests.conftest import use_component_sys_path

use_component_sys_path("datasetprovider")

import datasetprovider.server as datasetprovider_server  # noqa: E402
from datasetprovider.controller import Controller  # noqa: E402
from datasetprovider.proto.datasetprovider_pb2 import GetImageRequest  # noqa: E402

pytestmark = pytest.mark.unit

# A 3000x2000 px (3:2) sensor looking at a 3000x2000 dataset-pixel patch, so
# the frame has real pixel-level detail at every display size (a heavily
# upscaled crop would be too smooth to tell whether extra blur crept in).
SENSOR = (3000, 2000)
CROP = dict(x_start=500, y_start=1000, x_end=3500, y_end=3000)
CENTER = dict(current_x=2000, current_y=2000)
DISPLAYS = {"720p": (1280, 720), "1080p": (1920, 1080), "4k": (3840, 2160)}
EFFECTS = {"motion_blur": 8, "gaussian_blur": 3, "shake": 4}
# Measured ~0.08 (JPEG noise); one extra blur at display resolution gives 0.9-2.7.
LUMA_TOLERANCE = 0.5


@pytest.fixture
def provider(tmp_path, monkeypatch):
    """A DatasetProvider serving a 2x2 grid of textured 2000x2000 tiles, with blur effects configured."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config").mkdir()
    images = tmp_path / "images"
    images.mkdir()

    rng = np.random.default_rng(0)
    for index in range(4):
        # Fine texture plus some larger shapes: blur is clearly measurable on it.
        noise = rng.integers(0, 256, (2000, 2000, 3), dtype=np.uint8)
        tile = cv2.GaussianBlur(noise, (0, 0), 1.5)  # Fine, crop-like texture rather than per-pixel noise.
        cv2.circle(tile, (1000, 1000), 400, (40, 160, 40), -1)
        cv2.imwrite(str(images / f"tile_{index}.png"), tile)

    (tmp_path / "config" / "config.yaml").write_text(
        f"""
datasets:
  grid:
    path: {images}
    type: basic
blurs:
  motion_blur: {{handler: datasetprovider.blurs.motion.MotionBlur, minimum: 0, maximum: 128, step: 1, value: 0}}
  gaussian_blur: {{handler: datasetprovider.blurs.gaussian.GaussianBlur, minimum: 0, maximum: 129, step: 3, value: 0}}
  shake: {{handler: datasetprovider.blurs.shake.ShakeBlur, minimum: 0, maximum: 10, step: 1, value: 0}}
""",
        encoding="utf-8",
    )

    controller = Controller(minimap_save_scale=0.5)
    controller.load_dataset("grid")
    monkeypatch.setattr(datasetprovider_server, "controller", controller)
    monkeypatch.setattr(datasetprovider_server, "jpeg_quality", 100)
    return controller, datasetprovider_server.DatasetProviderServicer()


def _set_effects(controller: Controller, enabled: bool) -> None:
    for name, amount in EFFECTS.items():
        controller.set_blur_parameter(name, amount if enabled else 0)


def _view(provider, display: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Request the view at `display` size; returns `(displayed frame, sensor-resolution frame)`."""
    _controller, servicer = provider
    random.seed(1234)  # Shake picks a random offset; same offset for every request.
    response = servicer.GetImageBytes(
        GetImageRequest(
            **CENTER, **CROP,
            pixel_width=SENSOR[0], pixel_height=SENSOR[1],
            velocity_x=300, velocity_y=0, velocity_z=0,
            resize_width=display[0], resize_height=display[1],
        ),
        MagicMock(),
    )
    displayed = cv2.imdecode(np.frombuffer(response.image_data, np.uint8), cv2.IMREAD_COLOR)
    return displayed, servicer.last_processed_image.copy()


def _common_size(image: np.ndarray, width: int = 1280) -> np.ndarray:
    height = round(width * image.shape[0] / image.shape[1])
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA).astype(np.float32)


class TestDisplayResolutionDoesNotChangeTheCamera:
    def test_sensor_frame_is_identical_at_every_display_size(self, provider):
        _set_effects(provider[0], enabled=True)
        frames = {name: _view(provider, size)[1] for name, size in DISPLAYS.items()}

        assert frames["720p"].shape[:2] == (SENSOR[1], SENSOR[0])
        assert np.array_equal(frames["720p"], frames["1080p"])
        assert np.array_equal(frames["1080p"], frames["4k"])

    @pytest.mark.parametrize("display", DISPLAYS.values(), ids=DISPLAYS.keys())
    def test_displayed_frame_keeps_the_sensor_aspect_ratio(self, provider, display):
        _set_effects(provider[0], enabled=True)

        displayed, _ = _view(provider, display)

        height, width = displayed.shape[:2]
        assert width == max(display)  # Long side fitted to the display.
        assert width / height == pytest.approx(SENSOR[0] / SENSOR[1], rel=0.01)

    @pytest.mark.parametrize("display", DISPLAYS.values(), ids=DISPLAYS.keys())
    def test_displayed_frame_is_only_the_sensor_frame_rescaled(self, provider, display):
        # The sensor frame is the same at every display size (test above), so
        # if each displayed frame is nothing but that frame rescaled, every
        # effect looks equally strong at 720p, 1080p and 4K. An effect applied
        # at display resolution instead would show up as a difference here.
        _set_effects(provider[0], enabled=True)

        displayed, sensor_frame = _view(provider, display)
        height, width = displayed.shape[:2]
        interpolation = cv2.INTER_AREA if width < sensor_frame.shape[1] else cv2.INTER_LINEAR
        expected = cv2.cvtColor(cv2.resize(sensor_frame, (width, height), interpolation=interpolation), cv2.COLOR_RGB2BGR)

        # Compared in brightness only: JPEG keeps luma almost exactly but
        # subsamples colour, which alone would add ~2 levels on fine texture.
        luma = lambda image: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        difference = np.abs(luma(displayed) - luma(expected)).mean()
        assert difference < LUMA_TOLERANCE, f"displayed frame differs from the rescaled sensor frame by {difference:.2f} grey levels"

    def test_effects_are_actually_visible(self, provider):
        controller = provider[0]
        _set_effects(controller, enabled=False)
        sharp = _common_size(_view(provider, DISPLAYS["4k"])[0])
        _set_effects(controller, enabled=True)
        blurred = _common_size(_view(provider, DISPLAYS["4k"])[0])

        # Far above the ~0.08 JPEG noise floor measured above.
        assert np.abs(blurred - sharp).mean() > 3


class TestShake:
    def test_shake_shows_no_black_edges_and_keeps_the_view(self, provider):
        # Shake over-crops the dataset so its random shift has real pixels to
        # move in. That padding must be trimmed off again afterwards: left in,
        # it showed as black edges and zoomed the view out by the padding.
        controller = provider[0]
        _set_effects(controller, enabled=False)
        _, still = _view(provider, DISPLAYS["1080p"])
        controller.set_blur_parameter("shake", 10)
        _, shaken = _view(provider, DISPLAYS["1080p"])

        assert shaken.shape == still.shape
        border = np.concatenate([shaken[0], shaken[-1], shaken[:, 0], shaken[:, -1]])
        assert not np.any(border.max(axis=1) == 0), "black (zero-filled) pixels at the frame edge"
        # Same view, shifted by at most the shake amount (scaled from dataset to sensor pixels).
        assert np.abs(shaken.astype(np.float32) - still.astype(np.float32)).mean() < 60

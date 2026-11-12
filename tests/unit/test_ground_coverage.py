"""
Proof tests for the simulator's ground-footprint math: from sensor size,
focal length / FOV, resolution and height to the ground area a frame covers,
and from there to the crop taken out of the dataset.

`test_drone_camera_model.py` checks the formulas against copies of
themselves, which can't catch a wrong formula. These check against
independent references instead:

- a manufacturer-published GSD for a real drone camera,
- an independent pinhole ray-casting computation (projecting the sensor's
  corner rays onto the ground plane with vector math, sharing no code or
  formula with `DroneCameraModel`),
- the FOV identity `ground width = 2 * height * tan(FOV / 2)`, with FOV
  coming from `CameraParameters`, the way the device resolves it,
- what the crop must be physically: the dataset's own camera at its own
  capture height sees exactly one dataset frame.
"""

import math

import numpy as np
import pytest

from device.core.drone_camera_model import (
    DroneCameraModel,
    camera_model_from_parameters,
    crop_size_in_dataset_pixels,
    georeferenced_dataset_camera,
)
from elements.camera_parameters import CameraParameters

pytestmark = pytest.mark.unit


def _camera(**values) -> CameraParameters:
    """Resolve camera parameters the way the device does (`ChangeCameraParameters`)."""
    parameters = CameraParameters()
    parameters.apply_update(**{"fov": -1, "focal_length": -1, **values})
    return parameters


# DJI Phantom 4 Pro: 1" sensor, 13.2 x 8.8 mm, 5472 x 3648 px, 8.8 mm lens.
PHANTOM_4_PRO = dict(
    focal_length=8.8,
    sensor_width_metric=13.2,
    sensor_height_metric=8.8,
    sensor_width_pixels=5472,
    sensor_height_pixels=3648,
)

# A full-frame camera with a 50 mm lens, as used for earlier potato datasets.
FULL_FRAME_50MM = dict(
    focal_length=50,
    sensor_width_metric=35,
    sensor_height_metric=24,
    sensor_width_pixels=8192,
    sensor_height_pixels=5460,
)


def _ray_cast_footprint(camera: CameraParameters, height_m: float) -> tuple[float, float]:
    """
    Independent reference: cast rays from the pinhole through the sensor's
    edges onto the ground plane and measure the distance between the hits.

    Camera at (0, 0, height) looking straight down (-z); the sensor sits
    `focal_length` behind the pinhole. Units: everything in meters.
    """
    pinhole = np.array([0.0, 0.0, height_m])
    focal_m = camera.focal_length / 1000
    half_w = camera.sensor_width_metric / 2000
    half_h = camera.sensor_height_metric / 2000

    def ground_hit(sensor_x: float, sensor_y: float) -> np.ndarray:
        # A ray through the pinhole from a sensor point (x, y) leaves with
        # direction (-x, -y, -focal); the image is inverted, which doesn't
        # change distances.
        direction = np.array([-sensor_x, -sensor_y, -focal_m])
        t = -pinhole[2] / direction[2]  # Solve pinhole.z + t * dir.z == 0.
        return pinhole + t * direction

    width = np.linalg.norm(ground_hit(half_w, 0) - ground_hit(-half_w, 0))
    height = np.linalg.norm(ground_hit(0, half_h) - ground_hit(0, -half_h))
    return float(width), float(height)


class TestAgainstPublishedSpecs:
    def test_phantom_4_pro_gsd_at_100m_matches_dji(self):
        # DJI publishes 2.74 cm/pixel GSD at 100 m for the Phantom 4 Pro.
        model = camera_model_from_parameters(_camera(**PHANTOM_4_PRO), altitude_m=100)

        gsd_w_mm, gsd_h_mm = model.compute_gsd()

        assert gsd_w_mm / 10 == pytest.approx(2.74, abs=0.005)
        assert gsd_h_mm / 10 == pytest.approx(2.74, abs=0.005)

    def test_phantom_4_pro_footprint_at_100m_is_150_by_100_m(self):
        # Sensor 13.2 x 8.8 mm behind an 8.8 mm lens: the footprint is
        # 1.5x and 1.0x the height.
        coverage = camera_model_from_parameters(_camera(**PHANTOM_4_PRO), altitude_m=100).compute_coverage()

        assert coverage.ground_width_m == pytest.approx(150)
        assert coverage.ground_height_m == pytest.approx(100)
        assert coverage.area_m2 == pytest.approx(15_000)


class TestAgainstRayCasting:
    @pytest.mark.parametrize("camera_values", [PHANTOM_4_PRO, FULL_FRAME_50MM], ids=["phantom-4-pro", "full-frame-50mm"])
    @pytest.mark.parametrize("height_m", [1, 12, 37.5, 120])
    def test_footprint_matches_ray_cast(self, camera_values, height_m):
        camera = _camera(**camera_values)

        coverage = camera_model_from_parameters(camera, altitude_m=height_m).compute_coverage()
        expected_w, expected_h = _ray_cast_footprint(camera, height_m)

        assert coverage.ground_width_m == pytest.approx(expected_w)
        assert coverage.ground_height_m == pytest.approx(expected_h)


class TestAgainstFieldOfView:
    @pytest.mark.parametrize("height_m", [5, 12, 100])
    def test_footprint_width_is_2h_tan_half_fov_when_set_by_focal_length(self, height_m):
        camera = _camera(**FULL_FRAME_50MM)  # FOV derived from the 50 mm lens.

        coverage = camera_model_from_parameters(camera, altitude_m=height_m).compute_coverage()

        assert coverage.ground_width_m == pytest.approx(2 * height_m * math.tan(math.radians(camera.fov) / 2))

    @pytest.mark.parametrize("fov_deg", [30, 60, 84, 120])
    def test_footprint_width_is_2h_tan_half_fov_when_set_by_fov(self, fov_deg):
        # Setting FOV directly (the FOV slider) must give the footprint that FOV implies.
        camera = _camera(**{**FULL_FRAME_50MM, "focal_length": -1, "fov": fov_deg})

        coverage = camera_model_from_parameters(camera, altitude_m=12).compute_coverage()

        assert coverage.ground_width_m == pytest.approx(2 * 12 * math.tan(math.radians(fov_deg) / 2))

    def test_90_degree_fov_sees_twice_its_height(self):
        camera = _camera(**{**FULL_FRAME_50MM, "focal_length": -1, "fov": 90})

        coverage = camera_model_from_parameters(camera, altitude_m=10).compute_coverage()

        assert coverage.ground_width_m == pytest.approx(20)


class TestPhysicalProperties:
    def test_footprint_scales_linearly_with_height(self):
        camera = _camera(**FULL_FRAME_50MM)
        at_10 = camera_model_from_parameters(camera, altitude_m=10).compute_coverage()
        at_30 = camera_model_from_parameters(camera, altitude_m=30).compute_coverage()

        assert at_30.ground_width_m == pytest.approx(3 * at_10.ground_width_m)
        assert at_30.ground_height_m == pytest.approx(3 * at_10.ground_height_m)

    def test_doubling_focal_length_halves_the_footprint(self):
        wide = camera_model_from_parameters(_camera(**FULL_FRAME_50MM), altitude_m=12).compute_coverage()
        tele = camera_model_from_parameters(
            _camera(**{**FULL_FRAME_50MM, "focal_length": 100}), altitude_m=12,
        ).compute_coverage()

        assert tele.ground_width_m == pytest.approx(wide.ground_width_m / 2)

    def test_resolution_changes_gsd_but_not_footprint(self):
        full = camera_model_from_parameters(_camera(**FULL_FRAME_50MM), altitude_m=12)
        half = camera_model_from_parameters(
            _camera(**{**FULL_FRAME_50MM, "sensor_width_pixels": 4096, "sensor_height_pixels": 2730}),
            altitude_m=12,
        )

        assert half.compute_coverage().ground_width_m == pytest.approx(full.compute_coverage().ground_width_m)
        assert half.compute_gsd()[0] == pytest.approx(2 * full.compute_gsd()[0])

    def test_footprint_aspect_matches_sensor_aspect(self):
        coverage = camera_model_from_parameters(_camera(**FULL_FRAME_50MM), altitude_m=12).compute_coverage()

        assert coverage.ground_width_m / coverage.ground_height_m == pytest.approx(35 / 24)


class TestDatasetCrop:
    """The crop the device cuts out of the dataset for the simulated camera's view."""

    @staticmethod
    def _dataset_camera(capture_height_m: float = 12, **overrides) -> DroneCameraModel:
        return camera_model_from_parameters(_camera(**{**FULL_FRAME_50MM, **overrides}), altitude_m=capture_height_m)

    def test_same_camera_at_capture_height_sees_exactly_one_dataset_frame(self):
        crop_w, crop_h = crop_size_in_dataset_pixels(_camera(**FULL_FRAME_50MM), 12, self._dataset_camera())

        assert (crop_w, crop_h) == pytest.approx((8192, 5460), abs=1)

    @pytest.mark.parametrize("factor", [0.5, 2, 3])
    def test_flying_higher_crops_proportionally_more(self, factor):
        crop_w, crop_h = crop_size_in_dataset_pixels(_camera(**FULL_FRAME_50MM), 12 * factor, self._dataset_camera())

        assert crop_w == pytest.approx(8192 * factor, abs=1)
        assert crop_h == pytest.approx(5460 * factor, abs=1)

    def test_crop_covers_the_simulated_footprint_on_the_ground(self):
        # The crop, measured in meters with the dataset's own GSD, must equal
        # the ground area the simulated camera sees -- here a different
        # camera (Phantom 4 Pro) flying at 40 m over the full-frame dataset.
        dataset_camera = self._dataset_camera()
        sim = _camera(**PHANTOM_4_PRO)

        crop_w, crop_h = crop_size_in_dataset_pixels(sim, 40, dataset_camera)
        dataset_gsd_w_m, dataset_gsd_h_m = (gsd / 1000 for gsd in dataset_camera.compute_gsd())
        footprint = camera_model_from_parameters(sim, altitude_m=40).compute_coverage()

        assert crop_w * dataset_gsd_w_m == pytest.approx(footprint.ground_width_m, abs=dataset_gsd_w_m)
        assert crop_h * dataset_gsd_h_m == pytest.approx(footprint.ground_height_m, abs=dataset_gsd_h_m)

    def test_dataset_configured_by_fov_alone_uses_that_fov(self):
        # A dataset entry with only `fov` still reports the default focal
        # length (16 mm) alongside it; the FOV must win, or the dataset's GSD
        # (and so every crop) is computed for the wrong lens.
        fov = math.degrees(2 * math.atan(35 / (2 * 50)))  # The FOV of the 50 mm lens.
        by_fov = self._dataset_camera(focal_length=16, fov=fov)

        assert by_fov.focal_length_mm == pytest.approx(50)
        assert by_fov.compute_gsd() == pytest.approx(self._dataset_camera().compute_gsd())


class TestGeoreferencedDataset:
    """
    A GeoTIFF knows its real ground scale. Orthomosaics are often resampled
    (the ABDrone beetroot map is 1.17 cm/px, while its Zenmuse P1 at 16 m saw
    0.2 cm/px), so the crop must follow the georeference, not the camera.
    """

    ZENMUSE_P1 = dict(focal_length=35, sensor_width_metric=35.9, sensor_height_metric=24,
                      sensor_width_pixels=8192, sensor_height_pixels=5460)

    def test_dataset_gsd_equals_the_georeferenced_scale(self):
        camera = georeferenced_dataset_camera(_camera(**self.ZENMUSE_P1), 0.0117, 0.0116)

        gsd_w_mm, gsd_h_mm = camera.compute_gsd()

        assert gsd_w_mm == pytest.approx(11.7)
        assert gsd_h_mm == pytest.approx(11.6)

    def test_crop_covers_the_simulated_footprint_at_the_map_scale(self):
        sim = _camera(**self.ZENMUSE_P1)
        dataset_camera = georeferenced_dataset_camera(_camera(**self.ZENMUSE_P1), 0.0117, 0.0117)

        crop_w, crop_h = crop_size_in_dataset_pixels(sim, 16, dataset_camera)
        footprint = camera_model_from_parameters(sim, altitude_m=16).compute_coverage()

        # 16 m * 35.9 / 35 = 16.4 m of field, at 1.17 cm per map pixel.
        assert footprint.ground_width_m == pytest.approx(16 * 35.9 / 35)
        assert crop_w == pytest.approx(footprint.ground_width_m / 0.0117, abs=1)
        assert crop_h == pytest.approx(footprint.ground_height_m / 0.0117, abs=1)

"""
Unit tests for `CameraParameters.apply_update`: applying a dataset's full set
of camera values must give the same result no matter what was active before
-- previously FOV was computed from the old dataset's sensor width, so
selecting a dataset and then pressing "Refresh All" showed two different FOVs.
"""

import math

import pytest

from elements.camera_parameters import CameraParameters

pytestmark = pytest.mark.unit

DATASET = dict(
    fov=-1,
    focal_length=50,
    sensor_width_metric=35,
    sensor_height_metric=24,
    sensor_width_pixels=8192,
    sensor_height_pixels=5460,
)


def _snapshot(camera: CameraParameters) -> tuple:
    return (
        camera.fov,
        camera.focal_length,
        camera.sensor_width_metric,
        camera.sensor_height_metric,
        camera.sensor_width_pixels,
        camera.sensor_height_pixels,
    )


class TestFullUpdate:
    def test_applying_the_same_values_twice_is_stable(self):
        camera = CameraParameters()

        camera.apply_update(**DATASET)
        first = _snapshot(camera)
        camera.apply_update(**DATASET)

        assert _snapshot(camera) == pytest.approx(first)

    def test_result_does_not_depend_on_the_previous_dataset(self):
        fresh = CameraParameters()
        fresh.apply_update(**DATASET)

        previously_other = CameraParameters()
        previously_other.apply_update(
            fov=-1, focal_length=16, sensor_width_metric=13.2,
            sensor_height_metric=8.8, sensor_width_pixels=5472, sensor_height_pixels=3648,
        )
        previously_other.apply_update(**DATASET)

        assert _snapshot(previously_other) == pytest.approx(_snapshot(fresh))

    def test_fov_matches_the_new_sensor_and_focal_length(self):
        camera = CameraParameters()
        camera.apply_update(**DATASET)

        expected = math.degrees(2 * math.atan(35 / (2 * 50)))
        assert camera.fov == pytest.approx(expected)
        assert camera.sensor_height_metric == 24  # Given explicitly, so kept as-is.

    def test_given_fov_takes_priority_over_focal_length(self):
        camera = CameraParameters()
        camera.apply_update(**{**DATASET, "fov": 70})

        assert camera.fov == 70
        assert camera.focal_length == pytest.approx(35 / (2 * math.tan(math.radians(35))))


class TestSingleFieldUpdates:
    def test_changing_sensor_width_recomputes_fov_for_the_same_lens(self):
        camera = CameraParameters()
        camera.apply_update(**DATASET)

        camera.apply_update(sensor_width_metric=24)

        assert camera.focal_length == 50
        assert camera.fov == pytest.approx(math.degrees(2 * math.atan(24 / (2 * 50))))

    def test_fov_slider_updates_focal_length(self):
        camera = CameraParameters()
        camera.apply_update(**DATASET)

        camera.apply_update(fov=60)

        assert camera.fov == 60
        assert camera.focal_length == pytest.approx(35 / (2 * math.tan(math.radians(30))))

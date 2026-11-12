"""Unit tests for device/core/drone_camera_model.py's pure camera-geometry math."""

import pytest

from device.core.drone_camera_model import DroneCameraModel

pytestmark = pytest.mark.unit


@pytest.fixture
def model() -> DroneCameraModel:
    return DroneCameraModel(
        sensor_width_mm=35,
        sensor_height_mm=35,
        res_width_px=4000,
        res_height_px=4000,
        focal_length_mm=16,
        altitude_m=16,
    )


class TestComputeGsd:
    def test_matches_the_pinhole_camera_formula(self, model):
        # GSD (mm/px) = sensor_size_mm * altitude_m * 1000 / (focal_length_mm * res_px)
        gsd_w, gsd_h = model.compute_gsd()

        expected = (35 * 16 * 1000) / (16 * 4000)
        assert gsd_w == pytest.approx(expected)
        assert gsd_h == pytest.approx(expected)

    def test_doubling_altitude_doubles_gsd(self, model):
        gsd_w_before, _ = model.compute_gsd()

        model.altitude_m *= 2
        gsd_w_after, _ = model.compute_gsd()

        assert gsd_w_after == pytest.approx(gsd_w_before * 2)


class TestComputeCoverage:
    def test_ground_dimensions_and_area_are_consistent_with_gsd(self, model):
        coverage = model.compute_coverage()
        gsd_w, gsd_h = model.compute_gsd()

        assert coverage.ground_width_m == pytest.approx((gsd_w * 4000) / 1000)
        assert coverage.ground_height_m == pytest.approx((gsd_h * 4000) / 1000)
        assert coverage.area_m2 == pytest.approx(coverage.ground_width_m * coverage.ground_height_m)


class TestProjectToNewConfig:
    def test_unspecified_fields_keep_current_values(self, model):
        baseline = model.compute_coverage()

        projection = model.project_to_new_config()

        assert projection.new_ground_width_m == pytest.approx(baseline.ground_width_m)
        assert projection.area_ratio == pytest.approx(1.0)
        assert projection.gsd_ratio == pytest.approx(1.0)

    def test_doubling_altitude_quadruples_area_ratio(self, model):
        # Ground width and height both scale linearly with altitude, so area
        # (their product) scales with the square of the altitude change.
        projection = model.project_to_new_config(new_altitude_m=model.altitude_m * 2)

        assert projection.area_ratio == pytest.approx(4.0)
        assert projection.gsd_ratio == pytest.approx(2.0)

    def test_project_to_new_config_does_not_mutate_the_original_model(self, model):
        original_altitude = model.altitude_m

        model.project_to_new_config(new_altitude_m=original_altitude * 5)

        assert model.altitude_m == original_altitude


class TestGroundAreaToPixels:
    def test_round_trips_with_compute_coverage(self, model):
        coverage = model.compute_coverage()

        px_w, px_h, gsd_w, gsd_h = model.ground_area_to_pixels(
            ground_width_m=coverage.ground_width_m,
            ground_height_m=coverage.ground_height_m,
        )

        assert px_w == pytest.approx(model.res_width_px, abs=1)
        assert px_h == pytest.approx(model.res_height_px, abs=1)

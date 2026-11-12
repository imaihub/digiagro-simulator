"""Unit tests for client/core/minimap_manager.py's coordinate conversion math."""

import numpy as np
import pytest

from client.core.minimap_manager import MinimapManager

pytestmark = pytest.mark.unit


@pytest.fixture
def manager() -> MinimapManager:
    # A 100x100 minimap representing a 1000x2000 (width, height) dataset:
    # scale_x = 100/1000 = 0.1, scale_y = 100/2000 = 0.05.
    minimap = np.zeros((100, 100, 3), dtype=np.uint8)
    return MinimapManager(minimap=minimap, bounds=(1000, 2000))


class TestInitialization:
    def test_scale_factors_are_derived_from_minimap_and_bounds(self, manager):
        assert manager.scale_x == pytest.approx(0.1)
        assert manager.scale_y == pytest.approx(0.05)

    def test_cursor_starts_at_the_center_of_the_dataset(self, manager):
        assert manager.cursor_pos == (500, 1000)


class TestGetAbsoluteCoordinates:
    def test_converts_minimap_pixels_to_dataset_pixels(self, manager):
        dataset_x, dataset_y = manager.get_absolute_coordinates(minimap_x=10, minimap_y=10)

        assert dataset_x == 100  # 10 / 0.1
        assert dataset_y == 200  # 10 / 0.05

    def test_origin_maps_to_origin(self, manager):
        assert manager.get_absolute_coordinates(0, 0) == (0, 0)


class TestGetScaledCoordinates:
    def test_converts_dataset_pixels_to_minimap_pixels(self, manager):
        assert manager.get_scaled_coordinates(500, 1000) == (50, 50)

    def test_round_trips_with_get_absolute_coordinates(self, manager):
        original = (30, 40)
        dataset_coords = manager.get_absolute_coordinates(*original)
        back_to_minimap = manager.get_scaled_coordinates(*dataset_coords)

        assert back_to_minimap == original


class TestMoveCursor:
    def test_moves_by_the_given_relative_offset(self, manager):
        manager.move_cursor(dx=10, dy=-20)

        assert manager.cursor_pos == (510, 980)

    def test_clamps_to_zero_on_the_low_end(self, manager):
        manager.move_cursor(dx=-10_000, dy=-10_000)

        assert manager.cursor_pos == (0, 0)

    def test_clamps_to_bounds_on_the_high_end(self, manager):
        manager.move_cursor(dx=10_000, dy=10_000)

        assert manager.cursor_pos == (1000, 2000)


class TestDrawMinimap:
    def test_returns_an_image_the_same_shape_as_the_minimap(self, manager):
        result = manager.draw_minimap(current_pos=(500, 1000), queued_waypoints=[])

        assert result.shape == manager.minimap.shape

    def test_does_not_mutate_the_stored_minimap(self, manager):
        original = manager.minimap.copy()

        manager.draw_minimap(current_pos=(500, 1000), queued_waypoints=[(100, 100)])

        assert np.array_equal(manager.minimap, original)

    def test_handles_a_setpoint_and_queued_waypoints_without_error(self, manager):
        result = manager.draw_minimap(
            current_pos=(500, 1000),
            queued_waypoints=[(200, 200), (800, 1800)],
            setpoint=(400, 400),
        )

        assert result.shape == manager.minimap.shape

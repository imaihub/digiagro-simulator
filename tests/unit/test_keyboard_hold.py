"""
Unit tests for `KeyProcessor`'s held-key handling: movement/zoom keys keep
producing commands for as long as they are held (so holding WASD moves the
drone continuously), a quick tap still registers once, and toggle keys fire
once per press.
"""

import pytest

from client.core.devices.keyboard import KeyProcessor
from client.core.movement.waypoint import WaypointCommand
from client.core.movement.xy import XYCommand
from client.core.movement.zoom import ZoomCommand

pytestmark = pytest.mark.unit


@pytest.fixture
def keyboard() -> KeyProcessor:
    processor = KeyProcessor()
    processor.set_window_focused(True)
    return processor


def _xy_degrees(commands) -> list[float]:
    return [command.degrees for command in commands if isinstance(command, XYCommand)]


class TestHeldMovementKeys:
    def test_held_key_moves_on_every_poll_until_released(self, keyboard):
        keyboard.handle_key_press("w")

        for _ in range(3):
            assert _xy_degrees(keyboard.parse_signal()) == [270]

        keyboard.handle_key_release("w")
        assert _xy_degrees(keyboard.parse_signal()) == []

    def test_tap_between_polls_still_moves_once(self, keyboard):
        keyboard.handle_key_press("d")
        keyboard.handle_key_release("d")

        assert _xy_degrees(keyboard.parse_signal()) == [0]
        assert _xy_degrees(keyboard.parse_signal()) == []

    @pytest.mark.parametrize(
        ("keys", "expected_degrees"),
        [("s", 90), ("a", 180), ("wd", 315), ("sa", 135)],
    )
    def test_directions_and_diagonals(self, keyboard, keys, expected_degrees):
        for key in keys:
            keyboard.handle_key_press(key)

        assert _xy_degrees(keyboard.parse_signal()) == [pytest.approx(expected_degrees)]

    def test_opposite_keys_cancel_out(self, keyboard):
        keyboard.handle_key_press("a")
        keyboard.handle_key_press("d")

        assert _xy_degrees(keyboard.parse_signal()) == []

    def test_held_zoom_repeats(self, keyboard):
        keyboard.handle_key_press("g")

        for _ in range(2):
            zooms = [c.magnitude for c in keyboard.parse_signal() if isinstance(c, ZoomCommand)]
            assert zooms == [10]

    def test_losing_focus_releases_held_keys(self, keyboard):
        keyboard.handle_key_press("w")
        keyboard.set_window_focused(False)
        keyboard.set_window_focused(True)

        assert _xy_degrees(keyboard.parse_signal()) == []

    def test_presses_are_ignored_while_unfocused(self, keyboard):
        keyboard.set_window_focused(False)
        keyboard.handle_key_press("w")

        assert keyboard.parse_signal() == []


class TestToggleKeys:
    def test_toggle_fires_once_per_press_even_if_held(self, keyboard):
        keyboard.handle_key_press("1")

        assert any(isinstance(c, WaypointCommand) for c in keyboard.parse_signal())
        assert not any(isinstance(c, WaypointCommand) for c in keyboard.parse_signal())

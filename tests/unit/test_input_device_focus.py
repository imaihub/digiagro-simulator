"""
Unit tests for window-focus notifications: `MainAppWidget` calls
`set_window_focused` on whichever input device is active, so every device
must accept it -- not only `KeyProcessor`.
"""

import pytest

from client.core.devices.joystick import Joystick

pytestmark = pytest.mark.unit


class TestJoystickWindowFocus:
    def test_joystick_accepts_focus_changes(self):
        # Bypass __init__, which needs a physical controller attached.
        joystick = object.__new__(Joystick)

        joystick.set_window_focused(True)
        joystick.set_window_focused(False)

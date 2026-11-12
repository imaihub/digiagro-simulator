import math
import threading

from client.core.devices.base_device import BaseDevice
from client.core.movement.base import MovementCommand, SettingCommand
from client.core.movement.waypoint import WaypointCommand, ClearWaypoints
from client.core.movement.xy import XYCommand
from client.core.movement.zoom import ZoomCommand


class KeyProcessor(BaseDevice):
    """
    Keyboard input device for controlling the simulator.

    Key presses are pushed in from the Qt GUI (`handle_key_press`, called from
    an application-wide event filter installed by `MainAppWidget`) rather than
    captured through a background OS-level hook: an earlier version used a
    `pynput` listener, which on Linux relies on the X11 RECORD extension to
    observe key events globally. That works under a plain X11 session, but
    under Wayland it depends on XWayland grabs being allowed, and GNOME has
    increasingly shipped `xwayland-allow-grabs` disabled by default (it is off
    out of the box since around GNOME 48 / Ubuntu 26.04) to stop X11 clients
    from keylogging other applications. With grabs disabled, pynput's listener
    starts without error but silently never receives events, so keyboard
    controls would work on Ubuntu 24.04 (or any session with grabs allowed)
    and silently do nothing on Ubuntu 26.04. Routing key events through Qt's
    own event system instead removes the dependency on X11 grabs entirely --
    the compositor delivers key events straight to the focused window using
    the same path on X11 and Wayland alike.

    Key presses are only accepted while the simulator window is focused, so
    the drone doesn't move because the user is typing in another application.
    Window-focus state is pushed in separately by `set_window_focused`,
    normally called from `MainAppWidget.changeEvent`, using Qt's
    `isActiveWindow()`, which is maintained correctly by the platform plugin
    on both X11 and Wayland.
    """

    # Keys that act for as long as they are held (re-sent on every poll).
    HOLD_KEYS = frozenset({"w", "a", "s", "d", "g", "t"})

    def __init__(self) -> None:
        """Initialize the keyboard processor."""
        super().__init__()
        self._lock = threading.Lock()
        self._held_keys: set[str] = set()
        self._pressed_keys: set[str] = set()
        self._window_focused = False

    def set_window_focused(self, focused: bool) -> None:
        """
        Update whether the simulator window currently has focus.

        Losing focus releases all held keys, since the matching key-release
        events would go to another window.

        :param focused: Whether the simulator window is currently focused.
        :return: None.
        """
        self._window_focused = focused
        if not focused:
            with self._lock:
                self._held_keys.clear()
                self._pressed_keys.clear()

    def handle_key_press(self, key: str) -> None:
        """
        Record a key press forwarded from the Qt GUI (auto-repeat events excluded).

        :param key: Lowercase character of the key that was pressed.
        :return: None.
        """
        if not self._window_focused:
            return

        with self._lock:
            self._pressed_keys.add(key)
            if key in self.HOLD_KEYS:
                self._held_keys.add(key)

    def handle_key_release(self, key: str) -> None:
        """
        Record a key release forwarded from the Qt GUI (auto-repeat events excluded).

        :param key: Lowercase character of the key that was released.
        :return: None.
        """
        with self._lock:
            self._held_keys.discard(key)

    def _take_active_keys(self) -> tuple[set[str], set[str]]:
        """Return `(active hold keys, keys pressed since last poll)` and reset the pressed set."""
        with self._lock:
            pressed = self._pressed_keys
            self._pressed_keys = set()
            active = self._held_keys | (pressed & self.HOLD_KEYS)
        return active, pressed

    def parse_signal(self) -> list[MovementCommand | SettingCommand]:
        """
        Convert the current keyboard state into movement or setting commands.

        Key mapping:

        - `w`/`a`/`s`/`d`: move up/left/down/right while held (combinable for diagonals).
        - `g`: zoom out while held.
        - `t`: zoom in while held.
        - `m`: toggle minimap.
        - `i`: toggle analyzer inference.
        - `1`: add/select waypoint.
        - `2`: clear waypoints.

        :return: List of commands generated from the current key state.
        """
        commands = []
        active, pressed = self._take_active_keys()

        # Screen coordinates: +x is right (d), +y is down (s).
        dx = ("d" in active) - ("a" in active)
        dy = ("s" in active) - ("w" in active)
        if dx or dy:
            degrees = math.degrees(math.atan2(dy, dx)) % 360
            commands.append(XYCommand(degrees=degrees, magnitude=5))

        # Zoom out / in (opposite keys cancel out)
        zoom = 10 * (("g" in active) - ("t" in active))
        if zoom:
            commands.append(ZoomCommand(magnitude=zoom))

        if "m" in pressed:
            self.device_parameter_controller.toggle_minimap()
            command = self.device_parameter_controller.get_minimap_toggle_command()
            commands.append(command)

        if "i" in pressed:
            self.device_parameter_controller.toggle_analyzer()
            command = self.device_parameter_controller.get_analyzer_toggle_command()
            commands.append(command)

        if "1" in pressed:
            command = WaypointCommand(None)
            commands.append(command)

        if "2" in pressed:
            command = ClearWaypoints()
            commands.append(command)

        return commands

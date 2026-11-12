from abc import ABC, abstractmethod

from client.core.device_value import DeviceParameterController
from client.core.movement.base import MovementCommand, SettingCommand


class BaseDevice(ABC):
    """
    Abstract base class for client input devices.

    Input devices convert raw hardware or software input into movement and
    setting commands. Examples include keyboard input and joystick/controller
    input.
    """

    def __init__(self) -> None:
        """
        Initialize the base device without an attached parameter controller.
        """
        self.device_parameter_controller: DeviceParameterController | None = None

    def add_device_parameter_controller(
        self,
        device_parameter_controller: DeviceParameterController,
    ) -> None:
        """
        Attach the shared device parameter controller.

        The parameter controller stores toggle state for settings such as
        analyzer mode, minimap mode, and waypoint mode.

        :param device_parameter_controller: Shared device parameter controller.
        :return: None.
        """
        self.device_parameter_controller = device_parameter_controller

    @abstractmethod
    def parse_signal(self) -> list[MovementCommand | SettingCommand]:
        """
        Parse current input state into executable commands.

        :return: List of movement or setting commands.
        """
        pass

    def key_pressed(self, key: str) -> None:
        """
        Notify the device of a key press from the Qt GUI.

        Most devices don't read keyboard input. `KeyProcessor` overrides this.

        :param key: Lowercase character of the pressed key.
        :return: None.
        """
        pass
    def set_window_focused(self, focused: bool) -> None:
        """
        Notify the device of a change in the simulator window's focus.

        Called by `MainAppWidget` for whichever input device is active. Most
        devices don't care: a joystick is read through pygame regardless of
        window focus. `KeyProcessor` overrides this to ignore key presses
        while another application has focus.

        :param focused: Whether the simulator window is currently focused.
        :return: None.
        """
        pass

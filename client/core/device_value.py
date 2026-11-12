from client.core.enums.toggle_enum import ToggleEnums
from client.core.movement.base import SettingCommand
from client.core.movement.inference import InferenceCommand
from client.core.movement.minimap import MinimapCommand


class DeviceParameterController:
    """
    Store the latest input-device toggle states.

    This controller keeps track of persistent device settings such as analyzer
    inference, minimap mode, and waypoint switch state. Input devices update
    this object while parsing raw signals, and the dispatcher reads it to decide
    how commands should be executed.
    """

    def __init__(self) -> None:
        """
        Initialize all toggle states to their default values.
        """
        self.last_analyzer_toggle: bool = False
        self.last_minimap_toggle: bool = False
        self.last_setpoint_toggle: ToggleEnums = ToggleEnums.DEFAULT

    def toggle_analyzer(self) -> None:
        """
        Toggle analyzer inference on or off.

        :return: None.
        """
        self.last_analyzer_toggle = not self.last_analyzer_toggle

    def toggle_minimap(self) -> None:
        """
        Toggle minimap/waypoint mode on or off.

        :return: None.
        """
        self.last_minimap_toggle = not self.last_minimap_toggle

    def toggle_setpoint(self, value: ToggleEnums) -> None:
        """
        Store the latest waypoint switch state.

        :param value: New waypoint switch state.
        :return: None.
        """
        self.last_setpoint_toggle = value

    def get_minimap_toggle_command(self) -> MinimapCommand:
        """
        Create a minimap toggle command from the stored minimap state.

        :return: Minimap command with state `1` when enabled, otherwise `0`.
        """
        state = 1 if self.last_minimap_toggle else 0
        return MinimapCommand(state=state)

    def get_analyzer_toggle_command(self) -> InferenceCommand:
        """
        Create an inference toggle command from the stored analyzer state.

        :return: Inference command with state `1` when enabled, otherwise `0`.
        """
        state = 1 if self.last_analyzer_toggle else 0
        return InferenceCommand(state=state)

    def get_current_commands(self) -> list[SettingCommand]:
        """
        Return commands representing the current persistent toggle states.

        This is useful during startup to synchronize the simulator with the
        client-side input state.

        :return: Current minimap and analyzer toggle commands.
        """
        return [
            self.get_minimap_toggle_command(),
            self.get_analyzer_toggle_command(),
        ]
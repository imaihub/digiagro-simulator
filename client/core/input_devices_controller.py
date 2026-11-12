from collections import defaultdict

from client.core.command_iteration import CommandIteration
from client.core.device_value import DeviceParameterController
from client.core.devices.joystick import Joystick
from client.core.devices.keyboard import KeyProcessor
from client.core.movement.base import SettingCommand
from client.core.movement.inference import InferenceCommand
from client.core.movement.minimap import MinimapCommand
from client.core.movement.waypoint import WaypointCommand
from elements.utils.logger import Logger


class InputController:
    """
    Coordinate one or more input devices.

    The input controller owns the shared `DeviceParameterController`, attaches it
    to all registered input devices, polls each device for commands, and combines
    the results into one `CommandIteration`.

    Duplicate command types within a single polling iteration are ignored. This
    prevents multiple devices from producing the same command type at the same
    time and causing duplicated dispatches.
    """

    def __init__(self) -> None:
        """
        Initialize the input controller without any registered devices.
        """
        self.logger = Logger.setup_logger()
        self.devices: list[KeyProcessor | Joystick] = []
        self.device_parameters_controller = DeviceParameterController()
        self.count_commands: defaultdict[type, int] = defaultdict(int)

    def add_input_device(self, device: KeyProcessor | Joystick) -> None:
        """
        Register an input device.

        The shared device parameter controller is attached to the device before
        it is stored.

        :param device: Keyboard or joystick input device.
        :return: None.
        """
        device.add_device_parameter_controller(
            device_parameter_controller=self.device_parameters_controller,
        )
        self.devices.append(device)

    def get_device_parameters(self) -> DeviceParameterController:
        """
        Return the shared device parameter controller.

        :return: Shared input-device state controller.
        """
        return self.device_parameters_controller

    def get_current_switches_commands(self) -> list[SettingCommand]:
        """
        Return commands representing the current persistent switch states.

        If a joystick is registered, its physical switch state is used. Otherwise
        the stored software toggle state is used.

        :return: List of setting commands representing the current toggle state.
        """
        for device in self.devices:
            if isinstance(device, Joystick):
                return device.get_current_switches_commands()

        return self.device_parameters_controller.get_current_commands()

    def parse_signals(self) -> CommandIteration:
        """
        Poll all registered input devices and collect their commands.

        Commands are deduplicated by command type within the same iteration. The
        shared device parameter controller is updated when persistent setting
        commands are observed.

        :return: Command iteration containing commands to dispatch.
        """
        command_iteration = CommandIteration()

        for device in self.devices:
            commands = device.parse_signal()
            for command in commands:
                if self.count_commands[type(command)] > 0:
                    continue

                self.count_commands[type(command)] += 1
                command_iteration.add_command(command)

                if isinstance(command, MinimapCommand):
                    self.device_parameters_controller.last_minimap_toggle = bool(command.state)

                if isinstance(command, InferenceCommand):
                    self.device_parameters_controller.last_analyzer_toggle = bool(command.state)

                if isinstance(command, WaypointCommand):
                    self.device_parameters_controller.last_setpoint_toggle = command.state

        self.count_commands = defaultdict(int)

        return command_iteration
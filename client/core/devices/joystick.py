import math
import os

from client.core.devices.base_device import BaseDevice
from client.core.enums.toggle_enum import ToggleEnums
from client.core.movement.base import MovementCommand, SettingCommand
from client.core.movement.waypoint import WaypointCommand
from client.core.movement.xy import XYCommand
from client.core.movement.zoom import ZoomCommand
from elements.utils.logger import Logger

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import pygame


class Joystick(BaseDevice):
    """
    Input device implementation for a physical USB joystick/controller.

    The joystick is read through pygame. Raw axis and button values are converted
    into client movement commands such as XY movement, zoom movement, waypoint
    selection, analyzer toggles, and minimap toggles.
    """

    def __init__(self, trigger_threshold: float) -> None:
        """
        Initialize the joystick device.

        :param trigger_threshold: Deadzone threshold. Axis values with absolute
            value below this threshold are ignored.
        :raises Exception: If no joystick/controller is connected.
        """
        super().__init__()
        self.logger = Logger.setup_logger()

        pygame.init()
        pygame.joystick.init()

        if pygame.joystick.get_count() == 0:
            raise Exception("No joystick found")

        self.joystick = pygame.joystick.Joystick(0)
        self.joystick.init()
        self.logger.info(f"Using controller: {self.joystick.get_name()}")
        self.trigger_threshold = trigger_threshold

    def get_current_switches_commands(self) -> list[SettingCommand]:
        """
        Return setting commands needed to synchronize initial switch state.

        This can be used when the client starts to make the simulator match the
        current physical switch state of the controller.

        :return: List of setting commands derived from current toggle state.
        """
        commands = []

        # Set Analyzer setting to current RC setting
        if self.device_parameter_controller.last_analyzer_toggle:
            command = self.device_parameter_controller.get_analyzer_toggle_command()
            commands.append(command)

        # Set Minimap setting to current RC setting
        if self.device_parameter_controller.last_minimap_toggle:
            command = self.device_parameter_controller.get_minimap_toggle_command()
            commands.append(command)

        return commands

    def should_process_value(self, value: float) -> bool:
        """
        Check whether an axis value is outside the configured deadzone.

        :param value: Raw joystick axis value.
        :return: True if the value should produce a command, otherwise False.
        """
        return abs(value) >= self.trigger_threshold

    def process_left_right_movement(
            self,
            direction_left_right: float,
            direction_up_down: float,
    ) -> XYCommand | None:
        """
        Convert joystick XY axes into a relative movement command.

        The two axis values are deadzone-filtered, converted to a polar direction
        and magnitude, and returned as an `XYCommand`.

        :param direction_left_right: Raw horizontal joystick axis value.
        :param direction_up_down: Raw vertical joystick axis value.
        :return: XY movement command, or None when both axes are inside the deadzone.
        """
        process_left_right = self.should_process_value(direction_left_right)
        process_up_down = self.should_process_value(direction_up_down)

        if not process_left_right and not process_up_down:
            return None

        if not process_left_right:
            direction_left_right = 0

        if not process_up_down:
            direction_up_down = 0

        magnitude = math.sqrt(direction_left_right ** 2 + direction_up_down ** 2)
        degrees = (math.atan2(direction_up_down, direction_left_right) * 180 / math.pi) % 360

        # Scale magnitude to a value between 0 and a maximum, if needed
        scaled_magnitude = float(magnitude)

        # Add direction-specific commands
        return XYCommand(degrees=degrees, magnitude=scaled_magnitude)

    def process_height_movement(self, height_up_down: float) -> ZoomCommand | None:
        """
        Convert the height/zoom joystick axis into a zoom command.

        :param height_up_down: Raw height/zoom joystick axis value.
        :return: Zoom command, or None when the axis is inside the deadzone.
        """
        if not self.should_process_value(height_up_down):
            return None

        return ZoomCommand(magnitude=float(height_up_down))

    def get_toggle(self, button_3: int, button_4: int) -> ToggleEnums:
        """
        Convert joystick switch button states into a waypoint toggle state.

        The physical switch is represented by two button values:

        - Up: button 3 off, button 4 on.
        - Middle: button 3 off, button 4 off.
        - Down: button 3 on, button 4 off.

        :param button_3: Current state of joystick button 3.
        :param button_4: Current state of joystick button 4.
        :return: Toggle enum representing the switch position.
        """
        if button_3 and not button_4:
            return ToggleEnums.DOWN
        elif not button_3 and not button_4:
            return ToggleEnums.MIDDLE
        return ToggleEnums.UP

    def parse_signal(self) -> list[MovementCommand | SettingCommand]:
        """
        Reads the signal from the joysticks and assembles a command list from it.
        """
        commands = []

        if pygame.joystick.get_count() == 0:
            return []

        pygame.event.pump()
        direction_up_down = self.joystick.get_axis(2)
        direction_left_right = self.joystick.get_axis(4)

        height_up_down = self.joystick.get_axis(1)

        analyzer_on = self.joystick.get_button(1)
        minimap_on = self.joystick.get_button(0)

        # Buttons 3 and 4
        # Up - 0, 1
        # Middle - 0, 0
        # Down - 1, 0
        toggle_value = self.get_toggle(button_3=self.joystick.get_button(3), button_4=self.joystick.get_button(4))

        xy_command = self.process_left_right_movement(direction_left_right=direction_left_right, direction_up_down=direction_up_down)
        if xy_command is not None:
            commands.append(xy_command)

        zoom_command = self.process_height_movement(height_up_down=height_up_down)
        if zoom_command is not None:
            commands.append(zoom_command)

        # Toggle waypoint command if the value changed
        if self.device_parameter_controller.last_setpoint_toggle != toggle_value:
            self.device_parameter_controller.last_setpoint_toggle = toggle_value
            waypoint_command = WaypointCommand(state=toggle_value)
            commands.append(waypoint_command)

        # Toggle analyzer command if the value changed
        if self.device_parameter_controller.last_analyzer_toggle != analyzer_on:
            self.device_parameter_controller.last_analyzer_toggle = analyzer_on
            analyzer_command = self.device_parameter_controller.get_analyzer_toggle_command()
            commands.append(analyzer_command)

        # Toggle minimap command if the value changed
        if self.device_parameter_controller.last_minimap_toggle != minimap_on:
            self.device_parameter_controller.last_minimap_toggle = minimap_on
            minimap_command = self.device_parameter_controller.get_minimap_toggle_command()
            commands.append(minimap_command)

        return commands

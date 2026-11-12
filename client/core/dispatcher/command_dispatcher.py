import traceback
from typing import TYPE_CHECKING

from client.core.command_iteration import CommandIteration
from client.core.device_value import DeviceParameterController
from client.core.movement.inference import InferenceCommand
from client.core.movement.minimap import MinimapCommand
from client.core.movement.waypoint import WaypointCommand, ClearWaypoints
from client.core.movement.xy import XYCommand
from client.core.movement.zoom import ZoomCommand

if TYPE_CHECKING:
    from client.core.controller import Controller


class CommandDispatcher:
    """
    Dispatch movement and setting commands to the active controller.

    The dispatcher translates command objects produced by input devices into
    controller actions. It decides whether XY input should move the drone
    directly or move the minimap cursor, whether zoom should control height, and
    whether waypoint/minimap/analyzer commands should update local state or send
    gRPC requests.
    """

    def __init__(self, controller: "Controller") -> None:
        """
        Initialize the dispatcher.

        :param controller: Main client controller instance. The controller is
            expected to expose `controller_command`, minimap state, logger, and
            helper methods for cursor movement and PID refresh.
        """
        self.controller = controller

    def dispatch(
        self,
        iteration: CommandIteration,
        device_parameters: DeviceParameterController,
    ) -> None:
        """
        Execute all commands in a parsed input iteration.

        :param iteration: Input iteration containing movement and setting commands.
        :param device_parameters: Shared state object containing current toggle
            values for minimap, analyzer, inference, and waypoint mode.
        :return: None.
        """
        for command in iteration.commands:
            try:
                if isinstance(command, MinimapCommand):
                    device_parameters.last_minimap_toggle = command.state
                elif isinstance(command, InferenceCommand):
                    device_parameters.last_analyzer_toggle = command.state
                elif isinstance(command, WaypointCommand):
                    if self.controller.current_drone_info is not None:
                        cursor_x, cursor_y = self.controller.minimap_manager.cursor_pos
                        result = self.controller.controller_client.send_waypoint_command(x=cursor_x, y=cursor_y, z=self.controller.current_drone_info.current_z)
                        if result is not None:
                            actual_x, actual_y, _, clipped = result
                            if clipped:
                                self.controller.logger.warning(
                                    f"Waypoint ({cursor_x}, {cursor_y}) isn't reachable at "
                                    f"the current height, clipped to nearest possible point "
                                    f"({actual_x}, {actual_y})."
                                )
                elif isinstance(command, XYCommand):
                    if not device_parameters.last_minimap_toggle:
                        self.controller.controller_client.send_setpoint_command(degrees=command.degrees, amplitude=command.magnitude)
                    else:
                        # Change cursor position on minimap instead
                        self.controller.translate_relative_cursor(direction=float(command.degrees), amplitude=float(command.magnitude))
                elif isinstance(command, ZoomCommand):
                    if not device_parameters.last_minimap_toggle:
                        self.controller.controller_client.send_zoom_command(n_pixels=command.magnitude)
                    else:  # Update relative height setpoint to 0 so the drone stops moving
                        self.controller.controller_client.send_zoom_command(n_pixels=0)
                elif isinstance(command, ClearWaypoints):
                    self.controller.controller_client.clear_waypoints()
            except Exception as e:
                self.controller.logger.error(traceback.format_exc())
                self.controller.logger.error(e)
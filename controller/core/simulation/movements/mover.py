from typing import TYPE_CHECKING

from controller.config.max_params import Params

if TYPE_CHECKING:
    from controller.core.simulation.sim_controls import SimulationBasicControls


class Mover:
    """
    Helper for applying movement-related setpoint updates.

    The mover updates controller state for zoom/resolution changes, relative XY
    setpoints, and height setpoint deltas. Most physical movement is handled by
    the PID loop in `SimulationBasicControls`.
    """

    def __init__(self, controller: "SimulationBasicControls", params: Params) -> None:
        """
        Initialize the mover.

        :param controller: Simulation controller object.
        :param params: Runtime bounds/configuration parameters.
        """
        self.controller = controller
        self.params = params

    def update_zoom(self, new_res_x: int, new_res_y: int) -> bool:
        """
        Update view resolution/zoom bounds.

        This method is legacy if height-based camera control is used instead of
        resolution-based zoom.

        :param new_res_x: Requested X resolution.
        :param new_res_y: Requested Y resolution.
        :return: True if requested resolution was accepted unchanged.
        """
        if new_res_x <= 0 or new_res_y <= 0:
            return False

        if (
            self.controller.min_res_x <= new_res_x <= self.controller.max_x_bound
            and self.controller.min_res_y <= new_res_y <= self.controller.max_y_bound
        ):
            self.controller.res_x = new_res_x
            self.controller.res_y = new_res_y
            return True

        if new_res_x > self.controller.max_x_bound or new_res_y > self.controller.max_y_bound:
            self.controller.res_x = self.controller.max_x_bound
            self.controller.res_y = int(self.controller.max_y_bound * self.controller.res_ratio)
            return False

        self.controller.res_x = self.controller.min_res_x
        self.controller.res_y = self.controller.min_res_y
        return False

    def update_position(self, new_pos: float) -> tuple[float, bool]:
        """
        Validate and return a new position.

        Currently accepts all positions. Bounds validation is handled elsewhere.

        :param new_pos: Proposed new position.
        :return: Tuple of proposed position and validity flag.
        """
        return new_pos, True

    def update_relative_setpoints(
        self,
        relative_setpoint_x: float,
        relative_setpoint_y: float,
    ) -> None:
        """
        Apply relative XY setpoint deltas to absolute setpoints.

        :param relative_setpoint_x: Relative X setpoint delta.
        :param relative_setpoint_y: Relative Y setpoint delta.
        :return: None.
        """
        absolute_x = self.controller.current_absolute_setpoint_x + relative_setpoint_x
        absolute_y = self.controller.current_absolute_setpoint_y + relative_setpoint_y

        self.controller.current_absolute_setpoint_x = min(
            max(0, absolute_x),
            self.controller.bounds[0],
        )
        self.controller.current_absolute_setpoint_y = min(
            max(0, absolute_y),
            self.controller.bounds[1],
        )

    def update_height_setpoint(self, zoom_in_x: float) -> None:
        """
        Update height delta from zoom input.

        :param zoom_in_x: Zoom/height input value.
        :return: None.
        """
        self.controller.delta_height = int(zoom_in_x * 0.001)
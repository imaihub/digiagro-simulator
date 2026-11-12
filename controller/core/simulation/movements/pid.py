import time
from typing import TYPE_CHECKING

import numpy as np

from elements.utils.logger import Logger

if TYPE_CHECKING:
    from controller.core.simulation.sim_controls import PIDParameters


class DronePIDController:
    """
    One-dimensional PID controller for simulated drone movement.

    The controller tracks a scalar position and setpoint, computes a target
    velocity from PID terms, clamps that velocity, applies optional smoothing and
    acceleration limits, and exposes P/I/D terms for visualization.
    """
    def __init__(
        self, start_position: float, initial_setpoint: float, parameters: "PIDParameters", waypoint_mode: bool = False
    ) -> None:
        """
        Initialize the Drone PID Controller.

        :param: start_position: Starting position of the drone, float value.
        :param initial_setpoint: Initial relative setpoint for the drone, float value.
        :param parameters: PID gains/limits for this controller.
        :param waypoint_mode: Whether this controller drives waypoint navigation.
        """
        self.logger = Logger.setup_logger()
        self.drone_position = start_position
        self.setpoint = initial_setpoint
        self.slowing_down = False

        self.waypoint_mode = waypoint_mode

        self.parameters = parameters
        self.parameters.max_velocity = parameters.max_velocity if parameters.max_velocity > 0 else 100000000

        self.new_waypoint = False

        self.P: float | None = None
        self.I: float | None = None
        self.D: float | None = None

        self.last_time = time.time()

        # State variables
        self.velocity = 0.0
        self.metric_velocity = 0.0
        self.integral = 0.0
        self.previous_error = 0.0

    def reset_velocity(self) -> None:
        """
        Reset velocity and PID memory.

        :return: None.
        """
        self.velocity = 0.0
        self.integral = 0.0
        self.previous_error = 0.0
        self.I = 0.0

    def set_parameters(self, parameters: "PIDParameters") -> None:
        """
        Replace PID parameters.

        Non-positive max velocity values are treated as unlimited.

        :param parameters: PID parameter object.
        :return: None.
        """
        self.parameters = parameters
        self.parameters.max_velocity = parameters.max_velocity if parameters.max_velocity > 0 else 100000000

    def update_setpoint(self, relative_setpoint: int, absolute: bool = False) -> None:
        """
        Update the relative setpoint for the drone.

        :param absolute: Value is absolute coordinate in the dataset
        :param relative_setpoint: Relative position to move toward.
        """
        if absolute:
            self.setpoint = relative_setpoint
        else:
            self.setpoint = self.drone_position + np.array(relative_setpoint, dtype=float)
        if self.waypoint_mode:
            self.new_waypoint = True

    def compute_pid(self, dt: float) -> float:
        """
        Compute the PID output for the current state.

        Constant drag is applied to the integral term every tick. This keeps the
        integral from lingering too long and replaces some damping behavior normally
        provided by Kd.
        """
        error = self.setpoint - self.drone_position

        self.P = self.parameters.Kp * error

        self.integral += self.parameters.Ki * error * dt

        if self.integral < 0:
            self.integral = max(-self.parameters.max_integral_error, self.integral)
        elif self.integral > 0:
            self.integral = min(self.parameters.max_integral_error, self.integral)
        else:
            self.integral = self.integral

        # Constant integral drag / decay.
        drag = self.parameters.drag

        if self.integral < 0:
            self.integral += min(drag, abs(self.integral))
        elif self.integral > 0:
            self.integral -= min(drag, self.integral)

        if self.integral < 0:
            self.I = max(-self.parameters.max_integral_error, self.integral)
        elif self.integral > 0:
            self.I = min(self.parameters.max_integral_error, self.integral)
        else:
            self.I = self.integral

        if self.new_waypoint or dt <= 0:
            derivative = 0.0
            self.new_waypoint = False
        else:
            derivative = (error - self.previous_error) / dt

        self.D = self.parameters.Kd * derivative
        self.previous_error = error

        if self.parameters.Ki == 0:
            self.I = 0

        output = self.P + self.I + self.D
        return output

    def update_state(self) -> float:
        """
        Update the drone's velocity using the PID output.

        The returned value is treated as movement per PID tick, matching the current
        simulator tuning. This version avoids low-pass velocity smoothing because
        smoothing made the camera view feel laggy.

        Braking is handled by:
        - constant integral drag in compute_pid()
        - snapping to zero near the target
        - stopping immediately when the target is crossed
        """
        current_time = time.time()
        dt = current_time - self.last_time
        self.last_time = current_time

        dt = max(0.001, min(dt, 0.2))
        self.last_dt = dt

        old_error = self.previous_error
        target_velocity = self.compute_pid(dt)

        error = self.setpoint - self.drone_position

        crossed_target = (
                old_error != 0
                and error != 0
                and np.sign(error) != np.sign(old_error)
        )

        if crossed_target:
            self.velocity = 0.0
            self.integral = 0.0
            return 0.0

        return target_velocity

    def set_speed(self, speed: float) -> None:
        """Directly override the current velocity, bypassing PID computation."""
        self.velocity = speed

    def update_drone_position(self, value: float) -> None:
        """Update the tracked drone position used as the PID error's reference point."""
        self.drone_position = value

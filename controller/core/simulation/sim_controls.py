import threading
from dataclasses import dataclass

from controller.config.config_parser import Config
from controller.config.max_params import Params
from controller.core.commands.device_client import DeviceClient
from controller.core.simulation.movements.mover import Mover
from controller.core.simulation.movements.pid import DronePIDController
from elements.utils.logger import Logger
from elements.utils.timer import Timer


@dataclass
class PIDParameters:
    """
    PID parameters for one movement axis.

    :param Kp: Proportional gain.
    :param Ki: Integral gain.
    :param Kd: Derivative gain.
    :param max_integral_error: Integral clamp.
    :param min_velocity: Deadband velocity threshold.
    :param max_velocity: Maximum absolute velocity. Non-positive means unlimited.
    :param drag: Integral decay applied while slowing down.
    """

    Kp: float
    Ki: float
    Kd: float
    max_integral_error: float
    min_velocity: float
    max_velocity: float
    drag: float


class SimulationBasicControls:
    """
    This class provides logic for the Drone Simulation.

    It enables reading images from disk that will be structured in a grid form. It also provides the update speed, zoom functions triggered by key-presses
    """

    RESOLUTION_MULTIPLIER = 10

    def __init__(self, config: Config, params: Params, device_command: DeviceClient, height_lock: threading.Lock) -> None:
        """Initialize simulation state, PID controllers, and start the background PID physics thread."""
        self.logger = Logger.setup_logger()
        self.device_command = device_command
        self.last_absolute_setpoint_x = None
        self.last_absolute_setpoint_y = None
        self.last_absolute_setpoint_z = None
        self.relative_setpoint_x = 0
        self.relative_setpoint_y = 0
        self.relative_setpoint_z = 0
        self.delta_height = 0

        self.height_lock = height_lock

        self.current_x = None
        self.current_y = None
        self.current_z = None
        self.width_img, self.height_img = None, None
        self.fly_mode = 0  # Follow RC

        self.params = params
        self.config = config

        self.bounds = self.device_command.get_bounds()
        self.manual_move_lock = threading.Lock()

        self._initialize_resolution(config)
        self._initialize_pid_controllers()

        self.current_absolute_setpoint_x = self.current_x
        self.current_absolute_setpoint_y = self.current_y
        self.current_absolute_setpoint_z = self.current_z

        self.pid_times = [1]

        self.mover = Mover(controller=self, params=self.params)
        self.start_velocity_physics_thread = threading.Thread(
            target=self.start_pid_controller,
            daemon=True,
        )
        self.start_velocity_physics_thread.start()

    def reload_settings(self) -> None:
        """Refresh bounds and resolution from `self.config`, then resync PID controllers to the recentered position."""
        self.bounds = self.device_command.get_bounds()

        # `_initialize_resolution` writes `self.current_x/current_y/current_z`
        # directly, which the always-running PID thread (`start_pid_controller`)
        # also reads and writes on every tick under `manual_move_lock`. Without
        # holding that same lock here, the PID thread can interleave a tick
        # between the reset and the resync below -- e.g. writing back a stale,
        # previous-dataset-scale `self.current_x` (from its own in-flight
        # `self.current_x = proposed_x`) right after it was just reset, or
        # right before the resync below reads it. That race is intermittent
        # (it depends on the PID thread's tick timing relative to this call),
        # which is why it doesn't reproduce with sparse, scripted RPC calls but
        # shows up reliably during continuous real movement input.
        with self.manual_move_lock:
            self._initialize_resolution(self.config)
            self._resync_pid_controllers_to_current_position()

    def _resync_pid_controllers_to_current_position(self) -> None:
        """
        Snap every PID controller's internal position/setpoint/velocity state
        to the freshly (re)computed `self.current_x/current_y/current_z` --
        e.g. after `_initialize_resolution` recenters the drone on a dataset
        switch.

        Without this, each PID controller keeps computing proposed positions
        from its own stale `drone_position` (left over from the PREVIOUS
        dataset's, possibly much larger, coordinate space). The new dataset's
        (correctly refreshed) bounds then reject that stale proposal as
        invalid on every tick, which is exactly the "Invalid proposed
        position, resetting velocity" loop -- the PID never recovers on its
        own because nothing ever moves `drone_position` close enough to a
        valid position again. The stale position also drifts out of sync
        with the actual drone position shown elsewhere (e.g. the minimap),
        which is what makes it look erratic rather than just stuck.

        Callers must already hold `manual_move_lock`.

        :return: None.
        """
        for axis_controller, value in (
            (self.pid_controller_x, self.current_x),
            (self.pid_controller_y, self.current_y),
            (self.pid_controller_z, self.current_z),
        ):
            axis_controller.update_drone_position(value)
            axis_controller.setpoint = value
            axis_controller.reset_velocity()

        self.current_absolute_setpoint_x = self.current_x
        self.current_absolute_setpoint_y = self.current_y
        self.current_absolute_setpoint_z = self.current_z

    def _initialize_resolution(self, config: Config) -> None:
        """
        Initialize resolution and scaling parameters.
        """
        self.real_res_x, self.real_res_y = config.screen_width, config.screen_height
        self.res_ratio = self.real_res_y / self.real_res_x
        self.delta_height = 0

        self.max_x_bound = self.params.max_res if self.params.max_res > 0 else self.bounds[0]
        self.max_y_bound = int(self.params.max_res * self.res_ratio) if self.params.max_res > 0 else self.bounds[1]
        self.min_res_x = max(self.real_res_x, self.params.min_res)
        self.min_res_y = int(self.res_ratio * self.min_res_x)


        self.current_x, self.current_y = self.bounds[0] // 2, self.bounds[1] // 2
        self.current_z = self.find_flyable_height(self._dataset_default_height())

    # Fraction of the dataset size the drone must be able to move away from
    # the center at a starting height. Without this, a height where the camera
    # sees exactly the whole dataset counted as valid, and the drone could not
    # move at all (what happened with the 3x3 sample dataset at 3 m).
    MOVE_ROOM_FRACTION = 0.05

    def _dataset_default_height(self) -> float:
        """Return the active dataset's configured height, or 5 m when it is unknown."""
        height = self.device_command.get_dataset_height()
        return height if height > 0 else 5.0

    def find_flyable_height(self, preferred: float) -> float:
        """
        Find a starting height that is valid at the dataset's center and
        leaves room to move, trying `preferred` first and then stepping down.

        Unlike X/Y, Z has no self-recovery once invalid (see
        `start_pid_controller`'s invalid branch), so a height that doesn't fit
        would leave the drone stuck until the user touched the height slider.

        :param preferred: Height to try first, usually the dataset's own height.
        :return: The first height that fits, or `preferred` if nothing in
            range works (e.g. the Device has no camera parameters yet; the
            height is checked again once they are set, see
            `Controller.change_camera_parameters`).
        """
        candidates = [preferred]
        height = float(int(preferred))
        while height >= 1.0:
            if height < preferred:
                candidates.append(height)
            height -= 1.0
        # A small dataset can only fit below 1 m, narrower than the 1 m steps.
        candidates += [round(h * 0.1, 1) for h in range(9, 0, -1) if h * 0.1 < preferred]

        for candidate in candidates:
            if self._has_room_to_move(candidate):
                return candidate
        return preferred

    def _has_room_to_move(self, height: float) -> bool:
        """Return whether `height` is valid at the center and a bit away from it."""
        dx = max(1, int(self.bounds[0] * self.MOVE_ROOM_FRACTION))
        dy = max(1, int(self.bounds[1] * self.MOVE_ROOM_FRACTION))
        center_x, center_y = int(self.bounds[0] // 2), int(self.bounds[1] // 2)
        for x, y in ((center_x, center_y), (center_x + dx, center_y + dy), (center_x - dx, center_y - dy)):
            valid, _, _ = self.device_command.is_position_valid(x=x, y=y, z=height)
            if not valid:
                return False
        return True

    def update_pid_parameters(self) -> None:
        """Reload X/Y PID gains for the current fly mode and reset their velocity state."""
        self.pid_controller_x.reset_velocity()
        self.pid_controller_y.reset_velocity()
        self.pid_controller_x.set_parameters(self._get_pid_parameters('x'))
        self.pid_controller_y.set_parameters(self._get_pid_parameters('y'))
        self.pid_controller_x.waypoint_mode = True if self.fly_mode else False
        self.pid_controller_y.waypoint_mode = True if self.fly_mode else False

    def _get_pid_parameters(self, axis: str) -> PIDParameters:
        """
        Retrieve PID parameters based on the axis and mode (freemode/waypoint).
        """
        mode = 'waypoint' if self.fly_mode else 'freemode'
        if axis == "z":
            return PIDParameters(
                Kp=getattr(self.config, f'PID_{axis}_Kp'),
                Kd=getattr(self.config, f'PID_{axis}_Kd'),
                Ki=getattr(self.config, f'PID_{axis}_Ki'),
                drag=getattr(self.config, f'PID_{axis}_drag'),
                max_integral_error=getattr(self.config, f'PID_{axis}_max_integral_error'),
                max_velocity=getattr(self.config, f'PID_{axis}_max_velocity'),
                min_velocity=getattr(self.config, f'PID_{axis}_min_velocity')
            )
        return PIDParameters(
            Kp=getattr(self.config, f'PID_{axis}_Kp_{mode}'),
            Kd=getattr(self.config, f'PID_{axis}_Kd_{mode}'),
            Ki=getattr(self.config, f'PID_{axis}_Ki_{mode}'),
            drag=getattr(self.config, f'PID_{axis}_drag_{mode}'),
            max_integral_error=getattr(self.config, f'PID_{axis}_max_integral_error_{mode}'),
            max_velocity=getattr(self.config, f'PID_{axis}_max_velocity_{mode}'),
            min_velocity=getattr(self.config, f'PID_{axis}_min_velocity_{mode}')
        )

    def _initialize_pid_controllers(self) -> None:
        """
        Initialize PID controllers with appropriate parameters.
        """
        self.pid_controller_x = self._create_pid_controller(self.current_x, self._get_pid_parameters('x'))
        self.pid_controller_y = self._create_pid_controller(self.current_y, self._get_pid_parameters('y'))
        self.pid_controller_z = self._create_pid_controller(self.current_z, self._get_pid_parameters('z'), waypoint_mode=False)
        # self.pid_controller_z = self._create_pid_controller(self.res_x, self._get_pid_parameters('z'), waypoint_mode=False)

    def _create_pid_controller(self, start_position: int, parameters: PIDParameters, waypoint_mode: bool = False) -> DronePIDController:
        """
        Helper method to create a PID controller.
        """
        return DronePIDController(
            start_position=start_position,
            initial_setpoint=start_position,
            parameters=parameters,
            waypoint_mode=waypoint_mode,
        )

    def execute_absolute_waypoint(self, waypoint: tuple) -> None:
        """Move toward an absolute (x, y, z) waypoint by converting it to relative PID setpoints."""
        # Setpoint is supposed to be relative for now, so first convert to that
        relative_waypoint_x = waypoint[0] - self.current_x
        relative_waypoint_y = waypoint[1] - self.current_y
        relative_waypoint_z = waypoint[2] - self.current_z

        if relative_waypoint_x:
            self.pid_controller_x.update_setpoint(relative_waypoint_x)
        if relative_waypoint_y:
            self.pid_controller_y.update_setpoint(relative_waypoint_y)
        if relative_waypoint_z:
            self.pid_controller_z.update_setpoint(relative_waypoint_z)

        self.current_absolute_setpoint_x = waypoint[0]
        self.current_absolute_setpoint_y = waypoint[1]
        self.current_absolute_setpoint_z = waypoint[2]

    def get_absolute_setpoint(self) -> tuple[float, float]:
        """Return the current absolute (x, y) setpoint."""
        return self.current_absolute_setpoint_x, self.current_absolute_setpoint_y

    def is_ready_with_waypoint(self) -> bool:
        """Return whether the drone is within target margin of its absolute setpoint, zeroing relative setpoints if so."""
        if (self.current_absolute_setpoint_x - self.config.target_margin < self.current_x < self.current_absolute_setpoint_x + self.config.target_margin and
                self.current_absolute_setpoint_y - self.config.target_margin < self.current_y < self.current_absolute_setpoint_y + self.config.target_margin and
                self.current_absolute_setpoint_z - 0.2 < self.current_z < self.current_absolute_setpoint_z + 0.2):
            # self.current_absolute_setpoint_z - self.config.target_margin < self.res_x < self.current_absolute_setpoint_z + self.config.target_margin):
            self.pid_controller_x.update_setpoint(0)  # Is relative, so the same as current location
            self.pid_controller_y.update_setpoint(0)  # Is relative, so the same as current location
            self.pid_controller_z.update_setpoint(0)  # Is relative, so the same as current location
            return True
        return False

    def set_fly_mode(self, mode: int) -> None:
        """Switch flight mode (0 = relative/freemode, 1 = waypoint) and resync setpoints accordingly."""
        self.fly_mode = mode
        if self.fly_mode == 0:
            if self.relative_setpoint_x != 0:
                self.pid_controller_x.update_setpoint(self.relative_setpoint_x)
                self.current_absolute_setpoint_x = self.pid_controller_x.setpoint
                self.relative_setpoint_x = 0

            if self.relative_setpoint_y != 0:
                self.pid_controller_y.update_setpoint(self.relative_setpoint_y)
                self.current_absolute_setpoint_y = self.pid_controller_y.setpoint
                self.relative_setpoint_y = 0
            # self.current_absolute_setpoint_z = self.res_x
        if self.fly_mode == 1:  # Go back to last waypoint
            self.current_absolute_setpoint_x = self.last_absolute_setpoint_x if self.last_absolute_setpoint_x is not None else self.current_x
            self.current_absolute_setpoint_y = self.last_absolute_setpoint_y if self.last_absolute_setpoint_y is not None else self.current_y
            self.current_absolute_setpoint_z = self.last_absolute_setpoint_z if self.last_absolute_setpoint_z is not None else self.current_z
            # self.current_absolute_setpoint_z = self.last_absolute_setpoint_z if self.last_absolute_setpoint_z is not None else self.res_x
        self.update_pid_parameters()

    def _consume_relative_setpoints_if_needed(self) -> None:
        """
        In fly_mode 0, consume relative setpoint deltas once per PID tick.
        """
        if self.fly_mode != 0:
            return

        self.pid_controller_x.update_setpoint(self.relative_setpoint_x)
        self.relative_setpoint_x = 0
        self.current_absolute_setpoint_x = self.pid_controller_x.setpoint

        self.pid_controller_y.update_setpoint(self.relative_setpoint_y)
        self.relative_setpoint_y = 0
        self.current_absolute_setpoint_y = self.pid_controller_y.setpoint

        with self.height_lock:
            self.pid_controller_z.update_setpoint(self.relative_setpoint_z)
            self.relative_setpoint_z = 0
            self.current_absolute_setpoint_z = self.pid_controller_z.setpoint

    def move(self, x: float | None, y: float | None, z: float | None) -> None:
        """
        Update current simulated position and PID controller positions.

        :param x: New X position. None leaves unchanged.
        :param y: New Y position. None leaves unchanged.
        :param z: New Z position. None leaves unchanged.
        :return: None.
        """
        if x is not None:
            self.pid_controller_x.update_drone_position(value=x)
            self.current_x = x

        if y is not None:
            self.pid_controller_y.update_drone_position(value=y)
            self.current_y = y

        if z is not None:
            self.pid_controller_z.update_drone_position(value=z)
            self.current_z = z

    def _scale_xy_velocity(self, velocity_x: float, velocity_y: float) -> tuple[float, float]:
        """
        Scale X/Y velocities together while respecting configured max velocities.

        If max_velocity is None, 0, or negative, that axis is treated as unlimited.
        """

        max_x = self.pid_controller_x.parameters.max_velocity
        max_y = self.pid_controller_y.parameters.max_velocity

        has_max_x = max_x is not None and max_x > 0
        has_max_y = max_y is not None and max_y > 0

        # No limits configured, so leave velocities untouched.
        if not has_max_x and not has_max_y:
            return velocity_x, velocity_y

        scale = 1.0

        if has_max_x and abs(velocity_x) > max_x:
            scale = min(scale, max_x / abs(velocity_x))

        if has_max_y and abs(velocity_y) > max_y:
            scale = min(scale, max_y / abs(velocity_y))

        return velocity_x * scale, velocity_y * scale

    def _store_pid_timing(self, timer: Timer) -> None:
        """
        Store recent PID loop timings.

        :param timer: Timer used for the current PID iteration.
        :return: None.
        """
        if len(self.pid_times) > 5:
            self.pid_times = self.pid_times[-5:]

        self.pid_times.append(timer.get_timings()["real_time"])

    def start_pid_controller(self) -> None:
        """
        Run the PID movement loop.

        The PID controllers output velocity values. Position updates are applied
        using the controller timestep, so movement is time-based instead of
        tick-based:

            new_position = old_position + velocity * dt

        This keeps movement consistent even when image rendering or inference changes
        the visible frame rate.

        `Timer` is constructed once, outside the loop, and reused every
        iteration via `with timer:` re-entering it, not re-instantiated
        inside the loop -- `Timer.__init__` creates two
        `multiprocessing.Event()` objects, which is expensive enough
        (especially on Windows) to do 20 times a second that it broke the
        `fps=20` pacing itself (observed spinning at 1000+ iterations/sec
        instead) and was severe enough to delay this component's own gRPC
        server from finishing startup. Most visible with no active dataset,
        where `is_position_valid` below fails fast on every call (a clean
        `FAILED_PRECONDITION` from Device, not a bug) so there's nothing else
        in the loop to dominate that cost.
        """
        fail_counter = 0
        position_was_invalid = False
        timer = Timer("PID iteration", fps=20, print_time=False)

        while True:
            with timer:
                with self.manual_move_lock:
                    self._consume_relative_setpoints_if_needed()

                    velocity_x = self.pid_controller_x.update_state()
                    velocity_y = self.pid_controller_y.update_state()

                    velocity_x, velocity_y = self._scale_xy_velocity(
                        velocity_x,
                        velocity_y,
                    )

                    self.pid_controller_x.velocity = velocity_x
                    self.pid_controller_y.velocity = velocity_y

                    dt_x = getattr(self.pid_controller_x, "last_dt", 0.1)
                    dt_y = getattr(self.pid_controller_y, "last_dt", 0.1)

                    with self.height_lock:
                        last_z_integral = self.pid_controller_z.I

                        velocity_z = self.pid_controller_z.update_state()
                        self.pid_controller_z.velocity = velocity_z

                        dt_z = getattr(self.pid_controller_z, "last_dt", 0.1)

                        proposed_z = (
                                self.pid_controller_z.drone_position
                                + self.pid_controller_z.velocity * dt_z
                        )

                    proposed_x = (
                            self.pid_controller_x.drone_position
                            + self.pid_controller_x.velocity * dt_x
                    )
                    proposed_y = (
                            self.pid_controller_y.drone_position
                            + self.pid_controller_y.velocity * dt_y
                    )

                    valid, x_difference, y_difference = self.device_command.is_position_valid(
                            x=int(proposed_x),
                            y=int(proposed_y),
                            z=proposed_z,
                        )
                    if not valid:
                        self.pid_controller_x.reset_velocity()
                        self.pid_controller_y.reset_velocity()

                        if fail_counter > 5:
                            fail_counter = 0
                            self.pid_controller_x.update_drone_position(self.current_x + x_difference)
                            self.pid_controller_y.update_drone_position(self.current_y + y_difference)
                            self.pid_controller_x.update_setpoint(0)
                            self.pid_controller_y.update_setpoint(0)
                        else:
                            fail_counter += 1

                        # Only log the start of a streak of invalid positions, not every tick.
                        if not position_was_invalid:
                            self.logger.warning(
                                "Invalid proposed position, resetting velocity."
                            )
                        position_was_invalid = True

                        with self.height_lock:
                            self.pid_controller_z.reset_velocity()
                            self.pid_controller_z.I = last_z_integral

                        self._store_pid_timing(timer)
                        continue

                    position_was_invalid = False
                    self.current_x = proposed_x
                    self.current_y = proposed_y

                    with self.height_lock:
                        self.current_z = proposed_z

                    self.device_command.send_velocities(
                        x=self.pid_controller_x.velocity,
                        y=self.pid_controller_y.velocity,
                        z=self.pid_controller_z.velocity,
                    )

                    self.device_command.send_positions(
                        current_x=self.current_x,
                        current_y=self.current_y,
                        current_z=self.current_z,
                    )

                    self.pid_controller_x.update_drone_position(self.current_x)
                    self.pid_controller_y.update_drone_position(self.current_y)

                    with self.height_lock:
                        self.pid_controller_z.update_drone_position(self.current_z)

                    self._store_pid_timing(timer)

    def update_relative_setpoints(self, relative_setpoint_x: float, relative_setpoint_y: float) -> None:
        """
        Updates the relative setpoints.

        :param relative_setpoint_x: Setpoint given by the drone controller
        :param relative_setpoint_y: Setpoint gives by the drone controller
        """
        self.relative_setpoint_x = relative_setpoint_x
        self.relative_setpoint_y = relative_setpoint_y

    def update_height_setpoint(self, zoom_in_x: float) -> None:
        """
        Update relative height setpoint from zoom input.

        The current scale maps one input unit to 0.01 height units.

        :param zoom_in_x: Height/zoom input value.
        :return: None.
        """
        self.relative_setpoint_z = zoom_in_x
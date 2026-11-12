import argparse
import math
import multiprocessing
import queue
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import yaml
from torchvision.utils import draw_segmentation_masks

from controller.config.config_parser import Config
from controller.config.max_params import Params
from controller.core.commands.analyzer_client import AnalyzerClient
from controller.core.commands.device_client import DeviceClient
from controller.core.simulation.sim_controls import SimulationBasicControls
from controller.core.visualize.combine_boxes import CombineBoxes
from controller.proto.device_pb2 import ImageResponse
from elements.datatypes.inference_results import (
    ObjectDetectionResult,
    SegmentationResult,
)
from elements.datatypes.options import ParameterOption
from elements.datatypes.position import Position
from elements.shared_frame import resolve_image
from elements.utils.logger import Logger
from elements.utils.misc import smart_round
from elements.utils.timer import Timer


class Controller:
    """
    Main Controller.

    This class coordinates the simulator. It talks to the Device component for
    drone state and image data, talks to Analyzer for inference, manages PID
    movement controls, handles waypoints, and exposes runtime settings used by
    the gRPC server and Client.
    """
    PIDValues = dict[str, dict[str, float]]
    PIDMode = Literal["freemode", "waypoint"]

    def __init__(self, args: argparse.Namespace) -> None:
        """
        Initialize Controller.

        :param args: Parsed command-line arguments containing runtime bounds
            such as `max_res` and `min_res`.
        """
        self.logger = Logger.setup_logger()
        self.config = Config()

        self.parameters: list[ParameterOption] | None = None

        self.height_lock = threading.Lock()
        self.lock = threading.Lock()

        self.params = Params()
        self.params.max_res = args.max_res
        self.params.min_res = args.min_res

        self.trigger_rate = 0.1
        self.demo_mode = False
        self.simulation_on = False
        self.image_path: str | None = None
        self.processed_image_path: str | None = None
        self.save_image_timer: Timer | None = None
        self.sim_thread: threading.Thread | None = None
        self.stop_event = multiprocessing.Event()

        self.combine_boxes = CombineBoxes()

        self.waypoint_queue: queue.Queue[tuple[float, float, float]] = queue.Queue()

        self.device_command = DeviceClient()
        self.analyzer_command = AnalyzerClient()

        self.controls = SimulationBasicControls(
            config=self.config,
            params=self.params,
            device_command=self.device_command,
            height_lock=self.height_lock,
        )

    def start_demo_mode(self) -> None:
        """Enable demo mode."""
        self.demo_mode = True

    def stop_demo_mode(self) -> None:
        """Disable demo mode."""
        self.demo_mode = False

    def get_trigger_rate(self) -> float:
        """
        Return the current image save trigger rate.

        :return: Trigger rate in Hz.
        """
        return self.trigger_rate

    def change_trigger_rate(self, trigger_rate: float) -> float:
        """
        Update the image save trigger rate.

        :param trigger_rate: New trigger rate in Hz.
        :return: Updated trigger rate.
        """
        self.trigger_rate = float(trigger_rate)
        if self.save_image_timer is not None:
            self.save_image_timer.set_fps(fps=self.trigger_rate)
        return self.trigger_rate

    def change_height(self, height: float) -> float:
        """
        Set the current drone height.

        Unlike X/Y, the height PID controller has no self-recovery when its
        target becomes invalid (e.g. too high for the active dataset's
        resolution to cover the ground area from): X/Y get nudged back into
        range after repeated failures, but Z would just keep proposing the
        same unreachable height forever, spamming "Invalid proposed
        position" warnings until something else (like a dataset switch)
        resets it. So this validates the requested height against the
        current X/Y up front and steps it down until it's reachable, rather
        than ever handing the PID controller a height it can't achieve.

        :param height: Requested height value.
        :return: The height that was actually applied (may differ from `height`
            if it had to be stepped down to stay valid).
        """
        with self.height_lock:
            valid_height = self._find_valid_height(
                x=self.controls.current_x,
                y=self.controls.current_y,
                preferred=height,
            )

            if valid_height is None:
                valid_height = self.controls.current_z
            elif valid_height != height:
                self.logger.warning(
                    f"Requested height {height} is invalid at the current position, using {valid_height} instead."
                )

            self.controls.current_z = valid_height
            self.controls.pid_controller_z.update_drone_position(valid_height)
            self.controls.pid_controller_z.update_setpoint(relative_setpoint=valid_height, absolute=True)
            self.controls.current_absolute_setpoint_z = valid_height

            return valid_height

    def _find_valid_height(self, x: float, y: float, preferred: float) -> float | None:
        """
        Find a height valid at (x, y), starting from `preferred` and
        stepping down.

        Uses a coarse 1.0 pass first, then falls back to a finer 0.1 pass
        over the low end -- a small dataset combined with the default (fairly
        large) camera parameters can have a valid window narrower than 1.0
        (e.g. valid at 0.3 but not at 1 or 2), which the coarse pass alone
        would step right over.

        :param x: X position to check validity at.
        :param y: Y position to check validity at.
        :param preferred: Height to try first.
        :return: A valid height, or None if nothing in range works.
        """
        height = preferred
        while height > 0:
            valid, _, _ = self.is_position_valid(current_x=int(x), current_y=int(y), current_z=height)
            if valid:
                return height
            height -= 1.0

        height = 1.0
        while height > 0:
            height -= 0.1
            if height <= 0:
                break
            valid, _, _ = self.is_position_valid(current_x=int(x), current_y=int(y), current_z=height)
            if valid:
                return height

        return None

    def get_height(self) -> float:
        """Return the current drone height."""
        return self.controls.current_z

    def start_simulation(self, simulation_name: str | None = None) -> None:
        """
        Start periodic image saving.

        :return: None.
        """
        self.stop_event.clear()

        with self.lock:
            if self.simulation_on:
                return

            self.simulation_on = True

        if simulation_name is None:
            folder_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        else:
            folder_name = f"{simulation_name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"

        self.sim_thread = threading.Thread(
            target=self.save_image_loop,
            args=(folder_name,),
            daemon=True,
        )
        self.sim_thread.start()

    def save_image_loop(self, folder_name: str) -> None:
        """
        Periodically request saving of raw and processed images.

        :param folder_name: Output folder name.
        :return: None.
        """

        while not self.stop_event.is_set():
            with self.lock:
                if not self.simulation_on:
                    break

                if self.is_ready():
                    self.simulation_on = False
                    self.stop_event.set()
                    break

            image_path = None
            processed_path = None

            with Timer(
                    "Saving image from controller component",
                    fps=self.trigger_rate,
                    print_time=False,
                    stop_event=self.stop_event,
            ) as self.save_image_timer:
                image_path, processed_path = self.device_command.save_image(
                    folder_name,
                    stop_event=self.stop_event,
                )

            if self.stop_event.is_set():
                break

            with self.lock:
                if not self.simulation_on:
                    break

                self.image_path = image_path
                self.processed_image_path = processed_path

        self.save_image_timer = None

    def stop_simulation(self) -> None:
        """
        Stop periodic image saving.

        :return: None.
        """
        with self.lock:
            self.simulation_on = False

        # Wake anything waiting inside Timer.wait_until()
        self.stop_event.set()

        # Also wake the current timer directly if it exists
        if self.save_image_timer is not None:
            self.save_image_timer.interrupt_wait()

        if self.sim_thread is not None and self.sim_thread.is_alive():
            self.sim_thread.join()

        self.controls.set_fly_mode(mode=0)
        self.clear_waypoints()

    def get_bounds(self) -> tuple[float, float]:
        """Return the active dataset's (width, height) bounds."""
        bound_x, bound_y = self.device_command.get_bounds()
        return bound_x, bound_y

    def is_position_valid(
        self, current_x: int, current_y: int, current_z: float | None = None, margin: float | None = None
    ) -> tuple[bool, float, float]:
        """
        Check whether a position is valid at the current height.

        :param current_x: X position.
        :param current_y: Y position.
        :param current_z: Z position.
        :param margin: Margin towards setpoint
        :return: True when Device reports the position is valid.
        """
        if current_z is not None:
            return self.device_command.is_position_valid(
                x=current_x,
                y=current_y,
                z=current_z,
                margin=margin
            )

        return self.device_command.is_position_valid(
            x=current_x,
            y=current_y,
            z=self.controls.current_z,
            margin=margin
        )

    def _draw_segmentation_result(
        self,
        image_np: np.ndarray,
        image_mask: np.ndarray,
        is_mask: bool,
        filter_segmentation: bool,
        invert_segmentation: bool,
    ) -> np.ndarray:
        """
        Apply or return a segmentation result.

        :param image_np: Original RGB image.
        :param image_mask: Segmentation mask image.
        :param is_mask: Whether to overlay a mask on the original image.
        :param filter_segmentation: Whether to use the mask as a hard filter.
        :param invert_segmentation: Whether to invert the mask.
        :return: Visualized segmentation image.
        """
        if not is_mask:
            return image_mask

        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1)

        mask_tensor = torch.from_numpy(image_mask)
        if mask_tensor.ndim == 3:
            mask_tensor = mask_tensor.any(dim=2)

        if invert_segmentation:
            mask_tensor = ~mask_tensor.bool()
        else:
            mask_tensor = mask_tensor.bool()

        alpha = 1.0 if filter_segmentation else 0.6
        color = (0, 0, 0)

        result = draw_segmentation_masks(
            image=image_tensor,
            masks=mask_tensor,
            alpha=alpha,
            colors=color,
        )

        return result.permute(1, 2, 0).numpy()

    def predict(
        self,
        view_response: ImageResponse,
        is_mask: bool,
        filter_segmentation: bool = False,
        invert_segmentation: bool = False,
    ) -> tuple[np.ndarray, str, str]:
        """
        Run Analyzer inference on a Device view response and visualize the result.

        :param view_response: Device `ImageResponse`, carrying either a
            shared-memory frame handle or JPEG `image_data`.
        :param is_mask: Whether segmentation results should be overlaid as masks.
        :param filter_segmentation: Whether segmentation should be used as a hard filter.
        :param invert_segmentation: Whether to invert segmentation masks.
        :return: Tuple of visualized image, model type, and model name.
        """
        image_np = resolve_image(view_response)

        result = self.analyzer_command.predict(image=image_np)

        if result is None:
            return image_np, "", ""

        if isinstance(result, ObjectDetectionResult):
            self.combine_boxes.set_boxes(result.boxes)
            image_np = self.combine_boxes.apply(image_np)
            return image_np, result.model_type, result.model_name

        if isinstance(result, SegmentationResult):
            image_np = self._draw_segmentation_result(
                image_np=image_np,
                image_mask=result.image,
                is_mask=is_mask,
                filter_segmentation=filter_segmentation,
                invert_segmentation=invert_segmentation,
            )
            return image_np, result.model_type, result.model_name

        return image_np, "", ""

    def overwrite_pid_config(self, mode: str) -> None:
        """Snapshot the current PID controller gains/drag and persist them for `mode`."""
        x_Kp = self.controls.pid_controller_x.parameters.Kp
        y_Kp = self.controls.pid_controller_y.parameters.Kp
        z_Kp = self.controls.pid_controller_z.parameters.Kp
        x_Ki = self.controls.pid_controller_x.parameters.Ki
        y_Ki = self.controls.pid_controller_y.parameters.Ki
        z_Ki = self.controls.pid_controller_z.parameters.Ki
        x_Kd = self.controls.pid_controller_x.parameters.Kd
        y_Kd = self.controls.pid_controller_y.parameters.Kd
        z_Kd = self.controls.pid_controller_z.parameters.Kd
        x_drag = self.controls.pid_controller_x.parameters.drag
        y_drag = self.controls.pid_controller_y.parameters.drag
        z_drag = self.controls.pid_controller_z.parameters.drag
        values = {
            "x": {"Kp": x_Kp, "Ki": x_Ki, "Kd": x_Kd, "drag": x_drag},
            "y": {"Kp": y_Kp, "Ki": y_Ki, "Kd": y_Kd, "drag": y_drag},
            "z": {"Kp": z_Kp, "Ki": z_Ki, "Kd": z_Kd, "drag": z_drag},
        }
        self.update_pid_config(mode=mode, values=values)

    def set_parameter(self, key: Any, value: Any) -> None:
        """
        Set an Analyzer runtime parameter.

        :param key: Parameter key.
        :param value: New parameter value.
        :return: None.
        """
        self.analyzer_command.set_parameter(key=key, value=value)

    def get_info(self) -> tuple[float, float, str, str, str, str, str, str] | None:
        """
        Return current drone info from Device.

        :return: Drone info tuple.
        """
        return self.device_command.get_drone_info()

    def get_parameter_options(self) -> tuple[list[ParameterOption], str]:
        """
        Return Analyzer parameter options.

        :return: Tuple of options and model type.
        """
        return self.analyzer_command.get_parameter_options()

    def set_model(self, model_name: str) -> tuple[list[ParameterOption], str]:
        """
        Set the active Analyzer model.

        :param model_name: Model key.
        :return: Tuple of parameter options and model type.
        """
        return self.analyzer_command.set_model(model=model_name)

    def get_model_options(self) -> tuple[list[str], str]:
        """
        Return available Analyzer models.

        :return: Tuple of model keys and the active model key.
        """
        return self.analyzer_command.get_model_options()

    def get_coordinates(self) -> tuple[str, str]:
        """
        Return coordinates for the current drone position.

        :return: Tuple `(lon, lat)`.
        """
        return self.device_command.get_coordinates(
            x=self.controls.current_x,
            y=self.controls.current_y,
        )

    def reload_settings(self) -> None:
        """
        Reload simulation bounds and resolution settings.

        :return: None.
        """
        self.controls.reload_settings()

    def update_max_speed_value(self, max_speed: float) -> None:
        """
        Update maximum X/Y PID velocity.

        :param max_speed: New maximum speed.
        :return: None.
        """
        self.controls.pid_controller_x.parameters.max_velocity = max_speed
        self.controls.pid_controller_y.parameters.max_velocity = max_speed

    def get_max_speed_value(self) -> float:
        """
        Return current maximum X PID velocity.

        :return: Maximum velocity.
        """
        return self.controls.pid_controller_x.parameters.max_velocity

    def reset_pid_values(self) -> None:
        """
        Reset PID controllers to configuration defaults.

        :return: None.
        """
        self.controls._initialize_pid_controllers()

    def set_fly_mode(self, mode: bool) -> None:
        """
        Set flight mode.

        :param mode: False/0 for relative control, True/1 for waypoint mode.
        :return: None.
        """
        self.controls.set_fly_mode(int(mode))

    def clear_waypoints(self) -> None:
        """
        Clear all queued waypoints safely.

        :return: None.
        """
        while True:
            try:
                self.waypoint_queue.get_nowait()
                self.waypoint_queue.task_done()
            except queue.Empty:
                break

    def remove_last_waypoint(self) -> bool:
        """
        Remove the most recently queued waypoint, if any.

        Waypoints are otherwise consumed in FIFO order (`waypoint_queue.get()`
        in `execute_waypoints`), so removing "the last one added" means
        popping from the opposite end of the underlying deque rather than
        `get()`-ing the front.

        :return: True if a waypoint was removed, False if the queue was empty.
        """
        with self.waypoint_queue.mutex:
            if not self.waypoint_queue.queue:
                return False
            self.waypoint_queue.queue.pop()

        self.waypoint_queue.task_done()
        return True

    def is_ready(self) -> bool:
        """
        Return whether the controller has no pending waypoint work.

        :return: True when no waypoints are pending and setpoints exist.
        """
        return (
            self.waypoint_queue.unfinished_tasks == 0
            and self.controls.current_absolute_setpoint_x is not None
            and self.controls.current_absolute_setpoint_y is not None
        )

    def get_view_bytes(
        self,
        resize_width: int = 1920,
        resize_height: int = 1080,
    ) -> ImageResponse | None:
        """
        Return the current camera view response from Device.

        :param resize_width: Requested image width.
        :param resize_height: Requested image height.
        :return: The Device `ImageResponse` (shared-memory handle or JPEG bytes), or None.
        """
        return self.device_command.get_image_bytes(
            resize_width=resize_width,
            resize_height=resize_height,
        )

    def load_dataset(self, dataset_name: str) -> None:
        """
        Load a dataset and reset drone position to the dataset center.

        :param dataset_name: Dataset key.
        :return: None.
        """
        self.device_command.change_dataset(dataset_name=dataset_name)
        bound_x, bound_y = self.device_command.get_bounds()

        with self.controls.manual_move_lock:
            self.controls.move(x=bound_x // 2, y=bound_y // 2, z=5)
            self.controls.current_absolute_setpoint_x = self.controls.current_x
            self.controls.current_absolute_setpoint_y = self.controls.current_y
            self.controls.current_absolute_setpoint_z = self.controls.current_z

            self.controls.pid_controller_x.reset_velocity()
            self.controls.pid_controller_y.reset_velocity()
            self.controls.pid_controller_z.reset_velocity()

    def get_minimap(self) -> tuple | None:
        """
        Return active minimap data from Device.

        :return: Minimap tuple or None.
        """
        return self.device_command.get_minimap()

    def get_dataset_info(
        self,
    ) -> tuple[str, str, float, float, float, float, float, float]:
        """
        Return active dataset metadata from Device.

        :return: Dataset info tuple.
        """
        return self.device_command.get_dataset_info()

    def get_dataset_options(self) -> tuple[list[str], str]:
        """
        Return available dataset keys.

        :return: Tuple of dataset keys and the active dataset key.
        """
        return self.device_command.get_dataset_options()

    def update_pid_value(self, axis: str, pid: str, value: float) -> None:
        """
        Update one PID parameter.

        :param axis: Axis name: `x`, `y`, or `z`.
        :param pid: Parameter name: `p`, `i`, `d`, or `drag`.
        :param value: New value.
        :return: None.
        """
        value = float(smart_round(value))
        axis = axis.lower()
        pid = pid.lower()

        controller_map = {
            "x": self.controls.pid_controller_x,
            "y": self.controls.pid_controller_y,
            "z": self.controls.pid_controller_z,
        }

        pid_map = {
            "p": "Kp",
            "i": "Ki",
            "d": "Kd",
            "drag": "drag",
        }

        pid_controller = controller_map.get(axis)
        param_name = pid_map.get(pid)

        if pid_controller is None or param_name is None:
            self.logger.warning(f"Unknown PID update: axis={axis}, pid={pid}")
            return

        setattr(pid_controller.parameters, param_name, value)

    def update_relative_setpoints(self, direction: float, amplitude: float) -> None:
        """
        Change setpoints relative to the drone.

        :param direction: Direction in degrees. 0 is right, 90 is up, 180 is left,
            and 270 is down.
        :param amplitude: Relative movement amplitude.
        :return: None.
        """
        direction_radians = math.radians(direction)

        amplitude_x = amplitude * math.cos(direction_radians)
        amplitude_y = amplitude * math.sin(direction_radians)

        relative_setpoint_x = amplitude_x * self.config.relative_setpoint_multiplier
        relative_setpoint_y = amplitude_y * self.config.relative_setpoint_multiplier

        self.controls.update_relative_setpoints(
            relative_setpoint_x=relative_setpoint_x,
            relative_setpoint_y=relative_setpoint_y,
        )

    def queue_waypoint(self, x: float, y: float, z: float) -> tuple[float, float, float, bool]:
        """
        Queue an absolute waypoint, clipped to the nearest position the drone
        can actually reach at its target height.

        :param x: Requested waypoint X coordinate.
        :param y: Requested waypoint Y coordinate.
        :param z: Requested waypoint height, or a falsy value to keep the
            current height setpoint.
        :return: The (possibly clipped) x, y, z that was actually queued, and
            whether clipping was needed.
        """
        target_z = z if z else self.controls.pid_controller_z.setpoint
        resolved_x, resolved_y, resolved_z, was_adjusted, reachable = self._resolve_waypoint(x, y, target_z)

        if not reachable:
            self.logger.warning(
                f"Waypoint ({x}, {y}) is not reachable at any height; queuing the closest attempt."
            )

        self.waypoint_queue.put((resolved_x, resolved_y, resolved_z))
        return resolved_x, resolved_y, resolved_z, was_adjusted

    def _resolve_waypoint(
        self,
        x: float,
        y: float,
        z: float,
    ) -> tuple[float, float, float, bool, bool]:
        """
        Resolve a requested waypoint to one the drone can actually reach.

        First clips X/Y to the nearest position valid at height `z` (the
        drone's camera crop needs room around its center, so a click near the
        edge of the minimap -- or the very edge itself -- can be outside
        what's actually reachable). If no X/Y position works at all at that
        height (the requested altitude's ground coverage is simply wider than
        the dataset), steps the height down until one does.

        :param x: Requested X coordinate.
        :param y: Requested Y coordinate.
        :param z: Requested height.
        :return: `(x, y, z, was_adjusted, reachable)`. `reachable` is False
            only if no valid position could be found even at height 0.
        """
        was_adjusted = False

        for _ in range(300):
            valid, x_difference, y_difference = self.is_position_valid(
                current_x=int(x),
                current_y=int(y),
                current_z=z,
            )

            if valid:
                return x, y, z, was_adjusted, True

            was_adjusted = True

            if x_difference or y_difference:
                x += x_difference
                y += y_difference
            else:
                # No X/Y position works at this height at all -- the only way
                # to make room is to come down. A coarse step keeps this from
                # exhausting the iteration budget on a large overshoot (e.g. a
                # waypoint queued at one height, then re-resolved much later
                # at a far higher one) before ever reaching a reachable height.
                z -= 1.0
                if z < 0:
                    return x, y, z, was_adjusted, False

        return x, y, z, was_adjusted, False

    def change_zoom(self, zoom: float) -> None:
        """
        Apply zoom input as a height setpoint change.

        :param zoom: Zoom/height input.
        :return: None.
        """
        self.update_height_setpoint(zoom_in_x=zoom)

    def update_height_setpoint(self, zoom_in_x: float) -> None:
        """
        Update relative height setpoint.

        :param zoom_in_x: Height/zoom input.
        :return: None.
        """
        self.controls.update_height_setpoint(zoom_in_x=zoom_in_x)

    def get_pid_info(self) -> tuple:
        """
        Return live PID P/I/D terms and drag values.

        :return: PID telemetry tuple.
        """
        return (
            self.controls.pid_controller_x.P,
            self.controls.pid_controller_y.P,
            self.controls.pid_controller_z.P,
            self.controls.pid_controller_x.I,
            self.controls.pid_controller_y.I,
            self.controls.pid_controller_z.I,
            self.controls.pid_controller_x.D,
            self.controls.pid_controller_y.D,
            self.controls.pid_controller_z.D,
            self.controls.pid_controller_x.parameters.drag,
            self.controls.pid_controller_y.parameters.drag,
            self.controls.pid_controller_z.parameters.drag,
        )

    def get_pid_config(self) -> tuple:
        """
        Return current PID configuration values.

        :return: PID config tuple.
        """
        return (
            self.controls.pid_controller_x.parameters.Kp,
            self.controls.pid_controller_y.parameters.Kp,
            self.controls.pid_controller_z.parameters.Kp,
            self.controls.pid_controller_x.parameters.Ki,
            self.controls.pid_controller_y.parameters.Ki,
            self.controls.pid_controller_z.parameters.Ki,
            self.controls.pid_controller_x.parameters.Kd,
            self.controls.pid_controller_y.parameters.Kd,
            self.controls.pid_controller_z.parameters.Kd,
            self.controls.pid_controller_x.parameters.drag,
            self.controls.pid_controller_y.parameters.drag,
            self.controls.pid_controller_z.parameters.drag,
        )

    def get_task_info(self) -> tuple[Position, list[Position]]:
        """
        Return current target setpoint and queued waypoints.

        :return: Tuple of current setpoint and queued waypoints.
        """
        x, y = self.controls.get_absolute_setpoint()
        setpoint = Position(x=x, y=y)

        queued_waypoints = [
            Position(waypoint[0], waypoint[1], waypoint[2])
            for waypoint in list(self.waypoint_queue.queue)
        ]

        return setpoint, queued_waypoints

    def change_camera_parameters(
        self,
        fov: float,
        focal_length: float,
        sensor_width_metric: float,
        sensor_height_metric: float,
        sensor_width_pixels: float,
        sensor_height_pixels: float,
    ) -> tuple[float, float, float, float, float, float] | None:
        """
        Update Device camera parameters.

        A new lens or sensor changes how much ground the camera sees, so the
        current height is checked again afterwards (see `_refit_height`).

        :return: Updated camera parameter tuple.
        """
        result = self.device_command.change_camera_parameters(
            fov=fov,
            focal_length=focal_length,
            sensor_width_pixels=sensor_width_pixels,
            sensor_height_pixels=sensor_height_pixels,
            sensor_width_metric=sensor_width_metric,
            sensor_height_metric=sensor_height_metric,
        )
        if result is not None:
            self._refit_height()
        return result

    def _refit_height(self) -> None:
        """
        Move the drone to a height that fits when the current one doesn't.

        At startup the height is picked before the client has sent its camera
        settings, so it can't be checked yet; with a wider camera it can also
        stop fitting. Without this the drone could not move at all until the
        user changed the height by hand.
        """
        with self.height_lock:
            current = self.controls.current_z
            if current is None or self.controls.current_x is None:
                return
            valid, _, _ = self.is_position_valid(
                current_x=int(self.controls.current_x),
                current_y=int(self.controls.current_y),
                current_z=current,
            )
            if valid:
                return
            height = self.controls.find_flyable_height(current)
            if height == current:
                return
            self.logger.info(f"Height {current} m does not fit with this camera, using {height} m instead.")
            self.controls.current_z = height
            self.controls.pid_controller_z.update_drone_position(height)
            self.controls.pid_controller_z.update_setpoint(relative_setpoint=height, absolute=True)
            self.controls.current_absolute_setpoint_z = height

    def get_camera_parameters(self) -> tuple[float, float, float, float, float, float, float] | None:
        """
        Return current Device camera parameters plus the current drone height.

        :return: `(fov, focal_length, sensor_width_metric, sensor_height_metric,
            sensor_width_pixels, sensor_height_pixels, height)`, or None on failure.
        """
        camera = self.device_command.get_camera_parameters()
        if camera is None:
            return None
        return (*camera, self.get_height())

    def set_blur_parameter(self, key: str, value: float) -> bool:
        """
        Update one blur effect's amount.

        :param key: Blur name, as returned by `get_blur_options`.
        :param value: New amount.
        :return: True on success, False on failure.
        """
        return self.device_command.set_blur_parameter(key=key, value=value)

    def get_blur_options(self) -> list[ParameterOption]:
        """
        Return every configured blur effect's range and current value.

        :return: List of blur options, empty on failure.
        """
        return self.device_command.get_blur_options()

    def update_pid_config(
            self,
            mode: PIDMode,
            values: PIDValues,
    ) -> None:
        """
        Update Kp, Ki, and Kd in controller/config/config.yaml.

        X and Y are updated inside the selected mode:
            PID_controller.<mode>.x
            PID_controller.<mode>.y

        Z is updated globally:
            PID_controller.z

        Example values:
            {
                "x": {"Kp": 8, "Ki": 8, "Kd": 0},
                "y": {"Kp": 6, "Ki": 4, "Kd": 0},
                "z": {"Kp": 10, "Ki": 50, "Kd": 0},
            }

        Other config values such as drag, min_velocity, max_velocity, screen size,
        target_margin, etc. are left unchanged.
        """
        config_path = Path("config/config.yaml")

        if mode not in {"freemode", "waypoint"}:
            raise ValueError(
                f"Invalid mode '{mode}'. Expected 'freemode' or 'waypoint'."
            )

        allowed_axes = {"x", "y", "z"}
        allowed_pid_keys = {"Kp", "Ki", "Kd", "drag"}

        unknown_axes = set(values.keys()) - allowed_axes
        if unknown_axes:
            raise ValueError(f"Unknown PID axes: {sorted(unknown_axes)}")

        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        pid_config = config.get("PID_controller")
        if pid_config is None:
            raise KeyError("Missing 'PID_controller' section in config.")

        mode_config = pid_config.get(mode)
        if mode_config is None:
            raise KeyError(f"Missing PID mode '{mode}' in config.")

        for axis, axis_values in values.items():
            unknown_pid_keys = set(axis_values.keys()) - allowed_pid_keys
            if unknown_pid_keys:
                raise ValueError(
                    f"Unknown PID keys for axis '{axis}': "
                    f"{sorted(unknown_pid_keys)}"
                )

            if axis in {"x", "y"}:
                axis_config = mode_config.get(axis)
                if axis_config is None:
                    raise KeyError(
                        f"Missing axis '{axis}' in PID mode '{mode}'."
                    )

            else:
                axis_config = pid_config.get("z")
                if axis_config is None:
                    raise KeyError("Missing global PID axis 'z'.")

            for key in allowed_pid_keys:
                if key in axis_values:
                    axis_config[key] = axis_values[key]

        with config_path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(
                config,
                file,
                sort_keys=False,
                default_flow_style=False,
            )

    def execute_waypoints(self) -> None:
        """
        Process queued waypoints sequentially.

        This method blocks forever and is intended to run in a background thread.

        :return: None.
        """

        def safe_task_done() -> None:
            """Mark the current waypoint task done, tolerating a duplicate call."""
            try:
                self.waypoint_queue.task_done()
            except ValueError:
                self.logger.warning(
                    "Waypoint queue task was already marked done elsewhere. "
                    "Ignoring duplicate task_done call."
                )

        while True:
            if not (self.simulation_on or self.demo_mode):
                # Nothing to do until a simulation/demo starts. Without this sleep
                # this loop busy-spins at ~100% of one CPU core, which starves the
                # GIL and was found to add tens of milliseconds of jitter to every
                # other Controller request (e.g. GetView) even while idle.
                time.sleep(0.1)
                continue

            while self.simulation_on or self.demo_mode:
                setpoint = self.waypoint_queue.get(block=True)

                try:
                    # The height may have changed since this waypoint was
                    # queued (e.g. the user zoomed during simulation), which
                    # can leave its X/Y no longer reachable at the current
                    # height -- re-resolve right before flying to it.
                    x, y, z, was_adjusted, reachable = self._resolve_waypoint(
                        setpoint[0], setpoint[1], setpoint[2],
                    )

                    if was_adjusted:
                        self.logger.warning(
                            f"Waypoint ({setpoint[0]}, {setpoint[1]}) at height "
                            f"{setpoint[2]} is out of bounds, adjusted to "
                            f"({x}, {y}) at height {z}."
                        )

                    if not reachable:
                        continue

                    self.controls.execute_absolute_waypoint((x, y, z))

                    while not self.controls.is_ready_with_waypoint():
                        time.sleep(1)

                except Exception:
                    self.logger.error(traceback.format_exc())

                finally:
                    safe_task_done()
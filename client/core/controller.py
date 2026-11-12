import json
import math
import os
import time
from typing import Any, Callable

import cv2
import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from client.config.config_parser import Config, Demo
from client.core.clients.controller_client import NO_ACTIVE_DATASET, ControllerClient, DroneInfo
from client.core.devices.joystick import Joystick
from client.core.devices.keyboard import KeyProcessor
from client.core.dispatcher.command_dispatcher import CommandDispatcher
from client.core.input_devices_controller import InputController
from client.core.minimap_manager import MinimapManager
from elements.datatypes.datatypes import ParameterOption
from elements.image_io import decode_image
from elements.shared_frame import resolve_image
from elements.utils.logger import Logger
from elements.utils.timer import Timer

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

import pygame

# Number of frames the FPS counter averages over before updating.
FPS_UPDATE_INTERVAL = 10


class Controller(QObject):
    """
    Main orchestrator class that connects all subsystems of the drone control application.
    """

    init_requested = pyqtSignal()

    param_set_ready = pyqtSignal(dict)
    blur_set_ready = pyqtSignal(dict)
    camera_params_set_ready = pyqtSignal(dict)
    # Real-world meters per dataset pixel, x and y (0 if the active dataset
    # isn't georeferenced). Drives the speed slider's and the velocity/height
    # info rows' optional "~ X m/s" / "m" labels.
    speed_conversion_ready = pyqtSignal(float, float)
    log_signal = pyqtSignal(str)

    drone_frame = pyqtSignal(np.ndarray)
    minimap_frame = pyqtSignal(np.ndarray)
    fps_ready = pyqtSignal(float)
    waypoints_pending = pyqtSignal(bool)

    drone_info = pyqtSignal(
        str,
        str,
        str,
        str,
        str,
        str,
        bool,
        str,
        str,
    )

    pid_info = pyqtSignal(
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
    )

    pid_config = pyqtSignal(
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
    )

    dataset = pyqtSignal(str)
    model = pyqtSignal(str)
    speed_ready = pyqtSignal(float)

    template_options = pyqtSignal(list)
    dataset_options = pyqtSignal(list)
    model_options = pyqtSignal(list)

    CAMERA_PARAM_CASTERS: dict[str, Callable[[float], float | int]] = {
        "fov": float,
        "focal_length": float,
        "sensor_width_metric": float,
        "sensor_height_metric": float,
        "sensor_width_pixels": int,
        "sensor_height_pixels": int,
    }

    CAMERA_PARAM_UI_KEYS: dict[str, str] = {
        "fov": "FOV",
        "focal_length": "focal_length",
        "sensor_width_metric": "sensor_width_metric",
        "sensor_height_metric": "sensor_height_metric",
        "sensor_width_pixels": "sensor_width_pixels",
        "sensor_height_pixels": "sensor_height_pixels",
    }

    PID_NAME_MAP: dict[str, str] = {
        "kp": "P",
        "ki": "I",
        "kd": "D",
        "drag": "Drag",
    }

    def __init__(
            self,
            input_device: KeyProcessor | Joystick,
            screen_width: int,
            screen_height: int,
            minimap_width: int,
            inference: bool = False,
    ) -> None:
        super().__init__()

        self.logger = Logger.setup_logger()

        self.demo_mode = False
        self.simulation_mode = False

        self._last_frame_time: float | None = None
        self._fps_frame_count = 0
        self._last_waypoints_pending: bool | None = None

        self.dataset_name_last = None
        self.model_name_last = None
        self.template_name_last = None
        # Last option lists from the backend, to offer only usable templates.
        self.available_datasets: list[str] = []
        self.available_models: list[str] = []

        self.invert_segmentation = False
        self.filter_segmentation = False
        self.is_mask = False

        self.current_waypoints = None
        self.current_drone_info = None
        self.simulation_name = None
        self.setpoint = None

        self.save_dir = None
        self.listener = None

        self.config = Config()

        self.input_device = input_device
        self.screen_width = screen_width
        self.screen_height = screen_height
        self.minimap_width = minimap_width

        self.model_type = "None"
        self.model_name = "None"

        self.screen_resolution_width = screen_width
        self.screen_resolution_height = screen_height

        self.minimap_manager: MinimapManager | None = None
        self.res_ratio = self.screen_resolution_height / self.screen_resolution_width
        self.inference_enabled = inference
        self.controller_client = ControllerClient()

        # Populated by `get_blur_parameters` from the backend's own
        # `get_blur_options()` -- lets `_handle_blur_parameter` route a slider
        # update by name without hardcoding which blur effects exist. See
        # `datasetprovider/blurs/base.py` for the "dynamically addable" design
        # this mirrors end-to-end.
        self._known_blur_names: set[str] = set()

        # Reused across every `process_images` iteration by the per-call
        # helpers below (`_fetch_drone_info` etc.), rather than constructing a
        # fresh `Timer` on every single call -- `Timer.__init__` creates two
        # `multiprocessing.Event()` objects, which is expensive enough
        # (especially on Windows) at up to ~30 calls/sec each to noticeably
        # starve the GUI thread. See the fuller note on `process_images`.
        self._drone_info_timer = Timer("Getting drone info", print_time=False)
        self._dataset_info_timer = Timer("Getting dataset info", print_time=False)
        self._drone_frame_timer = Timer("Getting image", print_time=False)
        self._pid_info_timer = Timer("Getting PID info", print_time=False)

        self.input_controller = InputController()
        self.input_controller.add_input_device(self.input_device)
        self.device_parameters_controller = self.input_controller.get_device_parameters()

        self.command_dispatcher = CommandDispatcher(controller=self)

        self.load_minimap()
        self.send_initial_settings()

        self.init_requested.connect(self._init_after_start)

    def _init_after_start(self) -> None:
        """Slot for `init_requested`: run the post-startup refresh once the GUI event loop is running."""
        self.refresh_options()
        self.refresh_runtime_parameters()
        self.get_PID_config()

    def refresh_options(self) -> None:
        """Refresh dataset/model/template options, PID config, runtime parameters, camera parameters, and speed."""
        self.get_dataset_options()
        self.get_model_options()
        self.get_template_options()
        self.get_PID_config()
        self.refresh_runtime_parameters()
        self.initialize_camera_parameters_from_dataset()
        self.refresh_speed_value()
        self.logger.info("Options refreshed, configuration in sync with components")

    def refresh_speed_value(self) -> None:
        """
        Fetch the current backend max-speed value and push it to the GUI slider.

        Keeps the "Speed" slider in sync with the backend's actual X/Y PID
        `max_velocity` on startup and refresh, rather than only reflecting the
        client-side config default until the user drags it themselves.
        """
        max_speed = self.controller_client.get_max_speed_value()

        if max_speed is not None:
            self.speed_ready.emit(float(max_speed))

    def refresh_runtime_parameters(self) -> None:
        """Refresh the active model's runtime parameters and the blur options from Controller."""
        self.get_params()
        self.get_blur_parameters()

    def get_blur_parameters(self) -> None:
        """
        Fetch every configured blur effect's range and current value, and
        emit them via `blur_set_ready`.

        Mirrors `get_params`, but for `datasetprovider/blurs/` instead of the
        active Analyzer model -- both end up rendered the same way, as a
        dynamically rebuilt `ControlPanel` section (see `maingui.py`).
        """
        options = self.controller_client.get_blur_options()
        self._known_blur_names = {option.parameter for option in options}

        blur_params = {
            option.parameter: {
                "min": option.minimum,
                "max": option.maximum,
                "step": option.step,
                "value": option.value,
            }
            for option in options
        }

        self.blur_set_ready.emit(blur_params)

    def get_params(self) -> None:
        """Fetch the active model's parameter options and emit them via `param_set_ready`."""
        parameters, model_type = self.controller_client.get_parameter_options()

        self.model_type = model_type
        model_params = {}

        for parameter in parameters:
            model_params[parameter.parameter] = {
                "min": parameter.minimum,
                "max": parameter.maximum,
                "step": parameter.step,
                "value": parameter.value,
            }

            self._update_mask_flags_from_parameter(
                parameter.parameter,
                parameter.value,
            )

        self.is_mask = any(
            parameter.parameter in {"filter_segmentation", "invert_segmentation"}
            for parameter in parameters
        )

        self.param_set_ready.emit(model_params)

    def _update_mask_flags_from_parameter(self, parameter_name: str, value: Any) -> None:
        """Sync `filter_segmentation`/`invert_segmentation` from a matching runtime parameter update."""
        if parameter_name == "filter_segmentation":
            self.filter_segmentation = int(value) == 1

        elif parameter_name == "invert_segmentation":
            self.invert_segmentation = int(value) == 1

    def initialize_camera_parameters_from_dataset(self) -> None:
        """
        Reinitialize backend camera parameters from the current dataset info
        and update the camera-parameter GUI.

        This should run:
          - once at startup
          - again after changing dataset
        """
        try:
            (
                dataset_name,
                dataset_creator,
                fov,
                focal_length,
                sensor_width_metric,
                sensor_height_metric,
                sensor_width_pixels,
                sensor_height_pixels,
                meters_per_pixel_x,
                meters_per_pixel_y,
            ) = self.controller_client.get_dataset_info()

            self.speed_conversion_ready.emit(float(meters_per_pixel_x), float(meters_per_pixel_y))

            self.get_blur_parameters()

            response = self.controller_client.change_camera_parameters(
                fov=float(fov),
                focal_length=float(focal_length),
                sensor_width_metric=float(sensor_width_metric),
                sensor_height_metric=float(sensor_height_metric),
                sensor_width_pixels=int(sensor_width_pixels),
                sensor_height_pixels=int(sensor_height_pixels),
            )

            height = self.controller_client.get_height()
            self.emit_camera_parameters((*response, height))

        except Exception as e:
            self.logger.error(
                f"Failed to initialize camera parameters from dataset: {e}",
                exc_info=True,
            )

    def emit_camera_parameters(self, camera_values) -> None:
        """
        Emit camera parameter values to the GUI.

        Supports either:
          - tuple/list:
            (fov, focal_length, sensor_width_metric, sensor_height_metric,
             sensor_width_pixels, sensor_height_pixels, height)
          - response object with matching attributes
          - dict with lowercase camera parameter keys
        """
        values = self._camera_values_to_dict(camera_values)

        if not values:
            return

        gui_values = {
            self.CAMERA_PARAM_UI_KEYS[key]: value
            for key, value in values.items()
            if key in [*self.CAMERA_PARAM_UI_KEYS]
        }

        gui_values["height"] = values["height"]
        self.camera_params_set_ready.emit(gui_values)

    def _camera_values_to_dict(self, camera_values) -> dict[str, float | int]:
        """Normalize a tuple/list, response object, or dict of camera values into a `CAMERA_PARAM_CASTERS`-keyed dict."""
        if camera_values is None:
            return {}

        if isinstance(camera_values, dict):
            return {
                key: camera_values[key]
                for key in self.CAMERA_PARAM_CASTERS
                if key in camera_values
            }

        if isinstance(camera_values, (tuple, list)):
            if len(camera_values) < 6:
                return {}

            return {
                "fov": camera_values[0],
                "focal_length": camera_values[1],
                "sensor_width_metric": camera_values[2],
                "sensor_height_metric": camera_values[3],
                "sensor_width_pixels": camera_values[4],
                "sensor_height_pixels": camera_values[5],
                "height": camera_values[6]
            }

        return {
            "fov": getattr(camera_values, "fov", None),
            "focal_length": getattr(camera_values, "focal_length", None),
            "sensor_width_metric": getattr(camera_values, "sensor_width_metric", None),
            "sensor_height_metric": getattr(camera_values, "sensor_height_metric", None),
            "sensor_width_pixels": getattr(camera_values, "sensor_width_pixels", None),
            "sensor_height_pixels": getattr(camera_values, "sensor_height_pixels", None),
            "height": getattr(camera_values, "height", None),
        }

    def get_PID_config(self) -> None:
        """Fetch the active PID config from Controller and emit it via `pid_config`."""
        (
            kp_x,
            kp_y,
            kp_z,
            ki_x,
            ki_y,
            ki_z,
            kd_x,
            kd_y,
            kd_z,
            x_drag,
            y_drag,
            z_drag,
        ) = self.controller_client.get_pid_config()

        self.pid_config.emit(
            kp_x,
            kp_y,
            kp_z,
            ki_x,
            ki_y,
            ki_z,
            kd_x,
            kd_y,
            kd_z,
            x_drag,
            y_drag,
            z_drag,
        )

    def overwrite_pid_config(self, mode: str) -> None:
        """Overwrite the active PID config with the named `mode`."""
        success = self.controller_client.overwrite_pid_config(mode=mode)
        if success:
            self.logger.info("Configuration PID Overwritten")
        else:
            self.logger.warning("Overwriting Configuration PID Failed")

    def get_dataset_options(self) -> None:
        """Fetch available dataset keys and emit them via `dataset_options`, then select the active one via `dataset`."""
        result = self.controller_client.get_dataset_options()
        if result is None:
            self.dataset_options.emit([])
            return

        datasets, active = result
        if active and active not in datasets:
            datasets = [active, *datasets]
        self.available_datasets = list(datasets)
        self.dataset_options.emit(datasets)

        if active:
            # Already active on the backend, so selecting it in the dropdown must not trigger a reload.
            self.dataset_name_last = active
            self.dataset.emit(active)

    def get_template_options(self) -> None:
        """
        Emit the usable template names via `template_options`.

        A template is only offered when its dataset is configured (the
        downloadable datasets ship commented out in the DatasetProvider
        config) and its model can run here (CUDA models are hidden without a
        working GPU). Call after `get_dataset_options`/`get_model_options`.
        """
        templates = [
            name for name, template in self.config.templates.items()
            if template.dataset_name in self.available_datasets
            and (not self.inference_enabled or template.model_name in self.available_models)
        ]
        self.template_options.emit(templates)

    def get_model_options(self) -> None:
        """Fetch available model keys and emit them via `model_options` (empty if inference is disabled)."""
        if not self.inference_enabled:
            self.model_options.emit([])
            return

        result = self.controller_client.get_model_options()
        if result is None:
            return

        models, active = result
        if active and active not in models:
            models = [active, *models]
        self.available_models = list(models)
        self.model_options.emit(models)

        if active:
            # Already active on the backend, so selecting it in the dropdown must not trigger a reload.
            self.model_name_last = active
            self.model.emit(active)

    def set_template(self, template: str) -> tuple[str | None, str | None]:
        """Activate a template and return its `(dataset_name, model_name)`, or `(None, None)` while simulating."""
        if template == self.template_name_last:
            return self.dataset_name_last, self.model_name_last

        if self.simulation_mode:
            return None, None

        self.template_name_last = template

        selected_template = self.config.templates[template]

        return selected_template.dataset_name, selected_template.model_name

    def set_dataset(self, dataset: str) -> None:
        """Switch the active dataset and refresh dependent state (params, camera, minimap)."""
        if dataset == self.dataset_name_last:
            return

        if self.simulation_mode:
            return

        self.logger.info(f"Setting dataset to {dataset}")
        self.dataset_name_last = dataset

        self.controller_client.change_dataset(dataset=dataset)
        self.controller_client.reload_settings_command()

        self.refresh_runtime_parameters()
        self.initialize_camera_parameters_from_dataset()
        self.load_minimap()
        self.get_params()

    def set_model(self, model: str) -> None:
        """Switch the active analyzer model and refresh its runtime parameters."""
        if model == self.model_name_last:
            return

        self.logger.info(f"Setting model to {model}")
        self.model_name_last = model

        if not self.inference_enabled:
            return

        parameters, model_type = self.controller_client.set_model(model=model)
        self.model_type = model_type

        self._emit_model_parameters(parameters)

    def gather_simulation_settings(self) -> dict:
        """Collect the current dataset/model/waypoints/blur/height/speed/PID into a JSON-serializable dict."""
        _, waypoints = self.controller_client.get_task_info() or ((0, 0), [])
        blur = {option.parameter: option.value for option in self.controller_client.get_blur_options()}
        pid = self.controller_client.get_pid_config() or (0,) * 12
        (kp_x, kp_y, kp_z, ki_x, ki_y, ki_z, kd_x, kd_y, kd_z, x_drag, y_drag, z_drag) = pid

        return {
            "dataset": self.dataset_name_last,
            "model": self.model_name_last,
            "waypoints": [{"x": x, "y": y, "z": z} for x, y, z in waypoints],
            "blur": blur,
            "height": self.controller_client.get_height(),
            "speed": self.controller_client.get_max_speed_value(),
            "pid": {
                "Kp_x": kp_x, "Kp_y": kp_y, "Kp_z": kp_z,
                "Ki_x": ki_x, "Ki_y": ki_y, "Ki_z": ki_z,
                "Kd_x": kd_x, "Kd_y": kd_y, "Kd_z": kd_z,
                "x_drag": x_drag, "y_drag": y_drag, "z_drag": z_drag,
            },
        }

    def save_simulation_settings_to_file(self, file_path: str) -> None:
        """
        Write the current simulation configuration to a JSON file.

        :param file_path: Destination file path.
        :return: None.
        """
        settings = self.gather_simulation_settings()
        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(settings, file, indent=2)

    def load_simulation_settings_from_file(self, file_path: str) -> None:
        """
        Read a previously-saved simulation configuration and apply it.

        :param file_path: Source file path.
        :return: None.
        """
        with open(file_path, "r", encoding="utf-8") as file:
            settings = json.load(file)
        self.apply_simulation_settings(settings)

    def apply_simulation_settings(self, settings: dict) -> None:
        """Apply a gathered/saved config (dataset/model/blur/height/speed/PID/waypoints). Doesn't start the run."""
        dataset = settings.get("dataset")
        if dataset:
            self.set_dataset(dataset)

        model = settings.get("model")
        if model:
            self.set_model(model)

        blur = settings.get("blur")
        if blur:
            for key, value in blur.items():
                self.controller_client.set_blur_parameter(key=key, value=value)
            self.get_blur_parameters()

        height = settings.get("height")
        if height is not None:
            self.controller_client.change_height(height=height)

        speed = settings.get("speed")
        if speed is not None:
            self.controller_client.update_max_speed_value(max_speed=speed)

        pid = settings.get("pid", {})
        for axis in ("x", "y", "z"):
            for pid_name, key_prefix in (("P", "Kp"), ("I", "Ki"), ("D", "Kd")):
                key = f"{key_prefix}_{axis}"
                if key in pid:
                    self.controller_client.update_pid_value(axis=axis, pid=pid_name, value=pid[key])
            drag_key = f"{axis}_drag"
            if drag_key in pid:
                self.controller_client.update_pid_value(axis=axis, pid="Drag", value=pid[drag_key])

        for waypoint in settings.get("waypoints", []):
            self.controller_client.send_waypoint_command(
                x=waypoint["x"], y=waypoint["y"], z=waypoint["z"],
            )

        self.get_PID_config()

    def _emit_model_parameters(self, parameters: list[ParameterOption]) -> None:
        """Build a parameter dict from the given options and emit it via `param_set_ready`."""
        param_dict = {}

        for parameter in parameters:
            param_dict[parameter.parameter] = {
                "min": parameter.minimum,
                "max": parameter.maximum,
                "step": parameter.step,
                "value": parameter.value,
            }

            self._update_mask_flags_from_parameter(
                parameter.parameter,
                parameter.value,
            )

        self.is_mask = any(
            parameter.parameter in {"filter_segmentation", "invert_segmentation"}
            for parameter in parameters
        )

        self.param_set_ready.emit(param_dict)

    def set_simulation_name(self, simulation_name: str) -> None:
        self.simulation_name = simulation_name

    def send_initial_settings(self) -> None:
        """Dispatch the current persistent toggle states so the simulator starts in sync."""
        command_iteration = self.input_controller.parse_signals()
        self.command_dispatcher.dispatch(
            iteration=command_iteration,
            device_parameters=self.device_parameters_controller,
        )

    def load_minimap(self, max_attempts: int = 5) -> None:
        """
        Try to build the `MinimapManager` from the currently active dataset,
        retrying every 3s for up to `max_attempts` tries.

        This runs synchronously during `__init__`, before the GUI window is
        shown, so it must not block forever: DatasetProvider/Controller now
        start cleanly with no active dataset configured (for example on a
        fresh setup, before one has been added through the Datasets tab), in
        which case `get_minimap_command()` returns `NO_ACTIVE_DATASET` and this
        gives up immediately instead of delaying the window. For other
        failures (components still coming up), after `max_attempts`
        (covering the normal startup race against the other components still
        coming up), this gives up and leaves `minimap_manager` as `None`
        instead, so the GUI can still start; `set_dataset()` calls this again
        once the user picks or adds a dataset.

        :param max_attempts: Number of attempts before giving up.
        :return: None.
        """
        for attempt in range(1, max_attempts + 1):
            try:
                minimap_result = self.controller_client.get_minimap_command()
                if minimap_result is NO_ACTIVE_DATASET:
                    # The backend is up but has no dataset -- retrying won't change that.
                    break

                if minimap_result is None:
                    self.logger.info(
                        f"Minimap not available yet ({attempt}/{max_attempts}); retrying in 3s..."
                    )
                    time.sleep(3)
                    continue

                minimap_bytes, self.bound_x, self.bound_y = minimap_result
                minimap = decode_image(buffer=minimap_bytes, to_rgb=True)

                minimap = cv2.resize(
                    minimap,
                    (
                        self.minimap_width,
                        int(self.minimap_width * (self.screen_height / self.screen_width)),
                    ),
                )

                self.minimap_manager = MinimapManager(
                    minimap=minimap,
                    bounds=(self.bound_x, self.bound_y),
                )
                return

            except Exception as e:
                self.logger.error(e, exc_info=True)
                self.logger.info(f"Waiting for minimap ({attempt}/{max_attempts})...")
                time.sleep(3)

        self.logger.info(
            "No dataset is active; starting without a minimap. Add a dataset "
            "from the Datasets tab, or pick one from the dataset dropdown, to "
            "populate it."
        )

    def process_images(self) -> None:
        """
        Continuously poll drone/dataset/PID state and emit it for the GUI
        (runs on a background thread).

        The `Timer` is constructed once, outside the loop, and reused every
        iteration via the same `with` block re-entering it -- not
        re-instantiated inside the loop. `Timer.__init__` creates two
        `multiprocessing.Event()` objects by default, which is expensive
        (especially on Windows) to do 30 times a second; a fresh Timer per
        iteration was severe enough on its own to starve the main GUI thread
        and delay the window actually appearing by up to a minute or more
        after startup, most visible with no active dataset -- where every
        fetch below fails fast (a clean `FAILED_PRECONDITION`, not a bug; see
        `ControllerServer.GetDroneInfo` et al.) so there's nothing else in the
        loop to dominate that cost.

        Also backs off briefly on an actual exception, the same way
        `load_minimap` already does, rather than immediately retrying at full
        speed.
        """
        timer = Timer("Processing image", fps=30, print_time=False)

        while True:
            try:
                with timer:
                    drone_info = self._fetch_drone_info()

                    dataset_name, dataset_creator = self._fetch_dataset_identity()
                    image_np = self._fetch_drone_frame()

                    if image_np is None:
                        continue

                    self._emit_pid_info()
                    self._emit_drone_info(
                        drone_info=drone_info,
                        dataset_name=dataset_name,
                        dataset_creator=dataset_creator,
                    )
                    self._emit_minimap_frame(drone_info)
                    self._emit_drone_frame(image_np)

            except Exception as e:
                self.logger.error(e, exc_info=True)
                time.sleep(1)

    def _fetch_drone_info(self) -> DroneInfo | None:
        """Fetch and cache the latest drone state as `self.current_drone_info`."""
        with self._drone_info_timer:
            self.current_drone_info = self.controller_client.get_drone_info()
            return self.current_drone_info

    def _fetch_dataset_identity(self) -> tuple[str, str]:
        """Return `(dataset_name, dataset_creator)` for the active dataset."""
        with self._dataset_info_timer:
            (
                dataset_name,
                dataset_creator,
                fov,
                focal_length,
                sensor_width_metric,
                sensor_height_metric,
                sensor_width_pixels,
                sensor_height_pixels,
                meters_per_pixel_x,
                meters_per_pixel_y,
            ) = self.controller_client.get_dataset_info()

        return dataset_name, dataset_creator

    def _fetch_drone_frame(self) -> np.ndarray | None:
        """Fetch and decode the current drone camera view (with inference applied if enabled)."""
        with self._drone_frame_timer:
            response = self.controller_client.get_image_bytes(
                inference=(
                        self.device_parameters_controller.last_analyzer_toggle
                        and self.inference_enabled
                ),
                is_mask=self.is_mask,
                invert_segmentation=self.invert_segmentation,
                filter_segmentation=self.filter_segmentation,
                resize_width=self.screen_resolution_width,
                resize_height=self.screen_resolution_height,
            )

        if response is None or (not response.image_data and not response.shm_handle.shm_name):
            return None

        return resolve_image(response)

    def _emit_pid_info(self) -> None:
        """Fetch the current PID info and emit it via `pid_info`."""
        with self._pid_info_timer:
            (
                kp_x,
                kp_y,
                kp_z,
                ki_x,
                ki_y,
                ki_z,
                kd_x,
                kd_y,
                kd_z,
                x_drag,
                y_drag,
                z_drag,
            ) = self.controller_client.get_pid_info()

        self.pid_info.emit(
            kp_x,
            kp_y,
            kp_z,
            ki_x,
            ki_y,
            ki_z,
            kd_x,
            kd_y,
            kd_z,
            x_drag,
            y_drag,
            z_drag,
        )

    def _emit_drone_info(self, drone_info: DroneInfo, dataset_name: str, dataset_creator: str) -> None:
        """Emit the current drone state via `drone_info`."""
        self.drone_info.emit(
            drone_info.velocity_x,
            drone_info.velocity_y,
            drone_info.velocity_z,
            drone_info.lat,
            drone_info.lon,
            drone_info.current_z,
            self.device_parameters_controller.last_analyzer_toggle,
            dataset_name,
            dataset_creator,
        )

    def _emit_minimap_frame(self, drone_info: DroneInfo) -> None:
        """Redraw the minimap with the current position/setpoint/waypoints and emit it via `minimap_frame`."""
        if self.minimap_manager is None:
            return

        self.setpoint, self.current_waypoints = self.controller_client.get_task_info()

        pending = len(self.current_waypoints) > 0
        if pending != self._last_waypoints_pending:
            self._last_waypoints_pending = pending
            self.waypoints_pending.emit(pending)

        minimap = self.minimap_manager.draw_minimap(
            current_pos=(drone_info.current_x, drone_info.current_y),
            setpoint=self.setpoint,
            queued_waypoints=self.current_waypoints,
        )

        minimap = cv2.cvtColor(
            cv2.resize(minimap, (minimap.shape[1], minimap.shape[0])),
            cv2.COLOR_BGR2RGB,
        )

        self.minimap_frame.emit(minimap)

    def _emit_drone_frame(self, image_np: np.ndarray) -> None:
        """Convert the frame to RGB, emit it via `drone_frame`, and update the FPS counter."""
        self.drone_frame.emit(cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB))
        self._emit_fps()

    def _emit_fps(self) -> None:
        """Emit the actually-achieved frame rate via `fps_ready` (not the Timer(fps=30) cap it's wrapped in)."""
        now = time.time()

        # Averaged over FPS_UPDATE_INTERVAL frames so the counter doesn't jitter every frame.
        if self._last_frame_time is None:
            self._last_frame_time = now
            self._fps_frame_count = 0
            return

        self._fps_frame_count += 1
        if self._fps_frame_count >= FPS_UPDATE_INTERVAL:
            elapsed = now - self._last_frame_time
            if elapsed > 0:
                self.fps_ready.emit(self._fps_frame_count / elapsed)
            self._last_frame_time = now
            self._fps_frame_count = 0

    def translate_relative_cursor(self, direction: float, amplitude: float) -> None:
        """Move the minimap cursor by a relative polar offset (direction in degrees, scaled amplitude)."""
        direction_radians = math.radians(float(direction))

        amplitude_x = float(amplitude) * math.cos(direction_radians)
        amplitude_y = float(amplitude) * math.sin(direction_radians)

        relative_setpoint_x = amplitude_x * 500 if abs(amplitude_x) > 0.1 else 0
        relative_setpoint_y = amplitude_y * 500 if abs(amplitude_y) > 0.1 else 0

        if self.minimap_manager is None:
            return

        self.minimap_manager.move_cursor(relative_setpoint_x, relative_setpoint_y)

    def set_pid_values(self, axis: str, p: float, i: float, d: float, drag: float) -> None:
        """Update all PID fields for one axis and refresh the cached PID config."""
        self.controller_client.update_pid_value(axis=axis, pid="P", value=p)
        self.controller_client.update_pid_value(axis=axis, pid="I", value=i)
        self.controller_client.update_pid_value(axis=axis, pid="D", value=d)
        self.controller_client.update_pid_value(axis=axis, pid="Drag", value=drag)

        self.get_PID_config()

    def set_image_quality_value(self, quality: int) -> None:
        """Update the image communication quality on Controller/DatasetProvider."""
        self.quality = int(quality)

        self.controller_client.set_parameter(
            key="image_quality",
            value=self.quality,
        )

        self.controller_client.update_image_quality_value(
            quality=self.quality,
        )

    def set_parameter(self, key: str, value: float) -> None:
        """Route a GUI parameter change to the right handler (local, PID, camera, blur, trigger, height, speed, or model)."""
        raw_key = key
        norm_key = self._normalize_parameter_key(key)

        if self._handle_local_parameter(raw_key, norm_key, value):
            self.refresh_runtime_parameters()
            return

        if self._handle_pid_parameter(norm_key, value):
            return

        if self._handle_camera_parameter(norm_key, value):
            return

        if self._handle_blur_parameter(norm_key, value):
            self.refresh_runtime_parameters()
            return

        if self._handle_trigger_parameter(norm_key, value):
            self.refresh_runtime_parameters()
            return

        if self._handle_height_parameter(norm_key, value):
            self.refresh_runtime_parameters()
            return

        if self._handle_speed_parameter(norm_key, value):
            return

        self.controller_client.set_parameter(
            key=raw_key,
            value=value,
        )
        self.refresh_runtime_parameters()

    @staticmethod
    def _normalize_parameter_key(key: str) -> str:
        """Normalize a GUI parameter key to lowercase/underscore form for handler dispatch."""
        return key.strip().lower().replace(" ", "_")

    def run_demo(self, demo: Demo) -> None:
        """
        Run a configured demo until `self.demo_mode` is cleared, then restore PID values.

        Switches to the demo's dataset and model, applies its PID values, and
        keeps queueing its route and waiting for the drone to fly it.
        """
        self.set_dataset(dataset=demo.dataset_name)
        self.dataset.emit(demo.dataset_name)

        time.sleep(2)

        self.set_model(model=demo.model_name)
        self.model.emit(demo.model_name)

        (Kp_x, Kp_y, Kp_z, Ki_x, Ki_y, Ki_z, Kd_x, Kd_y, Kd_z, x_drag, y_drag, z_drag) = self.controller_client.get_pid_config()
        self.controller_client.send_fly_mode_command(value=1)
        for axis, pid in demo.pid.items():
            self.set_pid_values(axis=axis, p=pid["Kp"], i=pid["Ki"], d=pid["Kd"], drag=pid["drag"])

        waypoints = self._demo_route(demo)

        while self.demo_mode:
            for x, y, height in waypoints:
                self.controller_client.send_waypoint_command(x=int(x), y=int(y), z=height)

            current_waypoints = self.controller_client.get_task_info()[1]
            while not len(current_waypoints) == 0 and self.demo_mode:
                current_waypoints = self.controller_client.get_task_info()[1]
                time.sleep(0.5)

        self.controller_client.clear_waypoints()
        self.set_pid_values(axis="x", p=Kp_x, i=Ki_x, d=Kd_x, drag=x_drag)
        self.set_pid_values(axis="y", p=Kp_y, i=Ki_y, d=Kd_y, drag=y_drag)
        self.set_pid_values(axis="z", p=Kp_z, i=Ki_z, d=Kd_z, drag=z_drag)

    def _demo_route(self, demo: Demo) -> list[tuple[float, float, float]]:
        """Return the demo's `(x, y, height)` waypoints, generating a serpentine from the dataset bounds if configured."""
        if demo.serpentine is None:
            return demo.waypoints

        rows, margin, height = demo.serpentine.rows, demo.serpentine.margin, demo.serpentine.height
        self.bound_x, self.bound_y = self.controller_client.get_bounds()

        waypoints = []
        for k in range(1, rows + 1):
            y = max((self.bound_y - margin * self.res_ratio) / rows * k, margin * self.res_ratio)
            left, right = (margin, y, height), (self.bound_x - margin, y, height)
            waypoints.extend([left, right] if k % 2 == 0 else [right, left])
        return waypoints

    def _handle_local_parameter(self, raw_key: str, norm_key: str, value: float) -> bool:
        """
        Handle parameters that also affect local client state.

        Segmentation display flags are stored locally because the client needs them
        while requesting frames, but they are also sent to the backend so refreshed
        parameter values stay in sync.
        """
        if norm_key == "filter_segmentation":
            synced_value = 1 if value > 0 else 0
            self.filter_segmentation = bool(synced_value)

            self.controller_client.set_parameter(
                key=raw_key,
                value=synced_value,
            )
            return True

        if norm_key == "invert_segmentation":
            synced_value = 1 if value > 0 else 0
            self.invert_segmentation = bool(synced_value)

            self.controller_client.set_parameter(
                key=raw_key,
                value=synced_value,
            )
            return True

        if norm_key == "image_quality":
            self.set_image_quality_value(quality=int(value))
            return True

        return False

    def _handle_pid_parameter(self, norm_key: str, value: float) -> bool:
        """Update a `kp_x`/`ki_y`/`kd_z`/`drag_x`-style PID parameter. Returns False if `norm_key` doesn't match."""
        if not norm_key.startswith(("kp_", "ki_", "kd_", "drag_")):
            return False

        pid_name, axis = norm_key.split("_", 1)
        pid = self.PID_NAME_MAP.get(pid_name)

        if pid is None:
            return True

        self.controller_client.update_pid_value(
            pid=pid,
            value=float(value),
            axis=axis,
        )

        self.get_PID_config()
        return True

    def _handle_camera_parameter(self, norm_key: str, value: float) -> bool:
        """Update a camera parameter (see `CAMERA_PARAM_CASTERS`). Returns False if `norm_key` doesn't match."""
        caster = self.CAMERA_PARAM_CASTERS.get(norm_key)

        if caster is None:
            return False

        camera_values = self.controller_client.change_camera_parameters(
            **{norm_key: caster(value)}
        )

        height = self.controller_client.get_height()
        camera_values = (*camera_values, height)

        self.emit_camera_parameters(camera_values)

        return True

    def _handle_blur_parameter(self, norm_key: str, value: float) -> bool:
        """
        Update one blur effect's amount.

        `norm_key` is checked against whatever `get_blur_parameters` last
        fetched from the backend, not a hardcoded name list -- a new blur
        effect (a new `BaseBlur` subclass plus a `datasetprovider/config/
        config.yaml` entry) is routed here automatically, with no client
        change needed. Returns False if `norm_key` isn't a known blur.
        """
        if norm_key not in self._known_blur_names:
            return False

        self.controller_client.set_blur_parameter(key=norm_key, value=float(value))
        return True

    def _handle_height_parameter(self, norm_key: str, value: float) -> bool:
        """Update the capture height. Returns False if `norm_key` isn't `"height"`."""
        if norm_key != "height":
            return False

        self.controller_client.change_height(
            height=value,
        )
        return True

    def _handle_speed_parameter(self, norm_key: str, value: float) -> bool:
        """
        Handle the simple "Speed" slider.

        Rather than requiring users to understand and tune per-axis PID gains
        (Kp/Ki/Kd) to change how fast the drone traverses the dataset, this
        drives the existing X/Y max-velocity cap directly -- one slider that
        speeds up or slows down manual/waypoint movement uniformly.
        """
        if norm_key != "speed":
            return False

        self.controller_client.update_max_speed_value(max_speed=float(value))
        return True

    def _handle_trigger_parameter(self, norm_key: str, value: float) -> bool:
        """Update the image-save trigger rate. Returns False if `norm_key` isn't `"images_per_second"`."""
        if norm_key != "images_per_second":
            return False

        self.images_per_second = float(value)
        # The wire-level RPC still calls this "trigger_rate" (in Hz) --
        # `images_per_second` is the same quantity, just an unambiguous name
        # for the GUI slider (was "trigger_rate", which didn't say whether it
        # meant seconds-between-saves or saves-per-second).
        self.controller_client.change_trigger_rate(
            trigger_rate=self.images_per_second,
        )
        return True

    def process_rc(self) -> None:
        """
        Continuously poll input devices and dispatch commands until
        interrupted (runs on a background thread).

        `Timer` is constructed once and reused every iteration -- see the
        matching note in `process_images`.
        """
        timer = Timer("Processing controls", fps=30, print_time=False)

        try:
            while True:
                with timer:
                    command_iteration = self.input_controller.parse_signals()
                    self.command_dispatcher.dispatch(
                        iteration=command_iteration,
                        device_parameters=self.device_parameters_controller,
                    )

        except KeyboardInterrupt:
            print("Exiting...")

        finally:
            pygame.quit()

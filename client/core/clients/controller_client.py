import dataclasses
import traceback

from grpc import RpcError, StatusCode
from proto.controller_pb2_grpc import ControllerServerStub

from client.proto.controller_pb2 import GetTaskInfoResponse, UpdatePIDValueRequest, RelativeSetpointCommandRequest, ZoomCommandRequest, WaypointCommandRequest, SetFlyModeRequest, GetPIDInfoResponse, GetPIDConfigResponse, UpdateMaxSpeedValueRequest, ImageResponse, GetImageRequest, \
    PredictionSegmentationResponse, PredictRequest, PredictResponse, SetParameterRequest, Empty, SetModelRequest, ModelOptionsResponse, GetParameterRequest, ChangeImageQualityRequest, DatasetOptionsResponse, GetDatasetInfoResponse, GetDroneStateResponse, ChangeDatasetRequest, \
    ChangeCameraParametersRequest, ChangeCameraParametersResponse, GetBlurOptionsResponse, SetBlurParameterRequest, GetCameraParametersResponse, ChangeTriggerRateRequest, ChangeTriggerRateResponse, GetTriggerRateResponse, \
    ChangeHeightRequest, ChangeHeightResponse, StartSimulationRequest, OverwritePIDConfigRequest, GetHeightRequest, GetHeightResponse
from elements.boundingbox import BoundingBox
from elements.client_base import ClientBase
from elements.datatypes.datatypes import ParameterOption
from elements.datatypes.inference_results import SegmentationResult, ObjectDetectionResult
from elements.ports import PortConfig
from elements.shared_frame import resolve_image
from elements.utils.timer import Timer

# Returned by `get_minimap_command` when the backend is reachable but has no active dataset.
NO_ACTIVE_DATASET = object()


@dataclasses.dataclass
class DroneInfo:
    """
    Current drone state as reported by Controller.

    Coordinates are expressed in dataset/simulation space. Velocities are the
    current per-axis movement values used by the simulator.

    :param current_x: Current X position.
    :param current_y: Current Y position.
    :param current_z: Current height/Z position.
    :param velocity_x: Current X velocity.
    :param velocity_y: Current Y velocity.
    :param velocity_z: Current Z velocity.
    :param lat: Current latitude-like coordinate, if provided by the dataset.
    :param lon: Current longitude-like coordinate, if provided by the dataset.
    """

    current_x: float
    current_y: float
    current_z: float
    velocity_x: float
    velocity_y: float
    velocity_z: float
    lat: str
    lon: str

class ControllerClient(ClientBase):
    """
    gRPC client wrapper for communication with the Controller service.

    This class centralizes all requests sent from the client GUI/controller to
    Controller. It manages the gRPC channel and stub, provides retry logic
    on connection failure, and exposes typed helper methods for simulation
    control, camera configuration, model selection, inference, PID tuning,
    dataset selection, minimap retrieval, and drone state queries.
    """

    def __init__(self, max_retries: int = 50, retry_delay: int = 1) -> None:
        """
        Initialize the Command class with a gRPC channel and stub.

        :param max_retries: Maximum number of reconnection attempts
        :param retry_delay: Delay between reconnection attempts in seconds
        """
        self._image_unavailable_logged = False
        super().__init__(ip_address=f"127.0.0.1:{PortConfig.PORT_CONTROLLER}", max_retries=max_retries, retry_delay=retry_delay, stub_class=ControllerServerStub)

    def start_simulation(self, demo_mode: bool = False, simulation_name: str | None = None) -> None:
        """
        Start the simulation stream on Controller.

        The server may stream responses containing paths of saved raw and processed
        images. This method consumes the stream until it ends or fails. On gRPC
        failure, the client attempts to reconnect.

        :return: None.
        """
        try:
            stream = self.stub.StartSimulation(StartSimulationRequest(demo_mode=demo_mode, simulation_name=simulation_name))

            for response in stream:
                if response.image_path and response.processed_image_path:
                    self.logger.info(f"Saved image to {response.image_path} and {response.processed_image_path}")

            self.logger.info("Finished with waypoints...")

        except RpcError as e:
            print(f"Stream failed: {e}")
            self._connect_to_server(e)

    def stop_simulation(self) -> None:
        """Stop the running simulation on Controller."""
        try:
            self.stub.StopSimulation(Empty())
        except RpcError as e:
            print(f"Stream failed: {e}")
            self._connect_to_server(e)

    def get_image_bytes(self, inference: bool, is_mask: bool, invert_segmentation: bool = False, filter_segmentation: bool = False, resize_width: int = 1920, resize_height: int = 1080) -> ImageResponse | None:
        """
        Request the current drone camera view from Controller.

        Controller may optionally run analyzer inference before returning the
        image. Segmentation output can be requested as a mask and optionally inverted
        or filtered.

        :param inference: Whether analyzer inference should be applied.
        :param is_mask: Whether the expected analyzer result should be handled as a mask.
        :param invert_segmentation: Whether segmentation output should be inverted.
        :param filter_segmentation: Whether segmentation output should be filtered.
        :param resize_width: Requested output image width.
        :param resize_height: Requested output image height.
        :return: The raw `ImageResponse` (shared-memory handle or JPEG bytes, plus
            model type/name), or None on failure.
        """
        try:
            with Timer("Fetching and packing image", print_time=False):
                response = self.stub.GetView(GetImageRequest(inference=inference, is_mask=is_mask, filter_segmentation=filter_segmentation, invert_segmentation=invert_segmentation, resize_width=resize_width, resize_height=resize_height))
            self._image_unavailable_logged = False
            return response
        except RpcError as e:
            # NOT_FOUND means no image is available (e.g. no active dataset); it's polled
            # every frame, so only log it once until an image comes through again.
            if e.code() == StatusCode.NOT_FOUND:
                if not self._image_unavailable_logged:
                    self._image_unavailable_logged = True
                    self.logger.info(f"No image available yet: {e.details()}")
            else:
                print(f"Failed to get image: {e}")
            self._connect_to_server(e)
            return None

    def get_pid_info(self) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float] | None:
        """
        Requests the PID information from the Controller server.

        :return: (P_x, P_y, P_z, I_x, I_y, I_z, D_x, D_y, D_z, x_drag, y_drag, z_drag), or None on failure.
        """
        try:
            response: GetPIDInfoResponse = self.stub.GetPIDInfo(Empty())
            return response.P_x, response.P_y, response.P_z, response.I_x, response.I_y, response.I_z, response.D_x, response.D_y, response.D_z, response.x_drag, response.y_drag, response.z_drag
        except RpcError as e:
            print(f"Failed to get PID info: {e}")
            self._connect_to_server(e)
            return None

    def get_pid_config(self) -> tuple[float, float, float, float, float, float, float, float, float, float, float, float] | None:
        """
        Requests the PID Config from the Controller server.

        :return: (Kp_x, Kp_y, Kp_z, Ki_x, Ki_y, Ki_z, Kd_x, Kd_y, Kd_z, x_drag, y_drag, z_drag), or None on failure.
        """
        try:
            response: GetPIDConfigResponse = self.stub.GetPIDConfig(Empty())
            return response.Kp_x, response.Kp_y, response.Kp_z, response.Ki_x, response.Ki_y, response.Ki_z, response.Kd_x, response.Kd_y, response.Kd_z, response.x_drag, response.y_drag, response.z_drag
        except RpcError as e:
            print(f"Failed to get PID config: {e}")
            self._connect_to_server(e)
            return None
    def get_bounds(self) -> tuple[float, float]:
        """
        Request active dataset bounds.

        :return: Tuple of width and height. Returns `(-1, -1)` on failure.
        """
        try:
            response = self.stub.GetBounds(Empty())
            return response.width, response.height
        except RpcError as e:
            self.logger.warning(f"Failed to get dataset bounds: {e}")
            self._connect_to_server(e)
            return -1, -1

    def get_task_info(self) -> tuple[tuple[float, float], list[tuple[float, float, float]]] | None:
        """
        Request the current task state from Controller.

        :return: Tuple containing the active setpoint `(x, y)` and a list of queued
            waypoint coordinates `(x, y, z)`, or None on failure.
        """
        try:
            response: GetTaskInfoResponse = self.stub.GetTaskInfo(Empty())
            setpoint = response.setpoint.x, response.setpoint.y

            waypoints = [(waypoint.x, waypoint.y, waypoint.z) for waypoint in response.waypoints]

            return setpoint, waypoints
        except RpcError as e:
            print(f"Failed to get image: {e}")
            self._connect_to_server(e)
            return None

    def reset_pid_values(self) -> None:
        """
        Reset all PID values.
        """
        try:
            request = Empty()
            self.stub.ResetPIDValues(request)
        except RpcError as e:
            print(f"Failed to send reset pid values command: {e}")
            self._connect_to_server(e)


    def overwrite_pid_config(self, mode: str) -> bool | None:
        """Overwrite the active PID config with the named `mode`. Returns None on failure."""
        try:
            request = OverwritePIDConfigRequest(mode=mode)
            response = self.stub.OverwritePIDConfig(request)
            return response.status == 200
        except RpcError as e:
            print(f"Failed to send overwrite pid config command: {e}")
            self._connect_to_server(e)


    def update_pid_value(self, axis: str, pid: str, value: float) -> None:
        """
        Update one PID-related value on Controller.

        :param axis: Axis to update, usually `"x"`, `"y"`, or `"z"`.
        :param pid: PID field to update, for example `"P"`, `"I"`, `"D"`, or `"Drag"`.
        :param value: New value for the selected PID field.
        :return: None.
        """
        try:
            request = UpdatePIDValueRequest(axis=axis, pid=pid, value=value)
            self.stub.UpdatePIDValue(request)
        except RpcError as e:
            print(f"Failed to send update pid value command: {e}")
            self._connect_to_server(e)

    def update_max_speed_value(self, max_speed: float) -> None:
        """
        Update the max speed value.

        :param max_speed: Max speed in pixels
        """
        try:
            request = UpdateMaxSpeedValueRequest(max_speed=max_speed)
            self.stub.UpdateMaxSpeedValue(request)
        except RpcError as e:
            print(f"Failed to send the update max value command: {e}")
            self._connect_to_server(e)

    def get_max_speed_value(self) -> float | None:
        """
        Get the max speed value.
        """
        try:
            request = Empty()
            return self.stub.GetMaxSpeedValue(request).max_speed
        except RpcError as e:
            print(f"Failed to send the get max value command: {e}")
            self._connect_to_server(e)

    def clear_waypoints(self) -> None:
        """
        Clear all waypoints.
        """
        try:
            request = Empty()
            self.stub.ClearWaypointsCommand(request)
        except RpcError as e:
            print(f"Failed to send the clear waypoints command: {e}")
            self._connect_to_server(e)

    def remove_last_waypoint(self) -> None:
        """
        Remove the most recently queued waypoint, if any.
        """
        try:
            request = Empty()
            self.stub.RemoveLastWaypointCommand(request)
        except RpcError as e:
            print(f"Failed to send the remove last waypoint command: {e}")
            self._connect_to_server(e)

    def send_setpoint_command(self, degrees: float, amplitude: float) -> None:
        """
        Send a relative XY movement command to Controller.

        :param degrees: Movement direction in degrees, where 0 points right in the
            client coordinate system.
        :param amplitude: Movement magnitude before server-side scaling.
        :return: None.
        """
        try:
            request = RelativeSetpointCommandRequest(degrees=float(degrees), amplitude=float(amplitude))
            self.stub.RelativeSetpointCommand(request)
        except RpcError as e:
            print(f"Failed to send setpoint command: {e}")
            self._connect_to_server(e)

    def reload_settings_command(self) -> None:
        """
        Send a reload settings request in case of having changed the dataset.
        """
        try:
            request = Empty()
            self.stub.ReloadSettings(request)
        except RpcError as e:
            print(f"Failed to reload settings command: {e}")
            self._connect_to_server(e)

    def send_zoom_command(self, n_pixels: float) -> None:
        """
        Send a zoom movement request to the Drone using a direction and number of pixels.

        :param n_pixels: How far to zoom
        """
        try:
            request = ZoomCommandRequest(n_pixels=float(n_pixels))
            self.stub.ZoomCommand(request)
        except RpcError as e:
            print(f"Failed to send zoom command: {e}")
            self._connect_to_server(e)

    def send_waypoint_command(self, x: int, y: int, z: int | str | None = None) -> tuple[int, int, float, bool] | None:
        """
        Send a request to open the minimap and choose where the drone must fly to.

        :return: `(x, y, z, clipped)` giving the actually-queued position (the
            server clips it to the nearest reachable one if needed) and
            whether clipping happened, or None if the request failed.
        """
        try:
            if z is not None:
                if isinstance(z, str):
                    z = z.split(" m")[0]
                request = WaypointCommandRequest(x=int(x), y=int(y), z=float(z))
            else:
                request = WaypointCommandRequest(x=int(x), y=int(y))
            response = self.stub.WaypointCommand(request)
            return response.x, response.y, response.z, response.clipped
        except RpcError as e:
            print(f"Failed to send waypoint command: {e}")
            self._connect_to_server(e)
            return None

    def send_fly_mode_command(self, value: int) -> None:
        """
        Toggle the fly mode of the drone, either follow waypoints, or relative setpoints.

        :param value: Value to toggle (0 for RC mode, 1 for waypoint mode)
        """
        try:
            request = SetFlyModeRequest(mode=value)
            self.stub.SetFlyMode(request)
        except RpcError as e:
            print(f"Failed to send fly mode command: {e}")
            traceback.print_exc()
            self._connect_to_server(e)


    def get_model_options(self) -> tuple[list[str], str] | None:
        """
        Requests the current models options.

        :return: Names of the models available and the active one (empty if none)
        """
        try:
            response: ModelOptionsResponse = self.stub.GetModelOptions(Empty())
            return list(response.models), response.active
        except RpcError as e:
            print(f"Failed to get models options: {e}")
            self._connect_to_server(e)
            return None

    def set_model(self, model: str) -> tuple[list[ParameterOption], str]:
        """
        Request a model switch on Controller/Analyzer.

        :param model: Model key to activate.
        :return: Tuple containing runtime parameter options for the selected model
            and the selected model type. Returns an empty option list and empty model
            type on failure.
        """
        try:
            request = SetModelRequest(model=model)
            response = self.stub.SetModel(request)
            options = []
            for option in response.options:
                op = ParameterOption(parameter=option.parameter, minimum=option.minimum, maximum=option.maximum, value=option.value, step=option.step)
                options.append(op)

            return options, response.model_type
        except RpcError as e:
            print(f"Failed to send change model command: {e}")
            self._connect_to_server(e)
            return [], ""

    def predict(
            self,
            image_data: bytes,
            box_threshold: float,
            resolution_width: int,
            resolution_height: int,
    ) -> None | SegmentationResult | ObjectDetectionResult:
        """
        Send an image to the active analyzer model through Controller.

        Depending on the active analyzer model, the response is converted into
        either a `SegmentationResult` or an `ObjectDetectionResult`.

        :param image_data: Encoded image bytes.
        :param box_threshold: Minimum confidence threshold for detection boxes.
        :param resolution_width: Width associated with the image/request.
        :param resolution_height: Height associated with the image/request.
        :return: Segmentation result, object detection result, or None on failure.
        """
        try:
            request = PredictRequest(image_data=image_data, box_threshold=box_threshold, resolution_width=resolution_width, resolution_height=resolution_height)

            response: PredictResponse = self.stub.Predict(request)

            if hasattr(response, "segmentation") and not response.segmentation.ByteSize() == 0:  # The model used by Analyzer was a segmentation model
                if isinstance(response.segmentation, PredictionSegmentationResponse):
                    return SegmentationResult(image=resolve_image(response.segmentation), model_name=response.model_name, model_type=response.model_type)

            elif hasattr(response, "detection"):  # The model used by Analyzer was a detection model
                boxes = []
                for prediction in response.detection.predictions:
                    box = BoundingBox(class_name=prediction.class_name)
                    box.set_minmax_xy(xmin=prediction.x1, ymin=prediction.y1, xmax=prediction.x2, ymax=prediction.y2)
                    box.confidence = prediction.confidence
                    boxes.append(box)

                return ObjectDetectionResult(boxes=boxes, model_name=response.model_name, model_type=response.model_type)

        except RpcError as e:
            print(f"Failed to send request: {e}")
            return None

    def set_parameter(self, key: str, value: object) -> None:
        """
        Change a models parameter value.
        """
        try:
            request = SetParameterRequest(key=key, value=str(value))
            self.stub.SetParameter(request)
        except RpcError as e:
            print(f"Failed to send set {key} command: {e}")
            self._connect_to_server(e)

    def get_parameter(self, key: str) -> str | None:
        """
        Get a models parameter value.
        """
        try:
            request = GetParameterRequest(key=key)
            response = self.stub.GetParameter(request)
            return response.value
        except RpcError as e:
            print(f"Failed to get param value: {e}")
            self._connect_to_server(e)

    def get_parameter_options(self) -> tuple[list[ParameterOption], str]:
        """
        Get the current models parameters options.
        """
        try:
            request = Empty()
            response = self.stub.GetParameterOptions(request)
            options = []
            for option in response.options:
                op = ParameterOption(parameter=option.parameter, minimum=option.minimum, maximum=option.maximum, value=option.value, step=option.step)
                options.append(op)

            return options, response.model_type
        except RpcError as e:
            print(f"Failed to get the parameter options: {e}")
            self._connect_to_server(e)
            return [], ""

    def get_image_quality(self) -> int | None:
        """
        Get the Image Communication Quality Value.
        """
        try:
            response = self.stub.GetImageQuality(Empty())
            return response.quality
        except RpcError as e:
            print(f"Failed to send change image quality command: {e}")
            self._connect_to_server(e)

    def update_image_quality_value(self, quality: int) -> None:
        """
        Change the Image Communication Quality Value.
        """
        try:
            request = ChangeImageQualityRequest(quality=quality)
            response = self.stub.ChangeImageQuality(request)
        except RpcError as e:
            print(f"Failed to send change image quality command: {e}")
            self._connect_to_server(e)

    def get_minimap_command(self) -> tuple[bytes, float, float] | object | None:
        """
        Fetches the minimap and bounds from the Controller.

        :return bytes of minimap image, bound_x pixels, bound_y pixels;
            `NO_ACTIVE_DATASET` if no dataset is active, or None on other failures
        """
        try:
            request = Empty()
            response = self.stub.GetMinimap(request)
            return response.image_data, response.bound_x, response.bound_y
        except RpcError as e:
            if e.code() == StatusCode.FAILED_PRECONDITION:
                return NO_ACTIVE_DATASET
            print(f"Failed to send get minimap command: {e}")
            self._connect_to_server(e)
            return None

    def change_dataset(self, dataset: str) -> None:
        """
        Change the dataset.
        """
        try:
            request = ChangeDatasetRequest(dataset=dataset)
            response = self.stub.ChangeDataset(request)
        except RpcError as e:
            print(f"Failed to send change dataset command: {e}")
            self._connect_to_server(e)

    def get_dataset_options(self) -> tuple[list[str], str] | None:
        """
        Requests the current dataset options.

        :return: Names of the datasets available and the active one (empty if none)
        """
        try:
            response: DatasetOptionsResponse = self.stub.GetDatasetOptions(Empty())
            return list(response.templates), response.active
        except RpcError as e:
            print(f"Failed to get dataset options: {e}")
            self._connect_to_server(e)
            return None

    def change_camera_parameters(
            self,
            fov: float = -1,
            focal_length: float = -1,
            sensor_width_metric: float = -1,
            sensor_height_metric: float = -1,
            sensor_width_pixels: float = -1,
            sensor_height_pixels: float = -1,
    ) -> tuple[float, float, float, float, float, float] | None:
        """
        Update camera and lens parameters in Controller.

        Parameters left at `-1` are interpreted by the server as unchanged.

        :param fov: Camera field of view.
        :param focal_length: Camera focal length.
        :param sensor_width_metric: Physical sensor width.
        :param sensor_height_metric: Physical sensor height.
        :param sensor_width_pixels: Sensor/image width in pixels.
        :param sensor_height_pixels: Sensor/image height in pixels.
        :return: Tuple containing the updated camera values.
        """
        try:
            request = ChangeCameraParametersRequest(fov=fov, focal_length=focal_length, sensor_width_metric=sensor_width_metric, sensor_height_metric=sensor_height_metric, sensor_width_pixels=sensor_width_pixels, sensor_height_pixels=sensor_height_pixels)
            response: ChangeCameraParametersResponse = self.stub.ChangeCameraParameters(request)
            return response.fov, response.focal_length, response.sensor_width_metric, response.sensor_height_metric, response.sensor_width_pixels, response.sensor_height_pixels
        except RpcError as e:
            print(f"Failed to change the camera and lens parameters: {e}")
            self._connect_to_server(e)
            return -1., -1., -1., -1., -1., -1.

    def get_camera_parameters(self) -> tuple[float, float, float, float, float, float, float] | None:
        """
        Get the active dataset's camera/lens parameters.

        :return: (fov, focal_length, sensor_width_metric, sensor_height_metric,
            sensor_width_pixels, sensor_height_pixels, height), or all `-1` on failure.
        """
        try:
            request = Empty()
            response: GetCameraParametersResponse = self.stub.GetCameraParameters(request)
            return response.fov, response.focal_length, response.sensor_width_metric, response.sensor_height_metric, response.sensor_width_pixels, response.sensor_height_pixels, response.height
        except RpcError as e:
            print(f"Failed to change the camera and lens parameters: {e}")
            self._connect_to_server(e)
            return -1., -1., -1., -1., -1., -1., -1.

    def get_trigger_rate(self) -> float:
        """Get the camera trigger rate. Returns `-1` on failure."""
        try:
            request = Empty()
            response: GetTriggerRateResponse = self.stub.GetTriggerRate(request)
            return response.trigger_rate
        except RpcError as e:
            print(f"Failed to get the trigger rate: {e}")
            self._connect_to_server(e)
            return -1.

    def change_trigger_rate(self, trigger_rate: float) -> float:
        """Update the camera trigger rate. Returns `-1` on failure."""
        try:
            request = ChangeTriggerRateRequest(trigger_rate=trigger_rate)
            response: ChangeTriggerRateResponse = self.stub.ChangeTriggerRate(request)
            return response.trigger_rate
        except RpcError as e:
            print(f"Failed to change the camera and lens parameters: {e}")
            self._connect_to_server(e)
            return -1.

    def change_height(self, height: float) -> float:
        """Update the drone capture height. Returns `-1` on failure."""
        try:
            request = ChangeHeightRequest(height=height)
            response: ChangeHeightResponse = self.stub.ChangeHeight(request)
            return response.height
        except RpcError as e:
            print(f"Failed to change the camera and lens parameters: {e}")
            self._connect_to_server(e)
            return -1.

    def set_blur_parameter(self, key: str, value: float) -> bool:
        """Update one blur effect's amount. Returns True on success, False on failure."""
        try:
            request = SetBlurParameterRequest(key=key, value=str(value))
            self.stub.SetBlurParameter(request)
            return True
        except RpcError as e:
            print(f"Failed to set blur parameter '{key}': {e}")
            self._connect_to_server(e)
            return False

    def get_blur_options(self) -> list[ParameterOption]:
        """Get every configured blur effect's range and current value. Returns an empty list on failure."""
        try:
            response: GetBlurOptionsResponse = self.stub.GetBlurOptions(Empty())
            return [
                ParameterOption(
                    parameter=option.parameter,
                    minimum=option.minimum,
                    maximum=option.maximum,
                    step=option.step,
                    value=option.value,
                )
                for option in response.options
            ]
        except RpcError as e:
            print(f"Failed to get blur options: {e}")
            self._connect_to_server(e)
            return []

    def get_height(self, height: float = -1) -> float | None:
        """Get the drone capture height. Returns `-1` on failure."""
        try:
            request = GetHeightRequest(height=height)
            response: GetHeightResponse = self.stub.GetHeight(request)
            return response.height
        except RpcError as e:
            print(f"Failed to change the height: {e}")
            self._connect_to_server(e)
            return -1.

    def get_dataset_info(self) -> tuple[str, str, float, float, float, float, float, float, float, float] | None:
        """
        Request metadata and camera defaults for the active dataset.

        :return: Tuple containing dataset name, creator, FOV, focal length, physical
            sensor dimensions, pixel sensor dimensions, and real-world meters
            per dataset pixel (x, y; 0 if the dataset isn't georeferenced).
        """
        try:
            response: GetDatasetInfoResponse = self.stub.GetDatasetInfo(Empty())
            return response.name, response.creator, response.fov, response.focal_length, response.sensor_width_metric, response.sensor_height_metric, response.sensor_width_pixels, response.sensor_height_pixels, response.meters_per_pixel_x, response.meters_per_pixel_y
        except RpcError as e:
            print(f"Failed to get dataset info: {e}")
            self._connect_to_server(e)
            return "", "", -1, -1, -1, -1, -1, -1, 0, 0

    def parse_drone_info(self, response: GetDroneStateResponse) -> DroneInfo:
        """
        Convert a gRPC drone state response into a local `DroneInfo` dataclass.

        :param response: Raw gRPC drone state response.
        :return: Parsed drone information.
        """
        drone_info = DroneInfo(current_x=response.current_x, current_y=response.current_y, current_z=response.current_z, velocity_x=response.velocity_x, velocity_y=response.velocity_y, velocity_z=response.velocity_z, lon=response.lon, lat=response.lat)
        return drone_info

    def get_drone_info(self) -> DroneInfo | None:
        """
        Requests the current drone state.

        :return: Parsed drone information, or None on failure.
        """
        try:
            response: GetDroneStateResponse = self.stub.GetDroneInfo(Empty())
            return self.parse_drone_info(response)
        except RpcError as e:
            print(f"Failed to get image: {e}")
            self._connect_to_server(e)

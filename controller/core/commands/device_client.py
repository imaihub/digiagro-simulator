from multiprocessing.synchronize import Event as EventType
from typing import Tuple

from PIL import Image
from grpc import RpcError, StatusCode

from controller.proto.device_pb2 import (
    ChangeCameraParametersRequest,
    ChangeDatasetRequest,
    DatasetOptionsResponse,
    Empty,
    GetBlurOptionsResponse,
    GetCoordinatesRequest,
    GetDatasetInfoResponse,
    GetDroneStateResponse,
    GetImageRequest,
    ImageResponse,
    IsPositionValidRequest,
    SaveImageRequest,
    SetParameterRequest,
    SetPositionsRequest,
    SetVelocitiesRequest,
)
from controller.proto.device_pb2_grpc import DeviceServerStub
from elements.client_base import ClientBase
from elements.datatypes.datatypes import ParameterOption
from elements.ports import PortConfig

Image.MAX_IMAGE_PIXELS = None


class DeviceClient(ClientBase):
    """
    gRPC client wrapper for the Device component.

    The client sends vehicle state updates to Device and retrieves camera views,
    drone telemetry, dataset metadata, minimap data, blur settings, and camera
    parameters.
    """

    def __init__(self, max_retries: int = 50, retry_delay: int = 1):
        """
        Initialize the Device client.

        :param max_retries: Maximum number of connection attempts.
        :param retry_delay: Delay between failed connection attempts in seconds.
        """
        super().__init__(
            ip_address=f"127.0.0.1:{PortConfig.PORT_DEVICE}",
            stub_class=DeviceServerStub,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )

    def get_dataset_options(self) -> tuple[list[str], str]:
        """
        Request available dataset keys.

        :return: Tuple of dataset keys and the active dataset key (empty if none).
            `([], "")` on failure.
        """
        try:
            response: DatasetOptionsResponse = self.stub.GetDatasetOptions(Empty())
            return list(response.templates), response.active
        except RpcError as e:
            self._log_rpc_error(f"Failed to get dataset options", e)
            self._connect_to_server(e)
            return [], ""

    def is_position_valid(self, x: int, y: int, z: float, margin: float | None = None) -> tuple[bool, float, float]:
        """
        Ask Device whether a proposed position is valid.

        :param x: Proposed X position.
        :param y: Proposed Y position.
        :param z: Proposed height/Z position.
        :param margin: Margin towards setpoint

        :return: True when the position is valid.
        """
        try:
            request = IsPositionValidRequest(
                current_x=x,
                current_y=y,
                current_z=z,
                margin=margin
            )
            response = self.stub.IsPositionValid(request)
            return response.valid, response.x_difference, response.y_difference
        except RpcError as e:
            self._log_rpc_error(f"Failed to check position validity", e)
            self._connect_to_server(e)
            return False, 0, 0

    def save_image(
            self,
            folder_name: str,
            stop_event: EventType,
            timeout_seconds: float = 50,
    ) -> tuple[str, str]:
        """
        Request Device/DatasetProvider to save the latest raw and processed images.

        :param folder_name: Output folder name.
        :param stop_event: Event used to skip work before starting the request.
        :param timeout_seconds: Maximum time to wait for the server response.
        :return: Tuple of raw and processed image paths. Empty strings on failure/stop.
        """
        if stop_event.is_set():
            return "", ""

        try:
            request = SaveImageRequest(folder_name=folder_name)

            response = self.stub.SaveImage(
                request,
                timeout=timeout_seconds,
            )

            if stop_event.is_set():
                return "", ""

            return response.image_path, response.processed_image_path

        except RpcError as e:
            if e.code() == StatusCode.DEADLINE_EXCEEDED:
                self.logger.warning("SaveImage timed out.")
            elif e.code() == StatusCode.CANCELLED:
                self.logger.warning("SaveImage was cancelled.")
            else:
                self._log_rpc_error(f"Failed to save image", e)
                self._connect_to_server(e)

            return "", ""

    def get_minimap(self) -> tuple[bytes, float, float] | None:
        """
        Fetch active dataset minimap and bounds from Device.

        :return: Tuple of minimap bytes, bound X, and bound Y, or None on failure.
        """
        try:
            response = self.stub.GetMinimap(Empty())
            return response.image_data, response.bound_x, response.bound_y
        except RpcError as e:
            self._log_rpc_error(f"Failed to get minimap", e)
            self._connect_to_server(e)
            return None

    def get_coordinates(self, x: float, y: float) -> Tuple[str, str]:
        """
        Convert dataset pixel coordinates to display coordinates.

        :param x: X pixel coordinate.
        :param y: Y pixel coordinate.
        :return: Tuple `(lon, lat)` as display strings.
        """
        try:
            request = GetCoordinatesRequest(x=x, y=y)
            response = self.stub.GetCoordinates(request)
            return response.lon, response.lat
        except RpcError as e:
            self._log_rpc_error(f"Failed to get coordinates", e)
            self._connect_to_server(e)
            return "", ""

    def get_bounds(self) -> Tuple[float, float]:
        """
        Request active dataset bounds.

        :return: Tuple of width and height. Returns `(-1, -1)` on failure.
        """
        try:
            response = self.stub.GetDatasetBounds(Empty())
            return response.width, response.height
        except RpcError as e:
            self._log_rpc_error(f"Failed to get dataset bounds", e)
            self._connect_to_server(e)
            return -1, -1

    def get_image_bytes(self, resize_width: int, resize_height: int) -> ImageResponse | None:
        """
        Request the current camera view from Device.

        :param resize_width: Requested output width.
        :param resize_height: Requested output height.
        :return: The raw `ImageResponse`, carrying either a shared-memory frame
            handle or JPEG `image_data`, or None on failure.
        """
        try:
            return self.stub.GetView(
                GetImageRequest(
                    resize_width=resize_width,
                    resize_height=resize_height,
                )
            )
        except RpcError as e:
            self._log_rpc_error(f"Failed to get image", e)
            self._connect_to_server(e)
            return None

    def send_positions(self, current_x: float, current_y: float, current_z: float) -> None:
        """
        Send current drone position to Device.

        :param current_x: Current X position.
        :param current_y: Current Y position.
        :param current_z: Current height/Z position.
        :return: None.
        """
        try:
            request = SetPositionsRequest(
                x=current_x,
                y=current_y,
                z=current_z,
            )
            self.stub.SetPositions(request)
        except RpcError as e:
            self._log_rpc_error(f"Failed to send position update", e)
            self._connect_to_server(e)

    def send_velocities(self, x: float, y: float, z: float) -> None:
        """
        Send current drone velocity to Device.

        :param x: X velocity.
        :param y: Y velocity.
        :param z: Z velocity.
        :return: None.
        """
        try:
            request = SetVelocitiesRequest(x=x, y=y, z=z)
            self.stub.SetVelocities(request)
        except RpcError as e:
            self._log_rpc_error(f"Failed to send velocity update", e)
            self._connect_to_server(e)

    def parse_drone_info(self, response: GetDroneStateResponse) -> dict[str, float | str]:
        """
        Convert a raw drone info response to a dictionary.

        :param response: Device drone state response.
        :return: Dictionary with drone position, velocity, and coordinates.
        """
        return {
            "current_x": response.current_x,
            "current_y": response.current_y,
            "current_z": response.current_z,
            "velocity_x": response.velocity_x,
            "velocity_y": response.velocity_y,
            "velocity_z": response.velocity_z,
            "lat": response.lat,
            "lon": response.lon,
        }

    def set_blur_parameter(self, key: str, value: float) -> bool:
        """
        Update one blur effect's amount.

        :param key: Blur name, as returned by `get_blur_options`.
        :param value: New amount.
        :return: True on success, False on failure.
        """
        try:
            request = SetParameterRequest(key=key, value=str(value))
            self.stub.SetBlurParameter(request)
            return True
        except RpcError as e:
            self._log_rpc_error(f"Failed to set blur parameter '{key}'", e)
            self._connect_to_server(e)
            return False

    def get_blur_options(self) -> list[ParameterOption]:
        """
        Request every configured blur effect's range and current value.

        :return: List of blur options, empty on failure.
        """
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
            self._log_rpc_error(f"Failed to get blur options", e)
            self._connect_to_server(e)
            return []

    def get_drone_info(self) -> tuple[float, float, str, str, str, str, str, str] | None:
        """
        Request current drone state from Device.

        :return: Tuple of position, velocity, and coordinates, or None on failure.
        """
        try:
            response: GetDroneStateResponse = self.stub.GetDroneInfo(Empty())
            return (
                response.current_x,
                response.current_y,
                response.current_z,
                response.velocity_x,
                response.velocity_y,
                response.velocity_z,
                response.lat,
                response.lon,
            )
        except RpcError as e:
            self._log_rpc_error(f"Failed to get drone info", e)
            self._connect_to_server(e)
            return None

    def get_dataset_info(
        self,
    ) -> tuple[str, str, float, float, float, float, float, float, float, float]:
        """
        Request dataset metadata and camera defaults from Device.

        :return: Dataset info tuple, ending with real-world meters per
            dataset pixel (x, y; 0 if not georeferenced). Placeholder values
            on failure.
        """
        try:
            response: GetDatasetInfoResponse = self.stub.GetDatasetInfo(Empty())
            return (
                response.name,
                response.creator,
                response.fov,
                response.focal_length,
                response.sensor_width_metric,
                response.sensor_height_metric,
                response.sensor_width_pixels,
                response.sensor_height_pixels,
                response.meters_per_pixel_x,
                response.meters_per_pixel_y,
            )
        except RpcError as e:
            self._log_rpc_error(f"Failed to get dataset info", e)
            self._connect_to_server(e)
            return "", "", -1, -1, -1, -1, -1, -1, 0, 0

    def get_dataset_height(self) -> float:
        """
        Request the active dataset's default flying height.

        :return: Height in meters from the dataset's config entry, or 0 when
            unknown (no dataset active, or Device unreachable).
        """
        try:
            response: GetDatasetInfoResponse = self.stub.GetDatasetInfo(Empty())
            return float(response.height)
        except RpcError as e:
            self._log_rpc_error(f"Failed to get dataset height", e)
            self._connect_to_server(e)
            return 0.0

    def change_dataset(self, dataset_name: str) -> None:
        """
        Request Device to load another dataset.

        :param dataset_name: Dataset key.
        :return: None.
        """
        try:
            request = ChangeDatasetRequest(dataset=dataset_name)
            self.stub.ChangeDataset(request)
        except RpcError as e:
            self._log_rpc_error(f"Failed to change dataset", e)
            self._connect_to_server(e)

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

        :return: Updated camera parameter tuple, or None on failure.
        """
        try:
            request = ChangeCameraParametersRequest(
                fov=fov,
                focal_length=focal_length,
                sensor_width_metric=sensor_width_metric,
                sensor_height_metric=sensor_height_metric,
                sensor_width_pixels=sensor_width_pixels,
                sensor_height_pixels=sensor_height_pixels,
            )
            response = self.stub.ChangeCameraParameters(request)
            return (
                response.fov,
                response.focal_length,
                response.sensor_width_metric,
                response.sensor_height_metric,
                response.sensor_width_pixels,
                response.sensor_height_pixels,
            )
        except RpcError as e:
            self._log_rpc_error(f"Failed to change camera parameters", e)
            self._connect_to_server(e)
            return None

    def get_camera_parameters(self) -> tuple[float, float, float, float, float, float] | None:
        """
        Request current Device camera parameters.

        :return: `(fov, focal_length, sensor_width_metric, sensor_height_metric,
            sensor_width_pixels, sensor_height_pixels)`, or None on failure.
        """
        try:
            response = self.stub.GetCameraParameters(Empty())
            return (
                response.fov,
                response.focal_length,
                response.sensor_width_metric,
                response.sensor_height_metric,
                response.sensor_width_pixels,
                response.sensor_height_pixels,
            )
        except RpcError as e:
            self._log_rpc_error(f"Failed to get camera parameters", e)
            self._connect_to_server(e)
            return None
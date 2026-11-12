from typing import Tuple

from grpc import RpcError

from device.proto.datasetprovider_pb2 import (
    ChangeDatasetRequest,
    DatasetOptionsResponse,
    Empty,
    GetBlurOptionsResponse,
    GetCoordinatesRequest,
    GetDatasetInfoResponse,
    GetImageRequest,
    ImageResponse,
    SaveImageRequest,
    SetParameterRequest,
)
from device.proto.datasetprovider_pb2_grpc import DatasetProviderServerStub
from elements.client_base import ClientBase
from elements.datatypes.datatypes import ParameterOption
from elements.ports import PortConfig


class DatasetProviderClient(ClientBase):
    """
    gRPC client wrapper for the DatasetProvider component.

    This class exposes convenience methods for retrieving cropped camera images,
    minimaps, dataset metadata, dataset options, coordinates, and blur settings
    from the DatasetProvider service.
    """
    def __init__(
        self,
        max_retries: int = 50,
        retry_delay: int = 1,
    ):
        """
        Initialize the DatasetProvider client.

        :param max_retries: Maximum number of connection attempts.
        :param retry_delay: Delay between failed connection attempts in seconds.
        """
        super().__init__(
            ip_address=f"127.0.0.1:{PortConfig.PORT_DATASET_PROVIDER}",
            stub_class=DatasetProviderServerStub,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )

    def save_image(self, folder_name: str) -> tuple[str, str]:
        """
        Request DatasetProvider to save the latest raw and processed images.

        :param folder_name: Output subfolder name used by DatasetProvider.
        :return: Tuple of raw image path and processed image path. Empty strings
            are returned when saving fails or the server does not provide paths.
        """
        try:
            request = SaveImageRequest(folder_name=folder_name)
            response = self.stub.SaveImage(request)

            image_path = getattr(response, "image_path", "")
            processed_image_path = getattr(response, "processed_image_path", "")

            return image_path, processed_image_path

        except RpcError as e:
            self._log_rpc_error(f"Failed to save image", e)
            self._connect_to_server(e)
            return "", ""

    def get_bounds(self) -> Tuple[float, float]:
        """
        Request the active dataset bounds.

        :return: Dataset width and height. Returns `(-1, -1)` on failure.
        """
        try:
            response = self.stub.GetDatasetBounds(Empty())
            return response.width, response.height

        except RpcError as e:
            self._log_rpc_error(f"Failed to get dataset bounds", e)
            self._connect_to_server(e)
            return -1, -1

    def get_minimap(self) -> tuple[bytes, float, float] | None:
        """
        Fetch the active dataset minimap and bounds.

        :return: Tuple containing minimap image bytes, bound X, and bound Y.
            Returns None on failure.
        """
        try:
            response = self.stub.GetMinimap(Empty())
            return response.image_data, response.bound_x, response.bound_y

        except RpcError as e:
            self._log_rpc_error(f"Failed to get minimap", e)
            self._connect_to_server(e)
            return None

    def get_dataset_info(self, ) -> tuple[str, str, float, float, float, float, float, float, float, float, float]:
        """
        Request metadata and camera defaults for the active dataset.

        :return: Tuple containing dataset name, creator, FOV, focal length,
            physical sensor dimensions, pixel sensor dimensions, height, and
            real-world meters per dataset pixel (x, y; 0 if not georeferenced).
            Placeholder values are returned on failure.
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
                response.height,
                response.meters_per_pixel_x,
                response.meters_per_pixel_y,
            )

        except RpcError as e:
            self._log_rpc_error(f"Failed to get dataset info", e)
            self._connect_to_server(e)
            return "", "", -1, -1, -1, -1, -1, -1, -1, 0, 0

    def get_dataset_options(self) -> tuple[list[str], str]:
        """
        Request available dataset options.

        :return: Tuple of dataset keys and the active dataset key (empty if none).
            Returns `([], "")` on failure.
        """
        try:
            response: DatasetOptionsResponse = self.stub.GetDatasetOptions(Empty())
            return list(response.templates), response.active

        except RpcError as e:
            self._log_rpc_error(f"Failed to get dataset options", e)
            self._connect_to_server(e)
            return [], ""

    def get_coordinates(self, x: float, y: float) -> Tuple[str, str]:
        """
        Convert dataset pixel coordinates to display coordinates.

        For GeoTIFF datasets, this usually returns longitude and latitude
        strings. For image datasets, this may return pixel coordinates.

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

    def set_blur_parameter(self, key: str, value: float) -> bool:
        """
        Update one DatasetProvider blur effect's amount.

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
        Request every configured DatasetProvider blur effect's range and current value.

        :return: List of blur options, empty on failure.
        """
        try:
            response: GetBlurOptionsResponse = self.stub.GetBlurOptions(Empty(), )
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

    def get_image_bytes(
        self,
        current_x: int,
        current_y: int,
        pixel_width: int,
        pixel_height: int,
    ) -> bytes | None:
        """
        Request a cropped image from the active dataset.

        :param current_x: Current X position.
        :param current_y: Current Y position.
        :param pixel_width: Requested crop width.
        :param pixel_height: Requested crop height.
        :return: Encoded image bytes, or None on failure.
        """
        try:
            request = GetImageRequest(
                pixel_width=int(pixel_width),
                pixel_height=int(pixel_height),
                current_x=current_x,
                current_y=current_y,
            )

            response: ImageResponse = self.stub.GetImageBytes(request)
            return response.image_data

        except RpcError as e:
            self._log_rpc_error(f"Failed to get image", e)
            self._connect_to_server(e)
            return None

    def get_image_bytes_with_coords(
        self,
        current_x: int,
        current_y: int,
        pixel_width: int,
        pixel_height: int,
        x_start: int,
        y_start: int,
        x_end: int,
        y_end: int,
        velocity_x: float,
        velocity_y: float,
        velocity_z: float,
        resize_width: int,
        resize_height: int,
    ) -> ImageResponse | None:
        """
        Request a cropped and processed image from the active dataset.

        This variant sends the crop coordinates, velocity values, and requested
        resize dimensions used by DatasetProvider when applying blur effects and
        encoding the response.

        :return: The raw `ImageResponse`, carrying either a shared-memory frame
            handle or JPEG `image_data`, or None on failure.
        """
        try:
            request = GetImageRequest(
                pixel_width=int(pixel_width),
                pixel_height=int(pixel_height),
                current_x=current_x,
                current_y=current_y,
                x_start=x_start,
                y_start=y_start,
                x_end=x_end,
                y_end=y_end,
                velocity_x=velocity_x,
                velocity_y=velocity_y,
                velocity_z=velocity_z,
                resize_width=resize_width,
                resize_height=resize_height,
            )

            return self.stub.GetImageBytes(request)

        except RpcError as e:
            self._log_rpc_error(f"Failed to get image with coordinates", e)
            self._connect_to_server(e)
            return None

    def change_dataset(self, dataset_name: str) -> None:
        """
        Request DatasetProvider to load another dataset.

        :param dataset_name: Dataset key as defined in DatasetProvider config.
        :return: None.
        """
        try:
            request = ChangeDatasetRequest(dataset=dataset_name)
            self.stub.ChangeDataset(request)

        except RpcError as e:
            self._log_rpc_error(f"Failed to change dataset", e)
            self._connect_to_server(e)

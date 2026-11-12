from dataclasses import dataclass, replace
from threading import Lock
from typing import Optional

from device.clients.dataset_provider_client import DatasetProviderClient
from device.core.drone_state import VehicleState
from device.core.sensors.base import Sensor
from elements.interfaces.sensor_messages import CameraFrame
from elements.shared_frame import resolve_image
from elements.utils.timer import Timer


@dataclass
class CameraPositionParameters:
    """
    Parameters describing the current simulated camera request.

    These values are sent to DatasetProvider to retrieve the cropped and
    processed image for the current drone position.
    """

    current_x: int = -1
    current_y: int = -1
    pixel_height: int = -1
    pixel_width: int = -1
    x_end: int = -1
    y_end: int = -1
    x_start: int = -1
    y_start: int = -1
    velocity_x: float = -1
    velocity_y: float = -1
    velocity_z: float = -1
    resize_width: int = -1
    resize_height: int = -1


@dataclass
class CameraSettings:
    """
    Camera sensor and lens settings.

    :param sensor_width: Physical sensor width.
    :param sensor_height: Physical sensor height.
    :param sensor_pixel_width: Sensor/image width in pixels.
    :param sensor_pixel_height: Sensor/image height in pixels.
    :param fov: Optional field of view.
    :param focal_length: Optional focal length.
    """

    sensor_width: int
    sensor_height: int
    sensor_pixel_width: int
    sensor_pixel_height: int
    fov: Optional[int] = None
    focal_length: Optional[int] = None


class Camera(Sensor[CameraFrame]):
    """
    Base class for a real camera sensor.

    This class is a placeholder for future hardware integration -- for
    example a ROS2 node subscribing to a `sensor_msgs/msg/Image` topic and
    translating each message into a `CameraFrame`.
    """
    def __init__(self, refresh_rate: int, vehicle_state: VehicleState) -> None:
        super().__init__(refresh_rate=refresh_rate, vehicle_state=vehicle_state)

    def run(self) -> None:
        """
        Run the real camera acquisition loop.

        :raises NotImplementedError: Always, until real camera support is added.
        """
        raise NotImplementedError("Real Camera interface not implemented")


class FakeCamera(Sensor[CameraFrame]):
    """
    Simulated camera sensor backed by DatasetProvider.

    The fake camera periodically requests the current camera view from
    DatasetProvider based on the drone position, viewport size, velocity, and
    resize settings.
    """
    def __init__(
        self,
        refresh_rate: int,
        vehicle_state: VehicleState,
        settings: CameraSettings,
        dataset_provider_client: DatasetProviderClient,
    ):
        """
        Initialize the fake camera.

        :param refresh_rate: Target refresh rate in Hz.
        :param vehicle_state: Shared drone state.
        :param settings: Camera sensor/lens settings.
        :param dataset_provider_client: Client used to request images from
            DatasetProvider.
        """
        super().__init__(refresh_rate=refresh_rate, vehicle_state=vehicle_state)

        self.camera_settings = settings
        self.dataset_provider_client = dataset_provider_client

        self.camera_position_params = CameraPositionParameters()

        self.params_lock = Lock()
        self.last_image_lock = Lock()

        # This loop polls DatasetProvider continuously and independently of when
        # Device's own GetView is actually called by Controller/Client. DatasetProvider's
        # response may reference a shared-memory frame that DatasetProvider itself will
        # recycle on this loop's very next iteration, so the frame is resolved (copied)
        # into a private, GC-owned NumPy array right away -- safe to cache for an
        # arbitrary amount of time, exactly like the plain JPEG bytes this used to cache.
        self.last_image: Optional[CameraFrame] = None

    def set_parameters(
        self,
        current_x: int = -1,
        current_y: int = -1,
        pixel_width: int = -1,
        pixel_height: int = -1,
        x_end: int = -1,
        y_end: int = -1,
        x_start: int = -1,
        y_start: int = -1,
        velocity_x: float = -1,
        velocity_y: float = -1,
        velocity_z: float = -1,
        resize_width: int = 1920,
        resize_height: int = 1080,
    ) -> None:
        """
        Update the camera request parameters.

        Parameters are copied under a lock so the camera acquisition loop can
        read a consistent snapshot.

        :return: None.
        """
        with self.params_lock:
            self.camera_position_params = CameraPositionParameters(
                current_x=current_x,
                current_y=current_y,
                pixel_width=pixel_width,
                pixel_height=pixel_height,
                x_end=x_end,
                y_end=y_end,
                x_start=x_start,
                y_start=y_start,
                velocity_x=velocity_x,
                velocity_y=velocity_y,
                velocity_z=velocity_z,
                resize_width=resize_width,
                resize_height=resize_height,
            )

    def _has_valid_params(self, params: CameraPositionParameters) -> bool:
        """
        Return whether the camera request has enough information to fetch an image.

        :param params: Camera request parameters.
        :return: True when position and viewport dimensions are valid.
        """
        return (params.current_x >= 0 and params.current_y >= 0 and params.pixel_width > 0 and params.pixel_height > 0)

    def run(self) -> None:
        """
        Continuously fetch fake camera images from DatasetProvider.

        The latest image bytes are stored thread-safely and can be retrieved with
        `fetch`.

        The `Timer` is constructed once and reused every iteration, not
        re-instantiated inside the loop -- see the matching note in
        `device/core/sensors/gps.py`.

        :return: None.
        """
        timer = Timer(
            name="Fetch fake camera view",
            fps=self.refresh_rate,
            print_time=False,
        )

        while True:
            try:
                with timer:
                    with self.params_lock:
                        params = replace(self.camera_position_params)

                    if not self._has_valid_params(params):
                        continue

                    response = self.dataset_provider_client.get_image_bytes_with_coords(
                        current_x=params.current_x,
                        current_y=params.current_y,
                        pixel_width=params.pixel_width,
                        pixel_height=params.pixel_height,
                        x_end=params.x_end,
                        y_end=params.y_end,
                        x_start=params.x_start,
                        y_start=params.y_start,
                        velocity_x=params.velocity_x,
                        velocity_y=params.velocity_y,
                        velocity_z=params.velocity_z,
                        resize_width=params.resize_width,
                        resize_height=params.resize_height,
                    )

                    if response is None or (not response.image_data and not response.shm_handle.shm_name):
                        continue

                    # Copy the frame out of DatasetProvider's shared-memory buffer
                    # right away -- see the comment on `last_image`.
                    image = resolve_image(response)
                    with self.last_image_lock:
                        self.last_image = CameraFrame(
                            image=image,
                            height=image.shape[0],
                            width=image.shape[1],
                        )

            except Exception:
                self.logger.exception("Failed to fetch fake camera view")

    def fetch(self) -> Optional[CameraFrame]:
        """
        Return the latest camera frame.

        :return: Latest `CameraFrame`, or None if no image is available.
        """
        with self.last_image_lock:
            return self.last_image

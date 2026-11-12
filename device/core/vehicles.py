import threading
from abc import ABC, abstractmethod

import numpy as np

from device.clients.dataset_provider_client import DatasetProviderClient
from device.core.drone_state import VehicleState
from device.core.sensors.camera import CameraSettings, FakeCamera
from device.core.sensors.gps import FakeGPS
from device.core.sensors.world_info import WorldInfo
from elements.datatypes.datatypes import ParameterOption


class Vehicle(ABC):
    """
    Abstract base class for vehicle implementations.

    A vehicle exposes movement, coordinate retrieval, and camera view retrieval.
    Concrete implementations may represent real hardware or simulated vehicles.
    """
    def __init__(self, refresh_rate: int = 30) -> None:
        """
        Initialize the vehicle.

        :param refresh_rate: Target sensor refresh rate in Hz.
        """
        self.refresh_rate = refresh_rate

    @abstractmethod
    def move(self, **args) -> None:
        """
        Move or update the vehicle state.

        :param args: Vehicle-specific movement parameters.
        :return: None.
        """
        pass

    @abstractmethod
    def get_coordinates(self) -> tuple[str, str] | None:
        """
        Return the latest known vehicle coordinates.

        :return: Coordinates from the active GPS/position sensor.
        """
        pass

    @abstractmethod
    def get_view(
        self,
        current_x: int = -1,
        current_y: int = -1,
        pixel_width: int = -1,
        pixel_height: int = -1,
        x_end: int = -1,
        y_end: int = -1,
        x_start: int = -1,
        y_start: int = -1,
        resize_width: int = 1920,
        resize_height: int = 1080,
    ) -> np.ndarray | None:
        """
        Return the latest vehicle camera view.

        :return: Encoded image bytes, or None when no image is available.
        """
        pass


class SimulatedDrone(Vehicle):
    """
    Simulated drone implementation backed by DatasetProvider.

    The simulated drone owns a shared `VehicleState`, fake GPS sensor, fake
    camera sensor, and world-info wrapper. It delegates image and coordinate
    retrieval to DatasetProvider.
    """
    def __init__(self, refresh_rate: int, vehicle_state: VehicleState) -> None:
        """
        Initialize the simulated drone.

        :param refresh_rate: Target refresh rate for fake sensors in Hz.
        :param vehicle_state: Shared vehicle state object.
        """
        super().__init__(refresh_rate=refresh_rate)

        self.vehicle_state = vehicle_state

        self.dataset_provider_client = DatasetProviderClient()

        self.gps_sensor = FakeGPS(
            refresh_rate=self.refresh_rate,
            vehicle_state=self.vehicle_state,
            dataset_provider_client=self.dataset_provider_client,
        )

        self.camera_settings = CameraSettings(
            sensor_width=35,
            sensor_height=24,
            sensor_pixel_width=4000,
            sensor_pixel_height=4000,
            focal_length=16,
        )

        self.camera_sensor = FakeCamera(
            refresh_rate=self.refresh_rate,
            vehicle_state=self.vehicle_state,
            settings=self.camera_settings,
            dataset_provider_client=self.dataset_provider_client,
        )

        self.world_info = WorldInfo(dataset_provider_client=self.dataset_provider_client, )

        self.gps_sensor_thread: threading.Thread | None = None
        self.camera_sensor_thread: threading.Thread | None = None

    def load_dataset(self, dataset_name: str) -> None:
        """
        Request DatasetProvider to load a dataset.

        :param dataset_name: Dataset key to load.
        :return: DatasetProvider response, if any.
        """
        return self.world_info.change_dataset(dataset_name=dataset_name)

    def move(
        self,
        x: float,
        y: float,
        z: float,
        velocity_x: float | None = None,
        velocity_y: float | None = None,
        velocity_z: float | None = None,
    ) -> None:
        """
        Update the simulated drone position and optionally velocity.

        :param x: New X position.
        :param y: New Y position.
        :param z: New Z position or height.
        :param velocity_x: Optional new X velocity.
        :param velocity_y: Optional new Y velocity.
        :param velocity_z: Optional new Z velocity.
        :return: None.
        """
        self.vehicle_state.current_x = x
        self.vehicle_state.current_y = y
        self.vehicle_state.current_z = z

        if velocity_x is not None:
            self.vehicle_state.velocity_x = velocity_x
        if velocity_y is not None:
            self.vehicle_state.velocity_y = velocity_y
        if velocity_z is not None:
            self.vehicle_state.velocity_z = velocity_z

    def get_coordinates(self) -> tuple[str, str] | None:
        """
        Return the latest fake GPS coordinates.

        `FakeGPS.fetch` returns a `GnssFix` -- the transport-agnostic shape a
        real GPS `Sensor` would also produce (see
        `elements.interfaces.sensor_messages`). `Vehicle` is where that
        common interface is translated into the plain tuple the rest of the
        app expects, so a future ROS2-backed `GPS` sensor would not require
        any change below this point.

        :return: Coordinates as `(lon, lat)`.
        """
        fix = self.gps_sensor.fetch()
        return (fix.longitude, fix.latitude) if fix is not None else None

    def set_blur_parameter(self, key: str, value: float) -> bool:
        """
        Update one DatasetProvider blur effect's amount.

        :param key: Blur name, as returned by `get_blur_options`.
        :param value: New amount.
        :return: True on success, False on failure.
        """
        return self.dataset_provider_client.set_blur_parameter(key=key, value=value)

    def get_blur_options(self) -> list[ParameterOption]:
        """
        Return every configured DatasetProvider blur effect's range and current value.

        :return: List of blur options, empty on failure.
        """
        return self.dataset_provider_client.get_blur_options()

    def get_view(
        self,
        current_x: int = -1,
        current_y: int = -1,
        pixel_width: int = -1,
        pixel_height: int = -1,
        x_end: int = -1,
        y_end: int = -1,
        x_start: int = -1,
        y_start: int = -1,
        resize_width: int = 1920,
        resize_height: int = 1080,
    ) -> np.ndarray | None:
        """
        Return the latest fake camera view.

        This method updates the fake camera request parameters and then returns
        the latest image fetched by the camera sensor thread. The returned image
        may be from the previous sensor cycle.

        `FakeCamera.fetch` returns a `CameraFrame` -- see the matching note in
        `get_coordinates` about why that unwrapping happens here rather than
        further down the call chain.

        :return: Latest RGB `uint8` image array, or None when unavailable.
        """
        self.camera_sensor.set_parameters(
            current_x=current_x,
            current_y=current_y,
            pixel_width=pixel_width,
            pixel_height=pixel_height,
            x_end=x_end,
            y_end=y_end,
            x_start=x_start,
            y_start=y_start,
            velocity_x=self.vehicle_state.velocity_x,
            velocity_y=self.vehicle_state.velocity_y,
            velocity_z=self.vehicle_state.velocity_z,
            resize_width=resize_width,
            resize_height=resize_height,
        )

        frame = self.camera_sensor.fetch()
        return frame.image if frame is not None else None

    def get_dataset_info(self) -> tuple[str, str, float, float, float, float, float, float, float, float, float] | None:
        """
        Return active dataset metadata and camera defaults.

        :return: Dataset info tuple.
        """
        return self.world_info.get_dataset_info()

    def get_dataset_options(self) -> tuple[list[str], str] | None:
        """
        Return available dataset keys.

        :return: Tuple of dataset keys and the active dataset key.
        """
        return self.world_info.get_dataset_options()

    def get_minimap(self) -> tuple[bytes, float, float] | None:
        """
        Return active dataset minimap data.

        :return: Tuple of minimap bytes and bounds.
        """
        return self.world_info.get_minimap()

    def get_dataset_bounds(self) -> tuple[float, float] | None:
        """
        Return active dataset bounds.

        :return: Tuple of dataset width and height.
        """
        return self.world_info.get_dataset_bounds()

    def start(self) -> None:
        """
        Start fake sensor loops in background daemon threads.

        :return: None.
        """
        self.gps_sensor_thread = threading.Thread(
            target=self.gps_sensor.run,
            daemon=True,
        )
        self.camera_sensor_thread = threading.Thread(
            target=self.camera_sensor.run,
            daemon=True,
        )

        self.gps_sensor_thread.start()
        self.camera_sensor_thread.start()

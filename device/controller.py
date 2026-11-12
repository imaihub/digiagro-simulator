from typing import Literal

import numpy as np

from device.core.drone_state import VehicleState
from device.core.vehicles import SimulatedDrone
from elements.datatypes.datatypes import ParameterOption
from elements.utils.logger import Logger


class Controller:
    """
    Main Device controller.

    The Device controller owns the active vehicle implementation and provides a
    compact API for the gRPC server. It forwards movement, image, minimap,
    dataset, blur, and telemetry requests to the selected vehicle.
    """
    def __init__(
        self,
        vehicle_option: Literal["simulated_drone"] = "simulated_drone",
    ):
        """
        Initialize the Device controller.

        :param vehicle_option: Vehicle implementation to use. Currently only
            `"simulated_drone"` is supported.
        :raises NotImplementedError: If the selected vehicle is unsupported.
        """
        self.logger = Logger.setup_logger()
        self.vehicle_option = vehicle_option
        self.vehicle_state = VehicleState()

        if self.vehicle_option == "simulated_drone":
            self.vehicle = SimulatedDrone(
                refresh_rate=20,
                vehicle_state=self.vehicle_state,
            )
            self.vehicle.start()
        else:
            raise NotImplementedError("Selected vehicle option is not supported", )

    def load_dataset(self, dataset_name: str) -> None:
        """
        Load a dataset through the active vehicle.

        :param dataset_name: Dataset key to load.
        :return: Vehicle-specific response.
        """
        return self.vehicle.load_dataset(dataset_name=dataset_name)

    def get_dataset_info(self) -> tuple[str, str, float, float, float, float, float, float, float, float, float] | None:
        """
        Return active dataset metadata and camera defaults.

        :return: Dataset info tuple.
        """
        return self.vehicle.get_dataset_info()

    def get_dataset_options(self) -> tuple[list[str], str] | None:
        """
        Return available dataset keys.

        :return: Tuple of dataset keys and the active dataset key.
        """
        return self.vehicle.get_dataset_options()

    def get_view_bytes(
        self,
        current_x: int = -1,
        current_y: int = -1,
        pixel_width: int = -1,
        pixel_height: int = -1,
        x_start: int = -1,
        y_start: int = -1,
        x_end: int = -1,
        y_end: int = -1,
        resize_width: int = 1920,
        resize_height: int = 1080,
    ) -> np.ndarray | None:
        """
        Return the current camera view as an image response.

        The request is forwarded to the active vehicle. For the simulated drone,
        this returns the latest image fetched by the fake camera sensor.

        :param current_x: Current X position.
        :param current_y: Current Y position.
        :param pixel_width: Requested crop width in pixels.
        :param pixel_height: Requested crop height in pixels.
        :param x_start: Crop start X.
        :param y_start: Crop start Y.
        :param x_end: Crop end X.
        :param y_end: Crop end Y.
        :param resize_width: Requested output width.
        :param resize_height: Requested output height.
        :return: Latest RGB `uint8` image array, or None when no image is available.
        """
        return self.vehicle.get_view(
            current_x=int(current_x),
            current_y=int(current_y),
            pixel_width=pixel_width,
            pixel_height=pixel_height,
            x_end=x_end,
            y_end=y_end,
            x_start=x_start,
            y_start=y_start,
            resize_width=resize_width,
            resize_height=resize_height,
        )

    def save_image(self, folder_name: str) -> tuple[str, str]:
        """
        Request saving of the latest raw and processed image pair.

        :param folder_name: Output folder name.
        :return: Tuple of raw and processed image paths, or empty strings on failure.
        """
        return self.vehicle.dataset_provider_client.save_image(folder_name=folder_name, )

    def get_blur_options(self) -> list[ParameterOption]:
        """
        Return every configured blur effect's range and current value.

        :return: List of blur options, empty on failure.
        """
        return self.vehicle.get_blur_options()

    def get_minimap(self) -> tuple[np.ndarray | bytes | None, int, int]:
        """
        Return active dataset minimap and bounds.

        :return: Tuple containing minimap bytes/array, width, and height.
        """
        if isinstance(self.vehicle, SimulatedDrone):
            return self.vehicle.get_minimap()

        return None, -1, -1

    def get_coordinates(self) -> tuple[str, str]:
        """
        Return the latest coordinates from the active vehicle.

        :return: Tuple `(lon, lat)` as display strings.
        """
        return self.vehicle.get_coordinates()

    def set_blur_parameter(self, key: str, value: float) -> bool:
        """
        Update one blur effect's amount through the active vehicle.

        :param key: Blur name, as returned by `get_blur_options`.
        :param value: New amount.
        :return: True on success, False on failure.
        """
        return self.vehicle.set_blur_parameter(key=key, value=value)

    def get_dataset_bounds(self) -> tuple[float, float]:
        """
        Return active dataset bounds.

        :return: Tuple of dataset width and height.
        """
        return self.vehicle.get_dataset_bounds()

    def move_drone(self, x: float, y: float, z: float) -> None:
        """
        Update the active vehicle position.

        :param x: New X position.
        :param y: New Y position.
        :param z: New Z position or height.
        :return: None.
        """
        self.vehicle.move(x=x, y=y, z=z)

    def set_velocities(self, x: float, y: float, z: float) -> None:
        """
        Update the shared vehicle velocity.

        :param x: X velocity.
        :param y: Y velocity.
        :param z: Z velocity.
        :return: None.
        """
        self.vehicle_state.velocity_x = x
        self.vehicle_state.velocity_y = y
        self.vehicle_state.velocity_z = z

    def get_info(self) -> tuple[float, float, float, float, float, float]:
        """
        Return position and velocity state.

        :return: Tuple `(current_x, current_y, current_z, velocity_x, velocity_y, velocity_z)`.
        """
        return self.vehicle_state.parse()

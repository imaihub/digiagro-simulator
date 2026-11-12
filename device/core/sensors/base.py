from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from device.core.drone_state import VehicleState
from elements.utils.logger import Logger

T = TypeVar("T")


class Sensor(ABC, Generic[T]):
    """
    Abstract base class for device sensors.

    Sensors read information from either real hardware or simulated/fake
    providers and expose the latest value through `fetch`. `T` is one of the
    transport-agnostic message types in `elements.interfaces.sensor_messages`
    (e.g. `GnssFix`, `CameraFrame`) -- this is the seam where a future
    ROS2-backed sensor (publishing/subscribing the same message shape over a
    topic instead of gRPC) could be swapped in without changing any caller of
    `fetch`.
    """
    def __init__(self, refresh_rate: int, vehicle_state: VehicleState) -> None:
        """
        Initialize the sensor.

        :param refresh_rate: Target refresh rate in Hz.
        :param vehicle_state: Shared vehicle state used by the sensor.
        """
        self.logger = Logger.setup_logger()
        self.refresh_rate = refresh_rate
        self.vehicle_state = vehicle_state
        self.value: T | None = None

    @abstractmethod
    def run(self) -> None:
        """
        Start the sensor loop.

        Concrete sensors usually run continuously and update `self.value`.

        :return: None.
        """
        pass

    def fetch(self) -> T | None:
        """
        Return the latest sensor value.

        :return: Latest value produced by the sensor, or None when unavailable.
        """
        return self.value

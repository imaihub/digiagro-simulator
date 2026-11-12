from device.clients.dataset_provider_client import DatasetProviderClient
from device.core.drone_state import VehicleState
from device.core.sensors.base import Sensor
from elements.interfaces.sensor_messages import GnssFix
from elements.utils.logger import Logger
from elements.utils.timer import Timer


class GPS(Sensor[GnssFix]):
    """
    Base class for a real GPS sensor.

    This class is a placeholder for future hardware integration -- for
    example a ROS2 node subscribing to a `sensor_msgs/msg/NavSatFix` topic
    and translating each message into a `GnssFix`.
    """
    def __init__(self, refresh_rate: int, vehicle_state: VehicleState) -> None:
        super().__init__(refresh_rate=refresh_rate, vehicle_state=vehicle_state)

    def run(self) -> None:
        """
        Run the real GPS acquisition loop.

        :raises NotImplementedError: Always, until real GPS support is added.
        """
        raise NotImplementedError("GPS interface not implemented")


class FakeGPS(Sensor[GnssFix]):
    """
    Simulated GPS sensor backed by DatasetProvider coordinate conversion.

    The fake GPS periodically requests coordinates for the current drone
    position. For GeoTIFF datasets, these are longitude/latitude strings. For
    image datasets, these may be pixel coordinate strings.
    """
    def __init__(
        self,
        refresh_rate: int,
        vehicle_state: VehicleState,
        dataset_provider_client: DatasetProviderClient,
    ) -> None:
        """
        Initialize the fake GPS sensor.

        :param refresh_rate: Target refresh rate in Hz.
        :param vehicle_state: Shared drone state.
        :param dataset_provider_client: Client used to request coordinates.
        """
        super().__init__(refresh_rate=refresh_rate, vehicle_state=vehicle_state)

        self.logger = Logger.setup_logger()
        self.dataset_provider_client = dataset_provider_client

    def run(self) -> None:
        """
        Continuously fetch coordinates from DatasetProvider.

        The `Timer` is constructed once and reused every iteration, not
        re-instantiated inside the loop -- `Timer.__init__` creates two
        `multiprocessing.Event()` objects by default, which is expensive
        (especially on Windows) to do on every pass, most visible with no
        active dataset where `get_coordinates` fails fast and there's nothing
        else in the loop to dominate that cost.

        :return: None.
        """
        timer = Timer(
            name="Fetch fake GPS coordinates",
            fps=self.refresh_rate,
            print_time=False,
        )

        while True:
            try:
                with timer:
                    lon, lat = self.dataset_provider_client.get_coordinates(
                        x=self.vehicle_state.current_x,
                        y=self.vehicle_state.current_y,
                    )
                    self.value = GnssFix(latitude=lat, longitude=lon)

            except Exception:
                self.logger.exception("Failed to fetch fake GPS coordinates")

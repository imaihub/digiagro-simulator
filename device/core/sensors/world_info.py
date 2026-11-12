from device.clients.dataset_provider_client import DatasetProviderClient
from elements.utils.logger import Logger
from elements.utils.timer import Timer


class WorldInfo:
    """
    Convenience wrapper for dataset/world metadata requests.

    This class exposes higher-level methods for retrieving minimaps, dataset
    metadata, dataset options, dataset bounds, and changing the active dataset.
    All requests are forwarded to DatasetProvider through `DatasetProviderClient`.
    """
    def __init__(self, dataset_provider_client: DatasetProviderClient):
        """
        Initialize the world info wrapper.

        :param dataset_provider_client: Client used to communicate with
            DatasetProvider.
        """
        self.logger = Logger.setup_logger()
        self.dataset_provider_client = dataset_provider_client

    def change_dataset(self, dataset_name: str) -> None:
        """
        Request a dataset switch.

        :param dataset_name: Dataset key to load.
        :return: DatasetProvider response, or None on failure.
        """
        try:
            with Timer(
                name=f"Changing dataset to {dataset_name}",
                print_time=False,
            ):
                return self.dataset_provider_client.change_dataset(dataset_name=dataset_name, )

        except Exception:
            self.logger.exception(f"Failed to change dataset to {dataset_name}")
            return None

    def get_minimap(self) -> tuple[bytes, float, float] | None:
        """
        Fetch the active dataset minimap.

        :return: Tuple of minimap bytes and bounds, or None on failure.
        """
        try:
            with Timer(name="Fetch minimap image", print_time=False):
                return self.dataset_provider_client.get_minimap()

        except Exception:
            self.logger.exception("Failed to fetch minimap image")
            return None

    def get_dataset_info(self) -> tuple[str, str, float, float, float, float, float, float, float, float, float] | None:
        """
        Fetch active dataset metadata and camera defaults.

        :return: Dataset info tuple, or None on failure.
        """
        try:
            with Timer(name="Get dataset info", print_time=False):
                return self.dataset_provider_client.get_dataset_info()

        except Exception:
            self.logger.exception("Failed to get dataset info")
            return None

    def get_dataset_options(self) -> tuple[list[str], str] | None:
        """
        Fetch available dataset keys.

        :return: Tuple of dataset keys and the active dataset key, or None on failure.
        """
        try:
            with Timer(name="Get dataset options", print_time=False):
                return self.dataset_provider_client.get_dataset_options()

        except Exception:
            self.logger.exception("Failed to get dataset options")
            return None

    def get_dataset_bounds(self) -> tuple[float, float] | None:
        """
        Fetch active dataset bounds.

        :return: Tuple of width and height, or None on failure.
        """
        try:
            with Timer(name="Get dataset bounds", print_time=False):
                return self.dataset_provider_client.get_bounds()

        except Exception:
            self.logger.exception("Failed to get dataset bounds")
            return None

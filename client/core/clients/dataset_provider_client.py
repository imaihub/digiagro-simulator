from typing import Iterator

from grpc import RpcError

from client.proto.datasetprovider_pb2 import (
    AddDatasetRequest,
    ConfirmationResponse,
    DatasetOptionsResponse,
    Empty,
    GetDatasetDetailsRequest,
    GetDatasetDetailsResponse,
    RemoveDatasetRequest,
    UpdateDatasetRequest,
)
from client.proto.datasetprovider_pb2_grpc import DatasetProviderServerStub
from elements.client_base import ClientBase
from elements.ports import PortConfig


class DatasetProviderClient(ClientBase):
    """
    Talks directly to DatasetProvider instead of through Controller/Device --
    dataset management isn't part of the live simulation control path.
    """

    def __init__(self, max_retries: int = 3, retry_delay: int = 1) -> None:
        # Short retry budget (vs. other clients' 50) -- this is only for the optional Datasets tab.
        super().__init__(
            ip_address=f"127.0.0.1:{PortConfig.PORT_DATASET_PROVIDER}",
            stub_class=DatasetProviderServerStub,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )

    def get_dataset_options(self) -> list[str]:
        """Get configured dataset keys. Returns an empty list on failure."""
        try:
            response: DatasetOptionsResponse = self.stub.GetDatasetOptions(Empty())
            return list(response.templates)
        except RpcError as e:
            self.logger.warning(f"Failed to get dataset options: {e}")
            self._connect_to_server(e)
            return []

    def add_dataset(
        self, key: str, path: str, creator: str, data_type: str, camera_params: dict | None = None
    ) -> Iterator:
        """
        Register a new dataset, streaming build/verification progress.

        :param camera_params: Optional camera fields (fov, focal_length,
            sensor_width/height_metric, sensor_width/height_pixels, height).
            Fields left out fall back to defaults; the width/height pairs
            must each be given together or the server rejects the call.
        """
        request = AddDatasetRequest(key=key, path=path, creator=creator, data_type=data_type, **(camera_params or {}))
        return self.stub.AddDataset(request)

    def update_dataset(
        self, key: str, path: str, creator: str, data_type: str, camera_params: dict | None = None, new_key: str = ""
    ) -> Iterator:
        """
        Edit a dataset's config entry -- see `add_dataset` for `camera_params`, which replaces it entirely.

        :param new_key: Rename the dataset to this key; empty keeps `key`.
        """
        request = UpdateDatasetRequest(
            key=key, path=path, creator=creator, data_type=data_type, new_key=new_key, **(camera_params or {})
        )
        return self.stub.UpdateDataset(request)

    def remove_dataset(self, key: str) -> tuple[bool, str]:
        """Remove a dataset's config entry. Returns `(success, error_message)`."""
        try:
            request = RemoveDatasetRequest(key=key)
            response: ConfirmationResponse = self.stub.RemoveDataset(request)
            return response.status == 200, ""
        except RpcError as e:
            return False, e.details() or str(e)

    def get_dataset_details(self, key: str) -> GetDatasetDetailsResponse | None:
        """Fetch a dataset's config entry without loading it. Returns None on failure."""
        try:
            request = GetDatasetDetailsRequest(key=key)
            return self.stub.GetDatasetDetails(request)
        except RpcError as e:
            self.logger.warning(f"Failed to get details for dataset '{key}': {e}")
            return None

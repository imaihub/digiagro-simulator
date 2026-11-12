"""
Integration test: a real DatasetProvider gRPC server, with no active dataset,
hit by a real gRPC client over a real (in-process, localhost) network
connection.

Regression coverage for the "starts and runs cleanly with no active dataset"
work this whole test suite exists because of: DatasetProvider must respond to
data-dependent RPCs with a clean `FAILED_PRECONDITION` instead of crashing or
hanging when no dataset has been loaded (for example on a fresh setup, before
one has ever been added or selected).
"""

from concurrent import futures
from pathlib import Path

import grpc
import pytest

from tests.conftest import free_tcp_port, use_component_sys_path

# `datasetprovider/controller.py` does `from config.config import Config`
# (not a package-qualified import), so its own directory must be on
# sys.path before it -- or anything importing it -- is imported. See
# `use_component_sys_path`'s docstring for why this isn't done globally.
use_component_sys_path("datasetprovider")

from datasetprovider.controller import Controller  # noqa: E402
from datasetprovider.proto import datasetprovider_pb2_grpc  # noqa: E402
from datasetprovider.proto.datasetprovider_pb2 import Empty, GetCoordinatesRequest  # noqa: E402
import datasetprovider.server as datasetprovider_server  # noqa: E402

pytestmark = pytest.mark.integration


@pytest.fixture
def dataset_provider_stub(monkeypatch):
    """
    Start a real `DatasetProviderServicer` (backed by a `Controller` with no
    dataset loaded) on a real gRPC server bound to a free local port, and
    return a stub connected to it. Both are torn down after the test.
    """
    # `Controller.__init__` loads `config/config.yaml`'s `blurs:` section
    # (relative path), matching how the component is actually run (cwd set
    # to its own directory -- see start_simulator.sh/.ps1).
    monkeypatch.chdir(Path(__file__).resolve().parent.parent.parent / "datasetprovider")

    monkeypatch.setattr(datasetprovider_server, "controller", Controller(minimap_save_scale=0.1))

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    datasetprovider_pb2_grpc.add_DatasetProviderServerServicer_to_server(
        datasetprovider_server.DatasetProviderServicer(),
        server,
    )
    port = free_tcp_port()
    server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()

    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    grpc.channel_ready_future(channel).result(timeout=5)
    stub = datasetprovider_pb2_grpc.DatasetProviderServerStub(channel)

    try:
        yield stub
    finally:
        channel.close()
        server.stop(grace=None)


class TestNoActiveDataset:
    def test_get_minimap_returns_failed_precondition_not_a_crash(self, dataset_provider_stub):
        with pytest.raises(grpc.RpcError) as exc_info:
            dataset_provider_stub.GetMinimap(Empty())

        assert exc_info.value.code() == grpc.StatusCode.FAILED_PRECONDITION
        assert "No dataset is active" in exc_info.value.details()

    def test_get_coordinates_returns_failed_precondition_not_a_crash(self, dataset_provider_stub):
        with pytest.raises(grpc.RpcError) as exc_info:
            dataset_provider_stub.GetCoordinates(GetCoordinatesRequest(x=0, y=0))

        assert exc_info.value.code() == grpc.StatusCode.FAILED_PRECONDITION
        assert "No dataset is active" in exc_info.value.details()

    def test_server_stays_responsive_after_several_failed_requests(self, dataset_provider_stub):
        # None of these should hang or take down the server -- exactly the
        # kind of repeated polling the client's background thread does.
        for _ in range(10):
            with pytest.raises(grpc.RpcError):
                dataset_provider_stub.GetMinimap(Empty())

        # The server must still be answering afterward.
        with pytest.raises(grpc.RpcError) as exc_info:
            dataset_provider_stub.GetMinimap(Empty())
        assert exc_info.value.code() == grpc.StatusCode.FAILED_PRECONDITION

"""
Integration test: a real DatasetProvider gRPC server hit by a real gRPC
client, exercising the `GetBlurOptions`/`SetBlurParameter` RPCs added for the
"dynamically addable blurs" design (see `datasetprovider/blurs/base.py` and
`datasetprovider/README.md`'s "Blur Effects" section). Unlike most
DatasetProvider RPCs, these work with no active dataset -- blurs are loaded
once at `Controller` construction, independent of any dataset.
"""

from concurrent import futures
from pathlib import Path

import grpc
import pytest
import yaml

from tests.conftest import free_tcp_port, use_component_sys_path

use_component_sys_path("datasetprovider")

from datasetprovider.controller import Controller  # noqa: E402
from datasetprovider.proto import datasetprovider_pb2_grpc  # noqa: E402
from datasetprovider.proto.datasetprovider_pb2 import Empty, SetParameterRequest  # noqa: E402
import datasetprovider.server as datasetprovider_server  # noqa: E402

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.fixture
def dataset_provider_stub(monkeypatch):
    monkeypatch.chdir(REPO_ROOT / "datasetprovider")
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


class TestGetBlurOptions:
    def test_returns_every_configured_blur(self, dataset_provider_stub):
        response = dataset_provider_stub.GetBlurOptions(Empty())
        names = {option.parameter for option in response.options}
        assert names == {"motion_blur", "gaussian_blur", "shake"}

    def test_options_carry_a_range_and_current_value(self, dataset_provider_stub):
        response = dataset_provider_stub.GetBlurOptions(Empty())
        gaussian = next(option for option in response.options if option.parameter == "gaussian_blur")
        configured = yaml.safe_load((REPO_ROOT / "datasetprovider" / "config" / "config.yaml").read_text())
        expected = configured["blurs"]["gaussian_blur"]
        assert gaussian.minimum == expected["minimum"]
        assert gaussian.maximum == expected["maximum"]
        assert gaussian.value == float(expected["value"])


class TestSetBlurParameter:
    def test_updates_the_reported_value(self, dataset_provider_stub):
        dataset_provider_stub.SetBlurParameter(SetParameterRequest(key="shake", value="4"))

        response = dataset_provider_stub.GetBlurOptions(Empty())
        shake = next(option for option in response.options if option.parameter == "shake")
        assert shake.value == 4

    def test_unknown_key_returns_invalid_argument_not_a_crash(self, dataset_provider_stub):
        with pytest.raises(grpc.RpcError) as exc_info:
            dataset_provider_stub.SetBlurParameter(SetParameterRequest(key="not_a_real_blur", value="1"))

        assert exc_info.value.code() == grpc.StatusCode.INVALID_ARGUMENT

        # The server must still be answering afterward.
        response = dataset_provider_stub.GetBlurOptions(Empty())
        assert len(response.options) == 3

"""
`analyzer/server.py --model` picks the model the Analyzer starts with.

It used to be ignored (the Analyzer always started with ALVQ-Plants-CUDA).
A model that isn't configured, or can't run here (a CUDA model without a
working GPU), falls back to the default instead of failing to start.
"""

import pytest

from tests.conftest import use_component_sys_path

use_component_sys_path("analyzer")

import analyzer.config.loader as loader  # noqa: E402
import analyzer.interfaces.servicer as servicer_module  # noqa: E402
from analyzer.config.loader import ConfigLoader  # noqa: E402

pytestmark = pytest.mark.unit

CONFIG = """
models:
  Other-CPU:
    model_type: segmentation
    handler: some.Handler
  ALVQ-Plants-CUDA:
    model_type: segmentation
    requires_digiagro: true
    handler: some.CudaHandler
  Mine-CPU:
    model_type: segmentation
    handler: some.OtherHandler
"""


@pytest.fixture
def start_with(monkeypatch, tmp_path):
    """Start a servicer on CONFIG with a working or broken GPU, without loading real handlers."""
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
    monkeypatch.setattr(servicer_module, "ConfigLoader", lambda: ConfigLoader(str(path)))
    monkeypatch.setattr(servicer_module.AnalyzerServerServicer, "_init_model", lambda self: setattr(self, "handler", object()))

    def start(model_key, gpu_works=True):
        monkeypatch.setattr(loader, "_digiagro_available", gpu_works)
        return servicer_module.AnalyzerServerServicer(model_key=model_key).config_loader.model_key

    return start


def test_requested_model_is_used(start_with):
    assert start_with("Mine-CPU") == "Mine-CPU"


def test_default_without_a_request(start_with):
    assert start_with(None) == "ALVQ-Plants-CUDA"


def test_unknown_model_falls_back_to_the_default(start_with):
    assert start_with("Typo-Model") == "ALVQ-Plants-CUDA"


def test_cuda_model_without_gpu_falls_back_to_one_that_runs(start_with):
    assert start_with("ALVQ-Plants-CUDA", gpu_works=False) == "Other-CPU"


def test_unknown_model_is_not_available(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
    assert not ConfigLoader(str(path)).is_model_available("Typo-Model")

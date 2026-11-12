"""
CUDA models must only be offered when the GPU really works.

With missing or broken GPU drivers the `digiagro` CUDA extension still
imports, but every CUDA call silently fails (or hangs), so selecting a CUDA
model froze the application. `is_digiagro_available()` therefore runs a GPU
self-test in a separate process with a timeout, and the CUDA models are
hidden when it fails.
"""

import subprocess

import pytest

import analyzer.config.loader as loader
from analyzer.config.loader import ConfigLoader

pytestmark = pytest.mark.unit

CONFIG = """
models:
  Fast-CUDA:
    model_type: segmentation
    requires_digiagro: true
    handler: some.Handler
  Slow-CPU:
    model_type: segmentation
    handler: some.OtherHandler
"""


@pytest.fixture
def config_path(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(CONFIG)
    return str(path)


@pytest.fixture(autouse=True)
def fresh_cache(monkeypatch):
    """Each test decides for itself whether the GPU works."""
    monkeypatch.setattr(loader, "_digiagro_available", None)
    monkeypatch.delenv("DRONE_SIMULATOR_DISABLE_CUDA", raising=False)


def _probe_returns(monkeypatch, works: bool) -> list:
    calls = []

    def fake_probe(*args, **kwargs):
        calls.append(1)
        return works, "" if works else "test says no"

    monkeypatch.setattr(loader, "_probe_cuda", fake_probe)
    return calls


class TestModelList:
    def test_cuda_models_hidden_when_gpu_self_test_fails(self, monkeypatch, config_path):
        _probe_returns(monkeypatch, works=False)

        config = ConfigLoader(config_path)

        assert config.get_available_models() == ["Slow-CPU"]
        assert config.model_key == "Slow-CPU"

    def test_selecting_a_hidden_cuda_model_falls_back_to_a_working_one(self, monkeypatch, config_path):
        _probe_returns(monkeypatch, works=False)
        config = ConfigLoader(config_path)

        config.load_model_config("Fast-CUDA")

        assert config.model_key == "Slow-CPU"

    def test_cuda_models_offered_when_gpu_works(self, monkeypatch, config_path):
        _probe_returns(monkeypatch, works=True)

        config = ConfigLoader(config_path)

        assert config.get_available_models() == ["Fast-CUDA", "Slow-CPU"]

    def test_self_test_runs_only_once(self, monkeypatch, config_path):
        calls = _probe_returns(monkeypatch, works=True)

        ConfigLoader(config_path).get_available_models()
        ConfigLoader(config_path).get_available_models()

        assert len(calls) == 1

    def test_environment_variable_disables_cuda_without_testing(self, monkeypatch, config_path):
        calls = _probe_returns(monkeypatch, works=True)
        monkeypatch.setenv("DRONE_SIMULATOR_DISABLE_CUDA", "1")

        assert ConfigLoader(config_path).get_available_models() == ["Slow-CPU"]
        assert calls == []


class TestSelfTest:
    def test_a_hanging_gpu_counts_as_not_working(self, monkeypatch):
        def hang(*args, **kwargs):
            raise subprocess.TimeoutExpired(cmd="probe", timeout=kwargs["timeout"])

        monkeypatch.setattr(loader.subprocess, "run", hang)

        works, reason = loader._probe_cuda(timeout_s=5)

        assert not works
        assert "did not respond" in reason

    @pytest.mark.parametrize("returncode, message", [(3, "no working CUDA GPU"), (1, "failed to load")])
    def test_a_failing_self_test_counts_as_not_working(self, monkeypatch, returncode, message):
        result = subprocess.CompletedProcess(args=[], returncode=returncode, stdout="", stderr="ImportError: libcudart.so")
        monkeypatch.setattr(loader.subprocess, "run", lambda *a, **k: result)

        works, reason = loader._probe_cuda()

        assert not works
        assert message in reason

    def test_real_self_test_fails_with_the_gpu_hidden(self, monkeypatch):
        # The real child process, with every GPU hidden from CUDA: the
        # extension still imports, but the round trip through the GPU fails.
        try:
            import analyzer.models.architectures.alvq.digiagro  # noqa: F401
        except ImportError:
            pytest.skip("digiagro extension not built on this machine")
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

        works, reason = loader._probe_cuda()

        assert not works
        assert "no working CUDA GPU" in reason

"""
Unit tests for DatasetProvider starting without any datasets: a missing,
empty, or dataset-less `config/config.yaml` must all behave as "no datasets
configured" (so the component starts with no active dataset) instead of
crashing, and startup without `--template` must fall back to the first
configured dataset that actually loads.
"""

import argparse

import pytest

from tests.conftest import use_component_sys_path

use_component_sys_path("datasetprovider")

import datasetprovider.server as datasetprovider_server  # noqa: E402
from datasetprovider.controller import Controller  # noqa: E402

pytestmark = pytest.mark.unit


def _write_config(root, content: str | None) -> None:
    if content is None:
        return
    (root / "config").mkdir()
    (root / "config" / "config.yaml").write_text(content, encoding="utf-8")


def _startup_args(template: str | None = None) -> argparse.Namespace:
    return argparse.Namespace(template=template, minimap_save_scale=0.1)


@pytest.mark.parametrize(
    "content",
    [None, "", "datasets:\n", "datasets: {}\nblurs:\n"],
    ids=["missing-file", "empty-file", "null-datasets", "empty-datasets-null-blurs"],
)
class TestEmptyConfig:
    def test_controller_starts_with_no_datasets_or_blurs(self, tmp_path, monkeypatch, content):
        monkeypatch.chdir(tmp_path)
        _write_config(tmp_path, content)

        controller = Controller(minimap_save_scale=0.1)

        assert controller.get_dataset_options() == []
        assert controller.get_blur_options() == []
        assert not controller.is_ready()

    def test_initialize_controller_starts_with_no_active_dataset(self, tmp_path, monkeypatch, content):
        monkeypatch.chdir(tmp_path)
        _write_config(tmp_path, content)

        controller = datasetprovider_server.initialize_controller(_startup_args())

        assert controller.config is None
        assert controller.dataset_loader is None


class TestStartupDatasetFallback:
    @pytest.fixture
    def controller_with_loads(self, tmp_path, monkeypatch):
        """Config with three datasets; `load_dataset` is stubbed so only `good-*` keys load."""
        monkeypatch.chdir(tmp_path)
        _write_config(
            tmp_path,
            "datasets:\n"
            "  broken:\n    path: does/not/exist\n"
            "  good-a:\n    path: a\n"
            "  good-b:\n    path: b\n",
        )
        attempted: list[str] = []

        def fake_load_dataset(self, dataset: str) -> None:
            attempted.append(dataset)
            if not dataset.startswith("good"):
                raise FileNotFoundError(dataset)
            self.config = dataset

        monkeypatch.setattr(Controller, "load_dataset", fake_load_dataset)
        return attempted

    def test_no_template_loads_first_dataset_that_works(self, controller_with_loads):
        controller = datasetprovider_server.initialize_controller(_startup_args())

        assert controller.config == "good-a"
        assert controller_with_loads == ["broken", "good-a"]

    def test_template_is_tried_first(self, controller_with_loads):
        controller = datasetprovider_server.initialize_controller(_startup_args("good-b"))

        assert controller.config == "good-b"
        assert controller_with_loads == ["good-b"]

    def test_broken_template_falls_back_to_other_datasets(self, controller_with_loads):
        controller = datasetprovider_server.initialize_controller(_startup_args("broken"))

        assert controller.config == "good-a"
        assert controller_with_loads == ["broken", "good-a"]

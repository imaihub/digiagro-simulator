"""
Unit tests for `datasetprovider.controller.Controller`'s blur registry --
the "dynamically addable" piece described in `datasetprovider/blurs/base.py`
and `datasetprovider/README.md`: blurs are loaded from `config/config.yaml`'s
`blurs:` section (name -> handler dotted path + range) rather than
hardcoded, so `get_blur_options`/`set_blur_parameter` work for however many
blurs are configured, and `_crop_padding` reflects whichever of them are
currently active.

Uses the real `config/config.yaml` (via `monkeypatch.chdir` into
`datasetprovider/`, matching how the component is actually run) rather than a
synthetic one, so this doubles as a regression check that the shipped config
is loadable.
"""

from pathlib import Path

import pytest
import yaml

from tests.conftest import use_component_sys_path

use_component_sys_path("datasetprovider")

from datasetprovider.controller import Controller  # noqa: E402

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


@pytest.fixture
def controller(monkeypatch) -> Controller:
    monkeypatch.chdir(REPO_ROOT / "datasetprovider")
    return Controller(minimap_save_scale=0.1)


class TestBlurRegistryLoading:
    def test_all_configured_blurs_are_instantiated(self, controller):
        assert set(controller.blurs.keys()) == {"motion_blur", "gaussian_blur", "shake"}

    def test_blur_instances_start_at_their_configured_value(self, controller):
        # Compared against config.yaml itself rather than hardcoded numbers, so
        # tuning a blur's starting value there doesn't break this test.
        configured = yaml.safe_load((REPO_ROOT / "datasetprovider" / "config" / "config.yaml").read_text())["blurs"]
        for name, cfg in configured.items():
            assert controller.blurs[name].amount == float(cfg.get("value", 0))


class TestGetBlurOptions:
    def test_returns_one_option_per_configured_blur(self, controller):
        options = controller.get_blur_options()
        assert {option["parameter"] for option in options} == {"motion_blur", "gaussian_blur", "shake"}

    def test_option_value_reflects_the_live_blur_amount(self, controller):
        controller.blurs["shake"].amount = 4
        options = {option["parameter"]: option for option in controller.get_blur_options()}
        assert options["shake"]["value"] == 4


class TestSetBlurParameter:
    def test_updates_the_live_blur_instance(self, controller):
        controller.set_blur_parameter("shake", 3)
        assert controller.blurs["shake"].amount == 3

    def test_updates_are_reflected_by_get_blur_options(self, controller):
        controller.set_blur_parameter("motion_blur", 12)
        options = {option["parameter"]: option for option in controller.get_blur_options()}
        assert options["motion_blur"]["value"] == 12

    def test_unknown_key_raises_key_error(self, controller):
        with pytest.raises(KeyError):
            controller.set_blur_parameter("not_a_real_blur", 5)


class TestCropPadding:
    def test_zero_when_no_blur_needs_padding(self, controller):
        assert controller._crop_padding() == 0

    def test_reflects_active_shake_amount(self, controller):
        controller.set_blur_parameter("shake", 5)
        assert controller._crop_padding() == 10

    def test_motion_and_gaussian_blur_never_add_padding(self, controller):
        controller.set_blur_parameter("motion_blur", 50)
        controller.set_blur_parameter("gaussian_blur", 51)
        assert controller._crop_padding() == 0

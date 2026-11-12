"""
Unit test for `client.core.controller.Controller._handle_blur_parameter`'s
dynamic-name dispatch -- the client-side half of "dynamically addable
blurs" (see `datasetprovider/blurs/base.py`). A slider's name is routed to
`ControllerClient.set_blur_parameter` only if it's in `_known_blur_names`,
which `get_blur_parameters` populates from whatever the backend currently
reports -- not a hardcoded name list -- so a newly configured blur effect is
routed correctly with no client change.

`Controller` is a `QObject` subclass (for its Qt signals); this test only
exercises `_handle_blur_parameter`, which doesn't touch any signal, so a bare
instance built via `object.__new__` (bypassing `QObject.__init__`, same
pattern as `test_client_base_reconnect.py`'s `make_bare_client`) is safe here
without a `QApplication`.
"""

from unittest.mock import MagicMock

import pytest

from tests.conftest import use_component_sys_path

use_component_sys_path("client")

from client.core.controller import Controller  # noqa: E402

pytestmark = pytest.mark.unit


def make_bare_controller(known_blur_names: set[str]) -> Controller:
    # PyQt6's QObject subclasses reject `object.__new__` ("not safe") --
    # `Controller.__new__` still skips `Controller.__init__`'s real work
    # (network clients, Qt setup) but goes through the sip/QObject
    # allocation `object.__new__` can't.
    controller = Controller.__new__(Controller)
    controller.controller_client = MagicMock()
    controller._known_blur_names = known_blur_names
    return controller


class TestHandleBlurParameter:
    def test_known_blur_name_is_forwarded_and_reports_handled(self):
        controller = make_bare_controller({"motion_blur", "gaussian_blur", "shake"})

        handled = controller._handle_blur_parameter("gaussian_blur", 7.0)

        assert handled is True
        controller.controller_client.set_blur_parameter.assert_called_once_with(key="gaussian_blur", value=7.0)

    def test_unknown_name_is_not_forwarded_and_reports_unhandled(self):
        controller = make_bare_controller({"motion_blur"})

        handled = controller._handle_blur_parameter("some_other_parameter", 1.0)

        assert handled is False
        controller.controller_client.set_blur_parameter.assert_not_called()

    def test_a_newly_configured_blur_name_is_handled_once_known(self):
        # Simulates a new blur effect appearing in DatasetProvider's config:
        # nothing here hardcodes "vignette" -- it's handled purely because
        # `_known_blur_names` (populated from `get_blur_parameters`) contains it.
        controller = make_bare_controller({"vignette"})

        handled = controller._handle_blur_parameter("vignette", 0.5)

        assert handled is True
        controller.controller_client.set_blur_parameter.assert_called_once_with(key="vignette", value=0.5)

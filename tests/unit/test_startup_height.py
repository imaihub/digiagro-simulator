"""
The drone must be able to move right after startup and after a dataset switch.

The starting height used to be "the highest of 5, 4, 3, ... m that fits",
without checking that the drone could still move. With the 3 x 3 Croptimal
sample (4800 px square, 1600 px per m of height) 3 m showed exactly the whole
dataset, so every move was rejected. The height was also chosen before the
client had sent its camera settings, so it was never checked against the
camera actually used.
"""

from types import SimpleNamespace

import pytest

from tests.conftest import use_component_sys_path

use_component_sys_path("controller")

from controller.core.commands.device_client import DeviceClient  # noqa: E402
from controller.core.controller import Controller  # noqa: E402
from controller.core.simulation.sim_controls import SimulationBasicControls  # noqa: E402

pytestmark = pytest.mark.unit

BOUNDS = (4800, 4800)


class FakeDevice:
    """Device stand-in: a square camera seeing `px_per_m` dataset pixels per meter of height."""

    def __init__(self, px_per_m: float = 1600.0, dataset_height: float = 1.0) -> None:
        self.px_per_m = px_per_m
        self.dataset_height = dataset_height

    def is_position_valid(self, x, y, z, margin=None):
        crop = z * self.px_per_m
        if z <= 0 or crop > BOUNDS[0]:
            return False, 0.0, 0.0
        half = crop / 2
        valid = half <= x <= BOUNDS[0] - half and half <= y <= BOUNDS[1] - half
        return valid, 0.0, 0.0

    def get_dataset_height(self) -> float:
        return self.dataset_height

    def get_camera_parameters(self):
        return 60.0, 18.0, 24.0, 24.0, 1600.0, 1600.0

    def change_camera_parameters(self, **kwargs):
        return tuple(kwargs.values())


def controls_with(device: FakeDevice) -> SimulationBasicControls:
    """A `SimulationBasicControls` without its PID thread or gRPC clients."""
    controls = SimulationBasicControls.__new__(SimulationBasicControls)
    controls.device_command = device
    controls.bounds = BOUNDS
    controls.current_x, controls.current_y = BOUNDS[0] // 2, BOUNDS[1] // 2
    return controls


class TestStartingHeight:
    def test_dataset_height_is_used_when_it_fits(self):
        controls = controls_with(FakeDevice(dataset_height=1.0))
        assert controls.find_flyable_height(controls._dataset_default_height()) == 1.0

    def test_height_showing_the_whole_dataset_is_not_chosen(self):
        # 3 m shows all 4800 px: valid at the exact center, but no room to move.
        controls = controls_with(FakeDevice())
        assert controls.find_flyable_height(3.0) == 2.0

    def test_steps_below_one_meter_for_a_tiny_dataset(self):
        controls = controls_with(FakeDevice(px_per_m=6000.0))
        height = controls.find_flyable_height(5.0)
        assert 0 < height < 1.0
        assert controls._has_room_to_move(height)

    def test_unknown_dataset_height_falls_back_to_5m(self):
        controls = controls_with(FakeDevice(px_per_m=100.0, dataset_height=0.0))
        assert controls._dataset_default_height() == 5.0

    def test_nothing_fits_returns_preferred(self):
        # E.g. the Device has no camera parameters yet: checked again later.
        device = FakeDevice()
        device.is_position_valid = lambda x, y, z, margin=None: (False, 0.0, 0.0)
        assert controls_with(device).find_flyable_height(1.0) == 1.0


class FakePID:
    def __init__(self) -> None:
        self.position = None
        self.setpoint = None

    def update_drone_position(self, value):
        self.position = value

    def update_setpoint(self, relative_setpoint, absolute=False):
        self.setpoint = relative_setpoint


def controller_with(device: FakeDevice, height: float) -> Controller:
    """A `Controller` without gRPC clients or threads, at `height` over the center."""
    import threading

    controller = Controller.__new__(Controller)
    controller.logger = SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None)
    controller.height_lock = threading.Lock()
    controller.device_command = device
    controls = controls_with(device)
    controls.current_z = height
    controls.pid_controller_z = FakePID()
    controls.current_absolute_setpoint_z = height
    controller.controls = controls
    return controller


CAMERA = dict(
    fov=60.0, focal_length=18.0, sensor_width_metric=24.0, sensor_height_metric=24.0,
    sensor_width_pixels=1600, sensor_height_pixels=1600,
)


class TestHeightAfterCameraChange:
    def test_height_that_no_longer_fits_is_lowered(self):
        # Startup: 4 m was picked before the camera was known; it doesn't fit.
        controller = controller_with(FakeDevice(), height=4.0)
        controller.change_camera_parameters(**CAMERA)
        assert controller.get_height() == 2.0
        assert controller.controls.pid_controller_z.setpoint == 2.0
        assert controller.controls.pid_controller_z.position == 2.0

    def test_height_that_fits_is_kept(self):
        # Also when it shows (almost) everything: the user may have chosen it.
        controller = controller_with(FakeDevice(), height=1.5)
        controller.change_camera_parameters(**CAMERA)
        assert controller.get_height() == 1.5


class TestCameraParameters:
    def test_controller_adds_the_drone_height(self):
        # Device's GetCameraParameters has no height; asking for it crashed
        # the call, so the client never got the camera settings.
        controller = controller_with(FakeDevice(), height=1.0)
        assert controller.get_camera_parameters() == (60.0, 18.0, 24.0, 24.0, 1600.0, 1600.0, 1.0)

    def test_device_client_reads_only_existing_fields(self):
        response = SimpleNamespace(
            fov=60.0, focal_length=18.0, sensor_width_metric=24.0, sensor_height_metric=24.0,
            sensor_width_pixels=1600.0, sensor_height_pixels=1600.0,
        )
        client = DeviceClient.__new__(DeviceClient)
        client.stub = SimpleNamespace(GetCameraParameters=lambda _request: response)
        assert client.get_camera_parameters() == (60.0, 18.0, 24.0, 24.0, 1600.0, 1600.0)

    def test_dataset_height_comes_from_dataset_info(self):
        client = DeviceClient.__new__(DeviceClient)
        client.stub = SimpleNamespace(GetDatasetInfo=lambda _request: SimpleNamespace(height=16.0))
        assert client.get_dataset_height() == 16.0

    def test_device_dataset_info_carries_the_height(self):
        from controller.proto.device_pb2 import GetDatasetInfoResponse

        assert GetDatasetInfoResponse(height=16.0).height == 16.0

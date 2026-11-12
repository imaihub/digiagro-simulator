"""
Unit tests for the transport-agnostic sensor message types in
`elements.interfaces.sensor_messages`, and for the `Vehicle`-level adapter
that unwraps them.

These types exist so a future ROS2-backed `Sensor` (publishing/subscribing
`sensor_msgs/msg/NavSatFix` or `sensor_msgs/msg/Image` shaped data instead of
polling DatasetProvider over gRPC) could be swapped in without changing
`Vehicle`, `Controller`, or the gRPC servicer -- see the module docstring in
`elements/interfaces/sensor_messages.py` and the matching notes on
`device.core.vehicles.SimulatedDrone.get_coordinates`/`get_view`.

`SimulatedDrone` is constructed via `object.__new__` (bypassing `__init__`,
which would open a real gRPC connection) with bare stand-in sensors, the same
pattern used in `test_client_base_reconnect.py`.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import use_component_sys_path

use_component_sys_path("device")

from device.core.vehicles import SimulatedDrone  # noqa: E402
from elements.interfaces.sensor_messages import CameraFrame, GnssFix  # noqa: E402

pytestmark = pytest.mark.unit


class _StubSensor:
    """A minimal stand-in for `Sensor` that returns a fixed `fetch()` value."""

    def __init__(self, value=None):
        self._value = value
        self.set_parameters_calls = []

    def fetch(self):
        return self._value

    def set_parameters(self, **kwargs):
        self.set_parameters_calls.append(kwargs)


def make_bare_drone(gps_value=None, camera_value=None) -> SimulatedDrone:
    drone = object.__new__(SimulatedDrone)
    drone.gps_sensor = _StubSensor(gps_value)
    drone.camera_sensor = _StubSensor(camera_value)
    drone.vehicle_state = SimpleNamespace(velocity_x=0.0, velocity_y=0.0, velocity_z=0.0)
    return drone


class TestGnssFix:
    def test_fields_match_navsatfix_naming(self):
        fix = GnssFix(latitude="52.0", longitude="6.5")
        assert fix.latitude == "52.0"
        assert fix.longitude == "6.5"


class TestCameraFrame:
    def test_fields_match_image_naming(self):
        image = np.zeros((10, 20, 3), dtype=np.uint8)
        frame = CameraFrame(image=image, height=10, width=20)
        assert frame.encoding == "rgb8"
        assert frame.image.shape == (10, 20, 3)


class TestVehicleAdaptsGnssFixToTuple:
    def test_get_coordinates_unwraps_fix_to_lon_lat_tuple(self):
        drone = make_bare_drone(gps_value=GnssFix(latitude="52.0", longitude="6.5"))
        assert drone.get_coordinates() == ("6.5", "52.0")

    def test_get_coordinates_returns_none_when_sensor_has_no_value(self):
        drone = make_bare_drone(gps_value=None)
        assert drone.get_coordinates() is None


class TestVehicleAdaptsCameraFrameToArray:
    def test_get_view_unwraps_frame_to_image_array(self):
        image = np.ones((4, 8, 3), dtype=np.uint8)
        drone = make_bare_drone(camera_value=CameraFrame(image=image, height=4, width=8))

        result = drone.get_view(current_x=1, current_y=1, pixel_width=8, pixel_height=4)

        assert result is image
        assert drone.camera_sensor.set_parameters_calls  # parameters were still forwarded

    def test_get_view_returns_none_when_sensor_has_no_frame(self):
        drone = make_bare_drone(camera_value=None)
        assert drone.get_view() is None

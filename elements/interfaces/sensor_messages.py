"""
Transport-agnostic value types produced by `device.core.sensors.base.Sensor`
implementations.

The original design intent for this project was for sensors (and the
components hosting them) to eventually be swappable for ROS2 nodes -- a real
GPS or camera driver publishing on a topic instead of `FakeGPS`/`FakeCamera`
polling DatasetProvider over gRPC. That never happened, and there is no
ROS2 dependency here now. What this module does is keep that door open
cheaply: the dataclasses below are shaped after the two standard ROS2
messages the real equivalents would use (`sensor_msgs/msg/NavSatFix` and
`sensor_msgs/msg/Image`), so a future ROS2-backed `Sensor` only has to
produce/consume these same shapes. Everything above the `Sensor` boundary
(`Vehicle`, `Controller`, the gRPC servicer) never sees a ROS2 or gRPC type
directly and would not need to change.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class GnssFix:
    """
    A single position reading, field-named after `sensor_msgs/msg/NavSatFix`.

    Kept as display strings rather than float degrees: non-GeoTIFF datasets
    report pixel coordinates, not real-world latitude/longitude. A real
    GNSS-backed `Sensor` would populate genuine float degrees here instead --
    consumers only rely on the field names, not the value type.
    """

    latitude: str
    longitude: str


@dataclass
class CameraFrame:
    """
    A single image reading, field-named after `sensor_msgs/msg/Image`.

    :param image: RGB `uint8` array (ROS2's `data`, decoded).
    :param height: Image height in pixels.
    :param width: Image width in pixels.
    :param encoding: Pixel layout, using ROS2 image-transport naming (e.g.
        `"rgb8"`) so a real camera driver node can plug in without the
        consumer renegotiating pixel layout.
    """

    image: np.ndarray
    height: int
    width: int
    encoding: str = "rgb8"

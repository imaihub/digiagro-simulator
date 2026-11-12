from dataclasses import dataclass

from client.core.movement.base import SettingCommand


@dataclass
class MinimapCommand(SettingCommand):
    """
    Command for enabling or disabling minimap/waypoint mode.

    :param state: Toggle state. Usually `1` for enabled and `0` for disabled.
    """

    state: int
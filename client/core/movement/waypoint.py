from dataclasses import dataclass

from client.core.enums.toggle_enum import ToggleEnums
from client.core.movement.base import MovementCommand


@dataclass
class WaypointCommand(MovementCommand):
    """
    Command representing a waypoint switch/action.

    The state is usually derived from the physical RC three-position switch. A
    value of `None` can be used by keyboard controls to indicate a generic
    waypoint action.

    :param state: Waypoint toggle state, or None for a generic waypoint command.
    """

    state: ToggleEnums | None


class ClearWaypoints(MovementCommand):
    """
    Command for clearing all queued waypoints.
    """

    pass
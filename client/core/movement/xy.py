from dataclasses import dataclass

from client.core.movement.base import MovementCommand


@dataclass
class XYCommand(MovementCommand):
    """
    Relative XY movement command.

    The command stores movement as polar coordinates. The dispatcher decides
    whether this moves the drone directly or moves the minimap cursor.

    :param degrees: Movement direction in degrees.
    :param magnitude: Movement magnitude.
    """

    degrees: float
    magnitude: float
from dataclasses import dataclass

from client.core.movement.base import MovementCommand


@dataclass
class ZoomCommand(MovementCommand):
    """
    Relative height/zoom movement command.

    :param magnitude: Signed zoom or height movement magnitude.
    """

    magnitude: float
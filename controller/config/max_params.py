from dataclasses import dataclass


@dataclass
class Params:
    """
    Runtime bounds for simulation movement and resolution.

    :param max_res: Optional maximum camera/view resolution. A value <= 0 means
        no explicit maximum is configured.
    :param min_res: Optional minimum camera/view resolution. A value <= 0 means
        the screen resolution is used as the minimum.
    :param max_velocity: Maximum movement velocity.
    """

    max_res: int = -1
    min_res: int = -1
    max_velocity: int = 2000
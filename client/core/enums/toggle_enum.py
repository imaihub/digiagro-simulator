from enum import Enum


class ToggleEnums(Enum):
    """
    Three-position toggle states used by input devices.

    The physical RC switch has three meaningful positions: down, middle, and up.
    `DEFAULT` is used as the initial state before the first real switch value is
    received.
    """

    DOWN = 0
    MIDDLE = 1
    UP = 2
    DEFAULT = 3
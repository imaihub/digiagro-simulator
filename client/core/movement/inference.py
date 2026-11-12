from dataclasses import dataclass

from client.core.movement.base import SettingCommand


@dataclass
class InferenceCommand(SettingCommand):
    """
    Command for enabling or disabling analyzer inference.

    :param state: Toggle state. Usually `1` for enabled and `0` for disabled.
    """

    state: int
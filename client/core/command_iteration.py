from client.core.movement.base import MovementCommand, SettingCommand


class CommandIteration:
    """
    Container for all commands parsed during one input polling iteration.

    Input devices produce commands, which are collected into a single
    `CommandIteration` before being passed to the command dispatcher.
    """

    def __init__(self) -> None:
        """
        Initialize an empty command iteration.
        """
        self.commands: list[MovementCommand | SettingCommand] = []

    def add_command(self, command: MovementCommand | SettingCommand) -> None:
        """
        Add a command to this iteration.

        :param command: Movement or setting command to add.
        :return: None.
        """
        self.commands.append(command)

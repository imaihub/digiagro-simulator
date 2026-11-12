class MovementCommand:
    """
    Base marker class for movement commands.

    Movement commands represent actions that move the drone, camera, cursor, or
    waypoint state. They are produced by input devices and consumed by the
    command dispatcher.
    """

    pass


class SettingCommand:
    """
    Base marker class for setting/toggle commands.

    Setting commands represent state changes such as enabling inference or
    switching minimap/fly mode.
    """

    pass
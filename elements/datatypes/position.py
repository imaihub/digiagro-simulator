class Position:
    """
    Class containing field for representing the drone's position.
    """
    def __init__(self, x: float, y: float, z: float | None = None):
        self.x = x
        self.y = y
        self.z = z

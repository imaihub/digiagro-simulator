from dataclasses import dataclass


@dataclass
class VehicleState:
    """
    Shared state of the simulated vehicle.

    This object stores the current position and velocity of the drone. It is
    shared between vehicle logic and fake sensors such as camera and GPS.

    :param current_x: Current X position in dataset/simulation coordinates.
    :param current_y: Current Y position in dataset/simulation coordinates.
    :param current_z: Current Z position or height.
    :param velocity_x: Current X velocity.
    :param velocity_y: Current Y velocity.
    :param velocity_z: Current Z velocity.
    """

    current_x: float = 0
    current_y: float = 0
    current_z: float = 0
    velocity_x: float = 0
    velocity_y: float = 0
    velocity_z: float = 0

    def parse(self) -> tuple[float, float, float, float, float, float]:
        """
        Return the vehicle state as a tuple.

        :return: Tuple containing position and velocity values in the order
            `(current_x, current_y, current_z, velocity_x, velocity_y, velocity_z)`.
        """
        return (
            self.current_x,
            self.current_y,
            self.current_z,
            self.velocity_x,
            self.velocity_y,
            self.velocity_z,
        )
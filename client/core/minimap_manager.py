import cv2
import numpy as np


class MinimapManager:
    """
    Handles minimap related functions, including loading and drawing information on it like waypoints.
    """
    def __init__(self, minimap: np.ndarray, bounds: tuple[int, int]) -> None:
        """
        :param minimap: Rendered minimap image.
        :param bounds: Full dataset (width, height) in dataset pixel units.
        """
        self.minimap = minimap
        self.bounds = bounds
        self.scale_x = self.minimap.shape[1] / self.bounds[0]
        self.scale_y = self.minimap.shape[0] / self.bounds[1]
        self.cursor_pos = self.bounds[0] // 2, self.bounds[1] // 2

    def move_cursor(self, dx: float, dy: float) -> None:
        """Move the cursor by a relative offset in dataset pixel units, clamped to `bounds`."""
        x, y = self.cursor_pos
        x = min(max(x + dx, 0), self.bounds[0])
        y = min(max(y + dy, 0), self.bounds[1])
        self.cursor_pos = x, y

    def get_absolute_coordinates(
            self,
            minimap_x: int,
            minimap_y: int
    ) -> tuple[int, int]:
        """Convert minimap-pixel coordinates to absolute dataset coordinates."""
        dataset_x = int(minimap_x / self.scale_x)
        dataset_y = int(minimap_y / self.scale_y)

        return dataset_x, dataset_y

    def get_scaled_coordinates(self, x: float, y: float) -> tuple[int, int]:
        """
        Scale absolute coordinate values back to minimap size.

        :param x: X coordinate to scale to minimap size
        :param y: Y coordinate to scale to minimap size

        :return: Scaled coordinates as tuple[x, y]
        """
        return int(x * self.scale_x), int(y * self.scale_y)

    def draw_minimap(
        self, current_pos: tuple[float, float], queued_waypoints: list, setpoint: tuple = (None, None)
    ) -> np.ndarray:
        """
        Draws information on the minimap, like current position, position of cursor, the current setpoint and queued waypoints.

        :param current_pos: Absolute current position in dataset
        :param queued_waypoints: List of queued waypoints
        :param setpoint: Current waypoint

        :return: Drawn on minimap in np.ndarray format
        """
        minimap_copy = self.minimap.copy()
        current_x, current_y = self.get_scaled_coordinates(*current_pos)
        cursor_x, cursor_y = self.get_scaled_coordinates(*self.cursor_pos)

        # Draw current position
        cv2.circle(minimap_copy, (current_x, current_y), radius=7, color=(255, 255, 0), thickness=2)

        # Draw setpoint if provided
        if setpoint[0] is not None and setpoint[1] is not None:
            setpoint_x, setpoint_y = self.get_scaled_coordinates(*setpoint)
            cv2.circle(minimap_copy, (setpoint_x, setpoint_y), radius=7, color=(0, 255, 255), thickness=2)

        for waypoint in queued_waypoints:
            setpoint_x, setpoint_y = self.get_scaled_coordinates(x=waypoint[0], y=waypoint[1])
            cv2.circle(minimap_copy, (setpoint_x, setpoint_y), radius=7, color=(255, 255, 255), thickness=2)

        # Draw cursor position
        cv2.circle(minimap_copy, (cursor_x, cursor_y), radius=7, color=(255, 0, 0), thickness=2)

        return minimap_copy

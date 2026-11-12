from typing import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QMouseEvent

from client.gui.widgets.image_view import ImageView


class Minimap(ImageView):
    """
    Image widget for displaying and interacting with the minimap.

    The minimap displays the current dataset overview and supports separate
    left- and right-click callbacks. Mouse clicks are converted from widget
    coordinates to image coordinates, taking aspect-ratio scaling and
    centering offsets into account.
    """

    def __init__(self) -> None:
        """
        Initialize the minimap display.
        """
        super().__init__(placeholder_text="Minimap")

        self.click_callback: Callable[[int, int], None] | None = None
        self.right_click_callback: Callable[[], None] | None = None

    def set_click_callback(self, callback: Callable[[int, int], None]) -> None:
        """
        Register a callback for left-clicks on the minimap.

        The callback receives image-space coordinates `(x, y)`.

        :param callback: Function called when the user left-clicks inside the displayed image.
        :return: None.
        """
        self.click_callback = callback

    def set_right_click_callback(self, callback: Callable[[], None]) -> None:
        """
        Register a callback for right-clicks on the minimap.

        Unlike `click_callback`, this takes no coordinates -- right-click is
        used to remove the most recently added waypoint, not to target one.

        :param callback: Function called when the user right-clicks inside the displayed image.
        :return: None.
        """
        self.right_click_callback = callback

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """
        Convert a mouse click to image coordinates and call the registered callback.

        Clicks outside the displayed pixmap are ignored.

        :param event: Qt mouse press event.
        :return: None.
        """
        if self.pixmap() is None:
            return

        if event.button() == Qt.MouseButton.RightButton:
            if self.right_click_callback is not None:
                self.right_click_callback()
            return

        if self.click_callback is None:
            return

        pixmap = self.pixmap()

        displayed_width = pixmap.width()
        displayed_height = pixmap.height()

        offset_x = (self.width() - displayed_width) // 2
        offset_y = (self.height() - displayed_height) // 2

        click_x = event.position().x()
        click_y = event.position().y()

        if (
            click_x < offset_x
            or click_x > offset_x + displayed_width
            or click_y < offset_y
            or click_y > offset_y + displayed_height
        ):
            return

        image_x = (click_x - offset_x) / displayed_width
        image_y = (click_y - offset_y) / displayed_height

        image_x *= self.frame_width
        image_y *= self.frame_height

        self.click_callback(int(image_x), int(image_y))
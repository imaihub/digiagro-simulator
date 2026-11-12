import cv2
import numpy as np

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap, QResizeEvent
from PyQt6.QtWidgets import QLabel

from client.gui.theme import current_theme


class ImageView(QLabel):
    """
    QLabel-based widget for displaying OpenCV/NumPy image frames.

    The widget accepts image frames as NumPy arrays, converts them to Qt images,
    and displays them scaled to the available widget size while preserving the
    aspect ratio.

    Frames are expected to be in BGR format by default, which matches OpenCV's
    common image representation.
    """

    def __init__(
        self,
        placeholder_text: str = "Image",
        background_color: str | None = None,
    ) -> None:
        """
        Initialize the image view.

        :param placeholder_text: Text shown before the first image is displayed.
        :param background_color: CSS color used as the widget background.
            Defaults to the current theme's `viewport` color.
        """
        super().__init__(placeholder_text)

        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        theme = current_theme()
        self.setStyleSheet(
            f"background-color: {background_color or theme.viewport};"
            f"color: {theme.placeholder};"
            "border-radius: 8px;"
        )

        self.frame_width = 0
        self.frame_height = 0

        self._pixmap: QPixmap | None = None

    def update_image(self, frame: np.ndarray) -> None:
        """
        Display a new image frame.

        :param frame: Image frame as a NumPy array in BGR format.
        :return: None.
        """
        if frame is None or frame.size == 0:
            return

        self.frame_height, self.frame_width = frame.shape[:2]

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        h, w, ch = frame_rgb.shape
        bytes_per_line = ch * w

        qt_image = QImage(
            frame_rgb.data,
            w,
            h,
            bytes_per_line,
            QImage.Format.Format_RGB888,
        ).copy()

        pixmap = QPixmap.fromImage(qt_image)

        if pixmap.isNull():
            return

        self._pixmap = pixmap
        self._update_scaled_pixmap()

    def _update_scaled_pixmap(self) -> None:
        """Rescale the currently held pixmap to the widget's current size."""
        if self._pixmap is None or self._pixmap.isNull():
            return

        if self.width() <= 0 or self.height() <= 0:
            return

        self.setPixmap(
            self._pixmap.scaled(
                self.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Rescale the displayed pixmap to fit the widget's new size."""
        self._update_scaled_pixmap()
        super().resizeEvent(event)
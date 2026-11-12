from typing import List, Optional

import cv2
import numpy as np

from elements.boundingbox import BoundingBox
from elements.utils.logger import Logger


def get_color_map(
    classes: Optional[list] = None,
    num_classes: Optional[int] = None,
    color_map_style: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """
    Create a color map for visualizing class-specific detections.

    Either `num_classes` or `classes` must be provided. When `classes` is given,
    the number of colors is derived from the number of classes.

    :param classes: Optional list of class names.
    :param num_classes: Optional number of classes.
    :param color_map_style: OpenCV color map style.
    :return: NumPy array containing one BGR color per class.
    """
    if num_classes is None:
        if classes is None:
            raise RuntimeError(
                "Either num_classes or classes should be provided to get_color_map."
            )
        num_classes = len(classes)

    if num_classes <= 0:
        raise ValueError("num_classes must be greater than zero.")

    color_indices = np.expand_dims(np.arange(num_classes), 1)
    color_indices = ((color_indices / max(1, num_classes - 1)) * 255).astype(np.uint8)

    return cv2.applyColorMap(
        np.ascontiguousarray(color_indices),
        color_map_style,
    )


class CombineBoxes:
    """
    Draw object detection bounding boxes on an image.

    The class stores a list of bounding boxes and applies them to an image using
    OpenCV drawing functions. It can optionally draw confidence text for each
    box.
    """

    def __init__(
        self,
        bpp: int = 8,
        ratios: tuple[float, float] | None = None,
        color_map: np.ndarray | None = None,
    ) -> None:
        """
        Initialize the bounding box visualizer.

        :param bpp: Bits per pixel used by the image. Currently only 8-bit
            images are expected in normal usage.
        :param ratios: Optional `(x_ratio, y_ratio)` used to scale boxes.
        :param color_map: Optional class color map.
        """
        super().__init__()

        self.logger = Logger.setup_logger()
        self.bpp = bpp
        self.boxes: list[BoundingBox] = []
        self.color_map = (
            get_color_map(classes=["leaf"])
            if color_map is None
            else color_map
        )
        self.ratios = ratios

    def get_color_for_id(self, index: int) -> tuple[int, int, int]:
        """
        Return a drawing color for a class index.

        If the class index exceeds the available color map, it wraps around.

        :param index: Class index.
        :return: BGR color tuple.
        """
        if len(self.color_map) == 0:
            return 0, 255, 0

        safe_index = int(index) % len(self.color_map)
        return tuple(int(v) for v in self.color_map[safe_index][0])

    def set_boxes(self, boxes: List[BoundingBox]) -> None:
        """
        Store boxes to draw on the next `apply` call.

        :param boxes: Bounding boxes to visualize.
        :return: None.
        """
        self.boxes = boxes

    def _clip_box(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        width: int,
        height: int,
    ) -> tuple[int, int, int, int]:
        """
        Clip bounding box coordinates to image bounds.

        :return: Clipped `(x1, y1, x2, y2)` coordinates.
        """
        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))

        return x1, y1, x2, y2

    def apply(self, img: np.ndarray, show_text: bool = False) -> np.ndarray:
        """
        Draw stored bounding boxes on an image.

        :param img: Input image as a NumPy array.
        :param show_text: Whether to draw detection confidence text.
        :return: Image with boxes drawn.
        """
        if len(self.boxes) == 0:
            self.logger.warning("No boxes found.")
            return img

        current_img = np.ascontiguousarray(img.copy())
        height, width = current_img.shape[:2]

        for box in self.boxes:
            x1, x2 = round(box.x1), round(box.x2)
            y1, y2 = round(box.y1), round(box.y2)

            if self.ratios is not None:
                x1 = round(x1 * self.ratios[0])
                x2 = round(x2 * self.ratios[0])
                y1 = round(y1 * self.ratios[1])
                y2 = round(y2 * self.ratios[1])

            x1, y1, x2, y2 = self._clip_box(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                width=width,
                height=height,
            )

            if x2 <= x1 or y2 <= y1:
                continue

            class_id = getattr(box, "class_id", 0)
            color = self.get_color_for_id(int(class_id))

            current_img = cv2.rectangle(
                current_img,
                (x1, y1),
                (x2, y2),
                color,
                thickness=10,
            )

            if show_text:
                confidence = round(box.confidence, 2)
                text_position = (
                    min(width - 1, x1 + 10),
                    min(height - 1, y1 + 60),
                )

                cv2.putText(
                    img=current_img,
                    text=str(confidence),
                    org=text_position,
                    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
                    fontScale=2,
                    color=color,
                    thickness=2,
                )

        return current_img
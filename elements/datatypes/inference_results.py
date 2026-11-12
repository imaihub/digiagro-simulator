from dataclasses import dataclass

import numpy as np

from elements.boundingbox import BoundingBox


@dataclass
class ObjectDetectionResult:
    boxes: list[BoundingBox]
    model_name: str
    model_type: str


@dataclass
class SegmentationResult:
    image: np.ndarray
    model_name: str
    model_type: str

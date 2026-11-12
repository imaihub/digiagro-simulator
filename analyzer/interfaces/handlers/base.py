from abc import ABC, abstractmethod

import numpy as np
import torch

from analyzer.config.loader import ConfigLoader
from analyzer.proto.analyzer_pb2 import (
    FrameHandle as FrameHandleProto,
    PredictionSegmentationResponse,
    PredictionBoundingBoxesCommandResponse,
    PredictRequest,
)
from elements.shared_frame import SharedFrameWriter, resolve_image, write_or_encode


class BaseHandler(ABC):
    """
    Abstract base class for analyzer prediction handlers.

    Concrete handlers implement model-specific inference logic for tasks such as
    object detection or segmentation. The base class stores shared configuration
    and device information, and provides helper methods for converting images to
    NumPy arrays and encoding output images for gRPC responses.
    """

    def __init__(self, config_loader: ConfigLoader, device: str = "cuda"):
        """
        Initialize a prediction handler.

        :param config_loader: Active analyzer configuration loader.
        :param device: Device used by the handler, for example `"cpu"` or `"cuda"`.
        """
        self.config_loader = config_loader
        self.device = device
        self._mask_shm_writer = SharedFrameWriter("analyzer_mask")

    @abstractmethod
    def predict(
        self,
        request: PredictRequest,
    ) -> PredictionSegmentationResponse | PredictionBoundingBoxesCommandResponse:
        """
        Run model inference for a gRPC prediction request.

        Concrete subclasses must implement this method and return the
        appropriate prediction response type for their task.

        :param request: gRPC prediction request.
        :return: Segmentation or object detection prediction response.
        """
        pass

    def _convert_to_numpy(self, image: np.ndarray | torch.Tensor) -> np.ndarray:
        """
        Convert an image-like object to a clipped uint8 NumPy array.

        PyTorch tensors are first moved to CPU before conversion. Values are
        clipped to the valid image range `[0, 255]` and cast to `uint8`.

        :param image: Image as a NumPy array or PyTorch tensor.
        :return: Image as a `uint8` NumPy array.
        """
        if hasattr(image, "cpu"):
            image = np.clip(image.cpu().numpy(), 0, 255).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image

    def _decode_request_image(self, request: PredictRequest) -> np.ndarray:
        """
        Decode the input image out of a `PredictRequest`, preferring shared memory.

        :param request: gRPC prediction request.
        :return: Decoded RGB `uint8` image array.
        """
        return resolve_image(request)

    def _build_segmentation_response(self, image: np.ndarray) -> PredictionSegmentationResponse:
        """
        Build a `PredictionSegmentationResponse` for a mask image, preferring
        shared memory over a JPEG-encoded `image_data` payload.

        :param image: RGB `uint8` mask image.
        :return: Segmentation response carrying a shared-memory handle or JPEG bytes.
        """
        image_data, handle = write_or_encode(
            image,
            self._mask_shm_writer,
            self.config_loader.get("image_quality"),
        )

        if handle is not None:
            return PredictionSegmentationResponse(
                shm_handle=FrameHandleProto(
                    shm_name=handle.shm_name,
                    height=handle.height,
                    width=handle.width,
                    channels=handle.channels,
                ),
            )

        return PredictionSegmentationResponse(image_data=image_data)
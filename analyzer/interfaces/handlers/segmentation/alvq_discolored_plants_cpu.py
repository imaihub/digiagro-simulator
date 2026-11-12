import cv2
import numpy as np
import torch

from analyzer.config.loader import ConfigLoader
from analyzer.interfaces.handlers.base import BaseHandler
from analyzer.models.architectures.alvq.alvq import load_alvq
from analyzer.proto.analyzer_pb2 import PredictRequest, PredictResponse


class SegmentationALVQDiscoloredPlantsCPU(BaseHandler):
    """
    CPU segmentation handler for ALVQ plant segmentation.

    This handler performs pixel-wise ALVQ inference on RGB image features using
    PyTorch on CPU. The resulting class probabilities are thresholded, filtered
    by hue range, cleaned with connected-component area filtering, and returned
    as an encoded segmentation image.
    """
    def __init__(self, config_loader: ConfigLoader):
        """
        Initialize the CPU ALVQ plant segmentation handler.

        :param config_loader: Active analyzer configuration loader. The loader
            must provide the ALVQ `weights_file` and dynamic options such as
            `threshold`, `hue_range_begin`, `hue_range_end`, and `min_area`.
        """
        super().__init__(config_loader=config_loader)
        self.net = load_alvq(self.config_loader.get("weights_file"))
        self.ds = 1

    def predict(self, request: PredictRequest) -> PredictResponse:
        """
        Run CPU ALVQ plant segmentation on an encoded image request.

        The input image is decoded to RGB, converted to normalized pixel
        features, classified by the ALVQ model, thresholded by class probability,
        filtered by hue range, and cleaned by connected-component area filtering.

        :param request: gRPC prediction request containing encoded image bytes.
        :return: gRPC prediction response containing an encoded segmentation image.
        """
        img = self._decode_request_image(request)

        rgb_feats = (img[..., 0:3].astype(np.float32) * (1 / 255)).reshape(-1, 3)

        with torch.no_grad():
            scalar = np.exp(self.net.log_probabilities(torch.from_numpy(rgb_feats)).numpy())

        scalar = scalar[:, 1].reshape(img.shape[:2])
        scalar = cv2.resize(scalar, (img.shape[1] // self.ds, img.shape[0] // self.ds), interpolation=cv2.INTER_AREA)
        scalar = cv2.resize(scalar, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)

        img2 = rgb_feats.reshape(img.shape)
        scalar[scalar < self.config_loader.get("threshold"), ...] = 0

        hsv = cv2.cvtColor(img2, cv2.COLOR_RGB2HSV)
        hue = hsv[..., 0] * (1 / 360)

        mask = (hue >= self.config_loader.get("hue_range_begin")) & (hue < self.config_loader.get("hue_range_end"))

        img2[~mask, :] = 0

        mask = mask.astype(np.uint8)
        output = cv2.connectedComponentsWithStats(mask, 4, cv2.CV_32S)
        labels = output[1]

        img2[output[2][labels, 4] < self.config_loader.get("min_area"), :] = 0
        img2[hue < self.config_loader.get("hue_range_begin"), :] = 0
        img2 = (img2 * 255).astype(np.uint8)

        image_np = self._convert_to_numpy(img2)
        inference_result = self._build_segmentation_response(image_np)

        response = PredictResponse()
        response.segmentation.CopyFrom(inference_result)
        response.model_name = "ALVQ CPU Discolored Plants"
        response.model_type = "segmentation"
        return response

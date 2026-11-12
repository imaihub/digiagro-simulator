import logging

import analyzer.models.architectures.alvq.digiagro as digiagro
import cv2
import numpy as np
import torch

from analyzer.config.loader import ConfigLoader
from analyzer.interfaces.handlers.base import BaseHandler
from analyzer.models.architectures.alvq.alvq import load_alvq
from analyzer.proto.analyzer_pb2 import PredictRequest, PredictResponse
from elements.utils.timer import Timer


class SegmentationALVQPlantStatsHandlerCUDA(BaseHandler):
    """
    CUDA segmentation handler for ALVQ plant segmentation with per-plant stats.

    Like `SegmentationALVQPlantsHandlerCUDA`, this uses the `digiagro` CUDA
    extension to compute an ALVQ heatmap and threshold it into a binary plant
    mask. It additionally calls `digiagro.attributes()` to get per connected
    component (per plant) area and hue moments, and `digiagro.outline()` to
    draw plant outlines -- both baked directly into the returned image as an
    outline plus per-plant text (log2 area, hue mean/std/skew), matching
    `notebooks/outline_stats.ipynb`.
    """

    def __init__(self, config_loader: ConfigLoader):
        """
        :param config_loader: Active analyzer configuration loader. Must
            provide `weights_file`, `threshold`, `min_area`, and
            `outline_thickness`.
        """
        super().__init__(config_loader=config_loader)

        self.net = load_alvq(self.config_loader.get("weights_file"))
        self.protos = np.ascontiguousarray(self.net.protos.detach().cpu().numpy(), dtype=np.float32)
        self.n_protos = self.protos.shape[0]
        assert self.n_protos == 2
        self.n_feats = self.protos.shape[1]

        self.mats = np.zeros((self.n_protos, self.n_feats, self.n_feats), dtype=np.float32)
        for i in range(self.n_protos):
            self.mats[i, ...] = self.matrix(i).numpy()

        self.stats = np.zeros((2, self.n_feats), dtype=np.float32)
        self.stats[1, :] = 1

        self.n_float32_bytes = 4
        self.n_rgb8_bytes = 3

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

        # Rebuilt lazily in predict() only when the image size changes.
        self._attributes_data = None
        self._attributes_wh = None

    def matrix(self, proto_nr: int) -> torch.Tensor:
        """Return the learned metric matrix for prototype `proto_nr`."""
        with torch.no_grad():
            if self.net.matrix_per_proto:
                return (self.net.mat[proto_nr, ...].T @ self.net.mat[proto_nr, ...].T).detach()

        return (self.net.mat[0, ...].T @ self.net.mat[0, ...]).detach()

    def predict(self, request: PredictRequest) -> PredictResponse:
        """
        Run CUDA ALVQ plant segmentation and draw per-plant outline + stats.

        Unlike the plain ALVQ segmentation handlers, this keeps the original
        image (rather than masking it out) and overlays a plant outline plus,
        per plant with area >= `min_area`, its log2 area and hue mean/std/skew
        next to a marker at its anchor point.

        :param request: gRPC prediction request with encoded image bytes.
        :return: gRPC prediction response with the annotated image.
        """
        img = self._decode_request_image(request)
        width = img.shape[1]
        height = img.shape[0]

        threshold = self.config_loader.get("threshold")
        min_area = self.config_loader.get("min_area")
        thickness = int(self.config_loader.get("outline_thickness"))

        with Timer(name="ALVQ Plant Stats CUDA", print_time=False):
            n = height * width

            n_img_bytes = n * self.n_rgb8_bytes
            n_heatmap_bytes = n * self.n_float32_bytes
            n_feat_bytes = self.n_feats * self.n_float32_bytes
            n_mats_bytes = self.n_protos * self.n_feats * n_feat_bytes
            n_proto_bytes = self.n_protos * n_feat_bytes

            width_outline_small = max(1, width // thickness)
            height_outline_small = max(1, height // thickness)
            n_outline_small_bytes = width_outline_small * height_outline_small * self.n_float32_bytes

            d_img = digiagro.device_vector(self.logger, n_img_bytes)
            d_heatmap = digiagro.device_vector(self.logger, n_heatmap_bytes)
            d_protos = digiagro.device_vector(self.logger, n_proto_bytes)
            d_mats = digiagro.device_vector(self.logger, n_mats_bytes)
            d_stats = digiagro.device_vector(self.logger, 2 * n_feat_bytes)
            d_bin = digiagro.device_vector(self.logger, n)
            d_outline = digiagro.device_vector(self.logger, n_heatmap_bytes)
            d_outline_small = digiagro.device_vector(self.logger, n_outline_small_bytes)

            digiagro.memcpy(self.logger, d_mats, self.mats, n_mats_bytes)
            digiagro.memcpy(self.logger, d_protos, self.protos, n_proto_bytes)
            digiagro.memcpy(self.logger, d_stats, self.stats, 2 * n_feat_bytes)
            digiagro.memcpy(self.logger, d_img, img, n_img_bytes)

            digiagro.heatmap_rgb_alvq(self.logger, d_img, n, d_mats, d_protos, d_stats, d_heatmap)
            digiagro.threshold_set(self.logger, d_heatmap, n, threshold, d_bin, False)

            if self._attributes_wh != (width, height):
                self._attributes_data = digiagro.attributes_data(self.logger, width, height)
                self._attributes_wh = (width, height)

            areas, right_anchors, hue_moments = digiagro.attributes(
                self.logger, self._attributes_data, d_bin, d_img
            )

            digiagro.outline(
                self.logger, d_bin, width, height, d_outline,
                width_outline_small, height_outline_small, d_outline_small,
            )

            outline = np.zeros((height, width), dtype=np.float32)
            digiagro.memcpy(self.logger, outline, d_outline, n_heatmap_bytes)

        img = self._convert_to_numpy(img)
        self._draw_outline_and_stats(img, outline, areas, right_anchors, hue_moments, min_area)

        inference_result = self._build_segmentation_response(img)

        response = PredictResponse()
        response.segmentation.CopyFrom(inference_result)
        response.model_name = "ALVQ CUDA Plant Stats"
        response.model_type = "segmentation"
        return response

    def _draw_outline_and_stats(
        self,
        img: np.ndarray,
        outline: np.ndarray,
        areas: np.ndarray,
        right_anchors: np.ndarray,
        hue_moments: np.ndarray,
        min_area: float,
    ) -> None:
        """Bakes the outline pixels and per-plant text/marker into `img` in place."""
        drawn = outline != 0.5
        img[drawn, :] = (outline[drawn] * 255).reshape(-1, 1)

        mu = hue_moments[:, 0]
        m2 = np.maximum(hue_moments[:, 1], 1e-7)
        m3 = hue_moments[:, 2]
        areas_flat = areas.ravel()

        std = np.sqrt(m2 / areas_flat)
        skew = np.sqrt(areas_flat) * m3 / (m2**1.5)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        color = (0, 0, 0)

        for i in range(areas.shape[0]):
            if areas_flat[i] < min_area:
                continue

            x_mu = int(right_anchors[i, 0])
            y_mu = int(right_anchors[i, 1])
            x_max = int(right_anchors[i, 2])

            lines = (
                f"log2 area: {np.log2(areas_flat[i]):.4f}",
                f"hue mean: {mu[i]:.4f}",
                f"hue std: {std[i]:.4f}",
                f"hue skew: {skew[i]:.4f}",
            )
            for line_index, text in enumerate(lines):
                y_offset = -28 + line_index * 19
                cv2.putText(img, text, (x_max + 10, y_mu + y_offset), font, font_scale, color, font_thickness)

            cv2.circle(img, center=(x_mu, y_mu), radius=6, color=(0, 0, 0), thickness=5)
            cv2.circle(img, center=(x_mu, y_mu), radius=2, color=(255, 255, 255), thickness=5)

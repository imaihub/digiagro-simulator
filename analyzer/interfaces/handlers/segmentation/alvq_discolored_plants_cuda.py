import logging

import analyzer.models.architectures.alvq.digiagro as digiagro
import numpy as np
import torch

from analyzer.config.loader import ConfigLoader
from analyzer.interfaces.handlers.base import BaseHandler
from analyzer.models.architectures.alvq.alvq import load_alvq
from analyzer.proto.analyzer_pb2 import PredictRequest, PredictResponse
from elements.utils.timer import Timer


class SegmentationALVQDiscoloredPlantsHandlerCUDA(BaseHandler):
    """
    CUDA segmentation handler for ALVQ plant segmentation.

    This handler uses a trained ALVQ model together with the native `digiagro`
    CUDA extension to perform pixel-wise plant segmentation. During
    initialization, the learned prototypes, metric matrices, and normalization
    statistics are extracted from the PyTorch model and stored as NumPy arrays.
    During prediction, these arrays are copied to device memory and used by the
    CUDA kernels to compute a heatmap, apply thresholding and hue filtering, and
    remove small connected components.

    The output is returned as an encoded segmentation image in a gRPC
    `PredictResponse`.
    """

    def __init__(self, config_loader: ConfigLoader):
        """
        Initialize the CUDA ALVQ plant segmentation handler.

        The configured ALVQ model is loaded from disk. Its prototypes, learned
        metric matrices, and feature normalization statistics are prepared for
        transfer to the CUDA backend during prediction.

        The configuration loader is expected to provide at least:

        - `weights_file`: Path to the serialized ALVQ PyTorch model.
        - `threshold`: Heatmap threshold used for binary segmentation.
        - `hue_range_begin`: Lower hue bound used for plant-color filtering.
        - `hue_range_end`: Upper hue bound used for plant-color filtering.
        - `min_area`: Minimum connected-component area to keep.

        :param config_loader: Active analyzer configuration loader.
        """
        super().__init__(config_loader=config_loader)

        self.net = load_alvq(self.config_loader.get("weights_file"))

        self.protos = np.ascontiguousarray(
            self.net.protos.detach().cpu().numpy(),
            dtype=np.float32,
        )
        self.n_protos = self.protos.shape[0]
        assert self.n_protos == 2

        self.n_feats = self.protos.shape[1]

        self.mats = np.zeros(
            (self.n_protos, self.n_feats, self.n_feats),
            dtype=np.float32,
        )
        for i in range(self.n_protos):
            self.mats[i, ...] = self.matrix(i).numpy()

        self.stats = np.zeros((2, self.n_feats), dtype=np.float32)
        self.stats[1, :] = 1

        self.n_float32_bytes = 4
        self.n_rgb8_bytes = 3
        self.n_bb_bytes = 16  # 4x4 uint32

        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

    def matrix(self, proto_nr: int) -> torch.Tensor:
        """Return the learned metric matrix for prototype `proto_nr`."""
        with torch.no_grad():
            if self.net.matrix_per_proto:
                return (self.net.mat[proto_nr, ...].T @ self.net.mat[proto_nr, ...].T).detach()

        return (self.net.mat[0, ...].T @ self.net.mat[0, ...]).detach()

    def predict(self, request: PredictRequest) -> PredictResponse:
        """
        Run CUDA ALVQ plant segmentation on an encoded image request.

        The image bytes are decoded into an RGB image, transferred to CUDA
        memory, and processed by the `digiagro` backend. The pipeline performs:

        1. ALVQ heatmap computation from RGB features.
        2. Hue-range filtering for plant-colored regions.
        3. Thresholding of the ALVQ heatmap.
        4. Connected-component area opening to remove small regions.
        5. RGB masking using the final binary segmentation result.

        The processed image is copied back to host memory, encoded, and returned
        as the segmentation field of a `PredictResponse`.

        :param request: gRPC prediction request containing encoded image bytes
            in `request.image_data`.
        :return: gRPC prediction response containing an encoded segmentation image.
        """
        img = self._decode_request_image(request)
        print(img.shape)
        width = img.shape[1]
        height = img.shape[0]

        with Timer(name="ALVQ CUDA Plants", print_time=False):
            n = height * width

            n_img_bytes = n * self.n_rgb8_bytes
            n_heatmap_bytes = n * self.n_float32_bytes
            n_feat_bytes = self.n_feats * self.n_float32_bytes
            n_mats_bytes = self.n_protos * self.n_feats * n_feat_bytes
            n_proto_bytes = self.n_protos * n_feat_bytes

            d_img = digiagro.device_vector(self.logger, n_img_bytes)
            d_heatmap = digiagro.device_vector(self.logger, n_heatmap_bytes)
            d_protos = digiagro.device_vector(self.logger, n_proto_bytes)
            d_mats = digiagro.device_vector(self.logger, n_mats_bytes)
            d_stats = digiagro.device_vector(self.logger, 2 * n_feat_bytes)
            d_bin = digiagro.device_vector(self.logger, n)

            digiagro.memcpy(self.logger, d_mats, self.mats, n_mats_bytes)
            digiagro.memcpy(self.logger, d_protos, self.protos, n_proto_bytes)
            digiagro.memcpy(self.logger, d_stats, self.stats, 2 * n_feat_bytes)

            digiagro.memcpy(self.logger, d_img, img, n_img_bytes)

            digiagro.heatmap_rgb_alvq(
                self.logger,
                d_img,
                n,
                d_mats,
                d_protos,
                d_stats,
                d_heatmap,
            )

            digiagro.segment_scalar_hue_range(
                self.logger,
                d_img,
                n,
                d_heatmap,
                self.config_loader.get("threshold"),
                self.config_loader.get("hue_range_begin"),
                self.config_loader.get("hue_range_end"),
            )

            digiagro.threshold_set(
                self.logger,
                d_heatmap,
                n,
                self.config_loader.get("threshold"),
                d_bin,
                False,
            )

            digiagro.bbox_area_opening(
                self.logger,
                d_bin,
                width,
                height,
                int(self.config_loader.get("min_area")),
            )

            digiagro.segment_rgb_with_threshold_set(
                self.logger,
                d_img,
                n,
                d_heatmap,
                d_bin,
            )

            digiagro.memcpy(self.logger, img, d_img, n_img_bytes)

        image_np = self._convert_to_numpy(img)
        inference_result = self._build_segmentation_response(image_np)

        response = PredictResponse()
        response.segmentation.CopyFrom(inference_result)
        response.model_name = "ALVQ CUDA Discolored Plants"
        response.model_type = "segmentation"

        return response
from typing import Any

import numpy as np
from grpc import RpcError

from controller.proto.analyzer_pb2 import (
    Empty,
    FrameHandle as FrameHandleProto,
    ModelOptionsResponse,
    GetParameterRequest,
    ParameterOption,
    PredictRequest,
    PredictResponse,
    SetModelRequest,
    SetParameterRequest,
)
from controller.proto.analyzer_pb2_grpc import AnalyzerServerStub
from elements.boundingbox import BoundingBox
from elements.client_base import ClientBase
from elements.datatypes.inference_results import ObjectDetectionResult, SegmentationResult
from elements.ports import PortConfig
from elements.shared_frame import SharedFrameWriter, resolve_image, write_or_encode

# Upper bounds for Analyzer calls, so a stuck Analyzer (e.g. a GPU driver that
# hangs) can't freeze the Controller, and with it the GUI, forever. Loading a
# model can take a while; a single prediction should not.
SET_MODEL_TIMEOUT_S = 120
PREDICT_TIMEOUT_S = 30


class AnalyzerClient(ClientBase):
    """
    gRPC client wrapper for the Analyzer component.

    The client sends image data to Analyzer for inference, manages active model
    selection, and reads or updates runtime model parameters.
    """

    def __init__(self, max_retries: int = 50, retry_delay: int = 1):
        """
        Initialize the Analyzer client.

        :param max_retries: Maximum number of connection attempts.
        :param retry_delay: Delay between failed connection attempts in seconds.
        """
        super().__init__(
            ip_address=f"127.0.0.1:{PortConfig.PORT_ANALYZER}",
            stub_class=AnalyzerServerStub,
            max_retries=max_retries,
            retry_delay=retry_delay,
        )
        self._input_shm_writer = SharedFrameWriter("controller_analyzer_input")

    def get_model_options(self) -> tuple[list[str], str]:
        """
        Request available Analyzer model keys.

        :return: Tuple of available model names and the active model key
            (empty if none). `([], "")` on failure.
        """
        try:
            response: ModelOptionsResponse = self.stub.GetModelOptions(Empty())
            return list(response.models), response.active
        except RpcError as e:
            self.logger.warning(f"Failed to get model options: {e}")
            self._connect_to_server(e)
            return [], ""

    def set_model(self, model: str) -> tuple[list[ParameterOption], str]:
        """
        Switch the active Analyzer model.

        :param model: Model key to activate.
        :return: Tuple of parameter options and model type.
        """
        try:
            request = SetModelRequest(model=model)
            response = self.stub.SetModel(request, timeout=SET_MODEL_TIMEOUT_S)

            options = [
                ParameterOption(
                    parameter=option.parameter,
                    minimum=option.minimum,
                    maximum=option.maximum,
                    value=option.value,
                    step=option.step,
                )
                for option in response.options
            ]

            return options, response.model_type

        except RpcError as e:
            self.logger.warning(f"Failed to set Analyzer model: {e}")
            self._connect_to_server(e)
            return [], ""

    def predict(self, image: np.ndarray) -> None | SegmentationResult | ObjectDetectionResult:
        """
        Send an image to Analyzer and return the inference result.

        The image is sent through shared memory (falling back to JPEG bytes if
        that fails) since Analyzer always runs on the same machine.

        :param image: RGB `uint8` image to run inference on.
        :return: Segmentation result, object detection result, or None.
        """
        try:
            image_data, handle = write_or_encode(image, self._input_shm_writer)

            if handle is not None:
                request = PredictRequest(
                    shm_handle=FrameHandleProto(
                        shm_name=handle.shm_name,
                        height=handle.height,
                        width=handle.width,
                        channels=handle.channels,
                    ),
                )
            else:
                request = PredictRequest(image_data=image_data)

            response: PredictResponse = self.stub.Predict(request, timeout=PREDICT_TIMEOUT_S)

            if response.segmentation.ByteSize() > 0:
                return SegmentationResult(
                    image=resolve_image(response.segmentation),
                    model_name=response.model_name,
                    model_type=response.model_type,
                )

            if response.detection.ByteSize() > 0:
                boxes = []
                for prediction in response.detection.predictions:
                    box = BoundingBox(class_name=prediction.class_name)
                    box.set_minmax_xy(
                        xmin=prediction.x1,
                        ymin=prediction.y1,
                        xmax=prediction.x2,
                        ymax=prediction.y2,
                    )
                    box.confidence = prediction.confidence
                    boxes.append(box)

                return ObjectDetectionResult(
                    boxes=boxes,
                    model_name=response.model_name,
                    model_type=response.model_type,
                )

            return None

        except RpcError as e:
            self.logger.warning(f"Failed to send Analyzer prediction request: {e}")
            self._connect_to_server(e)
            return None

    def set_parameter(self, key: str, value: object) -> None:
        """
        Update a runtime Analyzer model parameter.

        :param key: Parameter key.
        :param value: New parameter value.
        :return: None.
        """
        try:
            request = SetParameterRequest(key=key, value=str(value))
            self.stub.SetParameter(request)
        except RpcError as e:
            self.logger.warning(f"Failed to set Analyzer parameter {key}: {e}")
            self._connect_to_server(e)

    def get_parameter(self, key: str) -> Any | None:
        """
        Request a runtime Analyzer model parameter.

        :param key: Parameter key.
        :return: Parameter value, or None on failure.
        """
        try:
            request = GetParameterRequest(key=key)
            response = self.stub.GetParameter(request)
            return response.value
        except RpcError as e:
            self.logger.warning(f"Failed to get Analyzer parameter {key}: {e}")
            self._connect_to_server(e)
            return None

    def get_parameter_options(self) -> tuple[list[ParameterOption], str]:
        """
        Request runtime parameter options for the active Analyzer model.

        :return: Tuple of parameter options and model type.
        """
        try:
            response = self.stub.GetParameterOptions(Empty())

            options = [
                ParameterOption(
                    parameter=option.parameter,
                    minimum=option.minimum,
                    maximum=option.maximum,
                    value=option.value,
                    step=option.step,
                )
                for option in response.options
            ]

            return options, response.model_type

        except RpcError as e:
            self.logger.warning(f"Failed to get Analyzer parameter options: {e}")
            self._connect_to_server(e)
            return [], ""
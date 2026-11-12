import importlib
import inspect
import threading
import traceback

import grpc

from analyzer.config.loader import ConfigLoader
from analyzer.interfaces.handlers.base import BaseHandler
from analyzer.proto import analyzer_pb2_grpc
from analyzer.proto.analyzer_pb2 import (
    Empty,
    GetParameterRequest,
    PredictRequest,
    PredictResponse,
    ConfirmationResponse,
    GetParameterResponse,
    GetParameterOptionsResponse,
    ModelOptionsResponse,
    SetModelRequest,
    SetParameterRequest,
)
from elements.utils.logger import Logger


class AnalyzerServerServicer(analyzer_pb2_grpc.AnalyzerServerServicer):
    """
    gRPC servicer for the Analyzer component.

    The servicer owns the active analyzer configuration and model handler. It
    exposes RPC endpoints for model selection, runtime parameter updates,
    parameter introspection, available model listing, and prediction requests.

    Access to the active handler is protected by a lock because model switching,
    parameter updates, and prediction requests may otherwise interact with shared
    model state at the same time.
    """

    DEFAULT_MODEL = "ALVQ-Plants-CUDA"

    def __init__(self, model_key: str | None = None):
        """
        Initialize the analyzer servicer and load the starting model.

        A `ConfigLoader` is created, the starting model is selected, and the
        corresponding handler is initialized immediately. If no models are
        configured, or loading fails, starts with `self.handler = None` instead.

        :param model_key: Model to start with (`server.py --model`). When it is
            missing or can't run here (e.g. a CUDA model without a working
            GPU), `DEFAULT_MODEL` is used, or else the first model that can run.
        """
        super().__init__()
        self.logger = Logger.setup_logger()
        self.logger.info("AnalyzerServerServicer initialized")
        self.config_loader = ConfigLoader()
        self.lock = threading.Lock()
        self.handler: BaseHandler | None = None
        self.device = "cuda"

        if not self.config_loader.models_config:
            self.logger.info("No models configured in analyzer/config/config.yaml -- starting with no active model.")
            return

        # ConfigLoader() above already picked a model that can run here; only
        # replace it with the requested or preferred one when that can run too.
        for preferred in (model_key, self.DEFAULT_MODEL):
            if preferred and self.config_loader.is_model_available(preferred):
                self.config_loader.model_key = preferred
                break
        if model_key and self.config_loader.model_key != model_key:
            self.logger.warning(
                f"Model '{model_key}' is not configured or can't run here; "
                f"starting with '{self.config_loader.model_key}' instead."
            )

        try:
            with self.lock:
                self._init_model()
        except Exception as e:
            self.logger.error(
                f"Failed to load default model '{self.config_loader.model_key}': {e}. "
                f"Starting with no active model instead.",
                exc_info=True,
            )
            self.handler = None

    def _init_model(self) -> None:
        """
        Initialize the active model handler based on the selected model key.

        The handler class is resolved from the model's `handler:` config
        entry (a dotted `module.path.ClassName` string) and imported lazily.

        :raises ValueError: If the selected model config has no `handler`, or
            it can't be imported/instantiated.
        """
        self.config_loader.load_model_config(model_key=self.config_loader.model_key)

        handler_path = self.config_loader.get("handler")
        if not handler_path:
            raise ValueError(
                f"Model '{self.config_loader.model_key}' has no 'handler' configured "
                f"in config.yaml (expected a 'module.path.ClassName' string)."
            )

        module_path, _, class_name = handler_path.rpartition(".")
        try:
            module = importlib.import_module(module_path)
            handler_class = getattr(module, class_name)
        except (ImportError, AttributeError) as e:
            raise ValueError(
                f"Model '{self.config_loader.model_key}' has handler "
                f"'{handler_path}', which could not be imported: {e}"
            ) from e

        kwargs = {"config_loader": self.config_loader}
        if "device" in inspect.signature(handler_class.__init__).parameters:
            kwargs["device"] = self.device

        self.handler = handler_class(**kwargs)

    def GetModelOptions(self, request: Empty, context: grpc.ServicerContext) -> ModelOptionsResponse:
        """
        Return the list of available analyzer model configurations.

        :param request: Empty gRPC request.
        :param context: gRPC request context.
        :return: Response containing available model names.
        """
        try:
            models = self.config_loader.get_available_models()
            active = self.config_loader.model_key if self.handler is not None else ""
            return ModelOptionsResponse(models=models, active=active)
        except Exception as e:
            self.logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return ModelOptionsResponse()

    def GetParameterOptions(self, request: Empty, context: grpc.ServicerContext) -> GetParameterOptionsResponse:
        """
        Return runtime-adjustable parameter options for the active model.

        :param request: Empty gRPC request.
        :param context: gRPC request context.
        :return: Response containing dynamic parameter options and model type.
        """
        try:
            options, model_type = self.config_loader.get_options()
            return GetParameterOptionsResponse(options=options, model_type=model_type)
        except Exception as e:
            self.logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return GetParameterOptionsResponse()

    def SetModel(self, request: SetModelRequest, context: grpc.ServicerContext) -> GetParameterOptionsResponse:
        """
        Switch the active analyzer model.

        If loading the requested model fails, the previous model configuration is
        restored and reinitialized.

        :param request: gRPC request containing the requested model name.
        :param context: gRPC request context.
        :return: Parameter options for the newly active model, or the restored
            previous model if switching fails.
        """
        with self.lock:
            previous_model_name = self.config_loader.model_key

            try:
                self.config_loader.model_key = request.model
                self._init_model()
                options, model_type = self.config_loader.get_options()
                return GetParameterOptionsResponse(options=options, model_type=model_type)

            except Exception as e:
                self.logger.error(traceback.format_exc())
                self.logger.error(e)
                self.logger.error("Resetting previous config")

                self.config_loader.model_key = previous_model_name
                self._init_model()

                options, model_type = self.config_loader.get_options()
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetParameterOptionsResponse(options=options, model_type=model_type)

    def Predict(self, request: PredictRequest, context: grpc.ServicerContext) -> PredictResponse:
        """
        Run prediction using the active analyzer handler.

        :param request: gRPC prediction request containing encoded image data.
        :param context: gRPC request context.
        :return: Prediction response containing either detection or segmentation output.
        """
        with self.lock:
            if self.handler is None:
                context.set_details("No model is active. Select one first (SetModel).")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                return PredictResponse()

            try:
                return self.handler.predict(request)
            except Exception as e:
                self.logger.exception(traceback.format_exc())
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return PredictResponse()

    def SetParameter(self, request: SetParameterRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Update a runtime-adjustable parameter on the active model configuration.

        :param request: gRPC request containing parameter key and value.
        :param context: gRPC request context.
        :return: Confirmation response indicating whether the update was accepted.
        """
        with self.lock:
            if self.handler is None:
                context.set_details("No model is active. Select one first (SetModel).")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                return ConfirmationResponse(status=500)

            try:
                self.handler.config_loader.set(request.key, request.value)
                return ConfirmationResponse(status=200)
            except Exception as e:
                self.logger.exception(traceback.format_exc())
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def GetParameter(self, request: GetParameterRequest, context: grpc.ServicerContext) -> GetParameterResponse:
        """
        Retrieve a runtime parameter value from the active model configuration.

        :param request: gRPC request containing the parameter key.
        :param context: gRPC request context.
        :return: Response containing the parameter value as a string.
        """
        with self.lock:
            try:
                value = self.handler.config_loader.get(request.key, -1)
                response = GetParameterResponse(value=str(value))
                return response
            except Exception as e:
                self.logger.exception(traceback.format_exc())
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetParameterResponse(value="-1")
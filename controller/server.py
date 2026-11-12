import os
import sys
import threading
import time
from argparse import ArgumentParser
from concurrent import futures
from typing import Iterator

import grpc

from controller.core.controller import Controller
from controller.proto import controller_pb2_grpc
from controller.proto.analyzer_pb2 import ParameterOption as AnalyzerParameterOption
from controller.proto.controller_pb2 import (
    ChangeCameraParametersRequest,
    ChangeCameraParametersResponse,
    ChangeDatasetRequest,
    ChangeHeightRequest,
    ChangeHeightResponse,
    ChangeTriggerRateRequest,
    ChangeTriggerRateResponse,
    ConfirmationResponse,
    DatasetOptionsResponse,
    Empty,
    GetBlurOptionsResponse,
    GetCameraParametersResponse,
    GetCoordinatesRequest,
    GetCoordinatesResponse,
    GetDatasetInfoResponse,
    GetHeightRequest,
    GetImageRequest,
    GetMaxSpeedValueResponse,
    GetMinimapResponse,
    ModelOptionsResponse,
    GetParameterOptionsResponse,
    GetPIDConfigResponse,
    GetPIDInfoResponse,
    GetTaskInfoResponse,
    GetTriggerRateResponse,
    ImageResponse,
    IsPositionValidRequest,
    IsPositionValidResponse,
    IsReadyResponse,
    OverwritePIDConfigRequest,
    ParameterOption,
    RelativeSetpointCommandRequest,
    SetBlurParameterRequest,
    SetFlyModeRequest,
    SetModelRequest,
    SetParameterRequest,
    StartSimulationRequest,
    StartSimulationResponse,
    UpdateMaxSpeedValueRequest,
    UpdatePIDValueRequest,
    Waypoint,
    WaypointCommandRequest,
    WaypointCommandResponse,
    ZoomCommandRequest,
    GetDroneStateResponse, GetBoundsResponse, GetHeightResponse,
    FrameHandle as FrameHandleProto,
)
from elements.ports import PortConfig
from elements.shared_frame import SharedFrameWriter, write_or_encode
from elements.utils.logger import Logger
from elements.utils.timer import Timer

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

lock = threading.Lock()
logger = Logger.setup_logger()

controller: Controller | None = None


def main() -> None:
    """
    Parse startup arguments, initialize the Controller, and start
    the waypoint execution thread.

    :return: None.
    """
    global controller

    parser = ArgumentParser(description="Run the Controller gRPC server.")
    parser.add_argument("--max-res", type=int, default=-1)
    parser.add_argument("--min-res", type=int, default=-1)
    args = parser.parse_args()

    try:
        controller = Controller(args=args)
    except ConnectionError:
        logger.critical(
            "Controller failed to start: could not connect to Device "
            f"(127.0.0.1:{PortConfig.PORT_DEVICE}) or Analyzer "
            f"(127.0.0.1:{PortConfig.PORT_ANALYZER}). Make sure both processes "
            "are running and check their own logs under device/logs/ and "
            "analyzer/logs/ for why one of them might have failed to start.",
            exc_info=True,
        )
        sys.exit(1)

    waypoint_thread = threading.Thread(
        target=controller.execute_waypoints,
        daemon=True,
    )
    waypoint_thread.start()

    logger.info("Controller initialized")


def _ensure_controller(context: grpc.ServicerContext) -> bool:
    """
    Check whether the global controller is initialized.

    :param context: gRPC context.
    :return: True when the controller is initialized.
    """
    if controller is None:
        context.set_details("Controller is not initialized.")
        context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
        return False

    return True


def _to_parameter_options(options: list[AnalyzerParameterOption]) -> list[ParameterOption]:
    """
    Convert internal/shared parameter option objects to protobuf options.

    :param options: Iterable of option-like objects.
    :return: Protobuf parameter options.
    """
    return [
        ParameterOption(
            parameter=option.parameter,
            minimum=option.minimum,
            maximum=option.maximum,
            value=option.value,
            step=option.step,
        )
        for option in options
    ]


class ControllerServerServicer(controller_pb2_grpc.ControllerServerServicer):
    """
    gRPC servicer for the Controller / Controller component.

    The Controller service coordinates the simulator. It exposes movement
    commands, waypoint commands, image retrieval, Analyzer model control,
    Dataset/Device metadata, PID telemetry, camera settings, blur settings, and
    simulation image-saving controls.
    """

    def __init__(self) -> None:
        """
        Initialize the Controller gRPC servicer.
        """
        super().__init__()
        self._final_frame_writer = SharedFrameWriter("controller_final")

    def GetCoordinates(self, request: GetCoordinatesRequest, context: grpc.ServicerContext) -> GetCoordinatesResponse:
        """
        Return coordinates for the current drone position.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Coordinate response.
        """
        try:
            if not _ensure_controller(context):
                return GetCoordinatesResponse()

            lon, lat = controller.get_coordinates()
            return GetCoordinatesResponse(lon=lon, lat=lat)

        except Exception as e:
            logger.error(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return GetCoordinatesResponse()

    def SetModel(self, request: SetModelRequest, context: grpc.ServicerContext) -> GetParameterOptionsResponse:
        """
        Set the active Analyzer model.

        :param request: Request containing model key.
        :param context: gRPC context.
        :return: Parameter options for the selected model.
        """
        try:
            if not _ensure_controller(context):
                return GetParameterOptionsResponse()

            options, model_type = controller.set_model(request.model)
            return GetParameterOptionsResponse(
                options=_to_parameter_options(options),
                model_type=model_type,
            )

        except Exception as e:
            logger.error(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return GetParameterOptionsResponse()

    def GetModelOptions(self, request: Empty, context: grpc.ServicerContext) -> ModelOptionsResponse:
        """
        Return available Analyzer model options.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Model options response.
        """
        try:
            if not _ensure_controller(context):
                return ModelOptionsResponse()

            models, active = controller.get_model_options() or ([], "")
            return ModelOptionsResponse(models=models, active=active)

        except Exception as e:
            logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return ModelOptionsResponse()

    def GetDroneInfo(self, request: Empty, context: grpc.ServicerContext) -> GetDroneStateResponse:
        """
        Return current drone state.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Drone state response.
        """
        try:
            if not _ensure_controller(context):
                return GetDroneStateResponse()

            (
                current_x,
                current_y,
                current_z,
                velocity_x,
                velocity_y,
                velocity_z,
                lon,
                lat,
            ) = controller.get_info()

            return GetDroneStateResponse(
                current_x=current_x,
                current_y=current_y,
                current_z=current_z,
                velocity_x=velocity_x,
                velocity_y=velocity_y,
                velocity_z=velocity_z,
                lat=lat,
                lon=lon,
            )

        except Exception as e:
            logger.exception(f"Error fetching drone info: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return GetDroneStateResponse()

    def GetView(self, request: GetImageRequest, context: grpc.ServicerContext) -> ImageResponse:
        """
        Return the current camera view, optionally with Analyzer inference applied.

        :param request: Image request.
        :param context: gRPC context.
        :return: Image response.
        """
        try:
            if not _ensure_controller(context):
                return ImageResponse()

            with Timer("Fetching and packing image", print_time=False):
                with Timer("Getting image from Device", print_time=False):
                    view_response = controller.get_view_bytes(
                        resize_width=request.resize_width,
                        resize_height=request.resize_height,
                    )

                if view_response is None or (
                    not view_response.image_data and not view_response.shm_handle.shm_name
                ):
                    context.set_details("Could not get image from Device.")
                    context.set_code(grpc.StatusCode.NOT_FOUND)
                    return ImageResponse()

                model_name = ""
                model_type = ""

                if request.inference:
                    with Timer("Inference time from Controller component", print_time=False):
                        processed_image, model_type, model_name = controller.predict(
                            view_response=view_response,
                            is_mask=request.is_mask,
                            filter_segmentation=request.filter_segmentation,
                            invert_segmentation=request.invert_segmentation,
                        )

                    with Timer("Encoding image to return", print_time=False):
                        image_data, handle = write_or_encode(processed_image, self._final_frame_writer)
                else:
                    # No inference: relay Device's response straight through, no
                    # bytes touch this process at all when it used shared memory.
                    image_data = view_response.image_data
                    handle = (
                        view_response.shm_handle
                        if view_response.shm_handle.shm_name
                        else None
                    )

                if handle is not None:
                    return ImageResponse(
                        shm_handle=FrameHandleProto(
                            shm_name=handle.shm_name,
                            height=handle.height,
                            width=handle.width,
                            channels=handle.channels,
                        ),
                        model_name=model_name,
                        model_type=model_type,
                    )

                return ImageResponse(
                    image_data=image_data,
                    model_name=model_name,
                    model_type=model_type,
                )

        except Exception as e:
            logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return ImageResponse()

    def GetParameterOptions(self, request: Empty, context: grpc.ServicerContext) -> GetParameterOptionsResponse:
        """
        Return runtime parameter options for the active Analyzer model.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Parameter options response.
        """
        try:
            if not _ensure_controller(context):
                return GetParameterOptionsResponse()

            options, model_type = controller.get_parameter_options()
            return GetParameterOptionsResponse(
                options=_to_parameter_options(options),
                model_type=model_type,
            )

        except Exception as e:
            logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return GetParameterOptionsResponse()

    def SetParameter(self, request: SetParameterRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Set a runtime Analyzer parameter.

        :param request: Parameter update request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        try:
            if not _ensure_controller(context):
                return ConfirmationResponse(status=500)

            controller.set_parameter(request.key, request.value)
            return ConfirmationResponse(status=200)

        except Exception as e:
            logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return ConfirmationResponse(status=500)

    def GetTaskInfo(self, request: Empty, context: grpc.ServicerContext) -> GetTaskInfoResponse:
        """
        Return active setpoint and queued waypoints.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Task info response.
        """
        try:
            if not _ensure_controller(context):
                return GetTaskInfoResponse()

            setpoint, waypoints = controller.get_task_info()

            waypoint_responses = [
                Waypoint(x=waypoint.x, y=waypoint.y, z=waypoint.z)
                for waypoint in waypoints
            ]
            setpoint_response = Waypoint(x=setpoint.x, y=setpoint.y)

            return GetTaskInfoResponse(
                setpoint=setpoint_response,
                waypoints=waypoint_responses,
            )

        except Exception as e:
            logger.exception(e, exc_info=True)
            context.set_details(f"Error fetching task info: {e}")
            context.set_code(grpc.StatusCode.INTERNAL)
            return GetTaskInfoResponse()

    def GetPIDInfo(self, request: Empty, context: grpc.ServicerContext) -> GetPIDInfoResponse:
        """
        Return live PID P/I/D telemetry.

        :param request: Empty request.
        :param context: gRPC context.
        :return: PID info response.
        """
        try:
            if not _ensure_controller(context):
                return GetPIDInfoResponse()

            (
                P_x,
                P_y,
                P_z,
                I_x,
                I_y,
                I_z,
                D_x,
                D_y,
                D_z,
                x_drag,
                y_drag,
                z_drag,
            ) = controller.get_pid_info()

            return GetPIDInfoResponse(
                P_x=P_x or 0,
                P_y=P_y or 0,
                P_z=P_z or 0,
                I_x=I_x or 0,
                I_y=I_y or 0,
                I_z=I_z or 0,
                D_x=D_x or 0,
                D_y=D_y or 0,
                D_z=D_z or 0,
                x_drag=x_drag,
                y_drag=y_drag,
                z_drag=z_drag,
            )

        except Exception as e:
            logger.exception(f"Error fetching PID info: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return GetPIDInfoResponse()

    def IsPositionValid(self, request: IsPositionValidRequest, context: grpc.ServicerContext) -> IsPositionValidResponse:
        """
        Check whether a proposed position is valid.

        :param request: Position validation request.
        :param context: gRPC context.
        :return: Position validity response.
        """
        try:
            if not _ensure_controller(context):
                return IsPositionValidResponse(valid=False)

            valid, x_difference, y_difference = controller.is_position_valid(
                current_x=request.current_x,
                current_y=request.current_y,
                current_z=request.current_z,
            )

            return IsPositionValidResponse(valid=valid, x_difference=x_difference, y_difference=y_difference)

        except Exception as e:
            logger.exception(f"Error checking position validity: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return IsPositionValidResponse(valid=False)

    def GetDatasetInfo(self, request: Empty, context: grpc.ServicerContext) -> GetDatasetInfoResponse:
        """
        Return active dataset metadata.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Dataset info response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return GetDatasetInfoResponse()

                (
                    dataset_name,
                    dataset_creator,
                    fov,
                    focal_length,
                    sensor_width_metric,
                    sensor_height_metric,
                    sensor_width_pixels,
                    sensor_height_pixels,
                    meters_per_pixel_x,
                    meters_per_pixel_y,
                ) = controller.get_dataset_info()

                return GetDatasetInfoResponse(
                    name=dataset_name,
                    creator=dataset_creator,
                    fov=fov,
                    focal_length=focal_length,
                    sensor_width_metric=sensor_width_metric,
                    sensor_height_metric=sensor_height_metric,
                    sensor_width_pixels=sensor_width_pixels,
                    sensor_height_pixels=sensor_height_pixels,
                    meters_per_pixel_x=meters_per_pixel_x,
                    meters_per_pixel_y=meters_per_pixel_y,
                )

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetDatasetInfoResponse()

    def GetDatasetOptions(self, request: Empty, context: grpc.ServicerContext) -> DatasetOptionsResponse:
        """
        Return available dataset options.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Dataset options response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return DatasetOptionsResponse()

                templates, active = controller.get_dataset_options()
                return DatasetOptionsResponse(templates=templates or [], active=active)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return DatasetOptionsResponse()

    def GetPIDConfig(self, request: Empty, context: grpc.ServicerContext) -> GetPIDConfigResponse:
        """
        Return current PID configuration values.

        :param request: Empty request.
        :param context: gRPC context.
        :return: PID config response.
        """
        try:
            if not _ensure_controller(context):
                return GetPIDConfigResponse()

            (
                Kp_x,
                Kp_y,
                Kp_z,
                Ki_x,
                Ki_y,
                Ki_z,
                Kd_x,
                Kd_y,
                Kd_z,
                x_drag,
                y_drag,
                z_drag,
            ) = controller.get_pid_config()

            return GetPIDConfigResponse(
                Kp_x=Kp_x,
                Kp_y=Kp_y,
                Kp_z=Kp_z,
                Ki_x=Ki_x,
                Ki_y=Ki_y,
                Ki_z=Ki_z,
                Kd_x=Kd_x,
                Kd_y=Kd_y,
                Kd_z=Kd_z,
                x_drag=x_drag,
                y_drag=y_drag,
                z_drag=z_drag,
            )

        except Exception as e:
            logger.exception(f"Error fetching PID config: {e}", exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return GetPIDConfigResponse()

    def ChangeDataset(self, request: ChangeDatasetRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Load a different dataset.

        :param request: Dataset change request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                controller.load_dataset(dataset_name=request.dataset)
                return ConfirmationResponse(status=200)

            except Exception as e:
                logger.error(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def UpdatePIDValue(self, request: UpdatePIDValueRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Update one PID parameter.

        :param request: PID update request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                controller.update_pid_value(request.axis, request.pid, request.value)
                return ConfirmationResponse(status=200)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def ReloadSettings(self, request: Empty, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Reload settings and bounds.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                controller.reload_settings()
                return ConfirmationResponse(status=200)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def ResetPIDValues(self, request: Empty, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Reset PID controllers to defaults.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                controller.reset_pid_values()
                return ConfirmationResponse(status=200)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def UpdateMaxSpeedValue(self, request: UpdateMaxSpeedValueRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Update maximum horizontal speed.

        :param request: Max speed update request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                controller.update_max_speed_value(request.max_speed)
                return ConfirmationResponse(status=200)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def GetMinimap(self, request: Empty, context: grpc.ServicerContext) -> GetMinimapResponse:
        """
        Return active minimap data.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Minimap response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return GetMinimapResponse()

                minimap_result = controller.get_minimap()
                if minimap_result is None:
                    context.set_details("No dataset is active. Add or select one first.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return GetMinimapResponse()

                minimap_bytes, bound_x, bound_y = minimap_result
                return GetMinimapResponse(
                    image_data=minimap_bytes,
                    bound_x=bound_x,
                    bound_y=bound_y,
                )

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetMinimapResponse()

    def GetBounds(self, request: Empty, context: grpc.ServicerContext) -> GetBoundsResponse | GetMinimapResponse:
        """
        Return active minimap data.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Minimap response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return GetMinimapResponse()

                bound_x, bound_y = controller.get_bounds()
                return GetBoundsResponse(
                    width=bound_x,
                    height=bound_y,
                )

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetBoundsResponse()

    def GetMaxSpeedValue(self, request: Empty, context: grpc.ServicerContext) -> GetMaxSpeedValueResponse:
        """
        Return maximum horizontal speed.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Max speed response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return GetMaxSpeedValueResponse()

                max_speed = controller.get_max_speed_value()
                return GetMaxSpeedValueResponse(max_speed=max_speed)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetMaxSpeedValueResponse()

    def ZoomCommand(self, request: ZoomCommandRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Apply height/zoom command.

        :param request: Zoom command request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                controller.update_height_setpoint(request.n_pixels)
                return ConfirmationResponse(status=200)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details("Internal server error.")
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def WaypointCommand(self, request: WaypointCommandRequest, context: grpc.ServicerContext) -> WaypointCommandResponse:
        """
        Queue a waypoint, clipped to the nearest reachable position if needed.

        :param request: Waypoint command request.
        :param context: gRPC context.
        :return: Waypoint command response with the actually-queued position.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return WaypointCommandResponse(status=500)
                logger.info(f"Added waypoint: {request.x}, {request.y}, {request.z if request.z else 'unchanged height'}")

                x, y, z, clipped = controller.queue_waypoint(request.x, request.y, request.z)
                return WaypointCommandResponse(status=200, x=int(x), y=int(y), z=z, clipped=clipped)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return WaypointCommandResponse(status=500)

    def SetFlyMode(self, request: SetFlyModeRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Set flight mode.

        :param request: Fly mode request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                controller.set_fly_mode(request.mode)
                return ConfirmationResponse(status=200)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def ClearWaypointsCommand(self, request: Empty, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Clear queued waypoints.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                controller.clear_waypoints()
                return ConfirmationResponse(status=200)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def RemoveLastWaypointCommand(self, request: Empty, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Remove the most recently queued waypoint, if any.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                controller.remove_last_waypoint()
                return ConfirmationResponse(status=200)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def RelativeSetpointCommand(self, request: RelativeSetpointCommandRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Apply a relative setpoint command.

        :param request: Relative setpoint command request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        try:
            if not _ensure_controller(context):
                return ConfirmationResponse(status=500)

            controller.update_relative_setpoints(request.degrees, request.amplitude)
            return ConfirmationResponse(status=200)

        except Exception as e:
            logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return ConfirmationResponse(status=500)

    def IsReadyCommand(self, request: Empty, context: grpc.ServicerContext) -> IsReadyResponse:
        """
        Return whether the controller is ready for another task.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Readiness response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return IsReadyResponse(ready=False)

                ready = controller.is_ready()
                return IsReadyResponse(ready=ready)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return IsReadyResponse(ready=False)

    def ChangeCameraParameters(self, request: ChangeCameraParametersRequest, context: grpc.ServicerContext) -> ChangeCameraParametersResponse:
        """
        Update camera parameters through Device.

        :param request: Camera parameter update request.
        :param context: gRPC context.
        :return: Updated camera parameters.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ChangeCameraParametersResponse()

                response = controller.change_camera_parameters(
                    fov=request.fov,
                    focal_length=request.focal_length,
                    sensor_width_metric=request.sensor_width_metric,
                    sensor_height_metric=request.sensor_height_metric,
                    sensor_width_pixels=request.sensor_width_pixels,
                    sensor_height_pixels=request.sensor_height_pixels,
                )

                if response is None:
                    return ChangeCameraParametersResponse()

                return ChangeCameraParametersResponse(
                    fov=response[0],
                    focal_length=response[1],
                    sensor_width_metric=response[2],
                    sensor_height_metric=response[3],
                    sensor_width_pixels=response[4],
                    sensor_height_pixels=response[5],
                )

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ChangeCameraParametersResponse()

    def GetBlurOptions(self, request: Empty, context: grpc.ServicerContext) -> GetBlurOptionsResponse:
        """
        Return every configured blur effect's range and current value.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Blur options response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return GetBlurOptionsResponse()

                options = controller.get_blur_options()
                return GetBlurOptionsResponse(options=_to_parameter_options(options))

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetBlurOptionsResponse()

    def SetBlurParameter(self, request: SetBlurParameterRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Update one blur effect's amount.

        :param request: Request containing the blur name (`key`) and new amount (`value`).
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                success = controller.set_blur_parameter(key=request.key, value=float(request.value))
                if not success:
                    context.set_details(f"Failed to set blur parameter '{request.key}'.")
                    context.set_code(grpc.StatusCode.INTERNAL)
                    return ConfirmationResponse(status=500)

                return ConfirmationResponse(status=200)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def GetCameraParameters(self, request: Empty, context: grpc.ServicerContext) -> GetCameraParametersResponse:
        """
        Return camera parameters.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Camera parameters response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return GetCameraParametersResponse()

                response = controller.get_camera_parameters()
                if response is None:
                    return GetCameraParametersResponse()

                return GetCameraParametersResponse(
                    fov=response[0],
                    focal_length=response[1],
                    sensor_width_metric=response[2],
                    sensor_height_metric=response[3],
                    sensor_width_pixels=response[4],
                    sensor_height_pixels=response[5],
                    height=response[6],
                )

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetCameraParametersResponse()

    def OverwritePIDConfig(self, request: OverwritePIDConfigRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """Persist the current live PID gains to config.yaml for `request.mode`."""
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                controller.overwrite_pid_config(mode=request.mode)
                return ConfirmationResponse(status=500)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)

    def GetTriggerRate(self, request: Empty, context: grpc.ServicerContext) -> GetTriggerRateResponse:
        """
        Return image save trigger rate.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Trigger rate response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return GetTriggerRateResponse()

                trigger_rate = controller.get_trigger_rate()
                return GetTriggerRateResponse(trigger_rate=trigger_rate)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetTriggerRateResponse()

    def ChangeTriggerRate(self, request: ChangeTriggerRateRequest, context: grpc.ServicerContext) -> ChangeTriggerRateResponse:
        """
        Update image save trigger rate.

        :param request: Trigger rate update request.
        :param context: gRPC context.
        :return: Updated trigger rate response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ChangeTriggerRateResponse()

                trigger_rate = controller.change_trigger_rate(
                    trigger_rate=request.trigger_rate,
                )
                return ChangeTriggerRateResponse(trigger_rate=trigger_rate)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ChangeTriggerRateResponse()

    def GetHeight(self, request: GetHeightRequest, context: grpc.ServicerContext) -> GetHeightResponse:
        """
        Get current height.

        :return: Height response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return GetHeightResponse()

                height = controller.get_height()
                return GetHeightResponse(height=height)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetHeightResponse()

    def ChangeHeight(self, request: ChangeHeightRequest, context: grpc.ServicerContext) -> ChangeHeightResponse:
        """
        Set current height.

        :param request: Height update request.
        :param context: gRPC context.
        :return: Updated height response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ChangeHeightResponse()

                applied_height = controller.change_height(height=request.height)
                return ChangeHeightResponse(height=applied_height)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ChangeHeightResponse()

    def StartSimulation(self, request: StartSimulationRequest, context: grpc.ServicerContext) -> Iterator[StartSimulationResponse]:
        """
        Start periodic image saving and stream save paths.

        :param request: Empty request.
        :param context: gRPC context.
        :yield: Save path responses.
        """
        try:
            if not _ensure_controller(context):
                return

            if controller.simulation_on:
                return

            if request.demo_mode:
                controller.start_demo_mode()
                return

            controller.start_simulation(simulation_name=request.simulation_name)

            while True:
                with controller.lock:
                    if not controller.simulation_on:
                        break

                    image_path = controller.image_path
                    processed_path = controller.processed_image_path

                    controller.image_path = None
                    controller.processed_image_path = None

                if image_path and processed_path:
                    yield StartSimulationResponse(
                        image_path=image_path,
                        processed_image_path=processed_path,
                    )

                time.sleep(0.1)

            controller.stop_simulation()

        except Exception as e:
            logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return

    def StopSimulation(self, request: Empty, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Stop periodic image saving.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if not _ensure_controller(context):
                    return ConfirmationResponse(status=500)

                controller.stop_demo_mode()
                controller.stop_simulation()
                return ConfirmationResponse(status=200)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)


def serve() -> None:
    """
    Start the Controller gRPC server.

    :return: None. Blocks until terminated.
    """
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=8),
        options=[
            ("grpc.max_send_message_length", 1024 * 1024 * 1024),
            ("grpc.max_receive_message_length", 1024 * 1024 * 1024),
        ],
    )

    controller_pb2_grpc.add_ControllerServerServicer_to_server(
        ControllerServerServicer(),
        server,
    )

    server.add_insecure_port(f"[::]:{PortConfig.PORT_CONTROLLER}")
    server.start()

    logger.info(
        f"Controller gRPC server started on port "
        f"{PortConfig.PORT_CONTROLLER}",
    )

    server.wait_for_termination()


if __name__ == "__main__":
    main()
    serve()
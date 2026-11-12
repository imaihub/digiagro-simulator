import os
import sys
import threading
import traceback
from concurrent import futures
from typing import Dict

import grpc

import device.proto.device_pb2 as device_pb2
import device.proto.device_pb2_grpc as device_pb2_grpc
from device.controller import Controller
from device.core.drone_camera_model import (
    DroneCameraModel,
    camera_model_from_parameters,
    crop_size_in_dataset_pixels,
    georeferenced_dataset_camera,
)
from device.proto.controller_pb2 import (
    ChangeCameraParametersResponse,
    IsPositionValidResponse,
)
from elements.camera_parameters import CameraParameters
from elements.ports import PortConfig
from elements.shared_frame import SharedFrameWriter, write_or_encode
from elements.utils.logger import Logger
from elements.utils.timer import Timer

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

lock = threading.Lock()
logger = Logger.setup_logger()

controller: Controller | None = None


def _clamp(value: int, lower: int, upper: int) -> int:
    """
    Clamp an integer value to an inclusive range.

    :param value: Value to clamp.
    :param lower: Lower bound.
    :param upper: Upper bound.
    :return: Clamped value.
    """
    return max(lower, min(upper, value))


def main():
    """
    Initialize the Device controller.

    :return: None.
    """
    global controller

    try:
        controller = Controller()
    except ConnectionError:
        logger.critical(
            "Device failed to start: could not connect to DatasetProvider "
            f"at 127.0.0.1:{PortConfig.PORT_DATASET_PROVIDER}. Make sure the "
            "DatasetProvider process is running and check its own log under "
            "datasetprovider/logs/ for why it might have failed to start "
            "(for example an invalid dataset path in "
            "datasetprovider/config/config.yaml).",
            exc_info=True,
        )
        sys.exit(1)

    logger.info("Device controller initialized")


class DeviceServerServicer(device_pb2_grpc.DeviceServerServicer):
    """
    gRPC servicer for the Device component.

    The Device service exposes the simulated vehicle state, camera view,
    dataset information, minimap, blur settings, camera parameters, and basic
    position validation. It acts as the hardware-facing layer of the simulator,
    even when the hardware is simulated through DatasetProvider.
    """
    def __init__(self) -> None:
        """
        Initialize the Device gRPC servicer.
        """
        super().__init__()

        self.dataset_camera: DroneCameraModel | None = None
        self.dataset_parameters: CameraParameters | None = None
        self._dataset_tile_params: Dict[str, float] | None = None
        self.dataset_default_height: float = 3.0

        self.camera_parameters: CameraParameters = CameraParameters()
        self.lock = threading.Lock()
        self._view_shm_writer = SharedFrameWriter("device_view")

        self.bound_x = -1
        self.bound_y = -1

        if controller is not None:
            # get_minimap() returns None with no active dataset yet.
            minimap_result = controller.vehicle.get_minimap()
            if minimap_result is not None:
                _, self.bound_x, self.bound_y = minimap_result

    def _refresh_dataset_camera(self) -> tuple[CameraParameters, DroneCameraModel]:
        """
        Refresh cached dataset camera parameters and camera model.

        :return: Tuple containing dataset camera parameters and camera model.
        """
        if controller is None:
            raise RuntimeError("Controller is not initialized.")

        (
            dataset_name,
            dataset_creator,
            fov,
            focal_length,
            sensor_width_metric,
            sensor_height_metric,
            sensor_width_pixels,
            sensor_height_pixels,
            height,
            meters_per_pixel_x,
            meters_per_pixel_y,
        ) = controller.get_dataset_info()

        # Resolved exactly like the simulated camera (`ChangeCameraParameters`),
        # so flying the dataset's own camera at its capture height shows one
        # full dataset frame. Built from the resolved focal length: a dataset
        # configured by FOV alone used to get the default focal length instead.
        self.dataset_parameters = CameraParameters()
        self.dataset_parameters.apply_update(
            fov=fov,
            focal_length=focal_length,
            sensor_width_metric=sensor_width_metric,
            sensor_height_metric=sensor_height_metric,
            sensor_width_pixels=sensor_width_pixels,
            sensor_height_pixels=sensor_height_pixels,
        )
        if meters_per_pixel_x > 0 and meters_per_pixel_y > 0:
            # A georeferenced map knows its real ground scale; trust that over
            # the capture camera (orthomosaics are often resampled).
            self.dataset_camera = georeferenced_dataset_camera(
                self.dataset_parameters, meters_per_pixel_x, meters_per_pixel_y,
            )
        else:
            self.dataset_camera = camera_model_from_parameters(self.dataset_parameters, altitude_m=height)
        self.dataset_default_height = height

        return self.dataset_parameters, self.dataset_camera

    def get_dataset_objects(self) -> tuple[CameraParameters, DroneCameraModel]:
        """
        Return cached dataset camera objects, refreshing them when needed.

        :return: Tuple containing dataset parameters and camera model.
        """
        if self.dataset_parameters is None or self.dataset_camera is None:
            return self._refresh_dataset_camera()

        return self.dataset_parameters, self.dataset_camera

    def IsPositionValid(self, request, context) -> IsPositionValidResponse:
        """
        Check whether a requested drone position can produce a valid camera crop.

        :param request: Position validation request.
        :param context: gRPC context.
        :return: Response containing whether the position is valid.
        """
        try:
            if controller is None:
                context.set_details("Controller is not initialized.")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                return IsPositionValidResponse(valid=False)

            huge_w, huge_h = int(self.bound_x), int(self.bound_y)

            if huge_w <= 0 or huge_h <= 0:
                # Avoids raising below on every ~20Hz PID tick when no dataset is active.
                context.set_details("No dataset is active. Add or select one first.")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                return IsPositionValidResponse(valid=False)

            cam = self.camera_parameters
            if not cam.is_complete():
                context.set_details("Camera parameters are not complete.")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                return IsPositionValidResponse(valid=False)

            requested_x = float(request.current_x)
            requested_y = float(request.current_y)
            requested_z = float(request.current_z)

            if requested_z <= 0:
                return IsPositionValidResponse(valid=False)

            if self.dataset_camera is None:
                self.dataset_parameters, self.dataset_camera = self.get_dataset_objects()

            crop_w_px, crop_h_px = crop_size_in_dataset_pixels(cam, requested_z, self.dataset_camera)

            if crop_w_px <= 0 or crop_h_px <= 0:
                return IsPositionValidResponse(valid=False)

            # No center position can fit a crop larger than the whole dataset.
            if crop_w_px > huge_w or crop_h_px > huge_h:
                return IsPositionValidResponse(valid=False, x_difference=0.0, y_difference=0.0)

            half_w = crop_w_px / 2
            half_h = crop_h_px / 2

            min_x, max_x = half_w, huge_w - half_w
            min_y, max_y = half_h, huge_h - half_h

            valid = True
            x_difference = 0.0
            y_difference = 0.0

            # Delta to add to the current position to land on the nearest valid center.
            if requested_x < min_x:
                x_difference = min_x - requested_x
                valid = False
            elif requested_x > max_x:
                x_difference = max_x - requested_x
                valid = False

            if requested_y < min_y:
                y_difference = min_y - requested_y
                valid = False
            elif requested_y > max_y:
                y_difference = max_y - requested_y
                valid = False

            return IsPositionValidResponse(valid=valid, x_difference=x_difference, y_difference=y_difference)

        except Exception as e:
            logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            traceback.print_exc()
            return IsPositionValidResponse(valid=False)

    def GetView(self, request, context) -> device_pb2.ImageResponse:
        """
        Return the current simulated camera view.

        :param request: Image request containing resize dimensions.
        :param context: gRPC context.
        :return: Encoded image response.
        """
        try:
            with self.lock:
                with Timer("Fetching and packing image", print_time=False):
                    if controller is None:
                        context.set_details("Controller is not initialized.")
                        context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                        return device_pb2.ImageResponse()

                    cam = self.camera_parameters
                    if not cam.is_complete():
                        context.set_details("Camera parameters are not complete.")
                        context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                        return device_pb2.ImageResponse()

                    huge_w, huge_h = int(self.bound_x), int(self.bound_y)

                    if huge_w <= 0 or huge_h <= 0:
                        # Polled continuously; avoid raising (and logging a traceback) when no dataset is active.
                        context.set_details("No dataset is active. Add or select one first.")
                        context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                        return device_pb2.ImageResponse()

                    if self.dataset_camera is None:
                        self.dataset_parameters, self.dataset_camera = self.get_dataset_objects()

                    current_x = controller.vehicle_state.current_x
                    current_y = controller.vehicle_state.current_y

                    crop_w_px, crop_h_px = crop_size_in_dataset_pixels(
                        cam, controller.vehicle_state.current_z, self.dataset_camera,
                    )

                    x0 = int(round(current_x - crop_w_px / 2))
                    y0 = int(round(current_y - crop_h_px / 2))
                    x1 = x0 + crop_w_px
                    y1 = y0 + crop_h_px

                    x0 = _clamp(x0, 0, huge_w)
                    y0 = _clamp(y0, 0, huge_h)
                    x1 = _clamp(x1, 0, huge_w)
                    y1 = _clamp(y1, 0, huge_h)

                    if x1 <= x0 or y1 <= y0:
                        context.set_details("Crop is outside dataset bounds.")
                        context.set_code(grpc.StatusCode.OUT_OF_RANGE)
                        return device_pb2.ImageResponse()

                    camera_frame = controller.get_view_bytes(
                        current_x=current_x,
                        current_y=current_y,
                        pixel_width=cam.sensor_width_pixels,
                        pixel_height=cam.sensor_height_pixels,
                        x_start=x0,
                        x_end=x1,
                        y_start=y0,
                        y_end=y1,
                        resize_width=request.resize_width,
                        resize_height=request.resize_height,
                    )

                    if camera_frame is None:
                        context.set_details("Could not get Image from DatasetProvider.")
                        context.set_code(grpc.StatusCode.NOT_FOUND)
                        return device_pb2.ImageResponse()

                    # Published fresh, once per incoming request, so the handle we
                    # hand back is only ever touched by this one request/response.
                    image_data, handle = write_or_encode(camera_frame, self._view_shm_writer)

                    if handle is not None:
                        return device_pb2.ImageResponse(shm_handle=device_pb2.FrameHandle(
                            shm_name=handle.shm_name,
                            height=handle.height,
                            width=handle.width,
                            channels=handle.channels,
                        ), )

                    return device_pb2.ImageResponse(image_data=image_data)

        except Exception as e:
            logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return device_pb2.ImageResponse()

    def SetPositions(self, request, context) -> device_pb2.ConfirmationResponse:
        """
        Update the simulated drone position.

        :param request: Position update request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        try:
            if controller is None:
                context.set_details("Controller is not initialized.")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                return device_pb2.ConfirmationResponse(status=500)

            controller.move_drone(x=request.x, y=request.y, z=request.z)
            return device_pb2.ConfirmationResponse(status=200)

        except Exception as e:
            logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return device_pb2.ConfirmationResponse(status=500)

    def SetVelocities(self, request, context) -> device_pb2.ConfirmationResponse:
        """
        Update the simulated drone velocity.

        :param request: Velocity update request.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        try:
            if controller is None:
                context.set_details("Controller is not initialized.")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                return device_pb2.ConfirmationResponse(status=500)

            controller.set_velocities(x=request.x, y=request.y, z=request.z)
            return device_pb2.ConfirmationResponse(status=200)

        except Exception as e:
            logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return device_pb2.ConfirmationResponse(status=500)

    def GetDroneInfo(self, request, context) -> device_pb2.GetDroneStateResponse:
        """
        Return current simulated drone position, velocity, and coordinates.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Drone state response.
        """
        try:
            if controller is None:
                context.set_details("Controller is not initialized.")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                return device_pb2.GetDroneStateResponse()

            (
                current_x,
                current_y,
                current_z,
                velocity_x,
                velocity_y,
                velocity_z,
            ) = controller.get_info()

            lon, lat = controller.get_coordinates()

            try:
                lon = f"{round(float(lon), 3)}"
                lat = f"{round(float(lat), 3)}"
            except Exception:
                pass

            return device_pb2.GetDroneStateResponse(
                current_x=round(current_x, 3),
                current_y=round(current_y, 3),
                current_z=f"{round(current_z, 3)} m",
                velocity_x=f"{round(velocity_x, 3)}",
                velocity_y=f"{round(velocity_y, 3)}",
                velocity_z=f"{round(velocity_z, 3)} m/s",
                lat=lat,
                lon=lon,
            )

        except Exception as e:
            logger.exception(f"Error fetching drone info: {e}", exc_info=True)
            context.set_code(grpc.StatusCode.INTERNAL)
            return device_pb2.GetDroneStateResponse()

    def GetDatasetInfo(self, request, context) -> device_pb2.GetDatasetInfoResponse:
        """
        Return active dataset metadata.

        This also refreshes cached dataset camera objects used for crop
        calculations.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Dataset info response.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return device_pb2.GetDatasetInfoResponse()

                with Timer("Getting dataset info", print_time=False):
                    (
                        dataset_name,
                        dataset_creator,
                        fov,
                        focal_length,
                        sensor_width_metric,
                        sensor_height_metric,
                        sensor_width_pixels,
                        sensor_height_pixels,
                        height,
                        meters_per_pixel_x,
                        meters_per_pixel_y,
                    ) = controller.get_dataset_info()

                if sensor_width_pixels <= 0 or sensor_height_pixels <= 0:
                    # Placeholder values from DatasetProvider: no dataset is active.
                    context.set_details("No dataset is active. Add or select one first.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return device_pb2.GetDatasetInfoResponse()

                self._refresh_dataset_camera()

                return device_pb2.GetDatasetInfoResponse(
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
                    height=height,
                )

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return device_pb2.GetDatasetInfoResponse()

    def GetBlurOptions(self, request, context) -> device_pb2.GetBlurOptionsResponse:
        """
        Return every configured blur effect's range and current value.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Blur options, one `ParameterOption` per configured blur.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return device_pb2.GetBlurOptionsResponse()

                options = [
                    device_pb2.ParameterOption(
                        parameter=option.parameter,
                        minimum=option.minimum,
                        maximum=option.maximum,
                        step=option.step,
                        value=option.value,
                    )
                    for option in controller.get_blur_options()
                ]
                return device_pb2.GetBlurOptionsResponse(options=options)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return device_pb2.GetBlurOptionsResponse()

    def SetBlurParameter(self, request, context) -> device_pb2.ConfirmationResponse:
        """
        Update one blur effect's amount.

        :param request: Request containing the blur name (`key`) and new amount (`value`).
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return device_pb2.ConfirmationResponse(status=500)

                success = controller.set_blur_parameter(key=request.key, value=float(request.value))
                if not success:
                    context.set_details(f"Failed to set blur parameter '{request.key}'.")
                    context.set_code(grpc.StatusCode.INTERNAL)
                    return device_pb2.ConfirmationResponse(status=500)

                return device_pb2.ConfirmationResponse(status=200)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return device_pb2.ConfirmationResponse(status=500)

    def ChangeDataset(self, request, context) -> device_pb2.ConfirmationResponse:
        """
        Load another dataset.

        :param request: Request containing dataset key.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return device_pb2.ConfirmationResponse(status=500)

                controller.load_dataset(dataset_name=request.dataset)

                _, self.bound_x, self.bound_y = controller.vehicle.get_minimap()
                self._refresh_dataset_camera()

                # The drone's position/altitude are in the PREVIOUS dataset's
                # pixel/zoom space and are never otherwise reset on a dataset
                # switch -- e.g. flying high (far ground coverage) or far out
                # in a large dataset, then switching to a smaller one, could
                # leave the camera crop window entirely outside the new
                # bounds ("Crop is outside dataset bounds" in GetView).
                # Recenter to the new dataset and its own default altitude,
                # which are always in-bounds by construction.
                controller.vehicle_state.current_x = self.bound_x / 2
                controller.vehicle_state.current_y = self.bound_y / 2
                controller.vehicle_state.current_z = self.dataset_default_height

                return device_pb2.ConfirmationResponse(status=200)

            except Exception as e:
                logger.error(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return device_pb2.ConfirmationResponse(status=500)

    def GetDatasetOptions(self, request, context) -> device_pb2.DatasetOptionsResponse:
        """
        Return available dataset keys.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Dataset options response.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return device_pb2.DatasetOptionsResponse()

                templates, active = controller.get_dataset_options() or ([], "")
                return device_pb2.DatasetOptionsResponse(templates=templates, active=active)

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return device_pb2.DatasetOptionsResponse()

    def GetMinimap(self, request, context) -> device_pb2.GetMinimapResponse:
        """
        Return active dataset minimap.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Minimap response.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return device_pb2.GetMinimapResponse()

                minimap_result = controller.get_minimap()
                if minimap_result is None:
                    context.set_details("No dataset is active. Add or select one first.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return device_pb2.GetMinimapResponse()

                minimap_bytes, bound_x, bound_y = minimap_result

                return device_pb2.GetMinimapResponse(
                    image_data=minimap_bytes,
                    bound_x=bound_x,
                    bound_y=bound_y,
                )

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return device_pb2.GetMinimapResponse()

    def SaveImage(self, request, context) -> device_pb2.SaveImageResponse:
        """
        Request saving of the latest raw and processed image pair.

        :param request: Request containing output folder name.
        :param context: gRPC context.
        :return: Save image response containing output paths.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return device_pb2.SaveImageResponse()

                image_path, processed_image_path = controller.save_image(folder_name=request.folder_name, )

                return device_pb2.SaveImageResponse(
                    image_path=image_path,
                    processed_image_path=processed_image_path,
                )

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return device_pb2.SaveImageResponse()

    def GetDatasetBounds(self, request, context) -> device_pb2.DatasetBoundsResponse:
        """
        Return active dataset bounds.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Dataset bounds response.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return device_pb2.DatasetBoundsResponse()

                bound_x, bound_y = controller.get_dataset_bounds()

                return device_pb2.DatasetBoundsResponse(
                    width=bound_x,
                    height=bound_y,
                )

            except Exception as e:
                logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return device_pb2.DatasetBoundsResponse()

    def GetCoordinates(self, request, context) -> device_pb2.GetCoordinatesResponse:
        """
        Convert requested dataset pixel coordinates to display coordinates.

        :param request: Request containing X and Y coordinates.
        :param context: gRPC context.
        :return: Coordinate response.
        """
        try:
            if controller is None:
                context.set_details("Controller is not initialized.")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                return device_pb2.GetCoordinatesResponse()

            lon, lat = controller.vehicle.dataset_provider_client.get_coordinates(
                x=request.x,
                y=request.y,
            )

            return device_pb2.GetCoordinatesResponse(lon=lon, lat=lat)

        except Exception as e:
            logger.error(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return device_pb2.GetCoordinatesResponse()

    def ChangeCameraParameters(self, request, context) -> ChangeCameraParametersResponse:
        """
        Update active camera and lens parameters.

        Positive request values update the corresponding field; all of them
        are applied together and resolved once (see
        `CameraParameters.apply_update`), so the result doesn't depend on the
        previously active dataset's values.

        :param request: Camera parameter update request.
        :param context: gRPC context.
        :return: Updated camera parameters.
        """
        try:
            self.camera_parameters.apply_update(
                fov=request.fov,
                focal_length=request.focal_length,
                sensor_width_metric=request.sensor_width_metric,
                sensor_height_metric=request.sensor_height_metric,
                sensor_width_pixels=request.sensor_width_pixels,
                sensor_height_pixels=request.sensor_height_pixels,
            )

            return ChangeCameraParametersResponse(
                fov=self.camera_parameters.fov,
                focal_length=self.camera_parameters.focal_length,
                sensor_width_metric=self.camera_parameters.sensor_width_metric,
                sensor_height_metric=self.camera_parameters.sensor_height_metric,
                sensor_width_pixels=self.camera_parameters.sensor_width_pixels,
                sensor_height_pixels=self.camera_parameters.sensor_height_pixels,
            )

        except Exception as e:
            logger.error(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return ChangeCameraParametersResponse()

    def GetCameraParameters(self, request, context) -> ChangeCameraParametersResponse:
        """
        Return active camera and lens parameters.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Camera parameter response.
        """
        try:
            return ChangeCameraParametersResponse(
                fov=self.camera_parameters.fov,
                focal_length=self.camera_parameters.focal_length,
                sensor_width_metric=self.camera_parameters.sensor_width_metric,
                sensor_height_metric=self.camera_parameters.sensor_height_metric,
                sensor_width_pixels=self.camera_parameters.sensor_width_pixels,
                sensor_height_pixels=self.camera_parameters.sensor_height_pixels,
            )

        except Exception as e:
            logger.error(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return ChangeCameraParametersResponse()


def serve():
    """
    Start the Device gRPC server.

    :return: None. Blocks until the server is terminated.
    """
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=6),
        options=[
            ("grpc.max_send_message_length", 1024 * 1024 * 1024),
            ("grpc.max_receive_message_length", 1024 * 1024 * 1024),
        ],
    )

    device_pb2_grpc.add_DeviceServerServicer_to_server(
        DeviceServerServicer(),
        server,
    )

    server.add_insecure_port(f"[::]:{PortConfig.PORT_DEVICE}")
    server.start()

    logger.info(f"Device gRPC server started on port {PortConfig.PORT_DEVICE}")

    server.wait_for_termination()


if __name__ == "__main__":
    main()
    serve()

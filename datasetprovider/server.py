import argparse
import os
import queue
import threading
from argparse import ArgumentParser
from concurrent import futures
from datetime import datetime
from typing import Iterator

import cv2
import grpc
import numpy as np

from datasetprovider.controller import CAMERA_PARAM_FIELDS, Controller
from datasetprovider.proto import datasetprovider_pb2_grpc
from datasetprovider.proto.datasetprovider_pb2 import (
    AddDatasetProgress,
    AddDatasetRequest,
    ChangeDatasetRequest,
    ChangeImageQualityRequest,
    ConfirmationResponse,
    DatasetBoundsResponse,
    DatasetOptionsResponse,
    Empty,
    GetBlurOptionsResponse,
    GetCoordinatesRequest,
    GetCoordinatesResponse,
    GetDatasetDetailsRequest,
    GetDatasetDetailsResponse,
    GetDatasetInfoResponse,
    GetImageQualityResponse,
    GetImageRequest,
    GetMinimapResponse,
    ImageResponse,
    ParameterOption,
    RemoveDatasetRequest,
    SaveImageRequest,
    SaveImageResponse,
    SetParameterRequest,
    UpdateDatasetRequest,
)
from elements.ports import PortConfig
from elements.utils.logger import Logger
from elements.utils.timer import Timer

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

lock = threading.Lock()
logger = Logger.setup_logger()

controller: Controller | None = None
jpeg_quality = 90


def parse_args() -> argparse.Namespace:
    """
    Parse DatasetProvider server command-line arguments.

    :return: Parsed command-line arguments.
    """
    parser = ArgumentParser(
        description="Run the DatasetProvider gRPC server.",
    )

    parser.add_argument(
        "--template",
        type=str,
        default=None,
        help="Dataset key to load from config/config.yaml at startup. Optional -- falls back to the first configured dataset that loads.",
    )

    parser.add_argument(
        "--minimap-save-scale",
        type=float,
        default=0.1,
        help="Scale factor used when creating or loading minimap images.",
    )

    return parser.parse_args()


def initialize_controller(args: argparse.Namespace) -> Controller:
    """
    Create and initialize the DatasetProvider controller.

    :param args: Parsed command-line arguments.
    :return: Initialized DatasetProvider controller.
    """
    dataset_controller = Controller(
        minimap_save_scale=args.minimap_save_scale,
    )

    # Try the requested template first, then fall back to the other configured
    # datasets so the rest of the system (device/controller) always has an
    # active dataset to work with.
    try:
        candidates = dataset_controller.get_dataset_options()
    except Exception as e:
        logger.error(f"Failed to read dataset options from config: {e}", exc_info=True)
        candidates = []

    if args.template:
        candidates = [args.template] + [c for c in candidates if c != args.template]
    elif candidates:
        logger.info("No --template given, falling back to the first dataset in config/config.yaml that loads.")

    for candidate in candidates:
        try:
            dataset_controller.load_dataset(dataset=candidate)
            logger.info(f"Controller initialized with dataset/template: {candidate}")
            break
        except Exception as e:
            logger.error(f"Failed to load dataset/template '{candidate}': {e}", exc_info=True)
    else:
        if candidates:
            logger.warning("No dataset could be loaded at startup. Starting with no active dataset; add or select one in the client.")
        else:
            logger.info("No datasets configured in config/config.yaml. Starting with no active dataset; add one in the client.")

    return dataset_controller


def _ensure_dataset_ready(context: grpc.ServicerContext) -> bool:
    """Sets a FAILED_PRECONDITION error on `context` and returns False if no dataset is active."""
    if controller is None:
        context.set_details("Controller is not initialized.")
        context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
        return False

    if controller.dataset_loader is None:
        context.set_details("No dataset is active. Add or select one first.")
        context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
        return False

    return True


class DatasetProviderServicer(datasetprovider_pb2_grpc.DatasetProviderServerServicer):
    """
    gRPC servicer for the DatasetProvider component.

    The servicer exposes dataset images, minimaps, dataset metadata, coordinate
    conversion, image quality settings, blur settings, and image saving. It uses
    the module-level `controller` instance as the active DatasetProvider backend.

    Access to dataset operations is guarded by a shared lock because dataset
    loading and image cropping should not run concurrently with dataset changes.
    """

    def __init__(self) -> None:
        """Initialize the DatasetProvider servicer and background save worker."""
        super().__init__()

        self.logger = Logger.setup_logger()
        self.logger.info("DatasetProviderServicer initialized")

        self.last_image = None
        self.last_processed_image = None
        self.last_processed_image_buffer: bytes | None = None

        self.save_image_output_dir = "images"
        self.save_image_lock = threading.Lock()

        self.save_queue: queue.Queue = queue.Queue(maxsize=10)
        self.save_worker_thread = threading.Thread(
            target=self._save_images_worker_loop,
            daemon=True,
        )
        self.save_worker_thread.start()

    def _save_images_worker_loop(self) -> None:
        """Run for the servicer's lifetime, saving images queued by `save_image` so gRPC calls don't block on disk IO."""
        while True:
            task = self.save_queue.get()

            try:
                image, processed_image, image_path, processed_path = task

                cv2.imwrite(
                    image_path,
                    cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
                )

                cv2.imwrite(
                    processed_path,
                    cv2.cvtColor(processed_image, cv2.COLOR_RGB2BGR),
                )

                self.logger.info(
                    f"Saved images: {image_path}, {processed_path}",
                )

            except Exception:
                self.logger.exception(
                    "Failed to save queued DatasetProvider images.",
                    exc_info=True,
                )

            finally:
                self.save_queue.task_done()

    def _enqueue_save_images(
            self,
            image: np.ndarray,
            processed_image: np.ndarray,
            image_path: str,
            processed_path: str,
    ) -> bool:
        """
        Queue a raw/processed image pair for asynchronous saving.

        :param image: Raw image array.
        :param processed_image: Processed image array.
        :param image_path: Output path for the raw image.
        :param processed_path: Output path for the processed image.
        :return: True when the task was queued, otherwise False.
        """
        try:
            self.save_queue.put_nowait(
                (
                    image,
                    processed_image,
                    image_path,
                    processed_path,
                )
            )
            return True

        except queue.Full:
            self.logger.warning(
                "Save image queue is full. Dropping save request.",
            )
            return False

    def save_image(self, folder_name: str) -> tuple[str, str]:
        """
        Queue the latest raw and processed images for saving.

        The method copies the latest images under a lock and then queues the disk
        write outside the lock.

        :param folder_name: Subfolder under `self.save_image_output_dir`.
        :return: Tuple containing raw and processed image paths. Empty strings
            are returned when no image is available or the queue is full.
        """
        try:
            with self.save_image_lock:
                if self.last_image is None or self.last_processed_image is None:
                    self.logger.warning(
                        "Cannot save image because no image is available yet.",
                    )
                    return "", ""

                image_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")

                output_dir = os.path.join(
                    self.save_image_output_dir,
                    folder_name,
                )

                os.makedirs(output_dir, exist_ok=True)

                image_path = os.path.join(
                    output_dir,
                    f"{image_name}.png",
                )

                processed_path = os.path.join(
                    output_dir,
                    f"{image_name}_processed.png",
                )

                image_copy = self.last_image.copy()
                processed_copy = self.last_processed_image.copy()

            queued = self._enqueue_save_images(
                image=image_copy,
                processed_image=processed_copy,
                image_path=image_path,
                processed_path=processed_path,
            )

            if not queued:
                return "", ""

            return image_path, processed_path

        except Exception:
            self.logger.exception("Failed to queue image save.", exc_info=True)
            return "", ""

    def GetImageQuality(self, request: Empty, context: grpc.ServicerContext) -> GetImageQualityResponse:
        """
        Return the JPEG quality used for encoded image responses.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Image quality response.
        """
        try:
            global jpeg_quality
            return GetImageQualityResponse(quality=jpeg_quality)

        except Exception as e:
            self.logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return GetImageQualityResponse()

    def ChangeImageQuality(self, request: ChangeImageQualityRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Update the JPEG quality used for encoded image responses.

        :param request: Request containing the new quality value.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        try:
            global jpeg_quality
            jpeg_quality = int(request.quality)
            return ConfirmationResponse(status=200)

        except Exception as e:
            self.logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return ConfirmationResponse(status=500)

    def GetMinimap(self, request: Empty, context: grpc.ServicerContext) -> GetMinimapResponse:
        """
        Return the active dataset minimap and dataset bounds.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Encoded minimap image and dataset bounds.
        """
        with lock:
            try:
                global jpeg_quality

                if not _ensure_dataset_ready(context):
                    return GetMinimapResponse()

                minimap, bound_x, bound_y = controller.get_minimap()

                if minimap is None:
                    context.set_details("No minimap available.")
                    context.set_code(grpc.StatusCode.NOT_FOUND)
                    return GetMinimapResponse()

                _, buffer = cv2.imencode(
                    ".jpg",
                    cv2.cvtColor(minimap, cv2.COLOR_RGB2BGR),
                    [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
                )

                return GetMinimapResponse(
                    image_data=buffer.tobytes(),
                    bound_x=bound_x,
                    bound_y=bound_y,
                )

            except Exception as e:
                self.logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetMinimapResponse()

    def GetDatasetInfo(self, request: Empty, context: grpc.ServicerContext) -> GetDatasetInfoResponse:
        """
        Return metadata and camera parameters for the active dataset.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Dataset metadata response.
        """
        with lock:
            try:
                if not _ensure_dataset_ready(context):
                    return GetDatasetInfoResponse()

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

                return GetDatasetInfoResponse(
                    name=dataset_name,
                    creator=dataset_creator,
                    fov=fov,
                    focal_length=focal_length,
                    sensor_width_metric=sensor_width_metric,
                    sensor_width_pixels=sensor_width_pixels,
                    sensor_height_metric=sensor_height_metric,
                    sensor_height_pixels=sensor_height_pixels,
                    height=height,
                    meters_per_pixel_x=meters_per_pixel_x,
                    meters_per_pixel_y=meters_per_pixel_y,
                )

            except Exception as e:
                self.logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetDatasetInfoResponse()

    def GetDatasetOptions(self, request: Empty, context: grpc.ServicerContext) -> DatasetOptionsResponse:
        """
        Return all configured dataset keys and the active one.

        The currently active dataset is moved to the front of the returned list
        and returned in `active` (empty when none is active).

        :param request: Empty request.
        :param context: gRPC context.
        :return: Dataset options response.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return DatasetOptionsResponse()

                templates = controller.get_dataset_options()

                active_dataset = ""
                if controller.config is not None:
                    active_dataset = controller.config.dataset.config_name
                    if active_dataset in templates:
                        templates.remove(active_dataset)
                        templates.insert(0, active_dataset)

                return DatasetOptionsResponse(templates=templates, active=active_dataset)

            except Exception as e:
                self.logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return DatasetOptionsResponse()

    def AddDataset(self, request: AddDatasetRequest, context: grpc.ServicerContext) -> Iterator[AddDatasetProgress]:
        """Register a new dataset, streaming build/verification progress."""
        # Not wrapped in the module-level `lock` -- building can take a long time and would
        # block every other RPC; Controller.add_dataset takes its own narrower lock instead.
        if controller is None:
            yield AddDatasetProgress(done=True, success=False, error_message="Controller is not initialized.")
            return

        # Fires when the RPC ends for any reason, including the client
        # cancelling it, which then aborts the build and rolls it back.
        cancel_event = threading.Event()
        context.add_callback(cancel_event.set)

        try:
            camera_params = {field: getattr(request, field) for field in CAMERA_PARAM_FIELDS if request.HasField(field)}
            for item in controller.add_dataset(
                key=request.key,
                path=request.path,
                creator=request.creator,
                data_type=request.data_type,
                camera_params=camera_params,
                cancel_event=cancel_event,
            ):
                yield AddDatasetProgress(
                    stage=item["stage"],
                    current=item["current"],
                    total=item["total"],
                    done=item["done"],
                    success=True,
                    image_count=item.get("image_count", 0),
                    bound_width=item.get("bound_width", 0),
                    bound_height=item.get("bound_height", 0),
                )

        except Exception as e:
            self.logger.exception(e, exc_info=True)
            yield AddDatasetProgress(done=True, success=False, error_message=str(e))

    def UpdateDataset(self, request: UpdateDatasetRequest, context: grpc.ServicerContext) -> Iterator[AddDatasetProgress]:
        """Edit (and optionally rename) a dataset's config entry, streaming build progress if it needs a rebuild."""
        if controller is None:
            yield AddDatasetProgress(done=True, success=False, error_message="Controller is not initialized.")
            return

        cancel_event = threading.Event()
        context.add_callback(cancel_event.set)

        try:
            camera_params = {field: getattr(request, field) for field in CAMERA_PARAM_FIELDS if request.HasField(field)}
            for item in controller.update_dataset(
                key=request.key,
                path=request.path,
                creator=request.creator,
                data_type=request.data_type,
                camera_params=camera_params,
                new_key=request.new_key,
                cancel_event=cancel_event,
            ):
                yield AddDatasetProgress(
                    stage=item["stage"],
                    current=item["current"],
                    total=item["total"],
                    done=item["done"],
                    success=True,
                    image_count=item.get("image_count", 0),
                    bound_width=item.get("bound_width", 0),
                    bound_height=item.get("bound_height", 0),
                )

        except Exception as e:
            self.logger.exception(e, exc_info=True)
            yield AddDatasetProgress(done=True, success=False, error_message=str(e))

    def RemoveDataset(self, request: RemoveDatasetRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """Remove a dataset's config entry (source/cache files are left on disk)."""
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return ConfirmationResponse(status=500)

                controller.remove_dataset(key=request.key)
                return ConfirmationResponse(status=200)

            except Exception as e:
                self.logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def GetDatasetDetails(self, request: GetDatasetDetailsRequest, context: grpc.ServicerContext) -> GetDatasetDetailsResponse:
        """Return a dataset's config entry without loading it or touching the currently active dataset."""
        try:
            if controller is None:
                context.set_details("Controller is not initialized.")
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                return GetDatasetDetailsResponse()

            details = controller.get_dataset_details(key=request.key)
            return GetDatasetDetailsResponse(
                path=details["path"],
                creator=details["creator"],
                data_type=details["data_type"],
                **details["camera_params"],
            )

        except Exception as e:
            self.logger.exception(e, exc_info=True)
            context.set_details(str(e))
            context.set_code(grpc.StatusCode.INTERNAL)
            return GetDatasetDetailsResponse()

    def GetDatasetBounds(self, request: Empty, context: grpc.ServicerContext) -> DatasetBoundsResponse:
        """
        Return active dataset dimensions.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Dataset bounds response.
        """
        with lock:
            try:
                if not _ensure_dataset_ready(context):
                    return DatasetBoundsResponse()

                _, bound_x, bound_y = controller.get_minimap()

                return DatasetBoundsResponse(
                    width=bound_x,
                    height=bound_y,
                )

            except Exception as e:
                self.logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return DatasetBoundsResponse()

    def SaveImage(self, request: SaveImageRequest, context: grpc.ServicerContext) -> SaveImageResponse:
        """
        Queue the most recent raw and processed images for saving.

        :param request: Request containing the target folder name.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return ConfirmationResponse(status=500)

                image_path, processed_path = self.save_image(
                    folder_name=request.folder_name,
                )

                if not image_path or not processed_path:
                    context.set_details(
                        "Image save request was not queued. "
                        "The queue may be full or no image is available yet.",
                    )
                    context.set_code(grpc.StatusCode.RESOURCE_EXHAUSTED)
                    return SaveImageResponse()

                return SaveImageResponse(image_path=image_path, processed_image_path=processed_path)

            except Exception as e:
                self.logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse()

    def GetBlurOptions(self, request: Empty, context: grpc.ServicerContext) -> GetBlurOptionsResponse:
        """
        Return every configured blur effect's range and current value.

        Backed by `Controller.blur_config` (loaded from `config/config.yaml`'s
        `blurs:` section) -- adding a new `BaseBlur` subclass there is enough
        for it to show up here with no other server-side change.

        :param request: Empty request.
        :param context: gRPC context.
        :return: Blur options, one `ParameterOption` per configured blur.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return GetBlurOptionsResponse()

                options = [ParameterOption(**option) for option in controller.get_blur_options()]
                return GetBlurOptionsResponse(options=options)

            except Exception as e:
                self.logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetBlurOptionsResponse()

    def SetBlurParameter(self, request: SetParameterRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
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
                    return ConfirmationResponse(status=500)

                controller.set_blur_parameter(key=request.key, value=float(request.value))
                return ConfirmationResponse(status=200)

            except KeyError as e:
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                return ConfirmationResponse(status=400)

            except Exception as e:
                self.logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)

    def GetImageBytes(self, request: GetImageRequest, context: grpc.ServicerContext) -> ImageResponse:
        """
        Return the current cropped and processed dataset image.

        The requested viewport is cropped around the current drone position,
        processed with enabled blur effects, optionally resized, encoded as JPEG,
        and returned as bytes.

        :param request: Image request containing position, viewport, resize, and
            velocity information.
        :param context: gRPC context.
        :return: Encoded image response.
        """
        with lock:
            try:
                global jpeg_quality

                if not _ensure_dataset_ready(context):
                    return ImageResponse()

                pixel_width = request.x_end - request.x_start
                pixel_height = request.y_end - request.y_start

                image = controller.get_image(
                    current_x=request.current_x,
                    current_y=request.current_y,
                    pixel_width=pixel_width,
                    pixel_height=pixel_height,
                )

                if image is None or image.size == 0:
                    context.set_details("No raw image available.")
                    context.set_code(grpc.StatusCode.NOT_FOUND)
                    return ImageResponse()

                processed_image = controller.get_processed_image(
                    image=image,
                    current_x=request.current_x,
                    current_y=request.current_y,
                    pixel_width=pixel_width,
                    pixel_height=pixel_height,
                    velocity_x=request.velocity_x,
                    velocity_y=request.velocity_y,
                    velocity_z=request.velocity_z,
                )

                if processed_image is None or processed_image.size == 0:
                    if self.last_processed_image_buffer is not None:
                        return ImageResponse(
                            image_data=self.last_processed_image_buffer,
                        )

                    context.set_details("No processed image available.")
                    context.set_code(grpc.StatusCode.NOT_FOUND)
                    return ImageResponse()

                # The actual crop taken from the dataset rarely has exactly
                # `sensor_width/height_pixels` worth of pixels in it -- when
                # zoomed in close, the ground area the virtual camera covers
                # can correspond to far fewer dataset pixels than the sensor's
                # own resolution. A real camera always outputs at its native
                # sensor resolution regardless of how much ground area that
                # covers, so normalize to it here before anything downstream
                # (blur was already applied above; what's left is composing
                # the display-resolution image and, for inference, whatever
                # Controller forwards to Analyzer) sees a crop whose pixel
                # dimensions silently vary with zoom level.
                sensor_width, sensor_height = int(request.pixel_width), int(request.pixel_height)
                if sensor_width > 0 and sensor_height > 0:
                    h, w = processed_image.shape[:2]
                    if (w, h) != (sensor_width, sensor_height):
                        processed_image = cv2.resize(
                            processed_image,
                            (sensor_width, sensor_height),
                            interpolation=(
                                cv2.INTER_AREA
                                if sensor_width < w or sensor_height < h
                                else cv2.INTER_LINEAR
                            ),
                        )

                with self.save_image_lock:
                    self.last_image = cv2.resize(image, (request.pixel_width, request.pixel_height))
                    self.last_processed_image = processed_image

                h, w = processed_image.shape[:2]

                target_max_dim = max(
                    int(request.resize_width),
                    int(request.resize_height),
                )

                if target_max_dim > 0:
                    scale = target_max_dim / max(w, h)

                    new_w = max(1, int(round(w * scale)))
                    new_h = max(1, int(round(h * scale)))

                    resized_processed_image = cv2.resize(
                        processed_image,
                        (new_w, new_h),
                        interpolation=(
                            cv2.INTER_AREA
                            if scale < 1
                            else cv2.INTER_LINEAR
                        ),
                    )
                else:
                    resized_processed_image = processed_image

                _, buffer = cv2.imencode(
                    ".jpg",
                    cv2.cvtColor(resized_processed_image, cv2.COLOR_RGB2BGR),
                    [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality],
                )

                self.last_processed_image_buffer = buffer.tobytes()

                return ImageResponse(
                    image_data=self.last_processed_image_buffer,
                )

            except Exception as e:
                self.logger.exception(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ImageResponse()

    def GetCoordinates(self, request: GetCoordinatesRequest, context: grpc.ServicerContext) -> GetCoordinatesResponse:
        """
        Convert dataset pixel coordinates to display coordinates.

        For GeoTIFF datasets this returns longitude/latitude strings. For image
        datasets this returns the original pixel coordinates as strings.

        :param request: Coordinate request containing X and Y pixel coordinates.
        :param context: gRPC context.
        :return: Coordinate response.
        """
        with lock:
            try:
                if not _ensure_dataset_ready(context):
                    return GetCoordinatesResponse()

                lon, lat = controller.get_coordinates(
                    x=request.x,
                    y=request.y,
                )

                return GetCoordinatesResponse(
                    lon=lon,
                    lat=lat,
                )

            except Exception as e:
                self.logger.error(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return GetCoordinatesResponse()

    def ChangeDataset(self, request: ChangeDatasetRequest, context: grpc.ServicerContext) -> ConfirmationResponse:
        """
        Load a different dataset.

        :param request: Request containing the dataset key.
        :param context: gRPC context.
        :return: Confirmation response.
        """
        with lock:
            try:
                if controller is None:
                    context.set_details("Controller is not initialized.")
                    context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                    return ConfirmationResponse(status=500)

                controller.load_dataset(dataset=request.dataset)

                return ConfirmationResponse(status=200)

            except Exception as e:
                self.logger.error(e, exc_info=True)
                context.set_details(str(e))
                context.set_code(grpc.StatusCode.INTERNAL)
                return ConfirmationResponse(status=500)


def serve() -> None:
    """
    Start the DatasetProvider gRPC server.

    :return: None. Blocks until the server is terminated.
    """
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=4),
        options=[
            ("grpc.max_send_message_length", 1024 * 1024 * 1024),
            ("grpc.max_receive_message_length", 1024 * 1024 * 1024),
        ],
    )

    datasetprovider_pb2_grpc.add_DatasetProviderServerServicer_to_server(
        DatasetProviderServicer(),
        server,
    )

    server.add_insecure_port(f"[::]:{PortConfig.PORT_DATASET_PROVIDER}")
    server.start()

    logger.info(
        f"DatasetProvider gRPC server started on port "
        f"{PortConfig.PORT_DATASET_PROVIDER}",
    )

    server.wait_for_termination()


def main() -> None:
    """
    Initialize the DatasetProvider controller and start the gRPC server.

    :return: None.
    """
    global controller

    args = parse_args()
    controller = initialize_controller(args)

    serve()


if __name__ == "__main__":
    main()

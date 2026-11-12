import argparse
import atexit
import os
import socket
import subprocess
import sys
from copy import deepcopy

import torch
from torchvision.utils import draw_segmentation_masks

from elements.image_io import encode_image, load_image_numpy
from elements.shared_frame import resolve_image

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyzer"))  # Necessary for relative import in generated protobuf files

import time
from pathlib import Path
from typing import IO, Iterable

import cv2
import imagecodecs
import grpc
import numpy as np

from analyzer.proto.analyzer_pb2 import (
    GetParameterRequest,
    Empty,
    PredictRequest,
    PredictResponse,
    SetModelRequest,
    SetParameterRequest,
)
from analyzer.proto.analyzer_pb2_grpc import AnalyzerServerStub
from elements.ports import PortConfig

REPO_ROOT = Path(__file__).resolve().parent
ANALYZER_DIR = REPO_ROOT / "analyzer"
DEFAULT_ANALYZER_ADDRESS = f"127.0.0.1:{PortConfig.PORT_ANALYZER}"

SUPPORTED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
    ".jxl",
    ".avif",
}


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    :return: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description="Run Analyzer inference on a folder of images.", )

    parser.add_argument(
        "--input-folder",
        required=True,
        type=Path,
        help="Folder containing input images, or a path to a single image file.",
    )
    parser.add_argument(
        "--output-folder",
        required=True,
        type=Path,
        help="Folder where analyzed images will be saved.",
    )
    parser.add_argument(
        "--analyzer-address",
        default=DEFAULT_ANALYZER_ADDRESS,
        help="Analyzer gRPC address.",
    )
    parser.add_argument(
        "--no-auto-start-analyzer",
        action="store_true",
        help=("Don't automatically start a local Analyzer process. Requires an "
              "Analyzer already running and reachable at --analyzer-address "
              "(the previous default behavior)."),
    )
    parser.add_argument(
        "--analyzer-startup-timeout",
        type=float,
        default=60.0,
        help="Seconds to wait for an auto-started Analyzer to finish loading its model.",
    )
    parser.add_argument(
        "--model",
        default="ALVQ-Plants-CUDA",
        help="Optional Analyzer model key to activate before processing.",
    )
    parser.add_argument(
        "--param",
        action="append",
        default=["threshold=0.07", "hue_range_begin=0.1", "hue_range_end=1.00", "min_area=500"],
        help=("Analyzer runtime parameter in key=value format. "
              "Can be passed multiple times."),
    )
    parser.add_argument(
        "--box-threshold",
        type=float,
        default=0.25,
        help="Box threshold used when the Analyzer PredictRequest supports it.",
    )
    parser.add_argument(
        "--resize-width",
        type=int,
        default=None,
        help=("Optional width to resize each image to before sending it to the "
              "Analyzer. Must be passed together with --resize-height. Results "
              "(segmentation masks and detection boxes) are scaled back to the "
              "original image size before saving."),
    )
    parser.add_argument(
        "--resize-height",
        type=int,
        default=None,
        help="Optional height to resize each image to before sending it to the Analyzer. Must be passed together with --resize-width.",
    )
    parser.add_argument(
        "--extensions",
        nargs="*",
        default=[".jpg", ".png", ".avif"],
        help="Image extensions to process.",
    )
    parser.add_argument(
        "--save-original-on-empty",
        action="store_true",
        help=("Save the original image if Analyzer returns an empty prediction "
              "response."),
    )
    parser.add_argument(
        "--draw-confidence",
        action="store_true",
        help="Draw confidence text for object detection results.",
    )
    parser.add_argument(
        "--connect-timeout",
        type=float,
        default=10.0,
        help="Seconds to wait for Analyzer connection.",
    )

    parser.add_argument(
        "--filter-segmentation",
        action="store_true",
        help="Whether to use the models output mask as a hard filter.",
    )

    parser.add_argument(
        "--invert-segmentation",
        action="store_true",
        help="Whether to invert the models output mask.",
    )

    return parser.parse_args()


def create_analyzer_stub(
    address: str,
    connect_timeout: float,
) -> AnalyzerServerStub:
    """
    Create and validate an Analyzer gRPC stub.

    :param address: Analyzer address.
    :param connect_timeout: Connection timeout in seconds.
    :return: Analyzer server stub.
    :raises TimeoutError: If the Analyzer server is unreachable.
    """
    channel = grpc.insecure_channel(
        address,
        options=[
            ("grpc.max_send_message_length", 1024 * 1024 * 1024),
            ("grpc.max_receive_message_length", 1024 * 1024 * 1024),
        ],
    )

    try:
        grpc.channel_ready_future(channel).result(timeout=connect_timeout)
    except grpc.FutureTimeoutError as exc:
        raise TimeoutError(f"Could not connect to Analyzer at {address}. "
                           "Make sure the Analyzer server is running.") from exc

    return AnalyzerServerStub(channel)


def _port_is_open(host: str, port: int, timeout: float = 0.5) -> bool:
    """
    Check whether something is already listening on `host:port`.

    :param host: Target host.
    :param port: Target port.
    :param timeout: Connection attempt timeout in seconds.
    :return: True if a connection could be established.
    """
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def start_analyzer_process(model: str, startup_timeout: float) -> tuple[subprocess.Popen, IO]:
    """
    Start a local Analyzer server process and wait until it's ready.

    This makes the script standalone: it no longer requires the user to start
    `analyzer/server.py` in a separate terminal first. Analyzer's own model
    loading finishes before it opens its gRPC port (see `analyzer/server.py`),
    so waiting for the port is a reliable readiness signal -- and, mirroring
    `start_simulator.sh`/`.ps1`, this fails loudly with the process's own
    captured output instead of a bare connection-timeout error if the model
    fails to load (for example a missing `weights_file` path).

    :param model: Model key to pass to the Analyzer process, for its startup
        log line (the active model is actually set afterward over gRPC).
    :param startup_timeout: Seconds to wait for the Analyzer port to open.
    :return: Tuple of the running Analyzer `Popen` process and its open log file.
    :raises RuntimeError: If the Analyzer process exits, or never opens its
        port, within `startup_timeout`.
    """
    log_path = REPO_ROOT / "logs" / "image_analysis_analyzer.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w")

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "PYTHONUNBUFFERED": "1"}

    process = subprocess.Popen(
        [sys.executable, "server.py", "--model", model],
        cwd=str(ANALYZER_DIR),
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
    )

    print(f"[INFO] Starting local Analyzer process (pid {process.pid}); logging to {log_path}")
    atexit.register(_stop_analyzer_process, process, log_file)

    deadline = time.time() + startup_timeout
    while time.time() < deadline:
        if process.poll() is not None:
            log_file.close()
            raise RuntimeError(f"Analyzer process exited during startup (code {process.returncode}). "
                               f"See {log_path} for details.")

        if _port_is_open("127.0.0.1", PortConfig.PORT_ANALYZER):
            return process, log_file

        time.sleep(0.5)

    _stop_analyzer_process(process, log_file)
    raise RuntimeError(f"Analyzer did not open its port within {startup_timeout}s. "
                       f"See {log_path} for details, or pass --analyzer-startup-timeout to wait longer.")


def _stop_analyzer_process(process: subprocess.Popen, log_file: IO) -> None:
    """
    Stop an Analyzer process this script started, and close its log file.

    Safe to call more than once (for example once explicitly at the end of
    `main()`, and once again from the `atexit` safety net on interruption).

    :param process: Analyzer process to stop.
    :param log_file: Open log file handle to close.
    :return: None.
    """
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()

    if not log_file.closed:
        log_file.close()


def normalize_extensions(extensions: Iterable[str]) -> set[str]:
    """
    Normalize file extensions to lowercase dot-prefixed values.

    :param extensions: Extension strings.
    :return: Normalized extension set.
    """
    normalized = set()

    for extension in extensions:
        extension = extension.strip().lower()
        if not extension:
            continue
        if not extension.startswith("."):
            extension = f".{extension}"
        normalized.add(extension)

    return normalized


def collect_image_paths(
    input_folder: Path,
    extensions: set[str],
) -> list[Path]:
    """
    Recursively collect image paths from the input folder.

    :param input_folder: Root input folder.
    :param extensions: Supported extensions.
    :return: Sorted list of image paths.
    """
    return sorted(path for path in input_folder.rglob("*") if path.is_file() and path.suffix.lower() in extensions)


def parse_param_assignment(raw_param: str) -> tuple[str, str]:
    """
    Parse a key=value parameter assignment.

    :param raw_param: Raw parameter string.
    :return: Tuple of key and value.
    :raises ValueError: If the parameter is not in key=value format.
    """
    if "=" not in raw_param:
        raise ValueError(f"Invalid --param value '{raw_param}'. Expected key=value.", )

    key, value = raw_param.split("=", 1)
    key = key.strip()
    value = value.strip()

    if not key:
        raise ValueError(f"Invalid --param value '{raw_param}'. Parameter key is empty.", )

    return key, value


def set_model_if_requested(
    stub: AnalyzerServerStub,
    model: str | None,
) -> list[str]:
    """
    Switch Analyzer model when requested.

    :param stub: Analyzer gRPC stub.
    :param model: Optional model key.
    :return: Names of the active model's runtime parameters.
    """
    if not model:
        return [option.parameter for option in stub.GetParameterOptions(Empty()).options]

    response = stub.SetModel(SetModelRequest(model=model))

    print(f"[INFO] Activated Analyzer model '{model}' "
          f"with model_type='{response.model_type}'.")
    return [option.parameter for option in response.options]


MASK_PARAMETERS = {"filter_segmentation", "invert_segmentation"}


def output_is_mask(parameter_names: Iterable[str]) -> bool:
    """
    Whether the active model's segmentation output is a mask to draw over the
    photo, rather than a finished image (e.g. the per-plant stats model, which
    returns the photo with outlines and labels already drawn on it).

    Same rule as the client's live view (`Controller.get_params`): mask models
    are the ones exposing `filter_segmentation`/`invert_segmentation`.
    """
    return any(name in MASK_PARAMETERS for name in parameter_names)


def set_parameters(
    stub: AnalyzerServerStub,
    params: list[str],
) -> None:
    """
    Set Analyzer runtime parameters.

    :param stub: Analyzer gRPC stub.
    :param params: List of key=value strings.
    :return: None.
    """
    for raw_param in params:
        key, value = parse_param_assignment(raw_param)

        response = stub.SetParameter(SetParameterRequest(
            key=key,
            value=value,
        ))

        if response.status != 200:
            print(f"[WARN] Analyzer returned status={response.status} "
                  f"while setting parameter '{key}'.")
        else:
            print(f"[INFO] Set Analyzer parameter {key}={value}")


def model_mask_flags(
    stub: AnalyzerServerStub,
    parameter_names: Iterable[str],
    filter_flag: bool,
    invert_flag: bool,
) -> tuple[bool, bool]:
    """
    `(filter_segmentation, invert_segmentation)` to draw a mask model's output with.

    Read from the active model's own parameters, like the client's live view
    does, so a batch run looks the same as flying with that model: mask
    models default to `invert_segmentation: 1`, which this script used to
    ignore (it only looked at its own `--invert-segmentation` flag), drawing
    their output the wrong way round. The command-line flags still switch an
    option on; `--param invert_segmentation=0` switches it off.

    :param stub: Analyzer gRPC stub, with the model and `--param`s already set.
    :param parameter_names: Parameter names of the active model.
    :param filter_flag: `--filter-segmentation` given.
    :param invert_flag: `--invert-segmentation` given.
    :return: `(filter_segmentation, invert_segmentation)`.
    """
    names = set(parameter_names)

    def model_value(key: str) -> bool:
        if key not in names:
            return False
        try:
            return float(stub.GetParameter(GetParameterRequest(key=key)).value) == 1
        except (grpc.RpcError, ValueError):
            return False

    return (filter_flag or model_value("filter_segmentation"),
            invert_flag or model_value("invert_segmentation"))


def ensure_parent(path: Path) -> None:
    """
    Ensure the parent folder for a path exists.

    :param path: File path.
    :return: None.
    """
    path.parent.mkdir(parents=True, exist_ok=True)


def save_image(path: Path, image: np.ndarray) -> None:
    """
    Save an image to disk.

    :param path: Output image path.
    :param image: Image array, RGB order (converted to BGR before writing since `cv2.imwrite` expects that).
    :raises RuntimeError: If OpenCV fails to save the image.
    """
    ensure_parent(path)

    try:
        ok = cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    except cv2.error:
        ok = False
    if not ok:
        # OpenCV has no writer for some formats (e.g. JPEG XL); imagecodecs does.
        try:
            imagecodecs.imwrite(str(path), image)
        except Exception as error:
            raise RuntimeError(f"Failed to save image to {path}: {error}") from error


def set_optional_predict_fields(
    request: PredictRequest,
    box_threshold: float,
) -> None:
    """
    Set optional PredictRequest fields when they exist in the generated proto.

    This keeps the script compatible with slightly different PredictRequest
    definitions.

    :param request: Prediction request.
    :param box_threshold: Detection threshold.
    :return: None.
    """
    fields = request.DESCRIPTOR.fields_by_name

    if "box_threshold" in fields:
        request.box_threshold = float(box_threshold)


def draw_detection_result(
    original_image: np.ndarray,
    response: PredictResponse,
    draw_confidence: bool = False,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> np.ndarray:
    """
    Draw object detection predictions on the original image.

    :param original_image: Original OpenCV BGR image.
    :param response: Analyzer PredictResponse.
    :param draw_confidence: Whether to draw confidence text.
    :param scale_x: Factor to scale predicted X coordinates by, for example
        when the image sent to the Analyzer was resized before inference and
        boxes need to be mapped back to the original image's coordinate space.
    :param scale_y: Factor to scale predicted Y coordinates by.
    :return: Image with detections drawn.
    """
    output = np.ascontiguousarray(original_image.copy())
    height, width = output.shape[:2]

    for prediction in response.detection.predictions:
        x1 = int(round(prediction.x1 * scale_x))
        y1 = int(round(prediction.y1 * scale_y))
        x2 = int(round(prediction.x2 * scale_x))
        y2 = int(round(prediction.y2 * scale_y))

        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        color = (0, 255, 0)

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            thickness=2,
        )

        label = prediction.class_name or "object"

        if draw_confidence:
            label = f"{label} {prediction.confidence:.2f}"

        cv2.putText(
            output,
            label,
            (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            thickness=2,
        )

    return output


def draw_segmentation_result(
    image_np: np.ndarray,
    image_mask: np.ndarray,
    is_mask: bool,
    filter_segmentation: bool,
    invert_segmentation: bool,
) -> np.ndarray:
    """
    Apply or return a segmentation result.

    :param image_np: Original RGB image.
    :param image_mask: Segmentation mask image.
    :param is_mask: Whether to overlay a mask on the original image.
    :param filter_segmentation: Whether to use the mask as a hard filter.
    :param invert_segmentation: Whether to invert the mask.
    :return: Visualized segmentation image.
    """
    if not is_mask:
        return image_mask

    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1)

    mask_tensor = torch.from_numpy(image_mask)
    if mask_tensor.ndim == 3:
        mask_tensor = mask_tensor.any(dim=2)

    if invert_segmentation:
        mask_tensor = ~mask_tensor.bool()
    else:
        mask_tensor = mask_tensor.bool()

    alpha = 1.0 if filter_segmentation else 0.6
    color = (0, 0, 0)

    result = draw_segmentation_masks(
        image=image_tensor,
        masks=mask_tensor,
        alpha=alpha,
        colors=color,
    )

    return result.permute(1, 2, 0).numpy()


def response_to_output_image(
    original_image: np.ndarray,
    response: PredictResponse,
    save_original_on_empty: bool,
    draw_confidence: bool,
    filter_segmentation: bool,
    invert_segmentation: bool,
    model_width: int,
    model_height: int,
    is_mask: bool = True,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """
    Convert an Analyzer PredictResponse to output images, at the original
    image's size.

    Segmentation responses are decoded from `response.segmentation.image_data`
    and resized from the model's input size back to the original image size
    before being drawn on top of it. Detection responses are drawn onto the
    original image, with box coordinates scaled from the model's input size
    back to the original image size.

    :param original_image: Original, full-resolution OpenCV BGR image.
    :param response: Analyzer PredictResponse.
    :param save_original_on_empty: Whether to return original image on empty response.
    :param draw_confidence: Whether to draw confidence for detections.
    :param filter_segmentation: out the models output from the original image as the result.
    :param invert_segmentation: Invert the models output mask.
    :param model_width: Width of the image actually sent to the Analyzer
        (equal to the original width unless resizing was requested).
    :param model_height: Height of the image actually sent to the Analyzer
        (equal to the original height unless resizing was requested).
    :param is_mask: Whether a segmentation result is a mask to draw over the
        original image (see `output_is_mask`), or already the finished image.
    :return: `(cvat_mask_image, output_image)`, either of which may be `None`.
        `cvat_mask_image` is only produced for segmentation results; `output_image`
        is `None` when there is no result to save.
    """
    original_height, original_width = original_image.shape[:2]

    if response.segmentation.ByteSize() > 0:
        segmentation_image = resolve_image(response.segmentation)

        if segmentation_image is not None:
            segmentation_image = cv2.resize(segmentation_image, (original_width, original_height))

            # Save segmentation masks
            segmentation_image_cvat = deepcopy(segmentation_image)
            # Find pixels where any of the 3 channels is non-zero
            mask = np.any(segmentation_image_cvat > 0, axis=2)

            # Make those pixels white
            segmentation_image_cvat[mask] = [255, 255, 255]

            # Draw on top of original image to save
            segmentation_image = draw_segmentation_result(image_np=original_image, image_mask=segmentation_image, is_mask=is_mask, invert_segmentation=invert_segmentation, filter_segmentation=filter_segmentation)
            return segmentation_image_cvat, segmentation_image

        if save_original_on_empty:
            return None, original_image

        return None, None

    if response.detection.ByteSize() > 0:
        if original_image is None:
            return None, None

        return None, draw_detection_result(
            original_image=original_image,
            response=response,
            draw_confidence=draw_confidence,
            scale_x=original_width / model_width,
            scale_y=original_height / model_height,
        )

    if save_original_on_empty:
        return None, original_image

    return None, None


def analyze_image(
    stub: AnalyzerServerStub,
    input_path: Path,
    output_path: Path,
    box_threshold: float,
    save_original_on_empty: bool,
    draw_confidence: bool,
    filter_segmentation: bool,
    invert_segmentation: bool,
    resize_width: int | None = None,
    resize_height: int | None = None,
    is_mask: bool = True,
) -> bool:
    """
    Analyze one image and save the resulting image.

    :param stub: Analyzer gRPC stub.
    :param input_path: Input image path.
    :param output_path: Output image path.
    :param box_threshold: Detection threshold.
    :param save_original_on_empty: Whether to save original when response is empty.
    :param draw_confidence: Whether to draw confidence text for detections.
    :param filter_segmentation: out the models output from the original image as the result.
    :param invert_segmentation: Invert the models output mask.
    :param resize_width: Optional width to resize to before sending to the Analyzer.
        Results are scaled back to the original image size. Must be paired with
        `resize_height`.
    :param resize_height: Optional height to resize to before sending to the Analyzer.
    :param is_mask: See `response_to_output_image`.
    :return: True if an output image was saved.
    """
    original_image = load_image_numpy(str(input_path))

    model_image = original_image
    if resize_width is not None and resize_height is not None:
        model_image = cv2.resize(original_image, (resize_width, resize_height))

    model_height, model_width = model_image.shape[:2]

    request = PredictRequest(image_data=encode_image(model_image, image_quality=100))
    set_optional_predict_fields(
        request=request,
        box_threshold=box_threshold,
    )

    response = stub.Predict(request)

    cvat_output_image, output_image = response_to_output_image(
        original_image=original_image,
        response=response,
        save_original_on_empty=save_original_on_empty,
        draw_confidence=draw_confidence,
        filter_segmentation=filter_segmentation,
        invert_segmentation=invert_segmentation,
        model_width=model_width,
        model_height=model_height,
        is_mask=is_mask,
    )

    if output_image is None:
        return False

    save_image(output_path, output_image)
    return True


def build_output_path(
    input_folder: Path,
    output_folder: Path,
    input_path: Path,
) -> Path:
    """
    Build output path while preserving recursive structure.

    Example:
        input_folder/images/a/b/img.png
        output_folder/results

    becomes:
        output_folder/results/a/b/img.png

    :param input_folder: Root input folder.
    :param output_folder: Root output folder.
    :param input_path: Current input image path.
    :return: Mirrored output path.
    """
    relative_path = input_path.relative_to(input_folder)
    return output_folder / relative_path


def main() -> int:
    """
    Run folder analysis.

    :return: Process exit code.
    """
    args = parse_args()

    input_arg = args.input_folder.resolve()
    output_folder = args.output_folder.resolve()

    if not input_arg.exists():
        print(f"[ERROR] Input path does not exist: {input_arg}")
        return 1

    # A single image file's parent becomes the root, so its output lands directly in output_folder.
    single_image = input_arg.is_file()
    input_folder = input_arg.parent if single_image else input_arg

    if input_folder == output_folder:
        print("[ERROR] Input folder and output folder must be different.")
        return 1

    if (args.resize_width is None) != (args.resize_height is None):
        print("[ERROR] --resize-width and --resize-height must be passed together.")
        return 1

    if args.resize_width is not None and (args.resize_width <= 0 or args.resize_height <= 0):
        print("[ERROR] --resize-width and --resize-height must be positive.")
        return 1

    extensions = normalize_extensions(args.extensions)

    if single_image:
        image_paths = [input_arg] if input_arg.suffix.lower() in extensions else []
    else:
        image_paths = collect_image_paths(
            input_folder=input_folder,
            extensions=extensions,
        )

    if not image_paths:
        print(f"[WARN] No images found in {input_arg}")
        return 0

    analyzer_process = None
    analyzer_log_file = None

    can_auto_start = (not args.no_auto_start_analyzer and args.analyzer_address == DEFAULT_ANALYZER_ADDRESS)

    if can_auto_start and _port_is_open("127.0.0.1", PortConfig.PORT_ANALYZER):
        print(f"[INFO] Found an Analyzer already running on port {PortConfig.PORT_ANALYZER}; using it.")
    elif can_auto_start:
        try:
            analyzer_process, analyzer_log_file = start_analyzer_process(
                model=args.model,
                startup_timeout=args.analyzer_startup_timeout,
            )
        except RuntimeError as exc:
            print(f"[ERROR] {exc}")
            return 1
    elif args.no_auto_start_analyzer:
        print(f"[INFO] --no-auto-start-analyzer set; expecting Analyzer already running at {args.analyzer_address}.")

    try:
        print(f"[INFO] Connecting to Analyzer at {args.analyzer_address}")
        stub = create_analyzer_stub(
            address=args.analyzer_address,
            connect_timeout=args.connect_timeout,
        )

        parameter_names = set_model_if_requested(stub=stub, model=args.model)
        is_mask = output_is_mask(parameter_names)
        set_parameters(stub=stub, params=args.param)
        filter_segmentation, invert_segmentation = model_mask_flags(
            stub, parameter_names, args.filter_segmentation, args.invert_segmentation,
        )

        print(f"[INFO] Found {len(image_paths)} image(s).")
        print(f"[INFO] Input:  {input_arg}")
        print(f"[INFO] Output: {output_folder}")

        saved = 0
        skipped = 0
        failed = 0

        start_time = time.time()

        for index, input_path in enumerate(image_paths, start=1):
            output_path = build_output_path(
                input_folder=input_folder,
                output_folder=output_folder,
                input_path=input_path,
            )

            try:
                did_save = analyze_image(
                    stub=stub,
                    input_path=input_path,
                    output_path=output_path,
                    box_threshold=args.box_threshold,
                    save_original_on_empty=args.save_original_on_empty,
                    draw_confidence=args.draw_confidence,
                    filter_segmentation=filter_segmentation,
                    invert_segmentation=invert_segmentation,
                    resize_width=args.resize_width,
                    resize_height=args.resize_height,
                    is_mask=is_mask,
                )

                if did_save:
                    saved += 1
                    print(f"[{index}/{len(image_paths)}] SAVED "
                          f"{input_path.relative_to(input_folder)}")
                else:
                    skipped += 1
                    print(f"[{index}/{len(image_paths)}] EMPTY "
                          f"{input_path.relative_to(input_folder)}")

            except grpc.RpcError as exc:
                failed += 1
                print(f"[{index}/{len(image_paths)}] RPC ERROR "
                      f"{input_path.relative_to(input_folder)}: {exc}")

            except Exception as exc:
                failed += 1
                print(f"[{index}/{len(image_paths)}] ERROR "
                      f"{input_path.relative_to(input_folder)}: {exc}")

        elapsed = time.time() - start_time

        print()
        print("[DONE]")
        print(f"Saved:   {saved}")
        print(f"Skipped: {skipped}")
        print(f"Failed:  {failed}")
        print(f"Elapsed: {elapsed:.2f}s")

        return 0 if failed == 0 else 2
    finally:
        if analyzer_process is not None:
            print("[INFO] Stopping the Analyzer process this script started.")
            _stop_analyzer_process(analyzer_process, analyzer_log_file)


if __name__ == "__main__":
    sys.exit(main())

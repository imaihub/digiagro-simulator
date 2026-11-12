from dataclasses import dataclass
from typing import Optional


@dataclass
class Empty:
    pass


@dataclass
class ChangeImageQualityRequest:
    quality: int


@dataclass
class GetImageQualityResponse:
    quality: int


@dataclass
class GetCoordinatesRequest:
    x: float
    y: float


@dataclass
class GetCoordinatesResponse:
    lon: str
    lat: str


@dataclass
class ChangeDatasetRequest:
    dataset: str


@dataclass
class ConfirmationResponse:
    status: int


@dataclass
class GetImageRequest:
    current_x: int
    current_y: int
    pixel_width: int
    pixel_height: int
    x_start: int
    y_start: int
    x_end: int
    y_end: int


@dataclass
class ImageResponse:
    image_data: bytes


@dataclass
class GetMinimapResponse:
    image_data: bytes
    bound_x: int
    bound_y: int


@dataclass
class DatasetOptionsResponse:
    templates: list[str]


@dataclass
class DatasetBoundsResponse:
    width: int
    height: int


@dataclass
class GetDatasetInfoResponse:
    name: str
    creator: str
    fov: float
    focal_length: float
    sensor_width_metric: float
    sensor_height_metric: float
    sensor_width_pixels: float
    sensor_height_pixels: float
    height: float


@dataclass
class Empty:
    pass


@dataclass
class GetMinimapResponse:
    image_data: bytes
    bound_x: int
    bound_y: int


@dataclass
class DatasetOptionsResponse:
    templates: list[str]


@dataclass
class GetDatasetInfoResponse:
    name: str
    creator: str
    fov: float
    focal_length: float
    sensor_width_metric: float
    sensor_height_metric: float
    sensor_width_pixels: float
    sensor_height_pixels: float
    height: float


@dataclass
class ChangeDatasetRequest:
    dataset: str


@dataclass
class DatasetBoundsResponse:
    width: int
    height: int


@dataclass
class GetCoordinatesRequest:
    pass


@dataclass
class GetCoordinatesResponse:
    lon: str
    lat: str


@dataclass
class ConfirmationResponse:
    status: int


@dataclass
class GetImageRequest:
    output_width: int
    output_height: int


@dataclass
class ImageResponse:
    image_data: bytes


@dataclass
class SetPositionsRequest:
    x: float
    y: float
    z: float


@dataclass
class SetResolutionsRequest:
    res_x: float
    res_y: float


@dataclass
class SetVelocitiesRequest:
    x: float
    y: float
    z: float


@dataclass
class GetDroneStateResponse:
    current_x: float
    current_y: float
    velocity_x: float
    velocity_y: float
    velocity_z: float
    lon: str
    lat: str
    current_resolution_x: float
    current_resolution_y: float


@dataclass
class Empty:
    pass


@dataclass
class ChangeDatasetRequest:
    dataset: str


@dataclass
class SetModelRequest:
    model: str


@dataclass
class GetParameterOptionsResponse:
    options: list["ParameterOption"]
    model_type: str


@dataclass
class GetModelOptionsResponse:
    models: list[str]


@dataclass
class ParameterOption:
    parameter: str
    minimum: float
    maximum: float
    step: float
    value: float


@dataclass
class SetImageQualityRequest:
    quality: int


@dataclass
class SetParameterRequest:
    key: str
    value: str


@dataclass
class GetParameterRequest:
    key: str


@dataclass
class GetParameterResponse:
    value: str


@dataclass
class GetCoordinatesRequest:
    pass


@dataclass
class GetCoordinatesResponse:
    lon: str
    lat: str


@dataclass
class GetImageRequest:
    inference: bool
    is_mask: bool
    invert_segmentation: Optional[bool] = None
    filter_segmentation: Optional[bool] = None


@dataclass
class ImageResponse:
    image_data: bytes


@dataclass
class SetFlyModeRequest:
    mode: int


@dataclass
class GetMaxSpeedValueResponse:
    max_speed: float


@dataclass
class UpdateMaxSpeedValueRequest:
    max_speed: float


@dataclass
class UpdatePIDValueRequest:
    axis: str
    pid: str
    value: float


@dataclass
class WaypointCommandRequest:
    x: int
    y: int
    z: int


@dataclass
class RelativeSetpointCommandRequest:
    degrees: float
    amplitude: float


@dataclass
class ZoomCommandRequest:
    n_pixels: float


@dataclass
class Waypoint:
    x: float
    y: float


@dataclass
class GetPIDConfigResponse:
    Kp_x: float
    Kp_y: float
    Kp_z: float
    Ki_x: float
    Ki_y: float
    Ki_z: float
    Kd_x: float
    Kd_y: float
    Kd_z: float
    x_drag: float
    y_drag: float
    z_drag: float


@dataclass
class GetPIDInfoResponse:
    P_x: float
    P_y: float
    P_z: float
    I_x: float
    I_y: float
    I_z: float
    D_x: float
    D_y: float
    D_z: float
    x_drag: float
    y_drag: float
    z_drag: float


@dataclass
class GetTaskInfoResponse:
    waypoints: list[Waypoint]
    setpoint: Waypoint


@dataclass
class IsReadyResponse:
    ready: bool


@dataclass
class ChangeImageQualityRequest:
    quality: int


@dataclass
class GetImageQualityResponse:
    quality: int


@dataclass
class ChangeThresholdRequest:
    threshold: float


@dataclass
class GetThresholdResponse:
    threshold: float


@dataclass
class ChangeMinAreaRequest:
    min_area: int


@dataclass
class GetMinAreaResponse:
    min_area: int


@dataclass
class ChangeDownscaleFactorRequest:
    scale_factor: int


@dataclass
class GetDownscaleFactorResponse:
    scale_factor: int


@dataclass
class ReloadModelRequest:
    template: str


@dataclass
class ConfirmationResponse:
    status: int


@dataclass
class GetModelInfoResponse:
    model_name: str


@dataclass
class PredictionSegmentationResponse:
    image_data: bytes
    model_name: str


@dataclass
class ObjectDetectionPrediction:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_name: str


@dataclass
class PredictionBoundingBoxesCommandResponse:
    predictions: list[ObjectDetectionPrediction]
    model_name: str


@dataclass
class ChangeModelRequest:
    model: str


@dataclass
class ModelOptionsResponse:
    models: list[str]
    active: str = ""


@dataclass
class PredictRequest:
    image_data: bytes
    resolution_width: Optional[int] = None
    resolution_height: Optional[int] = None
    box_threshold: Optional[float] = None
    convert_to_bb: Optional[bool] = None


@dataclass
class PredictResponse:
    model_name: str
    model_type: str
    segmentation: Optional["PredictionSegmentationResponse"] = None
    detection: Optional["PredictionBoundingBoxesCommandResponse"] = None


@dataclass
class GetMinimapResponse:
    image_data: bytes
    bound_x: int
    bound_y: int


@dataclass
class DatasetOptionsResponse:
    templates: list[str]


@dataclass
class DatasetBoundsResponse:
    width: int
    height: int


@dataclass
class GetDatasetInfoResponse:
    name: str
    creator: str
    fov: float
    focal_length: float
    sensor_width_metric: float
    sensor_height_metric: float
    sensor_width_pixels: float
    sensor_height_pixels: float
    height: float


@dataclass
class GetDroneStateResponse:
    current_x: float
    current_y: float
    velocity_x: float
    velocity_y: float
    velocity_z: float
    lon: str
    lat: str
    current_resolution_x: float
    current_resolution_y: float


@dataclass
class CoverageResult:
    gsd_width_mpx: float
    gsd_height_mpx: float
    ground_width_m: float
    ground_height_m: float
    area_m2: float


@dataclass
class ProjectionResult:
    new_ground_width_m: float
    new_ground_height_m: float
    new_gsd_width_mpx: float
    new_gsd_height_mpx: float
    area_ratio: float
    gsd_ratio: float

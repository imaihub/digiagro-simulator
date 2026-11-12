from typing import TYPE_CHECKING, Tuple

from elements.datatypes.datatypes import CoverageResult, ProjectionResult

if TYPE_CHECKING:
    from elements.camera_parameters import CameraParameters


class DroneCameraModel:
    """
    Camera and flight geometry model.

    This model computes ground sampling distance, ground coverage, and projected
    coverage changes when camera or flight parameters change.

    Units used by this class:

    - sensor size: millimeters
    - focal length: millimeters
    - altitude: meters
    - image resolution: pixels
    - GSD: millimeters per pixel
    - ground coverage: meters
    """
    def __init__(
        self,
        sensor_width_mm: float,
        sensor_height_mm: float,
        res_width_px: int,
        res_height_px: int,
        focal_length_mm: float,
        altitude_m: float,
    ):
        """
        Initialize the camera geometry model.

        :param sensor_width_mm: Physical sensor width in millimeters.
        :param sensor_height_mm: Physical sensor height in millimeters.
        :param res_width_px: Image width in pixels.
        :param res_height_px: Image height in pixels.
        :param focal_length_mm: Lens focal length in millimeters.
        :param altitude_m: Camera/drone altitude in meters.
        """
        self.sensor_width_mm = sensor_width_mm
        self.sensor_height_mm = sensor_height_mm
        self.res_width_px = res_width_px
        self.res_height_px = res_height_px
        self.focal_length_mm = focal_length_mm
        self.altitude_m = altitude_m

    def compute_gsd(self) -> Tuple[float, float]:
        """
        Compute ground sampling distance for width and height.

        The returned values are in millimeters per pixel.

        :return: Tuple `(gsd_width_mm_per_px, gsd_height_mm_per_px)`.
        """
        gsd_w = (self.sensor_width_mm * self.altitude_m * 1000) / (self.focal_length_mm * self.res_width_px)

        gsd_h = (self.sensor_height_mm * self.altitude_m * 1000) / (self.focal_length_mm * self.res_height_px)

        return gsd_w, gsd_h

    def compute_coverage(self) -> CoverageResult:
        """
        Compute ground coverage at the current camera configuration.

        :return: Coverage result containing GSD, ground width, ground height,
            and covered area.
        """
        gsd_w, gsd_h = self.compute_gsd()

        ground_w = (gsd_w * self.res_width_px) / 1000
        ground_h = (gsd_h * self.res_height_px) / 1000

        return CoverageResult(
            gsd_width_mpx=gsd_w,
            gsd_height_mpx=gsd_h,
            ground_width_m=ground_w,
            ground_height_m=ground_h,
            area_m2=ground_w * ground_h,
        )

    def project_to_new_config(
        self,
        new_altitude_m: float | None = None,
        new_sensor_width_mm: float | None = None,
        new_sensor_height_mm: float | None = None,
        new_focal_length_mm: float | None = None,
        new_res_width_px: int | None = None,
        new_res_height_px: int | None = None,
    ) -> ProjectionResult:
        """
        Project coverage and GSD for a modified camera/flight configuration.

        Any argument left as None keeps the value from the current model.

        :param new_altitude_m: New altitude in meters.
        :param new_sensor_width_mm: New sensor width in millimeters.
        :param new_sensor_height_mm: New sensor height in millimeters.
        :param new_focal_length_mm: New focal length in millimeters.
        :param new_res_width_px: New image width in pixels.
        :param new_res_height_px: New image height in pixels.
        :return: Projection result containing new coverage and ratios relative
            to the current configuration.
        """
        new_model = DroneCameraModel(
            sensor_width_mm=(new_sensor_width_mm if new_sensor_width_mm is not None else self.sensor_width_mm),
            sensor_height_mm=(new_sensor_height_mm if new_sensor_height_mm is not None else self.sensor_height_mm),
            res_width_px=(new_res_width_px if new_res_width_px is not None else self.res_width_px),
            res_height_px=(new_res_height_px if new_res_height_px is not None else self.res_height_px),
            focal_length_mm=(new_focal_length_mm if new_focal_length_mm is not None else self.focal_length_mm),
            altitude_m=(new_altitude_m if new_altitude_m is not None else self.altitude_m),
        )

        baseline = self.compute_coverage()
        new = new_model.compute_coverage()

        area_ratio = new.area_m2 / baseline.area_m2
        gsd_ratio = new.gsd_width_mpx / baseline.gsd_width_mpx

        return ProjectionResult(
            new_ground_width_m=new.ground_width_m,
            new_ground_height_m=new.ground_height_m,
            new_gsd_width_mpx=new.gsd_width_mpx,
            new_gsd_height_mpx=new.gsd_height_mpx,
            area_ratio=area_ratio,
            gsd_ratio=gsd_ratio,
        )

    def ground_area_to_pixels(
        self,
        ground_width_m: float,
        ground_height_m: float,
    ) -> Tuple[int, int, float, float]:
        """
        Convert a ground area size to image pixel dimensions.

        :param ground_width_m: Ground width in meters.
        :param ground_height_m: Ground height in meters.
        :return: Tuple containing pixel width, pixel height, GSD width, and GSD height.
        """
        gsd_w, gsd_h = self.compute_gsd()

        px_w = int((ground_width_m * 1000) / gsd_w)
        px_h = int((ground_height_m * 1000) / gsd_h)

        return px_w, px_h, gsd_w, gsd_h

    def estimate_altitude_from_pixels(
        self,
        px_width: int,
        ground_width_m: float,
        res_width_px: int,
    ) -> float:
        """
        Estimate altitude from desired ground width and pixel coverage.

        :param px_width: Number of pixels covering the ground width.
        :param ground_width_m: Ground width in meters.
        :param res_width_px: Full image width in pixels.
        :return: Estimated altitude in meters.
        """
        gsd = (ground_width_m * 1000) / px_width
        altitude = (gsd * self.focal_length_mm * res_width_px) / (self.sensor_width_mm * 1000)
        return altitude


def camera_model_from_parameters(parameters: "CameraParameters", altitude_m: float) -> DroneCameraModel:
    """
    Build a `DroneCameraModel` from resolved `CameraParameters` at `altitude_m`.

    Uses the parameters' resolved focal length, so a camera configured by FOV
    alone gets the lens that FOV implies rather than a default focal length.
    """
    return DroneCameraModel(
        sensor_width_mm=parameters.sensor_width_metric,
        sensor_height_mm=parameters.sensor_height_metric,
        res_width_px=parameters.sensor_width_pixels,
        res_height_px=parameters.sensor_height_pixels,
        focal_length_mm=parameters.focal_length,
        altitude_m=altitude_m,
    )


def georeferenced_dataset_camera(
    parameters: "CameraParameters",
    meters_per_pixel_x: float,
    meters_per_pixel_y: float,
) -> DroneCameraModel:
    """
    Camera model for a dataset whose real ground scale is known from its
    georeference (a GeoTIFF orthomosaic), instead of from the capture camera.

    An orthomosaic is usually resampled while it is stitched, so its pixels
    need not match what the capture camera saw at its capture height (the
    ABDrone beetroot map is 1.17 cm/px, while its Zenmuse P1 at 16 m saw
    0.2 cm/px). The georeference is the ground truth, so this returns the
    capture camera at the altitude where its GSD equals that scale; crops
    then cover exactly the ground the simulated camera sees.

    :param parameters: Resolved dataset camera parameters (lens and sensor).
    :param meters_per_pixel_x: Ground width of one dataset pixel, in meters.
    :param meters_per_pixel_y: Ground height of one dataset pixel, in meters.
    :return: Camera model whose `compute_gsd()` matches the georeference.
    """
    # gsd_mm = sensor_mm * altitude_m * 1000 / (focal_mm * pixels), solved for altitude.
    altitude_m = (meters_per_pixel_x * parameters.focal_length * parameters.sensor_width_pixels
                  / parameters.sensor_width_metric)
    model = camera_model_from_parameters(parameters, altitude_m=altitude_m)
    # Square-ish pixels in practice, but honour a different y scale exactly.
    model.sensor_height_mm = (meters_per_pixel_y * 1000 * parameters.focal_length * parameters.sensor_height_pixels
                              / (altitude_m * 1000))
    return model


def crop_size_in_dataset_pixels(
    sim_parameters: "CameraParameters",
    altitude_m: float,
    dataset_camera: DroneCameraModel,
) -> Tuple[int, int]:
    """
    Size of the dataset region the simulated camera sees, in dataset pixels.

    The simulated camera's ground footprint at `altitude_m` is converted to
    dataset pixels using the GSD of the camera that captured the dataset.

    :return: `(crop_width_px, crop_height_px)`.
    """
    coverage = camera_model_from_parameters(sim_parameters, altitude_m).compute_coverage()
    crop_w_px, crop_h_px, _, _ = dataset_camera.ground_area_to_pixels(
        coverage.ground_width_m,
        coverage.ground_height_m,
    )
    return crop_w_px, crop_h_px

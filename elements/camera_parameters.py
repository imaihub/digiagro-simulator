import math


class CameraParameters:
    """Camera/sensor geometry for a dataset, with dependent fields resolved from whichever are given."""
    def __init__(
        self,
        fov: float = 60,
        focal_length: float = 35,
        sensor_width_metric: float = 35,
        sensor_height_metric: float = 35,
        sensor_width_pixels: int = 4000,
        sensor_height_pixels: int = 4000,
        height: float = 16,
    ):
        self.fov = fov
        self.focal_length = focal_length
        self.sensor_width_metric = sensor_width_metric
        self.sensor_height_metric = sensor_height_metric
        self.sensor_width_pixels = sensor_width_pixels
        self.sensor_height_pixels = sensor_height_pixels
        self.height = height

        self.resolve()

    def resolve(self, sensor_priority: str = "pixels", axis_priority: str = "width", update_fov_fl: bool = False) -> None:
        """
        Resolves all dependent camera parameters in a predictable way.

        sensor_priority: which sensor dimension is primary ('pixels' or 'metric')
        axis_priority: which axis to infer from the other if needed ('width' or 'height')
        """

        # --- Validate inputs ---
        if sensor_priority not in ("pixels", "metric"):
            raise ValueError("sensor_priority must be 'pixels' or 'metric'")

        if self.sensor_width_pixels <= 0 or self.sensor_height_pixels <= 0:
            if sensor_priority == "pixels":
                raise ValueError("Pixel dimensions must be positive")

        if self.sensor_width_metric <= 0 or self.sensor_height_metric <= 0:
            if sensor_priority == "metric":
                raise ValueError("Metric dimensions must be positive")

        # --- Resolve sensor aspect ratio ---
        if sensor_priority == "pixels":
            # Aspect from pixels
            aspect = self.sensor_width_pixels / self.sensor_height_pixels
            if axis_priority == "width" and self.sensor_width_metric > 0:
                self.sensor_height_metric = self.sensor_width_metric / aspect
            elif axis_priority == "height" and self.sensor_height_metric > 0:
                self.sensor_width_metric = self.sensor_height_metric * aspect
            else:
                # Fallback: compute missing metric from pixels + focal_length/fov
                if self.focal_length > 0 and self.fov > 0:
                    fov_rad = math.radians(self.fov)
                    self.sensor_width_metric = 2.0 * self.focal_length * math.tan(fov_rad / 2.0)
                    self.sensor_height_metric = self.sensor_width_metric / aspect
                else:
                    raise ValueError("Cannot resolve metric sensor size")

        else:  # metric priority
            aspect = self.sensor_width_metric / self.sensor_height_metric
            if axis_priority == "width" and self.sensor_width_pixels > 0:
                self.sensor_height_pixels = int(round(self.sensor_width_pixels / aspect))
            elif axis_priority == "height" and self.sensor_height_pixels > 0:
                self.sensor_width_pixels = int(round(self.sensor_height_pixels * aspect))
            else:
                raise ValueError("Cannot resolve pixel sensor size")

        # --- Update focal_length if FOV is set ---
        if self.fov > 0 and update_fov_fl:
            fov_rad = math.radians(self.fov)
            self.focal_length = self.sensor_width_metric / (2.0 * math.tan(fov_rad / 2.0))

        # --- Update FOV if focal_length is set but FOV is not ---
        elif self.focal_length > 0 and update_fov_fl:
            self.fov = math.degrees(2.0 * math.atan(self.sensor_width_metric / (2.0 * self.focal_length)))

    def apply_update(
        self,
        fov: float = -1,
        focal_length: float = -1,
        sensor_width_metric: float = -1,
        sensor_height_metric: float = -1,
        sensor_width_pixels: float = -1,
        sensor_height_pixels: float = -1,
    ) -> None:
        """
        Apply every positive argument, then resolve the dependent fields once.

        The result doesn't depend on the previous values of the fields being
        set, so sending the same full set twice (dataset selection, then
        "Refresh All") gives the same result both times. Applying the fields
        one at a time used to compute FOV from the *previous* dataset's sensor
        width and never update it when the new sensor size arrived.

        Order: sensor geometry first, then the lens. If `fov` is given, focal
        length is derived from it; otherwise a given `focal_length` derives
        FOV. If only the sensor changed, focal length is kept and FOV is
        recomputed, so the displayed FOV always matches lens and sensor.
        """
        sensor_updates = {
            "sensor_width_metric": sensor_width_metric,
            "sensor_height_metric": sensor_height_metric,
            "sensor_width_pixels": sensor_width_pixels,
            "sensor_height_pixels": sensor_height_pixels,
        }
        given = {name for name, value in sensor_updates.items() if value > 0}

        for name in given:
            value = sensor_updates[name]
            setattr(self, name, int(round(value)) if name.endswith("_pixels") else float(value))

        if given:
            self._resolve_sensor(given)

        if fov > 0:
            self.fov = float(fov)
            self.focal_length = self.sensor_width_metric / (2.0 * math.tan(math.radians(self.fov) / 2.0))
        elif focal_length > 0:
            self.focal_length = float(focal_length)
            self.fov = math.degrees(2.0 * math.atan(self.sensor_width_metric / (2.0 * self.focal_length)))
        elif given and self.focal_length > 0:
            self.fov = math.degrees(2.0 * math.atan(self.sensor_width_metric / (2.0 * self.focal_length)))

    def _resolve_sensor(self, given: set[str]) -> None:
        """Derive the sensor fields that weren't given from the ones that were."""
        metric = {"sensor_width_metric", "sensor_height_metric"}
        pixels = {"sensor_width_pixels", "sensor_height_pixels"}

        if metric | pixels <= given:
            return  # Fully specified; keep the values exactly as given.

        if len(given) == 1:
            # A single slider: keep the existing per-field behavior.
            (name,) = given
            self.resolve(
                sensor_priority="metric" if name in metric else "pixels",
                axis_priority="width" if "width" in name else "height",
            )
        elif pixels <= given:
            # Pixel aspect is known; derive the missing metric axis from the given one.
            self.resolve(sensor_priority="pixels", axis_priority="width" if "sensor_width_metric" in given else "height")
        elif metric <= given:
            self.resolve(sensor_priority="metric", axis_priority="width" if "sensor_width_pixels" in given else "height")
        else:
            self.resolve(sensor_priority="pixels", axis_priority="width")

    def is_complete(self) -> bool:
        """True if every field needed to render a view is set (fov or focal_length, plus all sensor dims)."""
        return ((self.fov > 0 or self.focal_length > 0) and self.sensor_width_metric > 0 and self.sensor_height_metric > 0 and self.sensor_width_pixels > 0 and self.sensor_height_pixels > 0)

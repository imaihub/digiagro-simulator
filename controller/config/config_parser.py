import os
from pathlib import Path
from typing import Any

import yaml


class Config:
    """
    Runtime configuration for the Controller / Controller component.

    The configuration is loaded from `config/config.yaml` and exposed through
    attributes used by the movement and PID control code. Attribute names are
    intentionally kept explicit because other components access them directly.
    """

    def __init__(self, config_path: str | Path = os.path.join("config", "config.yaml")):
        """
        Load controller configuration from YAML.

        :param config_path: Path to the controller configuration file.
        """
        with open(config_path, "r", encoding="utf-8") as file:
            self.INFO = yaml.safe_load(file) or {}

        screen_cfg = self.INFO.get("screen", {})
        self.screen_width = screen_cfg["width"]
        self.screen_height = screen_cfg["height"]

        self.target_margin = self.INFO["target_margin"]
        self.relative_setpoint_multiplier = self.INFO["relative_setpoint_multiplier"]

        self._load_pid_mode(axis="x", mode="freemode")
        self._load_pid_mode(axis="y", mode="freemode")

        self._load_pid_mode(axis="x", mode="waypoint")
        self._load_pid_mode(axis="y", mode="waypoint")

        self._load_pid_axis(axis="z", source=self.INFO["PID_controller"]["z"])

    def _load_pid_mode(self, axis: str, mode: str) -> None:
        """
        Load PID parameters for an XY axis and flight mode.

        Attributes are written in the existing format, for example:
        `PID_x_Kp_freemode`.

        :param axis: Axis name, usually `"x"` or `"y"`.
        :param mode: PID mode, usually `"freemode"` or `"waypoint"`.
        :return: None.
        """
        source = self.INFO["PID_controller"][mode][axis]
        suffix = f"_{mode}"

        self._set_pid_attrs(axis=axis, source=source, suffix=suffix)

    def _load_pid_axis(self, axis: str, source: dict[str, Any]) -> None:
        """
        Load PID parameters for an axis without a mode suffix.

        Used for the Z axis.

        :param axis: Axis name.
        :param source: Source configuration dictionary.
        :return: None.
        """
        self._set_pid_attrs(axis=axis, source=source, suffix="")

    def _set_pid_attrs(self, axis: str, source: dict[str, Any], suffix: str) -> None:
        """
        Store PID values as public attributes.

        :param axis: Axis name.
        :param source: Source configuration dictionary.
        :param suffix: Optional mode suffix.
        :return: None.
        """
        setattr(self, f"PID_{axis}_Kp{suffix}", float(source["Kp"]))
        setattr(self, f"PID_{axis}_Ki{suffix}", float(source["Ki"]))
        setattr(self, f"PID_{axis}_Kd{suffix}", float(source["Kd"]))
        setattr(self, f"PID_{axis}_max_integral_error{suffix}", source["max_integral_error"])
        setattr(self, f"PID_{axis}_max_velocity{suffix}", source["max_velocity"])
        setattr(self, f"PID_{axis}_min_velocity{suffix}", source["min_velocity"])
        setattr(self, f"PID_{axis}_drag{suffix}", source["drag"])
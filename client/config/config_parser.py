import os
from dataclasses import dataclass, field

import yaml


@dataclass
class Template:
    """
    Named startup/template configuration for a dataset and analyzer model.

    Templates are used by the client UI to quickly select a dataset/model pair.
    Optional segmentation flags can be used to adjust how segmentation output is
    interpreted by the client.

    :param template_name: Display/configuration name of the template.
    :param dataset_name: Dataset selected by this template.
    :param model_name: Analyzer model selected by this template.
    :param invert_segmentation: Optional flag indicating whether segmentation
        output should be inverted.
    :param filter_segmentation: Optional flag indicating whether segmentation
        output should be filtered.
    """

    template_name: str
    dataset_name: str
    model_name: str
    invert_segmentation: bool | None = None
    filter_segmentation: bool | None = None


@dataclass
class Serpentine:
    """
    Back-and-forth route over the whole dataset, generated from its bounds.

    :param rows: Number of passes across the dataset.
    :param margin: Distance from the dataset edges, in dataset pixels.
    :param height: Flight height in meters.
    """

    rows: int
    margin: float
    height: float


@dataclass
class Demo:
    """
    Demo shown as a button in the client when started with `--demo`.

    Pressing the button switches to the dataset and model, applies the PID
    values, and flies the route in a loop until the button is pressed again.
    The route is either a fixed list of waypoints or a generated serpentine.

    :param demo_name: Configuration name of the demo.
    :param label: Button tooltip, and button text when there is no icon.
    :param dataset_name: Dataset selected by this demo.
    :param model_name: Analyzer model selected by this demo.
    :param icon: Optional path of the button icon.
    :param pid: Optional PID values per axis (`x`, `y`, `z`), each a dict
        with `Kp`, `Ki`, `Kd` and `drag`.
    :param waypoints: Fixed route as `(x, y, height)` tuples, in dataset
        pixels and meters.
    :param serpentine: Generated route, used when `waypoints` is not set.
    """

    demo_name: str
    label: str
    dataset_name: str
    model_name: str
    icon: str | None = None
    pid: dict[str, dict[str, float]] = field(default_factory=dict)
    waypoints: list[tuple[float, float, float]] = field(default_factory=list)
    serpentine: Serpentine | None = None


class Config:
    """
    Load and expose the client configuration.

    The client configuration is read from `config/config.yaml`. It exposes
    template definitions, where each template maps a user-facing template name
    to a dataset and analyzer model, and the demos shown with `--demo`.

    Expected YAML structure:

        templates:
          template_name:
            dataset: dataset_name
            model: model_name
            invert_segmentation: false
            filter_segmentation: true
        demos:
          demo_name:
            label: Button tooltip
            icon: resources/icon.png
            dataset: dataset_name
            model: model_name
            PID:
              x: { Kp: 4, Ki: 0, Kd: 0, drag: 10 }
            waypoints:            # or `serpentine: {rows, margin, height}`
              - [x, y, height]
    """

    def __init__(self) -> None:
        """
        Load the client configuration file and parse all configured templates.
        """
        with open(os.path.join("config", "config.yaml"), "r") as file:
            self.INFO = yaml.safe_load(file)

        self.dataset_name = ""
        self.templates: dict[str, Template] = {}

        for template_name, template_cfg in self.INFO["templates"].items():
            self.templates[template_name] = Template(
                template_name=template_name,
                dataset_name=template_cfg["dataset"],
                model_name=template_cfg["model"],
                invert_segmentation=template_cfg.get("invert_segmentation"),
                filter_segmentation=template_cfg.get("filter_segmentation"),
            )

        self.demos: dict[str, Demo] = {}

        for demo_name, demo_cfg in (self.INFO.get("demos") or {}).items():
            self.demos[demo_name] = self._parse_demo(demo_name, demo_cfg)

    @staticmethod
    def _parse_demo(demo_name: str, demo_cfg: dict) -> Demo:
        """
        Parse one `demos:` entry.

        :raises ValueError: If the entry does not define exactly one route
            (`waypoints` or `serpentine`), or a waypoint is not `[x, y, height]`.
        """
        has_waypoints = "waypoints" in demo_cfg
        has_serpentine = "serpentine" in demo_cfg
        if has_waypoints == has_serpentine:
            raise ValueError(f"Demo '{demo_name}' must define either 'waypoints' or 'serpentine'")

        waypoints = []
        for point in demo_cfg.get("waypoints") or []:
            if len(point) != 3:
                raise ValueError(f"Demo '{demo_name}' waypoint {point} must be [x, y, height]")
            waypoints.append((float(point[0]), float(point[1]), float(point[2])))

        serpentine = None
        if has_serpentine:
            serpentine_cfg = demo_cfg["serpentine"]
            serpentine = Serpentine(
                rows=int(serpentine_cfg["rows"]),
                margin=float(serpentine_cfg["margin"]),
                height=float(serpentine_cfg["height"]),
            )

        return Demo(
            demo_name=demo_name,
            label=demo_cfg.get("label", demo_name),
            dataset_name=demo_cfg["dataset"],
            model_name=demo_cfg["model"],
            icon=demo_cfg.get("icon"),
            pid=demo_cfg.get("PID") or {},
            waypoints=waypoints,
            serpentine=serpentine,
        )
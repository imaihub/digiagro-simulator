import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget,
    QGroupBox,
    QVBoxLayout,
    QHBoxLayout,
    QLabel,
    QComboBox,
    QSlider,
    QFormLayout,
    QCheckBox,
    QFrame,
    QSizePolicy,
    QLayout, QPushButton, QScrollArea,
)

from client.config.config_parser import Demo
from client.gui.widgets.controls.button_panel_parameters import ButtonPanelParameters
from client.gui.widgets.controls.demo import DemoPanel
from client.gui.widgets.controls.editable_value import DoubleClickLabel, ValueEditor
from elements.utils.misc import smart_round, prettify, decimals_from_step

ControlKind = Literal["slider", "checkbox", "label"]


@dataclass
class Section:
    """
    UI section containing a label and a group box.

    A section groups related controls, such as camera parameters, blur settings,
    PID parameters, or model-specific analyzer parameters.

    :param widget: Group box that contains the section controls.
    :param layout: Layout inside the section group box.
    :param label: Label shown above the group box.
    """
    widget: QGroupBox
    layout: QVBoxLayout
    label: QLabel
    scroll_area: QScrollArea

@dataclass
class SliderRangeInfo:
    """
    Numeric mapping information for a slider.

    Qt sliders operate on integer ticks. This object stores the mapping between
    integer slider positions and real parameter values.

    :param min_val: Minimum real value.
    :param max_val: Maximum real value.
    :param step: Real value step size.
    :param num_ticks: Number of integer slider ticks.
    :param decimals: Number of decimals used for display formatting.
    """
    min_val: float
    max_val: float
    step: float
    num_ticks: int
    decimals: int

@dataclass
class ControlEntry:
    """
    Registry entry for one dynamically created control.

    The control panel stores every slider, checkbox, and read-only label in this
    structure so controls can be updated or removed reliably.

    :param name: Internal control name. This should usually be the raw config key.
    :param kind: Control type: `slider`, `checkbox`, or `label`.
    :param section_name: Name of the section containing this control.
    :param row_layout: Layout row containing the control widgets.
    :param label: Text label for sliders or read-only values.
    :param slider: Slider widget when this entry represents a slider.
    :param checkbox: Checkbox widget when this entry represents a checkbox.
    :param value_label: Value label when this entry represents a read-only label.
    :param range_info: Slider value mapping information.
    :param editor: Inline line edit for typing a slider value (sliders only).
    """
    name: str
    kind: ControlKind
    section_name: str
    row_layout: QHBoxLayout
    label: QLabel | None = None
    slider: QSlider | None = None
    checkbox: QCheckBox | None = None
    value_label: QLabel | None = None
    range_info: SliderRangeInfo | None = None
    editor: ValueEditor | None = None


class ControlPanel(QWidget):
    """
    Dynamic Qt control panel for model, dataset, template, and parameter controls.

    The panel can build sliders, checkboxes, and read-only value rows from a YAML
    or dictionary configuration. It also exposes dropdowns for model, dataset,
    and template selection.

    Controls are grouped into named sections. Parameter names are stored using
    raw configuration keys, while labels are prettified for display. This keeps
    controller communication stable while making the UI readable.
    """

    slider_changed = pyqtSignal(str, float)

    model_changed = pyqtSignal(str)
    dataset_changed = pyqtSignal(str)
    template_changed = pyqtSignal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        section_names: list[str] | None = None,
        slider_config: dict | str = "config/control_parameters.yaml",
        demos: dict[str, Demo] | None = None,
        exclude_pid: bool = False,
        simulation_buttons: bool = False,
    ) -> None:
        super().__init__(parent)

        self.exclude_pid = exclude_pid
        self.controls: dict[str, ControlEntry] = {}

        # Meters per dataset pixel, used to show the "speed" slider's value in
        # real-world m/s alongside its native px/s. Only known for
        # georeferenced (GeoTIFF) datasets with a projected/metric CRS; 0
        # means "unknown", in which case no m/s suffix is shown. Set via
        # `set_speed_conversion`.
        self._speed_meters_per_pixel: float = 0.0

        self.slider_widgets: dict[str, tuple[QLabel | QCheckBox, QSlider | None]] = {}

        self.group_box = QGroupBox("Control Panel")
        self.layout = QVBoxLayout()
        self.group_box.setLayout(self.layout)
        self.group_box.setSizePolicy(
            QSizePolicy.Policy.Minimum,
            QSizePolicy.Policy.Maximum,
        )

        self.demo_panel = None
        self.button_panel_parameters = None

        if demos:
            self.demo_panel = DemoPanel(demos)
            self.layout.addWidget(self.demo_panel)

        self.layout.addWidget(self._create_separator(), stretch=0)

        if simulation_buttons:
            self.button_panel_parameters = ButtonPanelParameters()
            self.layout.addWidget(self.button_panel_parameters)

        self.model_dropdown = QComboBox()
        self.dataset_dropdown = QComboBox()
        self.template_dropdown = QComboBox()

        self.model_dropdown.currentTextChanged.connect(self.model_changed)
        self.dataset_dropdown.currentTextChanged.connect(self.dataset_changed)
        self.template_dropdown.currentTextChanged.connect(self.template_changed)

        self.refresh_all_options_button = QPushButton()
        self.refresh_all_options_button.setText("Refresh All")
        self.refresh_all_options_button.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )

        self.set_pid_freemode_button = QPushButton()
        self.set_pid_freemode_button.setText("Overwrite freemode PID")
        self.set_pid_freemode_button.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )

        self.set_pid_waypoints_button = QPushButton()
        self.set_pid_waypoints_button.setText("Overwrite waypoints PID")
        self.set_pid_waypoints_button.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Fixed,
        )

        refresh_buttons_layout = QFormLayout()
        refresh_buttons_layout.addWidget(self.refresh_all_options_button)
        refresh_buttons_layout.addWidget(self.set_pid_freemode_button)
        refresh_buttons_layout.addWidget(self.set_pid_waypoints_button)

        self.refresh_buttons_form_widget = QWidget()
        self.refresh_buttons_form_widget.setLayout(refresh_buttons_layout)

        # Same scroll-area pattern as the dropdowns below, so the buttons stay
        # usable instead of being squeezed on a short window.
        self.refresh_buttons_scroll_area = QScrollArea()
        self.refresh_buttons_scroll_area.setWidgetResizable(True)
        self.refresh_buttons_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.refresh_buttons_scroll_area.setWidget(self.refresh_buttons_form_widget)

        self.refresh_buttons_widget = QGroupBox()
        self.refresh_buttons_widget.setFlat(True)
        self.refresh_buttons_widget.setSizePolicy(
            QSizePolicy.Policy.Minimum,
            QSizePolicy.Policy.Maximum,
        )
        refresh_buttons_group_layout = QVBoxLayout()
        refresh_buttons_group_layout.setContentsMargins(0, 0, 0, 0)
        refresh_buttons_group_layout.addWidget(self.refresh_buttons_scroll_area)
        self.refresh_buttons_widget.setLayout(refresh_buttons_group_layout)

        dropdowns_layout = QFormLayout()
        dropdowns_layout.addRow("Model:", self.model_dropdown)
        dropdowns_layout.addRow("Dataset:", self.dataset_dropdown)
        dropdowns_layout.addRow("Template:", self.template_dropdown)

        dropdowns_form_widget = QWidget()
        dropdowns_form_widget.setLayout(dropdowns_layout)

        # Wrapped in a scroll area so these rows stay readable/usable instead
        # of being squeezed down along with the rest of the control panel on
        # a short window -- same pattern used for the parameter sections below.
        dropdowns_scroll_area = QScrollArea()
        dropdowns_scroll_area.setWidgetResizable(True)
        dropdowns_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        dropdowns_scroll_area.setWidget(dropdowns_form_widget)

        self.dropdowns_widget = QGroupBox()
        self.dropdowns_widget.setFlat(True)
        self.dropdowns_widget.setSizePolicy(
            QSizePolicy.Policy.Minimum,
            QSizePolicy.Policy.Maximum,
        )
        dropdowns_group_layout = QVBoxLayout()
        dropdowns_group_layout.setContentsMargins(0, 0, 0, 0)
        dropdowns_group_layout.addWidget(dropdowns_scroll_area)
        self.dropdowns_widget.setLayout(dropdowns_group_layout)
        self.layout.addWidget(self.refresh_buttons_widget, stretch=0)
        self.layout.addWidget(self.dropdowns_widget, stretch=0)

        for combo in (
                self.model_dropdown,
                self.dataset_dropdown,
                self.template_dropdown,
        ):
            combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.layout.addWidget(self._create_separator(), stretch=0)

        self.sections: dict[str, Section] = {}

        for section_name in section_names or []:
            self.ensure_section(section_name)

        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        main_layout.addWidget(self.group_box)
        main_layout.addStretch(1)
        self.setLayout(main_layout)

        if slider_config:
            self.configure_sliders(slider_config)

    def _create_separator(self) -> QFrame:
        """Create a horizontal divider line."""
        separator = QFrame()
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        separator.setObjectName("Separator")
        return separator

    def update_pid_config(
            self,
            Kp_x: float, Kp_y: float, Kp_z: float,
            Ki_x: float, Ki_y: float, Ki_z: float,
            Kd_x: float, Kd_y: float, Kd_z: float,
            x_drag: float, y_drag: float, z_drag: float,
    ) -> None:
        """
        Update PID sliders from a backend PID configuration response.

        The method maps per-axis PID values to control names such as `Kp_x`, `Ki_y`,
        `Kd_z`, and `drag_x`. Missing sliders are ignored, allowing the same method
        to be used for panels that do not include PID controls.

        :return: None.
        """
        pid_values = {
            "x": {"Kp": Kp_x, "Ki": Ki_x, "Kd": Kd_x, "drag": x_drag},
            "y": {"Kp": Kp_y, "Ki": Ki_y, "Kd": Kd_y, "drag": y_drag},
            "z": {"Kp": Kp_z, "Ki": Ki_z, "Kd": Kd_z, "drag": z_drag},
        }

        for axis, vals in pid_values.items():
            for param, value in vals.items():
                slider_name = f"{param}_{axis}"
                self.update_slider_value(slider_name, value)

    def ensure_section(self, section_name: str | None) -> Section:
        """
        Return an existing section or create it if it does not exist.

        :param section_name: Name of the section to retrieve. If None or empty,
            `"parameters"` is used.
        :return: Section object containing the section widgets and layout.
        """
        if not section_name:
            section_name = "parameters"

        if section_name in self.sections:
            return self.sections[section_name]

        scroll_area = QScrollArea()
        scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll_area.setWidgetResizable(True)

        widget = QGroupBox()
        widget.setFlat(True)
        widget.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Maximum)

        # Parameter lists can get long, so keep them compact to limit scrolling
        font = widget.font()
        font.setPointSizeF(font.pointSizeF() * 0.9)
        widget.setFont(font)

        section_layout = QVBoxLayout()
        section_layout.setSpacing(2)
        section_layout.setContentsMargins(6, 2, 6, 2)
        widget.setLayout(section_layout)

        scroll_area.setWidget(widget)

        display_name = section_name if section_name.isupper() else prettify(section_name)
        label = QLabel(f"{display_name} Parameters")
        label.setObjectName("SectionHeader")

        section = Section(
            widget=widget,
            layout=section_layout,
            label=label,
            scroll_area=scroll_area
        )
        self.sections[section_name] = section

        self.layout.addWidget(label)
        self.layout.addWidget(scroll_area, stretch=0)

        return section

    def configure_sliders(self, config: dict | str | Path) -> None:
        """
        Build controls from a parameter configuration.

        The configuration can be passed directly as a dictionary or as a YAML file
        path. The expected shape is:

            parameters:
              section_name:
                parameter_name:
                  min: 0
                  max: 1
                  step: 0.01
                  default: 0.5

        A direct parameter form is also supported:

            parameters:
              parameter_name:
                section: section_name
                min: 0
                max: 1
                step: 0.01
                default: 0.5

        Parameters with min=0, max=1, and step=1 are represented as checkboxes.
        Parameters without min/max/step are represented as read-only labels.

        :param config: Configuration dictionary or path to a YAML file.
        :return: None.
        """
        if isinstance(config, (str, Path)):
            with open(config, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}

        parameters = config.get("parameters", {})

        param_keys = {"min", "max", "step", "default", "value", "section"}

        for outer_name, outer_cfg in parameters.items():
            if self.exclude_pid and outer_name == "PID":
                continue

            if not isinstance(outer_cfg, dict):
                continue

            # Case B: parameters -> param -> cfg
            # Only happens if this dict itself directly looks like a parameter config.
            if param_keys.intersection(outer_cfg.keys()):
                param_name = outer_name
                section_name = outer_cfg.get("section", "parameters")
                self._configure_one_param(param_name, outer_cfg, section_name)
                continue

            # Case A: parameters -> section -> param -> cfg
            section_name = outer_name
            for param_name, param_cfg in outer_cfg.items():
                if not isinstance(param_cfg, dict):
                    continue

                self._configure_one_param(param_name, param_cfg, section_name)

    def _configure_one_param(
            self,
            param_name: str,
            param_cfg: dict,
            default_section_name: str,
    ) -> None:
        """Build one slider/checkbox/label control from a single parameter's config dict."""
        control_name = param_name  # raw YAML key, e.g. "Kp_x"
        label_text = prettify(param_name)  # display text, e.g. "Kp x"
        section_name = param_cfg.get("section", default_section_name)

        value = param_cfg.get("default", param_cfg.get("value"))

        min_val = param_cfg.get("min")
        max_val = param_cfg.get("max")
        step = param_cfg.get("step")

        if self._is_checkbox_config(min_val, max_val, step):
            self.set_checkbox_value(control_name, self._to_bool(value), section_name)
            return

        if min_val is None or max_val is None or step is None:
            self.set_label_value(control_name, value, section_name)
            return

        self.add_or_update_slider(
            name=control_name,
            label_text=label_text,
            min_val=float(min_val),
            max_val=float(max_val),
            step=float(step),
            value=float(value),
            section_name=section_name,
        )

    def refresh_parameters(
            self,
            params: dict[str, dict[str, float | int | bool]],
            section_name: str = "parameters",
            remove_missing: bool = True,
    ) -> None:
        """
        Update or rebuild controls for one section only.

        Controls are updated only within the provided section. When `remove_missing` is
        True, controls in that section that are not present in `params` are removed.

        Params with min/max/step become sliders.
        Params with min=0, max=1, step=1 become checkboxes.
        Params with only value become read-only value labels.
        """
        self.ensure_section(section_name)

        incoming_names = set(params.keys())

        if remove_missing:
            for name, entry in list(self.controls.items()):
                if entry.section_name == section_name and name not in incoming_names:
                    self.remove_control(name)

        for name, cfg in params.items():
            value = smart_round(cfg.get("value", cfg.get("default")), max_significant=6)

            min_val = cfg.get("min")
            max_val = cfg.get("max")
            step = smart_round(cfg.get("step"), max_significant=6)

            if self._is_checkbox_config(min_val, max_val, step):
                self.set_checkbox_value(name, self._to_bool(value), section_name)
                continue

            if min_val is None or max_val is None or step is None:
                self.set_label_value(name, value, section_name)
                continue

            self.add_or_update_slider(
                name=name,
                label_text=prettify(name),
                min_val=float(min_val),
                max_val=float(max_val),
                step=float(step),
                value=float(value),
                section_name=section_name,
            )

    def update_parameters(self, params: dict[str, dict[str, float | int | bool]]) -> None:
        """
        Update existing controls without creating or removing controls.

        This method is intended for lightweight value updates when the set of
        available parameters is already known. Missing controls are ignored.

        :param params: Mapping from parameter name to a configuration dictionary.
            Each dictionary should contain either a `value` or `default` entry.
        :return: None.
        """
        for name, cfg in params.items():
            if name not in self.controls:
                continue

            if isinstance(cfg, dict):
                value = cfg.get("value", cfg.get("default"))
            else:
                value = cfg

            entry = self.controls[name]

            if entry.kind == "slider":
                self.update_slider_value(name, float(value))
            elif entry.kind == "checkbox":
                self.set_checkbox_value(name, self._to_bool(value), entry.section_name)
            elif entry.kind == "label":
                self.set_label_value(name, value, entry.section_name)

    def add_or_update_slider(
            self,
            name: str,
            label_text: str,
            min_val: float,
            max_val: float,
            step: float,
            value: float,
            section_name: str,
    ) -> None:
        """Create a slider control, or update it in place if one with this name already exists."""
        if name in self.controls:
            existing = self.controls[name]
            if existing.kind == "slider":
                self.update_slider_value(name, value)
                return

            self.remove_control(name)

        self._add_slider(
            name=name,
            label_text=label_text,
            min_val=min_val,
            max_val=max_val,
            step=step,
            default=value,
            section_name=section_name,
        )

    def set_speed_conversion(self, meters_per_pixel_x: float, meters_per_pixel_y: float = 0.0) -> None:
        """
        Set (or clear) the px/s -> m/s conversion shown next to the speed
        slider, and whether the height slider's value is a real, known
        measurement or just a guessed simulation parameter -- then
        immediately refresh both labels.

        :param meters_per_pixel_x: Real-world meters represented by one
            dataset pixel, or 0/None if unknown (e.g. a non-georeferenced
            dataset), which hides the m/s suffix and marks height as
            estimated again.
        :param meters_per_pixel_y: Unused here (kept for parity with the
            signal that also feeds the info panel's velocity display).
        :return: None.
        """
        self._speed_meters_per_pixel = meters_per_pixel_x or 0.0

        for name in ("speed", "height"):
            entry = self.controls.get(name)
            if entry is None or entry.kind != "slider" or entry.range_info is None:
                continue

            idx = entry.slider.value()
            value = self._index_to_value(idx, entry.range_info.min_val, entry.range_info.step)
            self._refresh_slider_label(entry, value)

    def _refresh_slider_label(self, entry: ControlEntry, value: float) -> None:
        """
        Re-render a slider's label for `value`. While its value is being typed
        in the inline editor, the label shows just the name, since the editor
        next to it holds the value.
        """
        base_label = entry.label.text().split(":", 1)[0]

        if entry.editor is not None and entry.editor.is_editing():
            entry.label.setText(f"{base_label}:")
            return

        entry.label.setText(self._format_slider_label(entry.name, base_label, value, entry.range_info.decimals))

    def _format_slider_label(self, name: str, label_text: str, value: float, decimals: int) -> str:
        """
        Build a slider's label text.

        Adds a "~ X m/s" suffix for the speed slider, and an "Estimated"
        prefix for the height slider (dropping its "m" unit), whenever no
        px/s -> m/s conversion is currently known -- i.e. the active dataset
        isn't georeferenced, so the configured height is just a guessed
        simulation parameter rather than a real measurement.

        :param name: Control name (as used in `self.controls`).
        :param label_text: Human-readable label prefix (any previously added
            "Estimated " prefix is stripped and re-derived fresh).
        :param value: Current slider value (in the slider's native unit).
        :param decimals: Number of decimals to display for the native value.
        :return: Formatted label text.
        """
        known = self._speed_meters_per_pixel > 0

        if name == "speed":
            text = f"{label_text}: {value:.{decimals}f}"
            if known:
                text += f" (~ {value * self._speed_meters_per_pixel:.2f} m/s)"
            return text

        if name == "height":
            label_text = label_text.removeprefix("Estimated ")
            if known:
                return f"{label_text}: {value:.{decimals}f} m"
            return f"Estimated {label_text}: {value:.{decimals}f}"

        return f"{label_text}: {value:.{decimals}f}"

    def _add_slider(
            self,
            name: str,
            label_text: str,
            min_val: float,
            max_val: float,
            step: float,
            default: float,
            section_name: str,
    ) -> None:
        """Create a new slider control and its row, registering it in `self.controls`."""
        section = self.ensure_section(section_name)

        min_val = smart_round(min_val)
        max_val = smart_round(max_val)
        step = smart_round(step)
        default = smart_round(default)

        if max_val < min_val:
            min_val, max_val = max_val, min_val

        if step <= 0:
            span = max_val - min_val
            step = span / 100 if span else 1.0

        num_ticks = int(round((max_val - min_val) / step))
        num_ticks = max(1, num_ticks)

        decimals = decimals_from_step(step)

        default_idx = self._value_to_index(default, min_val, step, num_ticks)
        snapped = self._index_to_value(default_idx, min_val, step)

        label = DoubleClickLabel(self._format_slider_label(name, label_text, snapped, decimals))
        label.setToolTip("Double-click to type a value")

        editor = ValueEditor()

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, num_ticks)
        slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        slider.setValue(default_idx)

        range_info = SliderRangeInfo(
            min_val=min_val,
            max_val=max_val,
            step=step,
            num_ticks=num_ticks,
            decimals=decimals,
        )

        row = QHBoxLayout()
        row.addWidget(label)
        row.addWidget(editor)
        row.addWidget(slider)

        section.layout.addLayout(row)

        entry = ControlEntry(
            name=name,
            kind="slider",
            section_name=section_name,
            row_layout=row,
            label=label,
            slider=slider,
            range_info=range_info,
            editor=editor,
        )

        def current_value() -> float:
            return self._index_to_value(slider.value(), min_val, step)

        def on_change(idx: int) -> None:
            real_value = self._index_to_value(idx, min_val, step)
            self._refresh_slider_label(entry, real_value)
            self.slider_changed.emit(name, float(real_value))

        def begin_edit() -> None:
            if not slider.isEnabled():
                return
            editor.begin(f"{current_value():.{decimals}f}")
            self._refresh_slider_label(entry, current_value())

        def commit_edit(text: str) -> None:
            # Typed values are clamped to the slider's range and snapped to its
            # step, exactly like dragging; unparsable text just restores the label.
            try:
                typed = float(text.strip().replace(",", "."))
            except ValueError:
                typed = math.nan

            if not math.isfinite(typed):
                self._refresh_slider_label(entry, current_value())
                return

            old_idx = slider.value()
            self.update_slider_value(name, typed)
            if slider.value() != old_idx:
                self.slider_changed.emit(name, float(current_value()))

        slider.valueChanged.connect(on_change)
        label.double_clicked.connect(begin_edit)
        editor.committed.connect(commit_edit)
        editor.cancelled.connect(lambda: self._refresh_slider_label(entry, current_value()))

        self.controls[name] = entry
        self.slider_widgets[name] = (label, slider)

    def update_slider_value(self, name: str, value: float, emit: bool = False) -> None:
        """Snap `value` onto the slider's tick grid and update its label; optionally re-emit `slider_changed`."""
        entry = self.controls.get(name)

        if entry is None or entry.kind != "slider":
            return

        if entry.slider is None or entry.label is None or entry.range_info is None:
            return

        info = entry.range_info

        idx = self._value_to_index(
            value=value,
            min_val=info.min_val,
            step=info.step,
            num_ticks=info.num_ticks,
        )
        snapped = self._index_to_value(idx, info.min_val, info.step)

        entry.slider.blockSignals(True)
        entry.slider.setValue(idx)
        entry.slider.blockSignals(False)

        self._refresh_slider_label(entry, snapped)

        if emit:
            self.slider_changed.emit(name, float(snapped))

    def set_control_enabled(self, name: str, enabled: bool) -> None:
        entry = self.controls.get(name)
        if entry is None:
            return

        for widget in (entry.slider, entry.label):
            if widget is not None:
                widget.setEnabled(enabled)

    def set_checkbox_value(
            self,
            checkbox_name: str,
            value: bool,
            section_name: str,
            emit: bool = False,
    ) -> None:
        """Create a checkbox control, or update its checked state in place if one already exists."""
        section = self.ensure_section(section_name)

        if checkbox_name in self.controls:
            entry = self.controls[checkbox_name]

            if entry.kind != "checkbox":
                self.remove_control(checkbox_name)
            else:
                if entry.checkbox is None:
                    return

                entry.checkbox.blockSignals(True)
                entry.checkbox.setChecked(bool(value))
                entry.checkbox.blockSignals(False)

                if emit:
                    self.slider_changed.emit(checkbox_name, float(bool(value)))

                return

        cb = QCheckBox(prettify(checkbox_name))
        cb.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        cb.setChecked(bool(value))

        cb.stateChanged.connect(
            lambda _state, name=checkbox_name, checkbox=cb: self.slider_changed.emit(
                name,
                1.0 if checkbox.isChecked() else 0.0,
            )
        )

        row = QHBoxLayout()
        row.addWidget(cb)
        section.layout.addLayout(row)

        entry = ControlEntry(
            name=checkbox_name,
            kind="checkbox",
            section_name=section_name,
            row_layout=row,
            checkbox=cb,
        )

        self.controls[checkbox_name] = entry
        self.slider_widgets[checkbox_name] = (cb, None)

    def set_label_value(
            self,
            name: str,
            value: float | str | None,
            section_name: str,
    ) -> None:
        """Create a read-only value label, or update its text in place if one already exists."""
        section = self.ensure_section(section_name)
        text = self._format_value(value)

        if name in self.controls:
            entry = self.controls[name]

            if entry.kind != "label":
                self.remove_control(name)
            else:
                if entry.value_label is not None:
                    entry.value_label.setText(text)
                return

        name_label = QLabel(f"{prettify(name)}:")
        value_label = QLabel(text)
        value_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        row = QHBoxLayout()
        row.addWidget(name_label)
        row.addStretch(1)
        row.addWidget(value_label)

        section.layout.addLayout(row)

        entry = ControlEntry(
            name=name,
            kind="label",
            section_name=section_name,
            row_layout=row,
            label=name_label,
            value_label=value_label,
        )

        self.controls[name] = entry
        self.slider_widgets[name] = (name_label, None)

    def remove_control(self, name: str) -> None:
        """
        Remove a control from the UI and internal registries.

        The control's row layout and child widgets are deleted safely using Qt's
        deferred deletion mechanism.

        :param name: Internal control name to remove.
        :return: None.
        """
        entry = self.controls.pop(name, None)

        if entry is None:
            return

        self.slider_widgets.pop(name, None)

        section = self.sections.get(entry.section_name)
        if section is not None:
            section.layout.removeItem(entry.row_layout)

        self._clear_layout(entry.row_layout)

    def clear_section(self, section_name: str) -> None:
        """Remove every control belonging to `section_name`."""
        for name, entry in list(self.controls.items()):
            if entry.section_name == section_name:
                self.remove_control(name)

    def clear_all_controls(self) -> None:
        """Remove every control in the panel."""
        for name in list(self.controls.keys()):
            self.remove_control(name)

    def _clear_layout(self, layout: QLayout) -> None:
        """Recursively delete a layout's child widgets/layouts, then the layout itself."""
        while layout.count():
            item = layout.takeAt(0)

            widget = item.widget()
            child_layout = item.layout()

            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

            if child_layout is not None:
                self._clear_layout(child_layout)

        layout.deleteLater()

    def on_param_update(
            self,
            name: str,
            value: float,
            min_val: float,
            max_val: float,
            step: float,
            section_name: str,
    ) -> None:
        """Apply a live parameter update from the backend as a checkbox or slider change."""
        if self._is_checkbox_config(min_val, max_val, step):
            self.set_checkbox_value(name, self._to_bool(value), section_name)
            return

        self.add_or_update_slider(
            name=name,
            label_text=prettify(name),
            min_val=min_val,
            max_val=max_val,
            step=step,
            value=value,
            section_name=section_name,
        )

    def load_available_templates(self, templates: list[str]) -> None:
        self.set_dropdown_items("template", templates)

    def load_available_datasets(self, datasets: list[str]) -> None:
        self.set_dropdown_items("dataset", datasets)

    def load_available_models(self, models: list[str]) -> None:
        self.set_dropdown_items("model", models)

    def set_current_model(self, model: str) -> None:
        self._set_current_combo_value(self.model_dropdown, model)

    def set_current_dataset(self, dataset: str) -> None:
        self._set_current_combo_value(self.dataset_dropdown, dataset)

    def set_current_template(self, template: str) -> None:
        self._set_current_combo_value(self.template_dropdown, template)

    def set_dropdown_items(self, dropdown_name: str, items: list[str]) -> None:
        """
        Keeps the current selection if it is still in `items` (e.g. on "Refresh All");
        otherwise defaults to an empty "none selected" entry instead of auto-selecting
        the first real item.
        """
        combo = getattr(self, f"{dropdown_name}_dropdown", None)

        if combo is None:
            return

        current = combo.currentText()

        # Signals stay blocked: the selection itself doesn't change, so nothing should reload.
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("")
        combo.addItems([item for item in items if item != ""])  # dedup our own placeholder if re-passed in
        index = combo.findText(current) if current else -1
        combo.setCurrentIndex(max(index, 0))
        combo.blockSignals(False)

    def _set_current_combo_value(self, combo: QComboBox, value: str) -> None:
        index = combo.findText(value)
        if index != -1:
            combo.setCurrentIndex(index)

    def _is_checkbox_config(self, min_val: float | None, max_val: float | None, step: float | None) -> bool:
        """A checkbox-shaped parameter has min=0, max=1, step=1."""
        if min_val is None or max_val is None or step is None:
            return False

        return (
                smart_round(min_val) == 0
                and smart_round(max_val) == 1
                and smart_round(step) == 1
        )

    def _to_bool(self, value: str | float | bool) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on", "checked"}

        return bool(value)

    def _format_value(self, value: float | str | None) -> str:
        if isinstance(value, float):
            value = smart_round(value)
            return str(value)

        return "" if value is None else str(value)

    def _value_to_index(
            self,
            value: float,
            min_val: float,
            step: float,
            num_ticks: int,
    ) -> int:
        idx = int(round((smart_round(value) - min_val) / step))
        return max(0, min(idx, num_ticks))

    def _index_to_value(self, idx: int, min_val: float, step: float) -> float:
        return smart_round(min_val + idx * step)

    def set_section_visible(self, section_name: str, visible: bool) -> None:
        """
        Show or hide a dynamic parameter section by name.

        This hides both the section label and the group box.
        """

        section = self.sections.get(section_name)

        if section is None:
            return

        section.label.setVisible(visible)
        section.widget.setVisible(visible)
        section.scroll_area.setVisible(visible)

    def set_pid_visible(self, visible: bool) -> None:
        """
        Show or hide PID controls.

        The YAML section is expected to be called 'PID', based on the existing
        exclude_pid check in configure_sliders().
        """

        self.set_section_visible("PID", visible)
        self.set_pid_freemode_button.setVisible(visible)
        self.set_pid_waypoints_button.setVisible(visible)
        self._fit_refresh_buttons()

    def _fit_refresh_buttons(self) -> None:
        """
        Size the refresh-buttons area to exactly its visible buttons.

        The PID overwrite buttons are only shown on the PID tab; a fixed-size
        area either clipped them there or left an empty gap on other tabs.
        """
        layout = self.refresh_buttons_form_widget.layout()
        layout.invalidate()
        layout.activate()
        self.refresh_buttons_scroll_area.setFixedHeight(
            self.refresh_buttons_form_widget.sizeHint().height()
        )

    def set_simulation_visible(self, visible: bool) -> None:
        if self.button_panel_parameters is not None:
            self.button_panel_parameters.setVisible(visible)

    def set_demo_visible(self, visible: bool) -> None:
        if self.demo_panel is not None:
            self.demo_panel.setVisible(visible)
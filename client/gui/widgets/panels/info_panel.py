from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget, QGroupBox, QFormLayout, QLabel, QVBoxLayout, QScrollArea


class InfoPanel(QWidget):
    """
    Form-style panel for displaying live simulation and dataset information.

    The panel shows stable rows for dataset metadata, model state, drone
    velocity, drone position, and height. Rows are created once and updated in
    place to avoid GUI flickering.
    """

    def __init__(self, parent: QWidget | None = None, title: str = "") -> None:
        super().__init__(parent)

        self.group = QGroupBox(title)
        group_layout = QVBoxLayout()
        group_layout.setContentsMargins(0, 0, 0, 0)
        self.group.setLayout(group_layout)

        self.form_widget = QWidget()
        self.layout = QFormLayout()
        self.form_widget.setLayout(self.layout)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setWidget(self.form_widget)

        group_layout.addWidget(scroll_area)

        self.rows: dict[str, QLabel] = {}
        self.previous_creator = None

        # Real-world meters per dataset pixel, x and y. 0 means unknown (the
        # active dataset isn't georeferenced), in which case velocity is
        # shown in its native px/s only. Set via `set_speed_conversion`.
        self._meters_per_pixel_x: float = 0.0
        self._meters_per_pixel_y: float = 0.0

        container = QVBoxLayout()
        container.addWidget(self.group)
        container.setContentsMargins(0, 0, 0, 0)
        self.setLayout(container)

        self._create_rows()

    def _create_rows(self) -> None:
        """
        Create all stable rows once.
        After this, update_info only changes QLabel contents.
        """
        self._add_text_row("Dataset Name")
        self._add_text_row("Dataset Creator")
        self._add_text_row("Model On")
        self._add_text_row("Velocity X")
        self._add_text_row("Velocity Y")
        self._add_text_row("Velocity Z")
        self._add_text_row("X / Longitude")
        self._add_text_row("Y / Latitude")
        self._add_text_row("Height")
        self._add_text_row("FPS")

    def _add_text_row(self, label: str) -> None:
        """
        Add a labeled text row to the form.

        :param label: Row label shown on the left side of the form.
        :return: None.
        """
        value_label = QLabel("")
        value_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.rows[label] = value_label
        self.layout.addRow(QLabel(label), value_label)

    def update_info(
        self,
        velocity_x: str,
        velocity_y: str,
        velocity_z: str,
        pos_x: str,
        pos_y: str,
        pos_z: str,
        model_on: bool,
        dataset_name: str,
        dataset_creator: str,
    ) -> None:
        """
        Update all displayed info values.

        Existing QLabel widgets are reused, which avoids unnecessary widget
        recreation and reduces flickering during high-frequency updates.

        :param velocity_x: Current X velocity.
        :param velocity_y: Current Y velocity.
        :param velocity_z: Current Z velocity.
        :param pos_x: Current X position or longitude.
        :param pos_y: Current Y position or latitude.
        :param pos_z: Current height/Z position.
        :param model_on: Whether analyzer/model inference is enabled.
        :param dataset_name: Active dataset name.
        :param dataset_creator: Dataset creator name or partner identifier.
        :return: None.
        """
        self._set_text("Dataset Name", dataset_name)
        self._set_creator("Dataset Creator", dataset_creator)
        self._set_text("Model On", model_on)

        self._set_velocity("Velocity X", velocity_x, self._meters_per_pixel_x)
        self._set_velocity("Velocity Y", velocity_y, self._meters_per_pixel_y)
        self._set_text("Velocity Z", velocity_z)

        self._set_text("X / Longitude", pos_x)
        self._set_text("Y / Latitude", pos_y)
        self._set_text("Height", pos_z)

    def set_fps(self, fps: float) -> None:
        self._set_text("FPS", f"{fps:.1f}")

    def set_speed_conversion(self, meters_per_pixel_x: float, meters_per_pixel_y: float) -> None:
        """
        Set (or clear) the px/s -> m/s conversion shown next to Velocity X/Y.

        :param meters_per_pixel_x: Real-world meters represented by one
            dataset pixel along X, or 0/None if unknown.
        :param meters_per_pixel_y: Same, along Y.
        :return: None.
        """
        self._meters_per_pixel_x = meters_per_pixel_x or 0.0
        self._meters_per_pixel_y = meters_per_pixel_y or 0.0

    def _set_velocity(self, label: str, value: str | float, meters_per_pixel: float) -> None:
        """
        Update a velocity row, appending "(~ X m/s)" when a px/s -> m/s
        conversion is currently known.

        :param label: Row label.
        :param value: Velocity value (native px/s, as a string or number).
        :param meters_per_pixel: Conversion factor for this axis, or 0 if unknown.
        :return: None.
        """
        text = str(value)

        if meters_per_pixel > 0:
            try:
                text += f" (~ {float(value) * meters_per_pixel:.3f} m/s)"
            except (TypeError, ValueError):
                pass

        self._set_text(label, text)

    def _set_text(self, label: str, value: str | float | bool) -> None:
        """Update `label`'s row text, creating the row first if it doesn't exist yet."""
        widget = self.rows.get(label)
        if widget is None:
            self._add_text_row(label)
            widget = self.rows[label]

        new_text = str(value)

        # Avoid repainting if nothing changed.
        if widget.text() != new_text:
            widget.setText(new_text)

    def _set_creator(self, label: str, dataset_creator: str) -> None:
        """Update the creator row, but only repaint it when the creator actually changes."""
        creator_text = str(dataset_creator)

        # Only update when the creator actually changes.
        if creator_text == self.previous_creator:
            return

        self.previous_creator = creator_text
        self._set_text(label, creator_text)

    def clear(self) -> None:
        """
        Clear values, but keep the row widgets alive.
        This prevents flickering when data comes back.
        """
        for widget in self.rows.values():
            widget.clear()

        self.previous_creator = None
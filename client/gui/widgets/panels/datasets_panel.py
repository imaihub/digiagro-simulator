import math
import os
import threading

from PyQt6.QtCore import Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QMouseEvent
from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from client.core.clients.dataset_provider_client import DatasetProviderClient
from client.gui.image_loading import load_pixmap
from client.proto.datasetprovider_pb2 import GetDatasetDetailsResponse
from elements.image_io import list_dataset_images

THUMBNAIL_SIZE = 120
BROWSER_COLUMNS = 6
BROWSER_PAGE_SIZE = 42  # 7 rows of 6 -- a deliberately small batch per "Load More" click.

# (field name, label, placeholder); field names match the proto request fields.
CAMERA_PARAM_INPUTS = (
    ("fov", "FOV (deg)", "e.g. 60"),
    ("focal_length", "Focal length (mm)", "e.g. 35"),
    ("sensor_width_metric", "Sensor width (mm)", "e.g. 35"),
    ("sensor_height_metric", "Sensor height (mm)", "e.g. 35"),
    ("sensor_width_pixels", "Sensor width (px)", "e.g. 4000"),
    ("sensor_height_pixels", "Sensor height (px)", "e.g. 4000"),
    ("height", "Capture height (m)", "e.g. 16"),
)
CAMERA_PARAM_PAIRS = (
    ("sensor_width_pixels", "sensor_height_pixels"),
    ("sensor_width_metric", "sensor_height_metric"),
)


CANCELLED_MESSAGE = "Cancelled."


class ClickableThumbnail(QLabel):
    """Opens its image in the OS's default viewer when clicked."""

    def __init__(self, image_path: str) -> None:
        super().__init__()
        self.image_path = image_path
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.image_path))


class DatasetsPanel(QWidget):
    """Tab for managing datasets: listing, adding, editing, removing, and browsing source images."""

    dataset_added = pyqtSignal()
    dataset_removed = pyqtSignal()

    # Marshal progress from the background add thread onto the GUI thread.
    _add_progress = pyqtSignal(str, int, int)
    _add_finished = pyqtSignal(bool, str, int, int, int)  # success, error, image_count, bound_w, bound_h

    def __init__(self, dataset_provider_client: DatasetProviderClient | None) -> None:
        super().__init__()

        self.dataset_provider_client = dataset_provider_client

        # Only file paths are listed up front; thumbnails render a page at a time.
        self._browsed_files: list[str] = []
        self._browsed_loaded_count = 0

        # None means the form is in "Add Dataset" mode instead of editing.
        self._editing_key: str | None = None

        # The in-flight AddDataset/UpdateDataset stream, kept so it can be cancelled.
        self._active_call = None
        self._cancel_requested = False

        self.dataset_list = QListWidget()

        self.form_group = QGroupBox("Add Dataset")
        self.name_field = QLineEdit()
        self.name_field.setPlaceholderText("Name (used as the dataset key)")
        self.creator_field = QLineEdit()
        self.creator_field.setPlaceholderText("Creator (optional)")
        self.path_field = QLineEdit()
        self.path_field.setPlaceholderText("Path to an image folder or a .tif file")
        self.type_dropdown = QComboBox()
        self.type_dropdown.addItems(["basic", "geotiff"])
        # A menu rather than one dialog: Qt's file dialogs pick either files or
        # folders, never both, and which one is wanted shouldn't depend on
        # having set the Type dropdown first.
        self.browse_button = QPushButton("Browse...")
        browse_menu = QMenu(self.browse_button)
        browse_menu.addAction("Image folder...", self._browse_for_folder)
        browse_menu.addAction("GeoTIFF file (.tif)...", self._browse_for_tif)
        self.browse_button.setMenu(browse_menu)
        self.browse_button.setStyleSheet("padding-right: 22px;")  # room for the menu arrow

        self.camera_param_fields: dict[str, QLineEdit] = {}
        for field, _label, placeholder in CAMERA_PARAM_INPUTS:
            line_edit = QLineEdit()
            line_edit.setPlaceholderText(f"Optional -- {placeholder}")
            self.camera_param_fields[field] = line_edit

        self.add_button = QPushButton("Add Dataset")
        self.cancel_edit_button = QPushButton("Cancel Edit")
        self.cancel_edit_button.setVisible(False)
        self.cancel_build_button = QPushButton("Cancel")
        self.cancel_build_button.setToolTip("Stop building the dataset; nothing is saved.")
        self.cancel_build_button.setVisible(False)
        self.edit_button = QPushButton("Edit Selected")
        self.remove_button = QPushButton("Remove Selected")
        self.refresh_button = QPushButton("Refresh")

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.status_label = QLabel("")

        self.stats_label = QLabel("")
        self.stats_label.setWordWrap(True)

        self.browser_layout = QGridLayout()
        browser_container = QWidget()
        browser_container.setLayout(self.browser_layout)
        self.browser_scroll = QScrollArea()
        self.browser_scroll.setWidgetResizable(True)
        self.browser_scroll.setWidget(browser_container)
        self.load_more_button = QPushButton("Load More Images")
        self.load_more_button.setVisible(False)

        self._setup_layout()
        self._connect_internal_signals()

        if self.dataset_provider_client is None:
            self.status_label.setText(
                "Could not connect to DatasetProvider -- dataset management is unavailable."
            )
            self.setEnabled(False)
        else:
            self.refresh_datasets()

    def _setup_layout(self) -> None:
        root_layout = QHBoxLayout()

        left_column = QVBoxLayout()

        list_group = QGroupBox("Datasets")
        list_layout = QVBoxLayout()
        list_layout.addWidget(self.dataset_list)

        list_buttons = QHBoxLayout()
        list_buttons.addWidget(self.refresh_button)
        list_buttons.addWidget(self.edit_button)
        list_buttons.addWidget(self.remove_button)
        list_layout.addLayout(list_buttons)
        list_group.setLayout(list_layout)

        add_layout = QVBoxLayout()
        add_layout.addWidget(self.name_field)
        add_layout.addWidget(self.creator_field)

        path_layout = QHBoxLayout()
        path_layout.addWidget(self.path_field, stretch=1)
        path_layout.addWidget(self.browse_button)
        add_layout.addLayout(path_layout)

        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("Type"))
        type_layout.addWidget(self.type_dropdown)
        add_layout.addLayout(type_layout)

        camera_group = QGroupBox("Camera Parameters (optional)")
        camera_grid = QGridLayout()
        for index, (field, label, _placeholder) in enumerate(CAMERA_PARAM_INPUTS):
            row, column = divmod(index, 2)
            camera_grid.addWidget(QLabel(label), row, column * 2)
            camera_grid.addWidget(self.camera_param_fields[field], row, column * 2 + 1)
        camera_group.setLayout(camera_grid)
        add_layout.addWidget(camera_group)

        buttons_layout = QHBoxLayout()
        buttons_layout.addWidget(self.add_button)
        buttons_layout.addWidget(self.cancel_edit_button)
        buttons_layout.addWidget(self.cancel_build_button)
        add_layout.addLayout(buttons_layout)

        add_layout.addWidget(self.progress_bar)
        add_layout.addWidget(self.status_label)
        self.form_group.setLayout(add_layout)

        left_column.addWidget(list_group, stretch=1)
        left_column.addWidget(self.form_group)

        left_widget = QWidget()
        left_widget.setLayout(left_column)

        browser_group = QGroupBox("Explore Images")
        browser_group_layout = QVBoxLayout()
        browser_group_layout.addWidget(self.stats_label)
        browser_group_layout.addWidget(self.browser_scroll, stretch=1)
        browser_group_layout.addWidget(self.load_more_button)
        browser_group.setLayout(browser_group_layout)

        splitter = QSplitter()
        splitter.addWidget(left_widget)
        splitter.addWidget(browser_group)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

        root_layout.addWidget(splitter)
        self.setLayout(root_layout)

    def _connect_internal_signals(self) -> None:
        self.path_field.textChanged.connect(self._sync_type_with_path)
        self.add_button.clicked.connect(self._on_add_clicked)
        self.cancel_edit_button.clicked.connect(self._exit_edit_mode)
        self.cancel_build_button.clicked.connect(self._on_cancel_build_clicked)
        self.edit_button.clicked.connect(self._on_edit_clicked)
        self.remove_button.clicked.connect(self._on_remove_clicked)
        self.refresh_button.clicked.connect(self.refresh_datasets)
        self.dataset_list.itemClicked.connect(self._on_dataset_selected)
        self.load_more_button.clicked.connect(self._load_more_thumbnails)
        self._add_progress.connect(self._on_add_progress)
        self._add_finished.connect(self._on_add_finished)

    def refresh_datasets(self) -> None:
        if self.dataset_provider_client is None:
            return

        self.dataset_list.clear()
        for key in self.dataset_provider_client.get_dataset_options():
            self.dataset_list.addItem(key)

    def _browse_for_folder(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select an image folder")
        if path:
            self.path_field.setText(path)
            self.type_dropdown.setCurrentText("basic")

    def _browse_for_tif(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select a GeoTIFF file", "", "TIFF files (*.tif)")
        if path:
            self.path_field.setText(path)

    def _sync_type_with_path(self, path: str) -> None:
        """A `.tif` path can only be a GeoTIFF dataset, so select that type for it."""
        if path.strip().lower().endswith(".tif"):
            self.type_dropdown.setCurrentText("geotiff")

    def _on_edit_clicked(self) -> None:
        """Load the selected dataset's details into the form and switch it into edit mode."""
        item = self.dataset_list.currentItem()
        if item is None:
            QMessageBox.information(self, "No dataset selected", "Select a dataset to edit first.")
            return

        key = item.text()
        details = self.dataset_provider_client.get_dataset_details(key)
        if details is None:
            QMessageBox.critical(self, "Failed to load dataset", f"Could not load details for '{key}'.")
            return

        self._editing_key = key
        self.name_field.setText(key)
        self.creator_field.setText(details.creator)
        self.path_field.setText(details.path)
        self.type_dropdown.setCurrentText(details.data_type)
        self._populate_camera_param_fields(details)

        self.form_group.setTitle(f"Edit Dataset: {key}")
        self.add_button.setText("Save Changes")
        self.cancel_edit_button.setVisible(True)

    def _populate_camera_param_fields(self, details: GetDatasetDetailsResponse) -> None:
        # Blank means unset on the entry (default applies), not 0.
        for field, _label, _placeholder in CAMERA_PARAM_INPUTS:
            line_edit = self.camera_param_fields[field]
            if details.HasField(field):
                line_edit.setText(str(getattr(details, field)))
            else:
                line_edit.clear()

    def _clear_camera_param_fields(self) -> None:
        for line_edit in self.camera_param_fields.values():
            line_edit.clear()

    def _collect_camera_params(self) -> dict:
        """Returns filled-in fields as {field: value}. Raises ValueError for a bad number or an incomplete pair."""
        camera_params: dict[str, float] = {}
        labels = {field: label for field, label, _placeholder in CAMERA_PARAM_INPUTS}

        for field, label, _placeholder in CAMERA_PARAM_INPUTS:
            text = self.camera_param_fields[field].text().strip()
            if not text:
                continue
            try:
                camera_params[field] = float(text)
            except ValueError:
                raise ValueError(f"'{label}' must be a number.")

        for field_a, field_b in CAMERA_PARAM_PAIRS:
            has_a, has_b = field_a in camera_params, field_b in camera_params
            if has_a != has_b:
                given, missing = (field_a, field_b) if has_a else (field_b, field_a)
                raise ValueError(
                    f"'{labels[given]}' was given without '{labels[missing]}' -- "
                    f"these must be specified together, or both left blank "
                    f"to use the defaults."
                )

        return camera_params

    def _exit_edit_mode(self) -> None:
        self._editing_key = None
        self.name_field.clear()
        self.creator_field.clear()
        self.path_field.clear()
        self._clear_camera_param_fields()
        self.form_group.setTitle("Add Dataset")
        self.add_button.setText("Add Dataset")
        self.cancel_edit_button.setVisible(False)
        self.cancel_build_button = QPushButton("Cancel")
        self.cancel_build_button.setToolTip("Stop building the dataset; nothing is saved.")
        self.cancel_build_button.setVisible(False)

    def _on_add_clicked(self) -> None:
        """Validate the form and start the add/update RPC on a background thread."""
        editing_key = self._editing_key
        name = self.name_field.text().strip()
        key = editing_key if editing_key is not None else name
        # Renaming: the entry is still looked up by its old key.
        new_key = name if editing_key is not None and name != editing_key else ""
        path = self.path_field.text().strip()
        creator = self.creator_field.text().strip()
        data_type = self.type_dropdown.currentText()

        if not name or not path:
            QMessageBox.warning(self, "Missing information", "Name and path are required.")
            return

        try:
            camera_params = self._collect_camera_params()
        except ValueError as e:
            QMessageBox.warning(self, "Invalid camera parameters", str(e))
            return

        self._set_building(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate until the first progress update sets a real range.
        self.status_label.setText("Starting...")

        threading.Thread(
            target=self._run_add,
            args=(key, path, creator, data_type, camera_params, editing_key is not None, new_key),
            daemon=True,
        ).start()

    def _set_building(self, building: bool) -> None:
        """Lock the form while a dataset builds, offering Cancel instead."""
        for widget in (
            self.add_button,
            self.cancel_edit_button,
            self.edit_button,
            self.remove_button,
            self.name_field,
            self.path_field,
            self.browse_button,
            self.type_dropdown,
        ):
            widget.setEnabled(not building)
        self.cancel_build_button.setVisible(building)
        self.cancel_build_button.setEnabled(True)

    def _on_cancel_build_clicked(self) -> None:
        """Cancel the in-flight build; DatasetProvider then rolls the entry back and removes partial files."""
        self._cancel_requested = True
        self.cancel_build_button.setEnabled(False)
        self.status_label.setText("Cancelling...")
        call = self._active_call
        if call is not None:
            call.cancel()

    def _run_add(
        self, key: str, path: str, creator: str, data_type: str, camera_params: dict, is_edit: bool, new_key: str = ""
    ) -> None:
        # Runs on a background thread -- the streaming call blocks while iterating.
        self._cancel_requested = False
        try:
            call = (
                self.dataset_provider_client.update_dataset(
                    key=key, path=path, creator=creator, data_type=data_type, camera_params=camera_params, new_key=new_key
                )
                if is_edit
                else self.dataset_provider_client.add_dataset(
                    key=key, path=path, creator=creator, data_type=data_type, camera_params=camera_params
                )
            )
            self._active_call = call
            if self._cancel_requested:  # Cancel clicked before the call existed.
                call.cancel()
            for item in call:
                if item.done:
                    self._add_finished.emit(item.success, item.error_message, item.image_count, item.bound_width, item.bound_height)
                    return
                self._add_progress.emit(item.stage, item.current, item.total)

            self._add_finished.emit(False, "Stream ended without a final response.", 0, 0, 0)
        except Exception as e:
            if self._cancel_requested:
                self._add_finished.emit(False, CANCELLED_MESSAGE, 0, 0, 0)
            else:
                self._add_finished.emit(False, str(e), 0, 0, 0)
        finally:
            self._active_call = None

    def _on_add_progress(self, stage: str, current: int, total: int) -> None:
        """Update the progress bar/status label from a streamed `AddDatasetProgress` message."""
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(current)
            self.status_label.setText(f"{stage}: {current}/{total}")
        else:
            self.status_label.setText(stage)

    def _on_add_finished(self, success: bool, error_message: str, image_count: int, bound_width: int, bound_height: int) -> None:
        """Handle the final streamed message: show the result and refresh the list/browser on success."""
        self._set_building(False)
        was_editing = self._editing_key is not None

        if not success and error_message == CANCELLED_MESSAGE:
            self.progress_bar.setVisible(False)
            self.status_label.setText("Cancelled -- nothing was saved.")
            return

        if success:
            key = self.name_field.text().strip()
            path = self.path_field.text().strip()
            creator = self.creator_field.text().strip() or "Unknown"

            self.status_label.setText("Saved successfully." if was_editing else "Added successfully.")
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(1)
            self._exit_edit_mode()
            self.refresh_datasets()
            self.dataset_added.emit()

            if not image_count:
                # Metadata-only edit -- no rebuild, so estimate stats instead.
                image_count, bound_width, bound_height = self._estimate_basic_dataset_stats(path)
            self._show_stats(source=path, creator=creator, image_count=image_count, bound_width=bound_width, bound_height=bound_height)
            self._start_browsing(path)

            matching_items = self.dataset_list.findItems(key, Qt.MatchFlag.MatchExactly)
            if matching_items:
                self.dataset_list.setCurrentItem(matching_items[0])
        else:
            self.progress_bar.setVisible(False)
            self.status_label.setText(f"Failed: {error_message}")
            QMessageBox.critical(self, "Failed to save dataset" if was_editing else "Failed to add dataset", error_message)

    def _on_remove_clicked(self) -> None:
        """Confirm and remove the selected dataset's config entry."""
        item = self.dataset_list.currentItem()
        if item is None:
            QMessageBox.information(self, "No dataset selected", "Select a dataset to remove first.")
            return

        key = item.text()
        confirm = QMessageBox.question(
            self,
            "Remove dataset",
            f"Remove '{key}' from the dataset list?\n\n"
            f"This only removes the config entry -- source images and any "
            f"generated cache files are left on disk untouched.",
        )
        if confirm != QMessageBox.StandardButton.Yes:
            return

        success, error_message = self.dataset_provider_client.remove_dataset(key)
        if success:
            self.refresh_datasets()
            self.dataset_removed.emit()
            self.stats_label.setText("")
            self._clear_browser()
        else:
            QMessageBox.critical(self, "Failed to remove dataset", error_message)

    def _on_dataset_selected(self, item: QListWidgetItem) -> None:
        """Show the selected dataset's stats and start browsing its source images."""
        key = item.text()
        details = self.dataset_provider_client.get_dataset_details(key)
        if details is None:
            self.stats_label.setText(f"Could not load details for '{key}'.")
            self._clear_browser()
            return

        if details.data_type == "geotiff":
            self.stats_label.setText(
                f"Source: {details.path}\nCreator: {details.creator}\nType: geotiff (single georeferenced file)"
            )
            self._clear_browser()
            return

        image_count, bound_width, bound_height = self._estimate_basic_dataset_stats(details.path)
        self._show_stats(
            source=details.path,
            creator=details.creator,
            image_count=image_count,
            bound_width=bound_width,
            bound_height=bound_height,
        )
        self._start_browsing(details.path)

    def _show_stats(self, source: str, creator: str, image_count: int, bound_width: int, bound_height: int) -> None:
        """Render dataset stats into `self.stats_label`."""
        self.stats_label.setText(
            f"Source: {source}\n"
            f"Creator: {creator}\n"
            f"Images: {image_count}\n"
            f"Bound size: {bound_width} x {bound_height} px"
        )

    def _estimate_basic_dataset_stats(self, path: str) -> tuple[int, int, int]:
        """Estimate (image_count, bound_width, bound_height) for a "basic" dataset without building its memmap."""
        files = self._list_dataset_images(path)
        if not files:
            return 0, 0, 0

        pixmap = load_pixmap(files[0])
        if pixmap.isNull():
            return len(files), 0, 0

        grid_size = math.ceil(math.sqrt(len(files)))
        return len(files), grid_size * pixmap.width(), grid_size * pixmap.height()

    def _list_dataset_images(self, path: str) -> list[str]:
        """List a "basic" dataset's image files (subdirectories first, else flat), excluding minimaps."""
        return list_dataset_images(path)

    def _start_browsing(self, path: str) -> None:
        self._browsed_files = self._list_dataset_images(path)
        self._browsed_loaded_count = 0
        self._clear_browser()
        self._load_more_thumbnails()

    def _clear_browser(self) -> None:
        """Remove all rendered thumbnails and reset the browser's paging state."""
        self._browsed_files = []
        self._browsed_loaded_count = 0
        self.load_more_button.setVisible(False)
        while self.browser_layout.count():
            item = self.browser_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _load_more_thumbnails(self) -> None:
        """Render the next page (`BROWSER_PAGE_SIZE`) of thumbnails for the currently browsed dataset."""
        start = self._browsed_loaded_count
        end = min(start + BROWSER_PAGE_SIZE, len(self._browsed_files))

        for index in range(start, end):
            path = self._browsed_files[index]
            container = QWidget()
            layout = QVBoxLayout()
            layout.setContentsMargins(2, 2, 2, 2)

            thumbnail = ClickableThumbnail(path)
            pixmap = load_pixmap(path)
            if pixmap.isNull():
                thumbnail.setText("(failed to load)")
            else:
                thumbnail.setPixmap(
                    pixmap.scaled(
                        THUMBNAIL_SIZE,
                        THUMBNAIL_SIZE,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                )
            thumbnail.setToolTip(path)
            layout.addWidget(thumbnail)

            path_label = QLabel(os.path.basename(path))
            path_label.setToolTip(path)
            path_label.setStyleSheet("font-size: 9px;")
            path_label.setWordWrap(True)
            layout.addWidget(path_label)

            container.setLayout(layout)
            self.browser_layout.addWidget(container, index // BROWSER_COLUMNS, index % BROWSER_COLUMNS)

        self._browsed_loaded_count = end

        remaining = len(self._browsed_files) - self._browsed_loaded_count
        self.load_more_button.setVisible(remaining > 0)
        if remaining > 0:
            self.load_more_button.setText(f"Load More Images ({remaining} remaining)")

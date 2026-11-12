import os
import subprocess
import sys
import threading
from pathlib import Path

import yaml
from PyQt6.QtCore import Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QMouseEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from client.gui.image_loading import load_pixmap

REPO_ROOT = Path(__file__).resolve().parents[4]
IMAGE_ANALYSIS_SCRIPT = REPO_ROOT / "image_analysis.py"
ANALYZER_CONFIG_PATH = REPO_ROOT / "analyzer" / "config" / "config.yaml"

THUMBNAIL_SIZE = 160
THUMBNAIL_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jxl", ".avif"}
MAX_THUMBNAILS = 200
GALLERY_COLUMNS = 3  # original/processed pairs per row

FALLBACK_PARAMETERS = {"threshold": "0.07"}


class ClickableThumbnail(QLabel):
    """Opens its image in the OS's default viewer when clicked."""

    def __init__(self, image_path: str) -> None:
        super().__init__()
        self.image_path = image_path
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.image_path))


class AnalysisPanel(QWidget):
    """Runs `image_analysis.py` as a subprocess so a crash/hang there can't take down the GUI."""

    _log_line = pyqtSignal(str)
    _run_finished = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()

        self._process: subprocess.Popen | None = None
        self._run_history: list[tuple[str, str]] = []  # (label, output_folder)

        self.single_image_checkbox = QCheckBox("Single image")
        self.input_folder_field = QLineEdit()
        self.input_folder_field.setPlaceholderText("Input folder")
        self.output_folder_field = QLineEdit()
        self.output_folder_field.setPlaceholderText("Output folder")
        self.model_dropdown = QComboBox()
        self.extensions_field = QLineEdit(".jpg,.png,.avif")

        self.parameters_table = QTableWidget(0, 2)
        self.parameters_table.setHorizontalHeaderLabels(["Parameter", "Value"])
        self.parameters_table.horizontalHeader().setStretchLastSection(True)
        self.parameters_table.setMaximumHeight(160)
        self.add_parameter_button = QPushButton("Add Parameter")
        self.remove_parameter_button = QPushButton("Remove Selected")

        self.run_button = QPushButton("Run")
        self.stop_button = QPushButton("Stop")
        self.stop_button.setEnabled(False)

        self.log_list = QListWidget()

        self.gallery_layout = QGridLayout()
        gallery_container = QWidget()
        gallery_container.setLayout(self.gallery_layout)
        self.gallery_scroll = QScrollArea()
        self.gallery_scroll.setWidgetResizable(True)
        self.gallery_scroll.setWidget(gallery_container)

        self.history_dropdown = QComboBox()
        self.history_dropdown.addItem("Previous results (this session)...")
        self.load_previous_button = QPushButton("Load Output Folder...")

        self._setup_layout()
        self._connect_internal_signals()

    def load_available_models(self, models: list[str]) -> None:
        """Repopulate the model dropdown, keeping the current selection if it's still available."""
        current = self.model_dropdown.currentText()
        self.model_dropdown.clear()
        self.model_dropdown.addItems(models)
        if current in models:
            self.model_dropdown.setCurrentText(current)

    def _on_model_changed(self, model_key: str) -> None:
        # Reads config.yaml directly rather than the live Analyzer's active model,
        # so previewing a different model's parameters doesn't disrupt the simulation.
        self.parameters_table.setRowCount(0)

        if not model_key:
            return

        parameters = self._read_model_parameters(model_key)
        for key, value in parameters.items():
            self._add_parameter_row(key, value)

    def _read_model_parameters(self, model_key: str) -> dict[str, str]:
        """Read a model's `dynamic_options` default values from the analyzer config; `FALLBACK_PARAMETERS` on error."""
        try:
            with open(ANALYZER_CONFIG_PATH, "r", encoding="utf-8") as file:
                config = yaml.safe_load(file)

            model_config = config.get("models", {}).get(model_key, {})
            dynamic_options = model_config.get("dynamic_options", {})

            return {
                key: str(options["value"])
                for key, options in dynamic_options.items()
                if isinstance(options, dict) and "value" in options
            }
        except Exception as e:
            self._append_log(f"Could not read parameters for '{model_key}' from {ANALYZER_CONFIG_PATH}: {e}")
            return dict(FALLBACK_PARAMETERS)

    def _setup_layout(self) -> None:
        root_layout = QVBoxLayout()

        form_group = QGroupBox("Run Image Analysis")
        form_layout = QVBoxLayout()

        input_layout = QHBoxLayout()
        input_layout.addWidget(self.single_image_checkbox)
        input_layout.addWidget(self.input_folder_field, stretch=1)
        input_browse = QPushButton("Browse...")
        input_browse.clicked.connect(self._browse_input)
        input_layout.addWidget(input_browse)
        form_layout.addLayout(input_layout)

        output_layout = QHBoxLayout()
        output_layout.addWidget(self.output_folder_field, stretch=1)
        output_browse = QPushButton("Browse...")
        output_browse.clicked.connect(lambda: self._browse_folder(self.output_folder_field))
        output_layout.addWidget(output_browse)
        form_layout.addLayout(output_layout)

        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("Model"))
        model_layout.addWidget(self.model_dropdown, stretch=1)
        form_layout.addLayout(model_layout)

        extensions_layout = QHBoxLayout()
        extensions_layout.addWidget(QLabel("Extensions (comma-separated)"))
        extensions_layout.addWidget(self.extensions_field, stretch=1)
        form_layout.addLayout(extensions_layout)

        form_layout.addWidget(QLabel("Model Parameters"))
        form_layout.addWidget(self.parameters_table)
        parameter_buttons = QHBoxLayout()
        parameter_buttons.addWidget(self.add_parameter_button)
        parameter_buttons.addWidget(self.remove_parameter_button)
        form_layout.addLayout(parameter_buttons)

        buttons_layout = QHBoxLayout()
        buttons_layout.addWidget(self.run_button)
        buttons_layout.addWidget(self.stop_button)
        form_layout.addLayout(buttons_layout)

        self.progress_status_label = QLabel("")
        form_layout.addWidget(self.progress_status_label)

        history_layout = QHBoxLayout()
        history_layout.addWidget(self.history_dropdown, stretch=1)
        history_layout.addWidget(self.load_previous_button)
        form_layout.addLayout(history_layout)

        form_group.setLayout(form_layout)

        results_splitter = QSplitter()

        log_group = QGroupBox("Log")
        log_layout = QVBoxLayout()
        log_layout.addWidget(self.log_list)
        log_group.setLayout(log_layout)

        gallery_group = QGroupBox("Results (original | processed)")
        gallery_group_layout = QVBoxLayout()
        gallery_group_layout.addWidget(self.gallery_scroll)
        gallery_group.setLayout(gallery_group_layout)

        results_splitter.addWidget(log_group)
        results_splitter.addWidget(gallery_group)

        root_layout.addWidget(form_group)
        root_layout.addWidget(results_splitter, stretch=1)
        self.setLayout(root_layout)

    def _connect_internal_signals(self) -> None:
        self.run_button.clicked.connect(self._on_run_clicked)
        self.stop_button.clicked.connect(self._on_stop_clicked)
        self.add_parameter_button.clicked.connect(lambda: self._add_parameter_row("", ""))
        self.remove_parameter_button.clicked.connect(self._on_remove_parameter_clicked)
        self.load_previous_button.clicked.connect(self._on_load_previous_clicked)
        self.history_dropdown.activated.connect(self._on_history_selected)
        self.model_dropdown.currentTextChanged.connect(self._on_model_changed)
        self._log_line.connect(self._append_log)
        self._run_finished.connect(self._on_run_finished)

    def _add_parameter_row(self, key: str, value: str) -> None:
        row = self.parameters_table.rowCount()
        self.parameters_table.insertRow(row)
        self.parameters_table.setItem(row, 0, QTableWidgetItem(key))
        self.parameters_table.setItem(row, 1, QTableWidgetItem(value))

    def _on_remove_parameter_clicked(self) -> None:
        selected_rows = sorted({index.row() for index in self.parameters_table.selectedIndexes()}, reverse=True)
        for row in selected_rows:
            self.parameters_table.removeRow(row)

    def _collect_parameters(self) -> list[str]:
        """Collect the parameters table's rows as `["key=value", ...]`, skipping incomplete rows."""
        params = []
        for row in range(self.parameters_table.rowCount()):
            key_item = self.parameters_table.item(row, 0)
            value_item = self.parameters_table.item(row, 1)
            key = key_item.text().strip() if key_item else ""
            value = value_item.text().strip() if value_item else ""
            if key and value:
                params.append(f"{key}={value}")
        return params

    def _browse_folder(self, field: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select folder")
        if path:
            field.setText(path)

    def _browse_input(self) -> None:
        """Open a file picker for a single image, or a folder picker, depending on the checkbox."""
        if self.single_image_checkbox.isChecked():
            path, _ = QFileDialog.getOpenFileName(self, "Select an image")
            if path:
                self.input_folder_field.setText(path)
        else:
            self._browse_folder(self.input_folder_field)

    def _on_run_clicked(self) -> None:
        """Validate the form and start `image_analysis.py` as a subprocess on a background thread."""
        input_folder = self.input_folder_field.text().strip()
        output_folder = self.output_folder_field.text().strip()
        model = self.model_dropdown.currentText()
        extensions = [e.strip() for e in self.extensions_field.text().split(",") if e.strip()]
        parameters = self._collect_parameters()

        if not input_folder or not output_folder:
            self._append_log("Input and output folders are required.")
            return

        if not extensions:
            extensions = [".jpg", ".png", ".avif"]

        self.log_list.clear()
        self._clear_gallery()
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.progress_status_label.setText("Running...")

        threading.Thread(
            target=self._run_analysis,
            args=(input_folder, output_folder, model, extensions, parameters),
            daemon=True,
        ).start()

    def _on_stop_clicked(self) -> None:
        if self._process is not None:
            self._process.terminate()

    def _run_analysis(
        self,
        input_folder: str,
        output_folder: str,
        model: str,
        extensions: list[str],
        parameters: list[str],
    ) -> None:
        """Run `image_analysis.py` as a subprocess, streaming its stdout to the log and emitting `_run_finished`."""
        command = [
            sys.executable, str(IMAGE_ANALYSIS_SCRIPT),
            "--input-folder", input_folder,
            "--output-folder", output_folder,
            "--extensions", *extensions,
        ]
        if model:
            command += ["--model", model]
        for param in parameters:
            command += ["--param", param]

        return_code = -1
        try:
            self._process = subprocess.Popen(
                command,
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            for line in self._process.stdout:
                self._log_line.emit(line.rstrip())

            self._process.wait()
            return_code = self._process.returncode
        except Exception as e:
            self._log_line.emit(f"Failed to run image_analysis.py: {e}")
        finally:
            self._process = None
            self._run_finished.emit(return_code)

    def _append_log(self, line: str) -> None:
        self.log_list.addItem(line)
        self.log_list.scrollToBottom()

    def _on_run_finished(self, return_code: int) -> None:
        """Restore the run/stop button states, populate the gallery, and record the run in history."""
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.progress_status_label.setText(f"Finished with exit code {return_code}.")
        self._append_log(f"Finished with exit code {return_code}.")

        output_folder = self.output_folder_field.text().strip()
        input_folder = self.input_folder_field.text().strip()
        self._populate_gallery(input_folder, output_folder)

        if return_code == 0 and output_folder:
            label = f"{Path(input_folder).name} -> {Path(output_folder).name}"
            self._run_history.append((label, output_folder))
            self.history_dropdown.addItem(label)

    def _on_history_selected(self, index: int) -> None:
        if index <= 0:
            return
        _, output_folder = self._run_history[index - 1]
        self._load_previous_results(output_folder)

    def _on_load_previous_clicked(self) -> None:
        path = QFileDialog.getExistingDirectory(self, "Select a previous output folder")
        if path:
            self._load_previous_results(path)

    def _load_previous_results(self, output_folder: str) -> None:
        self._append_log(f"Loading previous results from {output_folder}")
        self._populate_gallery(input_folder="", output_folder=output_folder)

    def _clear_gallery(self) -> None:
        while self.gallery_layout.count():
            item = self.gallery_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _make_thumbnail(self, path: str | None) -> QWidget:
        """Build a clickable thumbnail for `path`, or a placeholder label if `path` is None."""
        if path is None:
            placeholder = QLabel("(original not found)")
            placeholder.setFixedSize(THUMBNAIL_SIZE, THUMBNAIL_SIZE)
            placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
            return placeholder

        pixmap = load_pixmap(path)
        thumbnail = ClickableThumbnail(path)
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
        return thumbnail

    def _populate_gallery(self, input_folder: str, output_folder: str) -> None:
        """Render original/processed thumbnail pairs for every result image under `output_folder`."""
        if not output_folder or not os.path.isdir(output_folder):
            return

        output_root = Path(output_folder)
        # A single-image input pairs directly; a folder input pairs via relative path.
        input_root = Path(input_folder) if input_folder else None
        input_is_single_file = input_root is not None and input_root.is_file()

        processed_paths = []
        for root, _, files in os.walk(output_folder):
            for name in files:
                if os.path.splitext(name)[1].lower() in THUMBNAIL_EXTENSIONS:
                    processed_paths.append(Path(root) / name)

        processed_paths.sort()

        if len(processed_paths) > MAX_THUMBNAILS:
            self._append_log(
                f"Showing the first {MAX_THUMBNAILS} of {len(processed_paths)} result "
                f"images (the rest are still on disk in {output_folder})."
            )
            processed_paths = processed_paths[:MAX_THUMBNAILS]

        for index, processed_path in enumerate(processed_paths):
            if input_is_single_file:
                original_path = input_root
            elif input_root is not None:
                original_path = input_root / processed_path.relative_to(output_root)
            else:
                original_path = None
            original_str = str(original_path) if original_path is not None and original_path.exists() else None

            pair_widget = QWidget()
            pair_layout = QVBoxLayout()
            pair_layout.setContentsMargins(2, 2, 2, 2)

            images_layout = QHBoxLayout()
            images_layout.addWidget(self._make_thumbnail(original_str))
            images_layout.addWidget(self._make_thumbnail(str(processed_path)))
            pair_layout.addLayout(images_layout)

            path_label = QLabel(str(processed_path))
            path_label.setWordWrap(True)
            path_label.setStyleSheet("font-size: 10px;")
            pair_layout.addWidget(path_label)

            pair_widget.setLayout(pair_layout)

            self.gallery_layout.addWidget(pair_widget, index // GALLERY_COLUMNS, index % GALLERY_COLUMNS)

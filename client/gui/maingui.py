import threading
from argparse import Namespace

from PyQt6.QtCore import Qt, QEvent, QThread, QTimer
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QComboBox,
    QSizePolicy,
    QStackedWidget,
)

from client.core.clients.dataset_provider_client import DatasetProviderClient
from client.core.controller import Controller
from client.core.devices.joystick import Joystick
from client.core.devices.keyboard import KeyProcessor
from client.gui.widgets.controls.minimap import Minimap
from client.gui.widgets.drone.drone_view import DroneView
from client.gui.widgets.panels.analysis_panel import AnalysisPanel
from client.gui.widgets.panels.control_panel import ControlPanel
from client.gui.widgets.panels.datasets_panel import DatasetsPanel
from client.gui.widgets.panels.info_panel import InfoPanel
from client.gui.widgets.panels.keyboard_controls_panel import KeyboardControlsPanel
from client.gui.widgets.panels.log_panel import LogPanel
from client.gui.widgets.panels.pid_info_panel import PIDInfoPanel
from client.gui.widgets.panels.sidebar import SidebarPanel
from elements.utils.logger import Logger


class ClickOnlyComboBox(QComboBox):
    """Combo box that ignores keyboard input -- selectable only by mouse click."""

    def keyPressEvent(self, event: QKeyEvent) -> None:
        event.ignore()

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        event.ignore()


class MainAppWidget(QMainWindow):
    """Main window: assembles every GUI panel/tab and wires it to the Controller."""

    CAMERA_TAB_INDEX = 0
    PID_TAB_INDEX = 1
    KEYBOARD_TAB_INDEX = 2
    DATASETS_TAB_INDEX = 3
    ANALYSIS_TAB_INDEX = 4

    def __init__(self, args: Namespace) -> None:
        super().__init__()

        self.setWindowTitle("Drone Control Interface")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)

        self.demo = args.demo

        self.logger = Logger().setup_logger()

        input_device: Joystick | KeyProcessor | None = None

        if args.input_type == "joystick":
            try:
                input_device = Joystick(trigger_threshold=args.trigger_threshold)
            except Exception:
                self.logger.info("Joystick not working, falling back to keyboard controls")
                input_device = KeyProcessor()
                args.trigger_threshold = 0

        elif args.input_type == "keyboard":
            input_device = KeyProcessor()
            args.trigger_threshold = 0

        self.controller = Controller(
            input_device=input_device,
            inference=args.inference,
            screen_width=args.screen_width,
            screen_height=args.screen_height,
            minimap_width=args.minimap_width,
        )

        self.initialize_gui()
        self.create_layouts()
        self.initialize_sidebar()
        self.initialize_final_layout()
        self.connect_signals()

        self.controller_thread = QThread()
        self.controller.moveToThread(self.controller_thread)
        self.controller_thread.started.connect(self.controller.process_images)
        self.controller_thread.start()

        threading.Thread(
            target=self.controller.process_rc,
            daemon=True,
        ).start()

        QTimer.singleShot(200, self.controller.init_requested.emit)

        # Seed the input device with the initial focus state; further changes
        # are picked up by changeEvent below.
        self.controller.input_device.set_window_focused(self.isActiveWindow())

        if isinstance(self.controller.input_device, KeyProcessor):
            # Route key presses through Qt's own event system rather than a
            # background OS-level hook (see KeyProcessor's docstring): this
            # app-wide filter catches key presses regardless of which internal
            # widget currently has focus, so any widget grabbing keyboard
            # focus (e.g. a spin box) doesn't stop WASD from reaching the
            # drone, matching the previous global-hook behavior.
            QApplication.instance().installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        """
        Forward key presses and releases anywhere in this application to the
        keyboard input device (which tracks held keys for continuous movement).

        :param watched: Widget the event was sent to.
        :param event: Qt event.
        :return: False, so the event continues to be handled normally.
        """
        if event.type() in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and not event.isAutoRepeat():
            text = event.text().lower()
            if text:
                if event.type() == QEvent.Type.KeyPress:
                    # Text being typed into a field (e.g. a slider's inline
                    # value editor) mustn't also move the drone. Releases are
                    # still forwarded so a key held before focusing a field
                    # can't get stuck down.
                    if isinstance(QApplication.focusWidget(), QLineEdit):
                        return super().eventFilter(watched, event)
                    self.controller.input_device.handle_key_press(text)
                else:
                    self.controller.input_device.handle_key_release(text)

        return super().eventFilter(watched, event)

    def changeEvent(self, event) -> None:
        """
        Forward window activation changes to the active input device.

        Keyboard input should only be accepted while this window is focused.
        `isActiveWindow()` is maintained by Qt's platform plugin on both X11
        and Wayland, unlike OS-level "active window" queries.

        :param event: Qt change event.
        :return: None.
        """
        super().changeEvent(event)

        if event.type() == QEvent.Type.ActivationChange:
            self.controller.input_device.set_window_focused(self.isActiveWindow())

    def initialize_gui(self) -> None:
        """
        Create each shared widget once.

        Instead of:
            drone_view_pid + drone_view_parameters
            minimap_pid + minimap_parameters
            info_panel_pid + info_panel_parameters
            control_panel_pid + control_panel_parameters

        We now have:
            one DroneView
            one Minimap
            one InfoPanel
            one ControlPanel

        The only thing that changes between tabs is the bottom-middle panel.
        """

        self.drone_view = DroneView()

        self.minimap_image_view = Minimap()
        self.minimap_image_view.set_click_callback(self.on_minimap_clicked)
        self.minimap_image_view.set_right_click_callback(self.on_minimap_right_clicked)

        self.info_panel = InfoPanel(title="Drone Info")
        self.log_panel = LogPanel()
        self.pid_info_panel = PIDInfoPanel()
        self.keyboard_controls_panel = KeyboardControlsPanel()

        try:
            dataset_provider_client = DatasetProviderClient()
        except ConnectionError as e:
            self.logger.warning(f"Dataset management unavailable: {e}")
            dataset_provider_client = None
        self.datasets_panel = DatasetsPanel(dataset_provider_client)
        self.datasets_panel.dataset_added.connect(self.controller.get_dataset_options)
        self.datasets_panel.dataset_removed.connect(self.controller.get_dataset_options)

        self.analysis_panel = AnalysisPanel()

        self.control_panel = ControlPanel(
            exclude_pid=False,
            simulation_buttons=True,
            demos=self.controller.config.demos if self.demo else None,
        )

    def create_layouts(self) -> None:
        """
        Main visual layout:

        top:
            DroneView | ControlPanel

        bottom:
            stacked (InfoPanel | stacked middle panel) or KeyboardControlsPanel | Minimap

        The middle panel switches:
            camera tab -> LogPanel
            PID tab    -> PIDInfoPanel

        The keyboard-controls tab replaces InfoPanel + the middle panel
        entirely with KeyboardControlsPanel (rather than being squeezed into
        just the middle panel's normal share), since that diagram needs more
        room than either of those alone.
        """

        self.top_layout = QHBoxLayout()
        self.top_layout.addWidget(self.drone_view, 2)
        self.top_layout.addWidget(self.control_panel, 1)

        self.middle_stack = QStackedWidget()

        self.camera_page = QWidget()
        camera_layout = QVBoxLayout()
        camera_layout.addWidget(self.log_panel)
        self.camera_page.setLayout(camera_layout)

        self.pid_page = QWidget()
        pid_layout = QVBoxLayout()
        pid_layout.addWidget(self.pid_info_panel)
        self.pid_page.setLayout(pid_layout)

        self.middle_stack.addWidget(self.camera_page)
        self.middle_stack.addWidget(self.pid_page)

        self.info_and_middle_page = QWidget()
        info_and_middle_layout = QHBoxLayout()
        info_and_middle_layout.setContentsMargins(0, 0, 0, 0)
        info_and_middle_layout.addWidget(self.info_panel, 1)
        info_and_middle_layout.addWidget(self.middle_stack, 1)
        self.info_and_middle_page.setLayout(info_and_middle_layout)

        self.bottom_left_stack = QStackedWidget()
        self.bottom_left_stack.addWidget(self.info_and_middle_page)
        self.bottom_left_stack.addWidget(self.keyboard_controls_panel)

        self.bottom_layout = QHBoxLayout()
        self.bottom_layout.addWidget(self.bottom_left_stack, 2)
        self.bottom_layout.addWidget(self.minimap_image_view, 1)

    def initialize_sidebar(self) -> None:
        """Build the sidebar and the tab-content stack, and select the initial tab."""
        self.sidebar_panel = SidebarPanel()

        self.main_content = QWidget()
        main_content_layout = QVBoxLayout()
        main_content_layout.addLayout(self.top_layout, 3)
        main_content_layout.addLayout(self.bottom_layout, 1)
        self.main_content.setLayout(main_content_layout)

        # The Datasets/Analysis tabs are standalone views -- they don't use
        # the drone view, minimap, or control panel at all, so they replace
        # `main_content` entirely at this outer level instead of being
        # squeezed into `bottom_left_stack` alongside widgets meant to share
        # space with those.
        self.content_stack = QStackedWidget()
        self.content_stack.addWidget(self.main_content)
        self.content_stack.addWidget(self.datasets_panel)
        self.content_stack.addWidget(self.analysis_panel)

        self.sidebar_panel.tab_changed.connect(self.on_tab_changed)

        self.on_tab_changed(self.CAMERA_TAB_INDEX)

    def initialize_final_layout(self) -> None:
        """Combine the sidebar and content stack into the window's root layout."""
        main_container = QHBoxLayout()
        main_container.addWidget(self.sidebar_panel)
        main_container.addWidget(self.content_stack, 1)

        self.central_widget.setLayout(main_container)

        # Deliberately not sized from args.screen_width/height here -- those
        # are the requested camera *frame* resolution (passed to Controller
        # above), not a window size, and defaulting to 1920x1080 regardless of
        # the actual display made the window hang off the right/bottom edges
        # on anything smaller. main.py maximizes the window on show() instead.
        self.setMinimumSize(1024, 786)
        self.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Preferred,
        )

    def on_tab_changed(self, index: int) -> None:
        """
        Sidebar tab switch.

        The shared widgets stay alive.
        Only the bottom-middle widget changes.

        Tab 0:
            Camera / parameter view
            Shows log panel
            Hides PID controls

        Tab 1:
            PID view
            Shows PID info panel
            Shows PID controls

        Tab 2:
            Keyboard controls reference view
            Shows the keyboard diagram + key-binding legend
            Hides PID and camera/simulation controls

        Tab 3:
            Dataset management view
            Standalone -- replaces the drone view, minimap, and control
            panel entirely with the Add/Remove Dataset panel, rather than
            just swapping the bottom-middle widget like the other tabs.

        Tab 4:
            Batch image analysis view
            Standalone, same as tab 3 -- replaces everything with the
            image_analysis.py runner panel.
        """

        if index < 0 or index > self.ANALYSIS_TAB_INDEX:
            return

        is_camera_tab = index == self.CAMERA_TAB_INDEX
        is_pid_tab = index == self.PID_TAB_INDEX
        is_keyboard_tab = index == self.KEYBOARD_TAB_INDEX
        is_datasets_tab = index == self.DATASETS_TAB_INDEX
        is_analysis_tab = index == self.ANALYSIS_TAB_INDEX

        if is_datasets_tab:
            self.content_stack.setCurrentWidget(self.datasets_panel)
            return
        if is_analysis_tab:
            self.content_stack.setCurrentWidget(self.analysis_panel)
            return

        self.content_stack.setCurrentWidget(self.main_content)

        if is_keyboard_tab:
            self.bottom_left_stack.setCurrentWidget(self.keyboard_controls_panel)
        else:
            self.bottom_left_stack.setCurrentWidget(self.info_and_middle_page)
            self.middle_stack.setCurrentIndex(index)

        self.control_panel.set_pid_visible(is_pid_tab)
        self.control_panel.set_simulation_visible(is_camera_tab)

        if is_pid_tab:
            # The PID sliders otherwise only resync with the backend's actual
            # values as an accidental side effect of editing one of them (see
            # Controller._handle_pid_parameter), so switching to this tab could
            # show stale values (e.g. from startup) until the user edited
            # something. Refresh explicitly instead.
            self.controller.get_PID_config()

        if self.demo:
            self.control_panel.set_demo_visible(is_camera_tab)

    def connect_signals(self) -> None:
        """
        Connect everything once.

        This replaces connect_pid_signals() and connect_parameter_signals().
        """

        self.controller.log_signal.connect(self.log_panel.log)

        self.controller.drone_frame.connect(self.drone_view.update_image)
        self.controller.minimap_frame.connect(self.minimap_image_view.update_image)
        self.controller.drone_info.connect(self.info_panel.update_info)
        self.controller.drone_info.connect(self.on_drone_info_height_changed)
        self.controller.fps_ready.connect(self.info_panel.set_fps)
        self.controller.waypoints_pending.connect(self._on_waypoints_pending_changed)

        self.controller.pid_info.connect(self.pid_info_panel.update_pid_info)
        self.controller.pid_config.connect(self.control_panel.update_pid_config)

        self.controller.speed_ready.connect(
            lambda value: self.control_panel.update_slider_value("speed", value)
        )

        self.control_panel.slider_changed.connect(self.handle_slider_update)

        self.controller.param_set_ready.connect(
            lambda params: self.control_panel.refresh_parameters(
                params,
                section_name="model",
                remove_missing=True,
            )
        )

        self.controller.blur_set_ready.connect(
            lambda params: self.control_panel.refresh_parameters(
                params,
                section_name="blurs",
                remove_missing=True,
            )
        )

        self.controller.camera_params_set_ready.connect(
            self.control_panel.update_parameters
        )
        self.controller.speed_conversion_ready.connect(
            self.control_panel.set_speed_conversion
        )
        self.controller.speed_conversion_ready.connect(
            self.info_panel.set_speed_conversion
        )

        self.controller.dataset_options.connect(
            self.control_panel.load_available_datasets
        )

        self.controller.template_options.connect(
            self.control_panel.load_available_templates
        )

        self.controller.model_options.connect(
            self.control_panel.load_available_models
        )
        self.controller.model_options.connect(
            self.analysis_panel.load_available_models
        )

        self.controller.model.connect(
            self.control_panel.set_current_model
        )

        self.controller.dataset.connect(
            self.control_panel.set_current_dataset
        )

        self.control_panel.model_changed.connect(self.on_model_changed)
        self.control_panel.dataset_changed.connect(self.on_dataset_changed)
        self.control_panel.template_changed.connect(self.on_template_changed)

        if hasattr(self.control_panel, "button_panel_parameters"):
            self.control_panel.button_panel_parameters.clear_waypoints_button.clicked.connect(
                self.clear_waypoints
            )
            self.control_panel.button_panel_parameters.start_simulation_button.clicked.connect(
                self.start_simulation
            )
            self.control_panel.button_panel_parameters.stop_simulation_button.clicked.connect(
                self.stop_simulation
            )
            self.control_panel.button_panel_parameters.save_settings_button.clicked.connect(
                self.save_simulation_settings
            )
            self.control_panel.button_panel_parameters.load_settings_button.clicked.connect(
                self.load_simulation_settings
            )
            self._update_simulation_button_states()

        if self.control_panel.demo_panel is not None:
            self.control_panel.demo_panel.demo_clicked.connect(self.toggle_demo)

        self.control_panel.button_panel_parameters.simulation_name_field.textChanged.connect(self.on_simulation_name_changed)
        self.control_panel.refresh_all_options_button.clicked.connect(self.on_refresh_all_options_clicked)
        self.control_panel.set_pid_freemode_button.clicked.connect(self.on_overwrite_freemode_pid_clicked)
        self.control_panel.set_pid_waypoints_button.clicked.connect(self.on_overwrite_waypoints_pid_clicked)

    def on_refresh_all_options_clicked(self) -> None:
        """Request fresh dataset/model/template options from the controller."""
        self.controller.refresh_options()

    def on_drone_info_height_changed(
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
        Keep the height slider in sync with the drone's actual height.

        `InfoPanel.update_info` (connected to the same `drone_info` signal)
        updates the height text label, but the height slider in the control
        panel is otherwise only updated from the camera-parameters RPC
        round trip (on startup, dataset change, or dragging the slider
        itself) -- so height changes made via keyboard/joystick zoom commands
        previously only showed up in the text label, never on the slider.

        `pos_z` arrives as a display string with a unit suffix, e.g. `"16.323 m"`
        (see `device/server.py`'s `GetDroneState`), so only the leading numeric
        token is parsed.

        :return: None.
        """
        try:
            height = float(str(pos_z).split()[0])
        except (TypeError, ValueError, IndexError):
            return

        self.control_panel.update_slider_value("height", height)

    def on_overwrite_freemode_pid_clicked(self) -> None:
        """Overwrite the active PID config with the freemode defaults."""
        self.controller.overwrite_pid_config(mode="freemode")

    def on_overwrite_waypoints_pid_clicked(self) -> None:
        """Overwrite the active PID config with the waypoint-mode defaults."""
        self.controller.overwrite_pid_config(mode="waypoint")

    def on_minimap_clicked(self, minimap_x: int, minimap_y: int) -> None:
        """Convert a minimap click to dataset coordinates and send it as a waypoint."""
        if self.controller.minimap_manager is None:
            return

        dataset_x, dataset_y = (
            self.controller.minimap_manager.get_absolute_coordinates(
                minimap_x,
                minimap_y,
            )
        )

        result = self.controller.controller_client.send_waypoint_command(
            dataset_x,
            y=dataset_y,
        )

        if result is not None:
            actual_x, actual_y, _, clipped = result
            if clipped:
                self.logger.warning(
                    f"Waypoint ({dataset_x}, {dataset_y}) isn't reachable at "
                    f"the current height, clipped to nearest possible point "
                    f"({actual_x}, {actual_y})."
                )

    def on_minimap_right_clicked(self) -> None:
        """Remove the most recently queued waypoint."""
        self.controller.controller_client.remove_last_waypoint()

    def start_simulation(self, demo_mode: bool = False) -> None:
        """Start the simulation loop, unless demo or simulation mode is already active."""
        if self.controller.demo_mode:
            self.logger.info(
                "Can not start simulation when demo mode is active. "
                "Disable demo mode first by pressing the button again."
            )
            return

        if self.controller.simulation_mode:
            self.logger.info(
                "Can not start simulation when simulation mode is already active. "
            )
            return
        else:
            self.controller.simulation_mode = True

        if demo_mode:
            self.controller.demo_mode = True

        self.logger.info("Started simulation...")

        self.controller.controller_client.send_fly_mode_command(1)
        self.controller.get_PID_config()

        t = threading.Thread(
            target=self.controller.controller_client.start_simulation,
            args=(demo_mode, self.controller.simulation_name,),
            daemon=True,
        )
        t.start()

        self._update_simulation_button_states()

    def stop_simulation(self) -> None:
        """Stop the simulation loop, unless demo mode is active."""
        if self.controller.demo_mode:
            self.logger.info("Can not stop simulation when demo mode is active")
        elif self.controller.simulation_mode:
            self.logger.info("Manually stopped simulation...")
            self.controller.controller_client.stop_simulation()
            self.controller.simulation_mode = False
        elif not self.controller.simulation_mode:
            self.logger.info("Simulation was already inactive, stopping not necessary...")

        self._update_simulation_button_states()

    def _update_simulation_button_states(self) -> None:
        """
        Enable/disable the Start/Stop Simulation buttons to match what would
        actually happen if pressed right now, instead of leaving both always
        clickable and only rejecting the action afterwards via a log message.

        Demo mode owns the simulation lifecycle while active, so neither
        button does anything useful then -- both are disabled.

        :return: None.
        """
        button_panel_parameters = getattr(self.control_panel, "button_panel_parameters", None)
        if button_panel_parameters is None:
            return

        can_start = not self.controller.demo_mode and not self.controller.simulation_mode
        can_stop = not self.controller.demo_mode and self.controller.simulation_mode

        button_panel_parameters.start_simulation_button.setEnabled(can_start)
        button_panel_parameters.stop_simulation_button.setEnabled(can_stop)

    def _on_waypoints_pending_changed(self, pending: bool) -> None:
        """
        Disable the height slider while waypoints are queued but not yet
        flown to.

        Each queued waypoint captures its target height at the moment it's
        added (see `Controller.queue_waypoint`) and flies to exactly that
        height when reached, regardless of anything the height slider is set
        to in the meantime -- so changing height while waypoints are pending
        wouldn't do what it looks like it does (the drone would still jump to
        the captured height once it reaches the waypoint) without this.

        :param pending: Whether there are currently any queued waypoints.
        :return: None.
        """
        self.control_panel.set_control_enabled("height", not pending)

    def clear_waypoints(self) -> None:
        """Clear all queued waypoints, unless demo mode is active."""
        if not self.controller.demo_mode:
            self.controller.controller_client.clear_waypoints()
        else:
            self.logger.info("Can not clear waypoints when demo mode is active")

    def save_simulation_settings(self) -> None:
        """Prompt for a JSON file and save the current simulation settings to it."""
        if self.controller.simulation_mode:
            self.logger.info("Can not save settings while simulation mode is active")
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save Simulation Settings", "", "JSON files (*.json)"
        )
        if not file_path:
            return
        if not file_path.endswith(".json"):
            file_path += ".json"

        try:
            self.controller.save_simulation_settings_to_file(file_path)
            self.logger.info(f"Saved simulation settings to {file_path}")
        except Exception as e:
            self.logger.error(f"Failed to save simulation settings: {e}")
            QMessageBox.critical(self, "Failed to save settings", str(e))

    def load_simulation_settings(self) -> None:
        """Prompt for a JSON file and load simulation settings from it."""
        if self.controller.simulation_mode:
            self.logger.info("Can not load settings while simulation mode is active")
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Simulation Settings", "", "JSON files (*.json)"
        )
        if not file_path:
            return

        try:
            self.controller.load_simulation_settings_from_file(file_path)
            self.logger.info(
                f"Loaded simulation settings from {file_path}. Review "
                f"parameters and press Start Simulation when ready."
            )
        except Exception as e:
            self.logger.error(f"Failed to load simulation settings: {e}")
            QMessageBox.critical(self, "Failed to load settings", str(e))

    def toggle_demo(self, demo_name: str) -> None:
        """Start the configured demo `demo_name`, or cancel the running demo."""
        if self.controller.simulation_mode and not self.controller.demo_mode:
            self.logger.info("Can not initiate a demo while simulation mode is active, stop simulation first")
            return

        if self.controller.demo_mode:
            self.logger.info("Cancelling current demo mode")

            self.controller.demo_mode = False
            self.controller.controller_client.clear_waypoints()

            self.controller.controller_client.send_fly_mode_command(
                1 if self.controller.device_parameters_controller.last_minimap_toggle else 0
            )

            self.stop_simulation()
            return

        demo = self.controller.config.demos[demo_name]
        self.logger.info(f"Starting demo: {demo.label}...")
        self.controller.controller_client.clear_waypoints()

        demo_thread = threading.Thread(
            target=self.controller.run_demo,
            args=(demo,),
            daemon=True,
        )
        demo_thread.start()

        self.start_simulation(demo_mode=True)

    def handle_slider_update(self, name: str, value: float) -> None:
        """Forward a changed slider value to the controller as a parameter update."""
        self.controller.set_parameter(
            key=name,
            value=value,
        )

    def on_model_changed(self, model_name: str) -> None:
        """Apply a model selected from the dropdown, unless demo mode is active."""
        if self.controller.demo_mode:
            return

        if not model_name:
            return

        self.controller.set_model(model_name)

    def on_dataset_changed(self, dataset_name: str) -> None:
        """Apply a dataset selected from the dropdown, unless demo mode is active."""
        if self.controller.demo_mode:
            return

        if not dataset_name:
            return

        self.controller.set_dataset(dataset_name)

    def on_template_changed(self, template_name: str) -> None:
        """Apply a template (dataset+model pair), moving both into first position in their dropdowns."""
        if self.controller.demo_mode:
            return

        if not template_name:
            return

        dataset, model = self.controller.set_template(template_name)

        if dataset:
            current_items = [
                self.control_panel.dataset_dropdown.itemText(i)
                for i in range(self.control_panel.dataset_dropdown.count())
            ]

            new_items = [dataset] + [
                item for item in current_items
                if item != dataset
            ]

            self.control_panel.set_dropdown_items(
                "dataset",
                new_items,
            )
            self.control_panel.set_current_dataset(dataset)

            self.controller.set_dataset(dataset)

        if model:
            current_items = [
                self.control_panel.model_dropdown.itemText(i)
                for i in range(self.control_panel.model_dropdown.count())
            ]

            new_items = [model] + [
                item for item in current_items
                if item != model
            ]

            self.control_panel.set_dropdown_items(
                "model",
                new_items,
            )
            self.control_panel.set_current_model(model)
            self.controller.set_model(model)

    def on_simulation_name_changed(self, simulation_name: str) -> None:
        """Update the controller's stored simulation name."""
        self.controller.set_simulation_name(simulation_name=simulation_name)
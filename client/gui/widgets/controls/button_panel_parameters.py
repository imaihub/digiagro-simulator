from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget,
    QPushButton,
    QSizePolicy,
    QHBoxLayout,
    QLineEdit,
    QVBoxLayout,
    QLabel,
    QScrollArea,
)


class ButtonPanelParameters(QWidget):
    """
    Button panel for simulation and waypoint controls.

    This widget only creates the controls. The parent GUI is responsible for
    connecting button signals to controller actions.
    """

    def __init__(self) -> None:
        """
        Initialize the simulation name input and action buttons.
        """
        super().__init__()

        self.simulation_name_field = self._create_simulation_name_field()
        self.clear_waypoints_button = self._create_button("Clear Waypoints")
        self.start_simulation_button = self._create_button("Start Simulation")
        self.stop_simulation_button = self._create_button("Stop Simulation")
        self.save_settings_button = self._create_button("Save Settings...")
        self.load_settings_button = self._create_button("Load Settings...")

        self._setup_layout()

    @staticmethod
    def _create_button(text: str) -> QPushButton:
        """
        Create a standard expanding button.

        :param text: Button text.
        :return: Configured QPushButton.
        """
        button = QPushButton(text)
        button.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        return button

    @staticmethod
    def _create_simulation_name_field() -> QLineEdit:
        """
        Create the simulation name input field.

        :return: Configured QLineEdit.
        """
        field = QLineEdit()
        field.setPlaceholderText("Simulation Name")
        field.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        return field

    def _setup_layout(self) -> None:
        """
        Build and assign the widget layout.

        The simulation name field and buttons are wrapped in a scroll area
        (the same pattern used elsewhere in the control panel) so they stay
        usable instead of being squeezed down together with everything else
        when the window is short.

        :return: None.
        """
        content_layout = QVBoxLayout()

        name_layout = QHBoxLayout()
        name_layout.addWidget(QLabel("Simulation Name"))
        name_layout.addWidget(self.simulation_name_field)

        button_layout = QHBoxLayout()
        button_layout.setSpacing(20)
        button_layout.setContentsMargins(20, 0, 20, 0)

        button_layout.addWidget(self.clear_waypoints_button, stretch=1)
        button_layout.addWidget(self.start_simulation_button, stretch=1)
        button_layout.addWidget(self.stop_simulation_button, stretch=1)

        settings_layout = QHBoxLayout()
        settings_layout.setSpacing(20)
        settings_layout.setContentsMargins(20, 0, 20, 0)
        settings_layout.addWidget(self.save_settings_button, stretch=1)
        settings_layout.addWidget(self.load_settings_button, stretch=1)

        content_layout.addLayout(name_layout)
        content_layout.addLayout(button_layout)
        content_layout.addLayout(settings_layout)

        content_widget = QWidget()
        content_widget.setLayout(content_layout)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setWidget(content_widget)

        root_layout = QVBoxLayout()
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.addWidget(scroll_area)

        self.setLayout(root_layout)

    def get_simulation_name(self) -> str:
        """
        Return the entered simulation name.

        :return: Stripped simulation name.
        """
        return self.simulation_name_field.text().strip()
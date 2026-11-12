from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QButtonGroup, QWidget, QVBoxLayout, QPushButton, QLabel

from client.gui.theme import current_theme, tinted_icon
from client.gui.utils import scaled_px


class SidebarPanel(QWidget):
    """
    Vertical navigation sidebar for the main client window.

    The sidebar displays project logos and icon buttons for switching between
    main application views. It emits `tab_changed` with the requested tab index.
    """

    tab_changed = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        """
        Initialize the sidebar logos and navigation buttons.

        :param parent: Optional Qt parent widget.
        """
        super().__init__(parent)

        self.size_icons = scaled_px(64)
        self.size_icons_dict = {
            "resources/digiagro-logo.webp": scaled_px(128),
            "resources/Logo_NHL_Stenden_CVAI_Blue.png": scaled_px(96),
        }

        # Required for a plain QWidget subclass to paint its stylesheet background.
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setObjectName("Sidebar")

        layout = QVBoxLayout()
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        # The logos keep their own colors, so they sit on a white card rather
        # than directly on the green sidebar.
        for logo_path in self.size_icons_dict.keys():
            label = QLabel()
            label.setObjectName("SidebarLogoCard")
            pix = QIcon(logo_path).pixmap(self.size_icons_dict[logo_path])
            label.setPixmap(pix)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)

        layout.addStretch()

        buttons_box = QVBoxLayout()

        # Exclusive, so the button of the currently shown tab stays highlighted.
        self.button_group = QButtonGroup(self)
        self.button_group.setExclusive(True)

        self.camera_parameters_button = self._create_nav_button("resources/camera.svg", 0)
        self.pid_control_button = self._create_nav_button("resources/gamepad.svg", 1)
        self.keyboard_controls_button = self._create_nav_button("resources/keyboard.svg", 2)
        self.datasets_button = self._create_nav_button("resources/database.svg", 3)
        self.analysis_button = self._create_nav_button("resources/analysis.svg", 4)

        self.camera_parameters_button.setChecked(True)

        for button in self.button_group.buttons():
            buttons_box.addWidget(button, alignment=Qt.AlignmentFlag.AlignHCenter)

        layout.addLayout(buttons_box)

        self.setLayout(layout)

    def _create_nav_button(self, icon_path: str, tab_index: int) -> QPushButton:
        """Create a checkable sidebar button that emits `tab_changed` with `tab_index`."""
        button = QPushButton()
        button.setObjectName("SidebarButton")
        button.setCheckable(True)
        button.setIcon(tinted_icon(icon_path, current_theme().sidebar_icon))
        button.setIconSize(QSize(scaled_px(30), scaled_px(30)))
        button.setFixedSize(self.size_icons, self.size_icons)
        button.clicked.connect(lambda: self.tab_changed.emit(tab_index))
        self.button_group.addButton(button, tab_index)
        return button

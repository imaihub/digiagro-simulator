from PyQt6.QtCore import QSize, pyqtSignal
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QWidget, QPushButton, QSizePolicy, QHBoxLayout

from client.config.config_parser import Demo
from client.gui.utils import scaled_px


class DemoPanel(QWidget):
    """Panel with one demo-launch button per demo configured in `config/config.yaml`."""

    demo_clicked = pyqtSignal(str)

    def __init__(self, demos: dict[str, Demo]) -> None:
        super().__init__()
        button_size = QSize(scaled_px(120), scaled_px(120))

        widget_layout = QHBoxLayout()
        widget_layout.setSpacing(20)  # Controls space *between* buttons
        widget_layout.setContentsMargins(20, 0, 20, 0)  # Controls outer margins

        self.demo_buttons: dict[str, QPushButton] = {}
        for demo_name, demo in demos.items():
            button = QPushButton()
            button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            button.setToolTip(demo.label)
            if demo.icon:
                button.setIcon(QIcon(demo.icon))
                button.setIconSize(button_size)
            else:
                button.setText(demo.label)
            button.clicked.connect(lambda _checked=False, name=demo_name: self.demo_clicked.emit(name))

            self.demo_buttons[demo_name] = button
            widget_layout.addWidget(button, stretch=1)

        self.setLayout(widget_layout)

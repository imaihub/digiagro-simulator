from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QGroupBox, QScrollArea

# Must match the key bindings in client/core/devices/keyboard.py's
# KeyProcessor.parse_signal, and the keys highlighted in
# resources/keyboard_controls.png (regenerate that image if this changes).
KEY_BINDINGS = [
    ("W", "Move forward"),
    ("S", "Move backward"),
    ("A", "Move left"),
    ("D", "Move right"),
    ("T", "Zoom in"),
    ("G", "Zoom out"),
    ("M", "Toggle minimap"),
    ("I", "Toggle analyzer inference"),
    ("1", "Add / select waypoint"),
    ("2", "Clear waypoints"),
]


class KeyboardControlsPanel(QWidget):
    """
    Reference panel showing keyboard controls for the simulator.

    Displays a keyboard diagram (with the keys this app actually uses
    outlined in red) next to a text legend explaining what each key does.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        """
        Build the keyboard diagram and legend.

        :param parent: Optional Qt parent widget.
        """
        super().__init__(parent)

        layout = QHBoxLayout()
        layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        image_label = QLabel()
        pixmap = QPixmap("resources/keyboard_controls.png")
        if not pixmap.isNull():
            image_label.setPixmap(pixmap)
        else:
            image_label.setText("Keyboard diagram not found.")
        image_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        legend_group = QGroupBox("Key bindings")
        legend_layout = QVBoxLayout()

        for key, description in KEY_BINDINGS:
            row = QLabel(f"<b>{key}</b> &nbsp;&nbsp; {description}")
            row.setTextFormat(Qt.TextFormat.RichText)
            legend_layout.addWidget(row)

        legend_layout.addStretch()
        legend_group.setLayout(legend_layout)

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        content_layout = QHBoxLayout()
        content_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        content_layout.addWidget(image_label)
        content_layout.addWidget(legend_group)
        content_layout.addStretch()
        content.setLayout(content_layout)

        scroll_area.setWidget(content)
        layout.addWidget(scroll_area)

        self.setLayout(layout)

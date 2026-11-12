import traceback

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGroupBox, QLabel, QSpinBox, QTabWidget
)

from client.gui.widgets.drone.pid_graph import PIDPlotWidget


class PIDInfoPanel(QWidget):
    """
    Panel for visualizing live PID controller values.

    The panel contains a time-window selector and three plot tabs, one for each
    axis. Each plot displays the proportional, integral, and derivative terms
    over time.
    """

    time_window_changed = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        """
        Initialize the sidebar logos and navigation buttons.

        :param parent: Optional Qt parent widget.
        """
        super().__init__(parent)

        # === Outer group box ===
        self.group_box = QGroupBox("PID Info")
        group_layout = QVBoxLayout()
        self.group_box.setLayout(group_layout)

        # === Time window controls ===
        time_window_label = QLabel("Time Window (s):")
        self.time_window_spin = QSpinBox()
        self.time_window_spin.setRange(1, 300)
        self.time_window_spin.setValue(10)
        self.time_window_spin.valueChanged.connect(self._handle_time_window_change)

        time_layout = QHBoxLayout()
        time_layout.addWidget(time_window_label)
        time_layout.addWidget(self.time_window_spin)

        # === PID plots ===
        self.pid_plot_tabs = QTabWidget()
        self.pid_plot_x = PIDPlotWidget("X", seconds_window=self.time_window_spin.value())
        self.pid_plot_y = PIDPlotWidget("Y", seconds_window=self.time_window_spin.value())
        self.pid_plot_z = PIDPlotWidget("Z", seconds_window=self.time_window_spin.value())

        self.pid_plot_tabs.addTab(self.pid_plot_x, "X Axis")
        self.pid_plot_tabs.addTab(self.pid_plot_y, "Y Axis")
        self.pid_plot_tabs.addTab(self.pid_plot_z, "Z Axis")

        # Add widgets to layout
        group_layout.addLayout(time_layout)
        group_layout.addWidget(self.pid_plot_tabs)

        # === Final container layout ===
        container = QVBoxLayout()
        container.addWidget(self.group_box)
        container.setContentsMargins(0, 0, 0, 0)
        self.setLayout(container)

        self._update_counter = 0

    def _handle_time_window_change(self, value: int) -> None:
        """
        Update the visible time window for all PID plots.

        :param value: New time window in seconds.
        :return: None.
        """
        self.pid_plot_x.set_seconds_window(value)
        self.pid_plot_y.set_seconds_window(value)
        self.pid_plot_z.set_seconds_window(value)
        self.time_window_changed.emit(value)

    def update_pid_info(
            self,
            P_x: float,
            P_y: float,
            P_z: float,
            I_x: float,
            I_y: float,
            I_z: float,
            D_x: float,
            D_y: float,
            D_z: float,
            x_drag: float,
            y_drag: float,
            z_drag: float,
    ) -> None:
        """
        Update the PID plots from controller PID telemetry.

        The drag values are accepted because they are part of the controller signal,
        but this panel currently plots only P, I, and D values. Updates are throttled
        to reduce plotting overhead.

        :return: None.
        """
        try:
            self._update_counter += 1

            if self._update_counter < 10:
                return

            self._update_counter = 0
            self.pid_plot_x.update_plot(P_x, I_x, D_x)
            self.pid_plot_y.update_plot(P_y, I_y, D_y)
            self.pid_plot_z.update_plot(P_z, I_z, D_z)
        except Exception:
            traceback.print_exc()

import collections
import time
from typing import Deque

import pyqtgraph as pg
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from client.gui.theme import current_theme


class PIDPlotWidget(QWidget):
    """
    Real-time plot widget for PID controller values.

    This widget displays the proportional, integral, and derivative terms of a
    PID controller for a single axis. Values are stored in fixed-size deques and
    plotted over a rolling time window.

    The widget is intended for live debugging and tuning of the simulated drone
    controller. Each call to `update_plot` appends one new PID sample and redraws
    the visible window.

    :param axis_name: Name of the axis shown in the plot title, for example
        `"X"`, `"Y"`, or `"Z"`.
    :param seconds_window: Number of recent seconds to display.
    :param parent: Optional Qt parent widget.
    """

    def __init__(self, axis_name: str, seconds_window: float = 10, parent: QWidget | None = None) -> None:
        """
        Initialize the PID plot widget.

        :param axis_name: Axis name used in the plot title.
        :param seconds_window: Rolling time window in seconds.
        :param parent: Optional Qt parent widget.
        """
        super().__init__(parent)

        self.axis_name = axis_name
        self.seconds_window = seconds_window
        self.buffer_size = 1000

        self.timestamps: Deque[float] = collections.deque(maxlen=self.buffer_size)
        self.p_vals: Deque[float] = collections.deque(maxlen=self.buffer_size)
        self.i_vals: Deque[float] = collections.deque(maxlen=self.buffer_size)
        self.d_vals: Deque[float] = collections.deque(maxlen=self.buffer_size)

        self.start_time = time.time()

        layout = QVBoxLayout(self)

        self.plot_widget = pg.PlotWidget()
        layout.addWidget(self.plot_widget)

        self.plot_widget.setTitle(f"{axis_name} PID Values Over Time")
        self.plot_widget.setLabel("left", "Value")
        self.plot_widget.setLabel("bottom", "Seconds")
        self.plot_widget.showGrid(x=True, y=True)

        self.plot_widget.addLegend()

        theme = current_theme()

        self.curve_p = self.plot_widget.plot(
            pen=pg.mkPen(theme.plot_p, width=2),
            name="P",
        )
        self.curve_i = self.plot_widget.plot(
            pen=pg.mkPen(theme.plot_i, width=2),
            name="I",
        )
        self.curve_d = self.plot_widget.plot(
            pen=pg.mkPen(theme.plot_d, width=2),
            name="D",
        )

    def update_plot(self, p: float, i: float, d: float) -> None:
        """
        Append a PID sample and refresh the plot.

        The sample is timestamped with the current wall-clock time. Only samples
        inside the configured rolling time window are displayed.

        :param p: Proportional term value.
        :param i: Integral term value.
        :param d: Derivative term value.
        :return: None.
        """
        now = time.time()

        self.timestamps.append(now)
        self.p_vals.append(float(p))
        self.i_vals.append(float(i))
        self.d_vals.append(float(d))

        min_time = now - self.seconds_window

        visible_samples = [
            (timestamp, p_val, i_val, d_val)
            for timestamp, p_val, i_val, d_val in zip(
                self.timestamps,
                self.p_vals,
                self.i_vals,
                self.d_vals,
            )
            if timestamp >= min_time
        ]

        if not visible_samples:
            return

        times = [timestamp - self.start_time for timestamp, _, _, _ in visible_samples]
        p_vals = [p_val for _, p_val, _, _ in visible_samples]
        i_vals = [i_val for _, _, i_val, _ in visible_samples]
        d_vals = [d_val for _, _, _, d_val in visible_samples]

        self.curve_p.setData(times, p_vals)
        self.curve_i.setData(times, i_vals)
        self.curve_d.setData(times, d_vals)

    def clear(self) -> None:
        """
        Clear all buffered PID samples and reset the time origin.

        :return: None.
        """
        self.timestamps.clear()
        self.p_vals.clear()
        self.i_vals.clear()
        self.d_vals.clear()

        self.start_time = time.time()

        self.curve_p.clear()
        self.curve_i.clear()
        self.curve_d.clear()

    def set_seconds_window(self, seconds_window: float) -> None:
        """
        Update the visible rolling time window.

        :param seconds_window: Number of recent seconds to display.
        :return: None.
        """
        self.seconds_window = float(seconds_window)
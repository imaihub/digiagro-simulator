from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QListWidget

from elements.utils.logger import Logger


class LogPanel(QWidget):
    """
    GUI panel that displays application log messages.
    """

    log_received = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None, max_lines: int = 1000) -> None:
        super().__init__(parent)

        self.max_lines = max_lines
        self.log_widget = QListWidget()

        container = QVBoxLayout()
        container.addWidget(self.log_widget)
        container.setContentsMargins(0, 0, 0, 0)
        self.setLayout(container)

        self.log_received.connect(self._append_log)

        self.logger = Logger.setup_logger(
            log_callback=self.log
        )

    def log(self, text: str) -> None:
        """
        Thread-safe public log entry point.
        Can be called from any thread.
        """
        self.log_received.emit(text)

    def _append_log(self, text: str) -> None:
        """
        GUI-thread-only widget update.
        """
        print(text)
        self.log_widget.insertItem(0, text)

        while self.log_widget.count() > self.max_lines:
            last_index = self.log_widget.count() - 1
            self.log_widget.takeItem(last_index)
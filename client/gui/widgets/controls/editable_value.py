from PyQt6.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt6.QtGui import QFocusEvent, QKeyEvent, QMouseEvent
from PyQt6.QtWidgets import QApplication, QLabel, QLineEdit, QWidget


class DoubleClickLabel(QLabel):
    """Label that emits `double_clicked` on a left-button double click."""

    double_clicked = pyqtSignal()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
            event.accept()
            return

        super().mouseDoubleClickEvent(event)


class ValueEditor(QLineEdit):
    """
    Inline line edit for typing a slider value.

    Nothing is applied while typing. The edit is finished exactly once, by:

    - Enter/Return, or clicking anywhere outside the editor, or the editor
      losing focus -> `committed(text)`.
    - Escape -> `cancelled()`.

    A click on a non-focusable widget (e.g. the sliders, which use
    `NoFocus`) doesn't move keyboard focus, so outside clicks are caught with
    an app-wide event filter that is only installed while editing.
    """

    committed = pyqtSignal(str)
    cancelled = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._active = False
        self.setMaximumWidth(90)
        self.returnPressed.connect(self._commit)
        self.hide()

    def begin(self, text: str) -> None:
        """Show the editor pre-filled with `text`, fully selected and focused."""
        self._active = True
        self.setText(text)
        self.show()
        self.selectAll()
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        QApplication.instance().installEventFilter(self)

    def is_editing(self) -> bool:
        return self._active

    def _finish(self) -> bool:
        """Leave edit mode; returns False if the edit was already finished."""
        if not self._active:
            return False

        # Cleared before hide(): hiding moves focus away, which re-enters
        # focusOutEvent and must not finish the edit a second time.
        self._active = False
        QApplication.instance().removeEventFilter(self)
        self.hide()
        return True

    def _commit(self) -> None:
        text = self.text()
        if self._finish():
            self.committed.emit(text)

    def _cancel(self) -> None:
        if self._finish():
            self.cancelled.emit()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Escape:
            self._cancel()
            event.accept()
            return

        super().keyPressEvent(event)

    def focusOutEvent(self, event: QFocusEvent) -> None:
        super().focusOutEvent(event)
        self._commit()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if self._active and event.type() == QEvent.Type.MouseButtonPress:
            local = self.mapFromGlobal(event.globalPosition().toPoint())
            if not self.rect().contains(local):
                self._commit()

        return False

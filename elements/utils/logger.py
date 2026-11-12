import datetime
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from typing import Callable, Optional


class CallbackLogHandler(logging.Handler):
    """Logging handler that forwards each formatted record to a callback (e.g. a GUI log widget)."""
    def __init__(self, callback: Callable[[str], None]) -> None:
        super().__init__()
        self.callback = callback

    def set_callback(self, callback: Callable[[str], None]) -> None:
        self.callback = callback

    def emit(self, record: logging.LogRecord) -> None:
        try:
            log_entry = self.format(record)
            self.callback(log_entry)
        except Exception:
            self.handleError(record)


class Logger:
    """
    Provides a shared application logger.

    A callback can be attached later. Existing modules that already received
    the logger will also emit to the callback, because the callback handler is
    added to the same shared logger instance.
    """

    _logger: Optional[logging.Logger] = None
    _callback_handler: Optional[CallbackLogHandler] = None

    @staticmethod
    def setup_logger(log_callback: Optional[Callable[[str], None]] = None) -> logging.Logger:
        """Return the shared logger, creating it on first call. Attaches `log_callback` if given."""
        if Logger._logger is None:
            Logger._logger = logging.getLogger()
            Logger._logger.setLevel(logging.INFO)
            Logger._logger.propagate = False

            formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

            os.makedirs("logs", exist_ok=True)

            log_filename = datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S.log")

            file_handler = RotatingFileHandler(
                os.path.join("logs", log_filename),
                mode="a",
                maxBytes=10 * 1024 * 1024,
                backupCount=2,
                encoding="utf-8",
                delay=False,
            )
            file_handler.setFormatter(formatter)

            console_handler = logging.StreamHandler(stream=sys.stdout)
            console_handler.setFormatter(formatter)

            Logger._logger.addHandler(console_handler)
            Logger._logger.addHandler(file_handler)

        if log_callback is not None:
            Logger._set_callback_handler(log_callback)

        return Logger._logger

    @staticmethod
    def _set_callback_handler(log_callback: Callable[[str], None]) -> None:
        """Create the callback handler on first use, otherwise just swap its callback."""
        callback_formatter = logging.Formatter("%(levelname)s: %(message)s")

        if Logger._callback_handler is None:
            Logger._callback_handler = CallbackLogHandler(log_callback)
            Logger._callback_handler.setFormatter(callback_formatter)
            Logger._logger.addHandler(Logger._callback_handler)
        else:
            Logger._callback_handler.set_callback(log_callback)

    @staticmethod
    def remove_callback_handler() -> None:
        """Detach and close the current callback handler, if any."""
        if Logger._logger is None or Logger._callback_handler is None:
            return

        Logger._logger.removeHandler(Logger._callback_handler)
        Logger._callback_handler.close()
        Logger._callback_handler = None

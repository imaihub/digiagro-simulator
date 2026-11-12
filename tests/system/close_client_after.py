"""
Run the client GUI and close its window after CLOSE_AFTER seconds, the way a
user clicking the close button would. Used by test_shutdown.py; run it from
the client/ folder with QT_QPA_PLATFORM=offscreen.
"""

import faulthandler
import os
import sys

CLOSE_AFTER = float(os.environ.get("CLOSE_AFTER", "10"))
# If the client hangs after closing, print where every thread is stuck and exit.
faulthandler.dump_traceback_later(CLOSE_AFTER + 30, exit=True)

from PyQt6.QtCore import QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

sys.argv = ["main.py"]
sys.path.insert(0, os.getcwd())
import main as client_main  # noqa: E402


def close_windows() -> None:
    print("closing window", flush=True)
    for widget in QApplication.topLevelWidgets():
        if widget.isVisible():
            widget.close()


_exec = QApplication.exec


def exec_and_close_later(*_args):
    QTimer.singleShot(int(CLOSE_AFTER * 1000), close_windows)
    return _exec()


QApplication.exec = exec_and_close_later
sys.exit(client_main.main())

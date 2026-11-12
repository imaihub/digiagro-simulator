import os
import signal
import sys
from argparse import ArgumentParser, Namespace

# pygame (SDL, for the joystick) otherwise takes over SIGINT/SIGTERM and turns
# them into a joystick "quit" event, so Ctrl+C and stop requests were ignored
# by the GUI. Must be set before pygame is imported below.
os.environ.setdefault("SDL_NO_SIGNAL_HANDLERS", "1")

from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QIcon, QFont
from PyQt6.QtWidgets import QApplication, QMessageBox

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from client.gui.maingui import MainAppWidget
from client.gui.theme import THEMES, apply_theme
from client.gui.utils import scaled_pt
from elements.utils.logger import Logger


def parse_args() -> Namespace:
    """
    Parse command-line arguments for the client GUI.

    :return: Parsed command-line arguments.
    """
    parser = ArgumentParser(
        description="Start the DigiAgro client GUI.",
    )

    parser.add_argument(
        "--no-inference",
        action="store_false",
        dest="inference",
        help="Disable analyzer inference requests.",
    )
    parser.set_defaults(inference=True)

    parser.add_argument(
        "--input-type",
        type=str,
        default="joystick",
        choices=["keyboard", "joystick"],
        help="Input device used to control the simulator.",
    )

    parser.add_argument(
        "--trigger-threshold",
        type=float,
        default=0.2,
        help="Minimum absolute joystick axis value before movement is processed.",
    )

    parser.add_argument(
        "--screen-width",
        type=int,
        default=1920,
        help="Requested camera image width.",
    )

    parser.add_argument(
        "--screen-height",
        type=int,
        default=1080,
        help="Requested camera image height.",
    )

    parser.add_argument(
        "--minimap-width",
        type=int,
        default=700,
        help="Width of the minimap image. Height is scaled automatically.",
    )

    parser.add_argument(
        "--demo",
        action="store_true",
        help="Show demo controls in the GUI.",
    )

    parser.add_argument(
        "--theme",
        type=str,
        default="light",
        choices=list(THEMES),
        help="Neutral colors around the DigiAgro greens, either dark or light.",
    )

    return parser.parse_args()


def main() -> int:
    """
    Start the client GUI application.

    The application initializes Qt, applies the DigiAgro theme, creates the main
    window, and starts the Qt event loop.

    :return: Qt application exit code.
    """
    args = parse_args()

    app = QApplication(sys.argv)
    font = QFont("Arial")
    font.setPointSizeF(scaled_pt(11))
    app.setFont(font)
    app.setWindowIcon(QIcon("resources/digiagro-logo.webp"))

    apply_theme(app, args.theme)

    try:
        window = MainAppWidget(args)
    except ConnectionError:
        logger = Logger.setup_logger()
        logger.critical(
            "Client failed to start: could not connect to Controller. Make "
            "sure start_simulator.sh (or the Controller process specifically) "
            "is running, and check controller/logs/ -- and in turn "
            "device/logs/, datasetprovider/logs/, analyzer/logs/ -- for why "
            "it might not have come up.",
            exc_info=True,
        )
        QMessageBox.critical(
            None,
            "Failed to connect",
            "Could not connect to the Controller service.\n\n"
            "Make sure the simulator backend (start_simulator.sh) is running, "
            "then check controller/logs/, device/logs/, datasetprovider/logs/ "
            "and analyzer/logs/ for the underlying error.",
        )
        return 1

    window.showMaximized()

    quit_on_stop_signals(app)
    return app.exec()


def quit_on_stop_signals(app: QApplication) -> QTimer:
    """
    Close the GUI on Ctrl+C or SIGTERM the same way as closing its window, so
    the process exits (and start_simulator stops the backends).

    Python only runs signal handlers between bytecodes, which never happens
    while Qt's event loop waits in C++; the timer wakes Python up regularly.

    :param app: The running application.
    :return: The wake-up timer (kept alive by the caller's reference).
    """
    for stop_signal in (signal.SIGINT, signal.SIGTERM):
        signal.signal(stop_signal, lambda *_: app.quit())
    timer = QTimer(app)
    timer.timeout.connect(lambda: None)
    timer.start(250)
    return timer


if __name__ == "__main__":
    sys.exit(main())
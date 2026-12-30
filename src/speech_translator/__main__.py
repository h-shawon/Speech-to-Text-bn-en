"""Starts the app: uv run python -m speech_translator"""

from __future__ import annotations

import logging
import os
import signal
import sys
from pathlib import Path


def main() -> int:
    logging.basicConfig(level=logging.WARNING)  # details for the terminal; the window uses plain words
    # Wayland does not let a program keep its own window on top. Through X11, which these desktops also run, it can.
    if os.environ.get("WAYLAND_DISPLAY") and os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    # Qt prints a message when the desktop's font has no Bengali, though Noto Sans Bengali is then used.
    os.environ.setdefault("QT_LOGGING_RULES", "qt.text.font.db.info=false")

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    from .window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("speech-translator")
    app.setApplicationDisplayName("Speech translator")
    app.setDesktopFileName("speech-translator")  # links the window to its menu shortcut
    app.setWindowIcon(QIcon(str(Path(__file__).with_name("icon.svg"))))
    app.setQuitOnLastWindowClosed(False)  # the window hides first, while its threads end
    window = MainWindow()
    window.closed.connect(lambda all_ended: app.exit(0 if all_ended else 2))

    def interrupted(*_) -> None:  # Ctrl+C in the terminal: close as usual, but a second one ends it at once
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        window.close()

    signal.signal(signal.SIGINT, interrupted)
    window.show()
    result = app.exec()
    if result == 2:  # a thread is stuck inside a library, and would keep the program alive or crash it
        logging.getLogger(__name__).warning("a thread did not stop in time")
        os._exit(0)
    return result


if __name__ == "__main__":
    sys.exit(main())

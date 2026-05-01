#!/usr/bin/env python3
"""Xarit Desktop — entry point."""
from __future__ import annotations

import asyncio
import sys

from PyQt6.QtWidgets import QApplication
import qasync

from src.ui.main_window import MainWindow


def main() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("xarit-desktop")
    app.setOrganizationName("Xarit")

    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)

    window = MainWindow()
    window.set_event_loop(loop)
    window.show()

    with loop:
        loop.run_forever()


if __name__ == "__main__":
    main()

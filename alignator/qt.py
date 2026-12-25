"""Einheitlicher Zugang zu Qt: PySide6, auf 32-Bit-Systemen PyQt5."""
try:
    from PySide6.QtCore import *  # noqa: F401,F403
    from PySide6.QtGui import *  # noqa: F401,F403
    from PySide6.QtWidgets import *  # noqa: F401,F403
    QT6 = True
except ImportError:
    from PyQt5.QtCore import *  # noqa: F401,F403
    from PyQt5.QtCore import pyqtSignal as Signal  # noqa: F401
    from PyQt5.QtGui import *  # noqa: F401,F403
    from PyQt5.QtWidgets import *  # noqa: F401,F403
    QT6 = False


def position(event):
    """Mausposition als QPoint, in Qt 5 und 6 gleich."""
    return event.position().toPoint() if QT6 else event.pos()

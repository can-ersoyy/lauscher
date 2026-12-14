"""Companion window that shows the full live transcript beside the main overlay.

It is a separate frameless tool window, opened and closed from the overlay header. It keeps receiving
transcript lines while hidden, so opening it later shows everything said since the session started.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPaintEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizeGrip, QVBoxLayout, QWidget

from src.ui.theme import PANEL_RADIUS, PANEL_RGBA, STYLESHEET
from src.ui.widgets import LiveTranscript

TRANSCRIPT_WINDOW_WIDTH = 380
TRANSCRIPT_WINDOW_HEIGHT = 540
TRANSCRIPT_WINDOW_MIN_WIDTH = 260
TRANSCRIPT_WINDOW_MIN_HEIGHT = 240
TRANSCRIPT_GAP_PX = 12
TRANSCRIPT_WINDOW_ROLE = "lauscher-transcript"


class _DraggableTitle(QWidget):
    """Title strip that drags the frameless window via the compositor (works on X11 and Wayland)."""

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self.window().windowHandle()
            if handle is not None:
                handle.startSystemMove()
        super().mousePressEvent(event)


class TranscriptWindow(QWidget):
    """Frameless panel with the full transcript log and a size grip so it can be expanded."""

    dismissed = Signal()  # emitted when the user closes the window with its own ✕ button

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint)
        self.setObjectName(TRANSCRIPT_WINDOW_ROLE)
        self.setWindowTitle(TRANSCRIPT_WINDOW_ROLE)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet(STYLESHEET)
        self.setMinimumSize(TRANSCRIPT_WINDOW_MIN_WIDTH, TRANSCRIPT_WINDOW_MIN_HEIGHT)
        self.resize(TRANSCRIPT_WINDOW_WIDTH, TRANSCRIPT_WINDOW_HEIGHT)

        title = QLabel("Live transcript")
        title.setStyleSheet("font-weight: 600; font-size: 14px;")
        close_btn = QPushButton("✕")
        close_btn.setObjectName("flat")
        close_btn.setToolTip("Close transcript")
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.clicked.connect(self._on_close_clicked)

        header = _DraggableTitle()
        header_row = QHBoxLayout(header)
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.addWidget(title)
        header_row.addStretch(1)
        header_row.addWidget(close_btn)

        self._transcript = LiveTranscript(height_px=None)  # no fixed height: the window size drives it

        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addStretch(1)
        grip_row.addWidget(QSizeGrip(self), 0, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 8)
        root.setSpacing(10)
        root.addWidget(header)
        root.addWidget(self._transcript, 1)
        root.addLayout(grip_row)

    def _on_close_clicked(self) -> None:
        self.hide()
        self.dismissed.emit()

    def add_segment(self, start_sec: float, text: str) -> None:
        self._transcript.add_segment(start_sec, text)

    def clear(self) -> None:
        self._transcript.clear()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), PANEL_RADIUS, PANEL_RADIUS)
        painter.fillPath(path, QColor(*PANEL_RGBA))
        painter.setPen(QColor(255, 255, 255, 28))
        painter.drawPath(path)
        painter.end()

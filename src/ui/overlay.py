"""Floating, collapsible study overlay: header bar, live insights feed, and quick-ask drawer."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Coroutine
from datetime import datetime
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QHideEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QShowEvent,
)
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from src.pipeline.engine import (
    DisplayStatus,
    EngineEvent,
    ErrorRaised,
    InsightAdded,
    LectureEngine,
    StatusChanged,
    TranscriptAdded,
)
from src.ui.theme import (
    LAUNCHER_SIZE,
    MAX_OVERLAY_SIZE,
    MIN_OVERLAY_HEIGHT,
    MIN_OVERLAY_WIDTH,
    OVERLAY_HEIGHT,
    OVERLAY_WIDTH,
    PANEL_RADIUS,
    PANEL_RGBA,
    RESIZE_GRIP_PX,
    STYLESHEET,
)
from src.ui.transcript_window import TRANSCRIPT_GAP_PX, TranscriptWindow
from src.ui.widgets import InsightFeed, LauncherDot, QuickAskDrawer, StatusPill

_EXPANDED_MARGINS = (14, 12, 14, 12)

logger = logging.getLogger(__name__)

# Statuses in which the Pause button means "wake / resume listening".
_RESUME_STATES = frozenset({DisplayStatus.PAUSED, DisplayStatus.OFFLINE})
_ASK_CLOSED_LABEL = "Ask about this lecture ▴"
_ASK_OPEN_LABEL = "Close ask ▾"


class _DraggableHeader(QWidget):
    """Header strip that drags the frameless window via the compositor (works on X11 and Wayland)."""

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self.window().windowHandle()
            if handle is not None:
                handle.startSystemMove()
        super().mousePressEvent(event)


class _ResizeGrip(QWidget):
    """Bottom-right corner handle that resizes the frameless window via the compositor."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(RESIZE_GRIP_PX, RESIZE_GRIP_PX)
        self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        self.setToolTip("Drag to resize")

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(255, 255, 255, 90), 1.2))
        size = float(self.width())
        for offset in (4.0, 8.0):  # three short diagonal strokes pointing at the corner
            painter.drawLine(QPointF(size - offset, size - 2), QPointF(size - 2, size - offset))
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self.window().windowHandle()
            if handle is not None:
                handle.startSystemResize(Qt.Edge.RightEdge | Qt.Edge.BottomEdge)
        super().mousePressEvent(event)


class _Banner(QLabel):
    """Error strip that dismisses itself when clicked."""

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("banner")
        self.setWordWrap(True)
        self.setToolTip("Click to dismiss")
        self.setVisible(False)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setVisible(False)
        super().mousePressEvent(event)


class OverlayWidget(QWidget):
    """The overlay UI. Engine events update it; user actions are forwarded to the engine.

    Starts collapsed to a round launcher dot in the corner; clicking the dot expands the full panel,
    and the header's "–" button collapses it back.
    """

    def __init__(self, engine: LectureEngine, on_quit: Callable[[], None], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._engine = engine
        self._request_quit = on_quit
        self._collapsed = True  # the initial set_collapsed(True) below must not record the default size
        self._expanded_size = (OVERLAY_WIDTH, OVERLAY_HEIGHT)  # remembered across collapse so resizes persist
        self._tasks: set[asyncio.Task[Any]] = set()

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setStyleSheet(STYLESHEET)

        self._pill = StatusPill()
        self._pause_btn = self._button("Pause", self._on_pause_clicked)
        self._new_btn = self._button("New", self._on_new_session, tip="Start a new session")
        self._transcript_btn = self._button("Transcript", self._on_transcript_toggle,
                                            tip="Open the live transcript window")
        self._collapse_btn = self._button("–", self._on_collapse_clicked, flat=True, tip="Collapse")
        self._quit_btn = self._button("✕", self._request_quit, flat=True, tip="Quit Lauscher")
        self._header_buttons = (self._transcript_btn, self._pause_btn, self._new_btn, self._quit_btn)

        self._transcript_window = TranscriptWindow()
        self._transcript_window.dismissed.connect(self._on_transcript_dismissed)
        self._transcript_wanted = False  # the user's choice; the window is hidden whenever the overlay is hidden

        self._header = _DraggableHeader()
        header_row = QHBoxLayout(self._header)
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(6)
        header_row.addWidget(self._pill)
        header_row.addStretch(1)
        for widget in (*self._header_buttons, self._collapse_btn):
            header_row.addWidget(widget)

        self._banner = _Banner()
        self._feed = InsightFeed()
        self._drawer = QuickAskDrawer()
        self._drawer.setVisible(False)
        self._drawer.questionSubmitted.connect(self._on_question)
        self._ask_btn = self._button(_ASK_CLOSED_LABEL, self._on_ask_toggle, tip="Open quick ask")

        self._body = QWidget()
        body = QVBoxLayout(self._body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(8)
        body.addWidget(self._banner)
        body.addWidget(self._feed, 1)
        body.addWidget(self._drawer)
        body.addWidget(self._ask_btn, 0, Qt.AlignmentFlag.AlignLeft)

        self._grip = _ResizeGrip()
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 0, 0)
        grip_row.addStretch(1)
        grip_row.addWidget(self._grip, 0, Qt.AlignmentFlag.AlignBottom)

        self._dot = LauncherDot()
        self._dot.clicked.connect(lambda: self.set_collapsed(False))

        self._root = QVBoxLayout(self)
        self._root.setSpacing(10)
        self._root.addWidget(self._header)
        self._root.addWidget(self._body, 1)
        self._root.addLayout(grip_row)
        self._root.addWidget(self._dot)

        self._pill.set_status(engine.status)
        self._dot.set_status(engine.status)
        self._sync_pause_button(engine.status)
        engine.subscribe(self.handle_engine_event)
        self.set_collapsed(True)

    @property
    def is_collapsed(self) -> bool:
        return self._collapsed

    @property
    def feed(self) -> InsightFeed:
        return self._feed

    # ------------------------------------------------------------------ painting

    def paintEvent(self, _event: QPaintEvent) -> None:
        if self._collapsed:
            return  # the launcher dot paints its own disc; the window background stays transparent
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), PANEL_RADIUS, PANEL_RADIUS)
        painter.fillPath(path, QColor(*PANEL_RGBA))
        painter.setPen(QColor(255, 255, 255, 28))
        painter.drawPath(path)
        painter.end()

    # ------------------------------------------------------------------ engine events

    def handle_engine_event(self, event: EngineEvent) -> None:
        if isinstance(event, StatusChanged):
            self._pill.set_status(event.status)
            self._dot.set_status(event.status)
            self._sync_pause_button(event.status)
        elif isinstance(event, InsightAdded):
            self._feed.add_card(event.card)
        elif isinstance(event, TranscriptAdded):
            self._transcript_window.add_segment(event.segment.start_sec, event.segment.text)
        elif isinstance(event, ErrorRaised):
            self._banner.setText(event.message)
            self._banner.setVisible(True)

    # ------------------------------------------------------------------ layout

    def set_collapsed(self, collapsed: bool) -> None:
        """Shrink to the round launcher dot, or expand to the full panel.

        The top-right corner stays where it is, so the dot and the panel open from the same spot.
        (Wayland may ignore the move; the window then grows from its current top-left.)
        """
        right = self.x() + self.width()
        top = self.y()
        if not self._collapsed and collapsed:
            self._expanded_size = (self.width(), self.height())  # keep the user's chosen panel size
        self._collapsed = collapsed
        self._header.setVisible(not collapsed)
        self._body.setVisible(not collapsed)
        self._grip.setVisible(not collapsed)
        self._dot.setVisible(collapsed)
        if collapsed:
            self._root.setContentsMargins(0, 0, 0, 0)
            self.setFixedSize(LAUNCHER_SIZE, LAUNCHER_SIZE)
        else:
            self._root.setContentsMargins(*_EXPANDED_MARGINS)
            self.setMaximumSize(MAX_OVERLAY_SIZE, MAX_OVERLAY_SIZE)
            self.setMinimumSize(MIN_OVERLAY_WIDTH, MIN_OVERLAY_HEIGHT)
            self.resize(*self._expanded_size)
        self.move(right - self.width(), top)
        self.update()
        self._sync_transcript_window()

    # ------------------------------------------------------------------ actions

    def _on_collapse_clicked(self) -> None:
        self.set_collapsed(not self._collapsed)

    def _on_pause_clicked(self) -> None:
        resume = self._engine.status in _RESUME_STATES
        self._spawn(self._engine.set_paused(not resume))

    def _on_transcript_toggle(self) -> None:
        self._transcript_wanted = not self._transcript_wanted
        self._sync_transcript_window()

    def _on_transcript_dismissed(self) -> None:
        self._transcript_wanted = False
        self._sync_transcript_window()

    def _sync_transcript_window(self) -> None:
        """Show the transcript window beside the overlay, or hide it. Follows the user's choice and overlay visibility."""
        if self._transcript_wanted and self.isVisible():
            self._position_transcript_window()
            self._transcript_window.show()
        else:
            self._transcript_window.hide()
        self._transcript_btn.setText("Hide transcript" if self._transcript_wanted else "Transcript")

    def _position_transcript_window(self) -> None:
        """Place the transcript window to the left of the overlay, top-aligned. Wayland may ignore the move."""
        geometry = self.frameGeometry()
        width = self._transcript_window.width()
        self._transcript_window.move(max(0, geometry.left() - width - TRANSCRIPT_GAP_PX), geometry.top())

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        self._sync_transcript_window()

    def hideEvent(self, event: QHideEvent) -> None:
        super().hideEvent(event)
        self._transcript_window.hide()

    def _on_new_session(self) -> None:
        self._transcript_window.clear()
        self._feed.clear()
        self._banner.setVisible(False)
        title = f"Lecture {datetime.now():%Y-%m-%d %H:%M}"
        self._spawn(self._engine.new_session(title))

    def _on_ask_toggle(self) -> None:
        opening = not self._drawer.isVisible()
        self._drawer.setVisible(opening)
        self._ask_btn.setText(_ASK_OPEN_LABEL if opening else _ASK_CLOSED_LABEL)
        if opening:
            self._drawer.focus_input()

    def _on_question(self, question: str) -> None:
        self._spawn(self._run_question(question))

    async def _run_question(self, question: str) -> None:
        self._drawer.begin_answer()
        try:
            async for token in self._engine.ask(question):
                self._drawer.append_token(token)
        except Exception as exc:
            logger.exception("Quick ask failed")
            self._drawer.end_answer(error=str(exc) or type(exc).__name__)
        else:
            self._drawer.end_answer()

    def closeEvent(self, event: QCloseEvent) -> None:
        # Route window-manager close through the same orderly shutdown as the quit button.
        event.ignore()
        self._request_quit()

    # ------------------------------------------------------------------ helpers

    def _sync_pause_button(self, status: DisplayStatus) -> None:
        resume = status in _RESUME_STATES
        self._pause_btn.setText("Wake" if resume else "Pause")
        self._pause_btn.setToolTip("Resume listening" if resume else "Pause listening")

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> None:
        task = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._task_finished)

    def _task_finished(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if task.cancelled():
            return
        error = task.exception()
        if error is not None:
            logger.error("UI action failed", exc_info=error)
            self._banner.setText(str(error) or type(error).__name__)
            self._banner.setVisible(True)

    @staticmethod
    def _button(
        text: str,
        slot: Callable[[], None],
        *,
        flat: bool = False,
        tip: str = "",
    ) -> QPushButton:
        button = QPushButton(text)
        button.setToolTip(tip)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if flat:
            button.setObjectName("flat")
        button.clicked.connect(slot)
        return button

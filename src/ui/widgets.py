"""Reusable overlay widgets: status pill, insight cards, live feed, and the quick-ask drawer."""

from __future__ import annotations

from html import escape

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPaintEvent, QPen, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.core.models import InsightCard
from src.pipeline.engine import DisplayStatus
from src.ui.theme import CATEGORY_COLOURS, LAUNCHER_SIZE, PANEL_RGBA, STATUS_COLOURS

MAX_FEED_CARDS = 100


def format_timestamp(seconds: float | None) -> str:
    if seconds is None:
        return ""
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"


class LauncherDot(QWidget):
    """Round, collapsed trigger: a translucent disc with a status-coloured dot.

    A click (press + release without moving) emits ``clicked``. Dragging past the system drag
    threshold hands the move to the compositor, so the dot can be parked anywhere on screen.
    """

    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(LAUNCHER_SIZE, LAUNCHER_SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._colour = STATUS_COLOURS[DisplayStatus.SLEEPING]
        self._press_pos: QPointF | None = None
        self._dragging = False

    def set_status(self, status: DisplayStatus) -> None:
        self._colour = STATUS_COLOURS[status]
        self.setToolTip(f"Open Lauscher · {status.value}")
        self.update()

    def paintEvent(self, _event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        disc = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        painter.setPen(QPen(QColor(255, 255, 255, 40), 1))
        painter.setBrush(QColor(*PANEL_RGBA))
        painter.drawEllipse(disc)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self._colour))
        painter.drawEllipse(QPointF(self.width() / 2, self.height() / 2), 6.0, 6.0)
        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = QPointF(event.position())
            self._dragging = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._press_pos is not None and not self._dragging:
            moved = (QPointF(event.position()) - self._press_pos).manhattanLength()
            if moved >= QApplication.startDragDistance():
                self._dragging = True
                handle = self.window().windowHandle()
                if handle is not None:
                    handle.startSystemMove()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        was_click = self._press_pos is not None and not self._dragging
        self._press_pos = None
        self._dragging = False
        super().mouseReleaseEvent(event)
        if was_click and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


class StatusPill(QFrame):
    """Coloured dot plus status word, e.g. ``● Listening``."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("pill")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 3, 10, 3)
        self._label = QLabel()
        self._label.setTextFormat(Qt.TextFormat.RichText)
        self._label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        layout.addWidget(self._label)
        self.set_status(DisplayStatus.SLEEPING)

    def set_status(self, status: DisplayStatus) -> None:
        colour = STATUS_COLOURS[status]
        self._label.setText(f'<span style="color:{colour}">&#9679;</span>&nbsp;&nbsp;{escape(status.value)}')
        self._label.setToolTip(f"Lauscher: {status.value}")


MAX_TRANSCRIPT_LINES = 200


class LiveTranscript(QTextBrowser):
    """Scrolling read-only log of the latest transcribed speech, so you can see the app is hearing audio."""

    def __init__(self, parent: QWidget | None = None, *, height_px: int | None = 110) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setOpenExternalLinks(False)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setStyleSheet("QTextBrowser { background: rgba(255, 255, 255, 12); border-radius: 8px; padding: 6px;"
                           " color: #C9CED9; font-size: 12px; }")
        self.document().setMaximumBlockCount(MAX_TRANSCRIPT_LINES)
        if height_px is not None:
            self.setFixedHeight(height_px)  # small strip inside the fixed-size overlay; None lets the parent size it
        self.setPlaceholderText("Waiting for speech… (nothing transcribed yet)")

    def add_segment(self, start_sec: float, text: str) -> None:
        self.append(f'<span style="color:#8B93A7">{format_timestamp(start_sec)}</span>&nbsp; {escape(text)}')
        self.moveCursor(QTextCursor.MoveOperation.End)


class InsightCardWidget(QFrame):
    """One insight card: category, timestamp, title, markdown body, and optional source quote."""

    def __init__(self, card: InsightCard, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("card")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 9)
        layout.setSpacing(3)

        header = QHBoxLayout()
        colour = CATEGORY_COLOURS.get(str(card.category.value), "#94A3B8")
        category = QLabel(f'<span style="color:{colour}; font-weight:600">{escape(card.category.value.upper())}</span>')
        category.setTextFormat(Qt.TextFormat.RichText)
        stamp = QLabel(format_timestamp(card.start_sec))
        stamp.setObjectName("muted")
        header.addWidget(category)
        header.addStretch(1)
        header.addWidget(stamp)
        layout.addLayout(header)

        title = QLabel(card.title)
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        title.setStyleSheet("font-weight: 600; font-size: 14px;")
        layout.addWidget(title)

        if card.body.strip():
            body = QLabel(card.body)
            body.setTextFormat(Qt.TextFormat.MarkdownText)
            body.setWordWrap(True)
            layout.addWidget(body)

        if card.source_quote:
            quote = QLabel(f"“{card.source_quote}”")
            quote.setTextFormat(Qt.TextFormat.PlainText)
            quote.setObjectName("muted")
            quote.setWordWrap(True)
            layout.addWidget(quote)


class InsightFeed(QScrollArea):
    """Newest-first list of insight cards with an empty-state hint."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self._content = QWidget()
        self._layout = QVBoxLayout(self._content)
        self._layout.setContentsMargins(0, 0, 4, 0)
        self._layout.setSpacing(8)
        self._empty = QLabel("Listening for lecture insights…")
        self._empty.setObjectName("muted")
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._layout.addWidget(self._empty)
        self._layout.addStretch(1)
        self.setWidget(self._content)

        self._cards = 0

    @property
    def card_count(self) -> int:
        return self._cards

    def add_card(self, card: InsightCard) -> None:
        widget = InsightCardWidget(card)
        self._layout.insertWidget(0, widget)  # newest on top
        self._cards += 1
        self._empty.setVisible(False)
        # Layout order is [cards newest-first..., empty label, stretch], so the oldest card is at cards - 1.
        while self._cards > MAX_FEED_CARDS:
            item = self._layout.takeAt(self._cards - 1)
            if item is not None and item.widget() is not None:
                item.widget().deleteLater()
            self._cards -= 1
        self.verticalScrollBar().setValue(0)

    def clear(self) -> None:
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None and widget is not self._empty:
                widget.deleteLater()
        self._layout.addWidget(self._empty)
        self._layout.addStretch(1)
        self._empty.setVisible(True)
        self._cards = 0


class QuickAskDrawer(QFrame):
    """Question box plus a streaming answer pane."""

    questionSubmitted = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(6)

        row = QHBoxLayout()
        self._input = QLineEdit()
        self._input.setPlaceholderText("Ask about the lecture so far…")
        self._input.returnPressed.connect(self._submit)
        self._send = QPushButton("Ask")
        self._send.setObjectName("primary")
        self._send.clicked.connect(self._submit)
        row.addWidget(self._input, 1)
        row.addWidget(self._send)
        layout.addLayout(row)

        self._answer = QTextBrowser()
        self._answer.setOpenExternalLinks(False)
        self._answer.setMinimumHeight(120)
        self._answer.setMaximumHeight(180)
        layout.addWidget(self._answer)

        self._buffer = ""
        self._failed = False

    def focus_input(self) -> None:
        self._input.setFocus(Qt.FocusReason.PopupFocusReason)

    def begin_answer(self) -> None:
        self._buffer = ""
        self._failed = False
        self._answer.clear()
        self._set_busy(True)

    def append_token(self, token: str) -> None:
        self._buffer += token
        self._answer.insertPlainText(token)
        self._answer.moveCursor(QTextCursor.MoveOperation.End)

    def end_answer(self, error: str | None = None) -> None:
        if error is not None:
            self._failed = True
            self._answer.setPlainText(f"⚠ {error}")
        elif not self._failed:
            text = self._buffer.strip()
            if text:
                self._answer.setMarkdown(text)  # re-render the streamed plain text as markdown
            else:
                self._answer.setPlainText("(no answer)")
        self._set_busy(False)

    def _submit(self) -> None:
        question = self._input.text().strip()
        if not question or not self._send.isEnabled():
            return
        self._input.clear()
        self.questionSubmitted.emit(question)

    def _set_busy(self, busy: bool) -> None:
        self._send.setEnabled(not busy)
        self._input.setEnabled(not busy)
        if not busy:
            self._input.setFocus(Qt.FocusReason.OtherFocusReason)

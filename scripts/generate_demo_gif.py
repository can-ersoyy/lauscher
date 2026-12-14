"""Render the README demo GIF (``assets/demo.gif``) from the real overlay widgets.

Run from the repository root:

    QT_QPA_PLATFORM=offscreen uv run python scripts/generate_demo_gif.py

The real ``OverlayWidget`` and ``TranscriptWindow`` are driven by a scripted engine that has the
same surface the overlay uses (``status``, ``subscribe``, and engine events), so no audio device,
Whisper model, or Ollama server is needed. Each frame is a ``QWidget.grab()`` of the two windows
composited on a dark backdrop; ``ffmpeg`` then builds a palette-optimised GIF.

The story runs in three acts:

1. **Launch.** The app starts as the round launcher dot. A cursor walks to it and clicks.
2. **Open.** The real collapsed-to-expanded transition is animated: the panel unfolds from the dot
   (a growing rounded clip over the real expanded frame) and the transcript window appears.
3. **Work.** Transcript streams in, insight cards arrive, and a Quick Ask question is streamed back.

Quick Ask is driven through the drawer's begin/append/end API, which is the same path the overlay
uses to stream engine tokens into the answer pane.
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import QApplication

from src.core.models import InsightCard, InsightCategory, TranscriptSegment
from src.pipeline.engine import (
    DisplayStatus,
    EngineEvent,
    InsightAdded,
    StatusChanged,
    TranscriptAdded,
)
from src.ui.overlay import OverlayWidget
from src.ui.theme import LAUNCHER_SIZE, OVERLAY_HEIGHT, OVERLAY_WIDTH, PANEL_RADIUS
from src.ui.transcript_window import TRANSCRIPT_GAP_PX, TRANSCRIPT_WINDOW_WIDTH, TranscriptWindow

OUTPUT_PATH = REPO_ROOT / "assets" / "demo.gif"
FPS = 12
DURATION_SEC = 14.0  # the README asks for <= 15 s; the last ~2 s hold on the finished state

MARGIN_PX = 40
CANVAS_WIDTH = MARGIN_PX + TRANSCRIPT_WINDOW_WIDTH + TRANSCRIPT_GAP_PX + OVERLAY_WIDTH + MARGIN_PX  # 852
CANVAS_HEIGHT = OVERLAY_HEIGHT + 2 * MARGIN_PX  # 620
TRANSCRIPT_X = MARGIN_PX
OVERLAY_X = TRANSCRIPT_X + TRANSCRIPT_WINDOW_WIDTH + TRANSCRIPT_GAP_PX
PANELS_Y = MARGIN_PX

# Where the collapsed launcher dot sits: the top-right corner of the overlay's slot.
DOT_X = OVERLAY_X + OVERLAY_WIDTH - LAUNCHER_SIZE
DOT_Y = PANELS_Y
DOT_CENTER = QPointF(DOT_X + LAUNCHER_SIZE / 2, DOT_Y + LAUNCHER_SIZE / 2)

# Act 1 and 2 timing (seconds).
CURSOR_IN = 0.4  # the cursor appears on the canvas
CURSOR_ARRIVE = 1.35  # and reaches the dot here
OPEN_START = 1.5  # the click: the dot starts unfolding
OPEN_DURATION = 0.6  # the unfold takes this long
PULSE_SEC = 0.35  # the click ripple around the dot
CURSOR_START = QPointF(CANVAS_WIDTH * 0.42, CANVAS_HEIGHT * 0.9)
CURSOR_SHAPE = QPolygonF(
    [QPointF(x, y) for x, y in [(0, 0), (0, 17), (4.6, 13), (7.8, 20), (10.2, 19), (7, 12.4), (12.6, 12.4)]]
)
TEAL = QColor("#34D399")  # the listening colour, used for the click ripple

SESSION_ID = "demo"

# Lecture-clock timestamps (seconds) for transcript lines and insight cards.
TRANSCRIPT_LINES: list[tuple[float, float, str]] = [
    # (video time to show the line, lecture start_sec, text)
    (2.6, 842.0, "So the core problem is consensus: several machines have to agree on one ordered log of commands,"),
    (3.3, 849.5, "even when some of them crash or the network drops messages."),
    (4.0, 857.0, "Raft handles this with a single leader that replicates its log to everyone else."),
    (4.7, 864.5, "An entry counts as committed once a majority of the nodes have stored it."),
    (5.4, 873.0, "That majority is the quorum, and it is what keeps Raft safe during a partition."),
]

INSIGHT_CARDS: list[InsightCard] = [
    InsightCard(
        session_id=SESSION_ID,
        category=InsightCategory.DEFINITION,
        title="Consensus",
        body="Machines agreeing on one ordered sequence of commands, despite crashes and delays.",
        source_quote="several machines have to agree on one ordered log of commands",
        start_sec=842.0,
    ),
    InsightCard(
        session_id=SESSION_ID,
        category=InsightCategory.CAVEAT,
        title="A majority, not everyone",
        body="Commit needs a majority of nodes. Slow or crashed followers can lag behind.",
        start_sec=864.5,
    ),
    InsightCard(
        session_id=SESSION_ID,
        category=InsightCategory.ANALOGY,
        title="Quorum as a committee",
        body="Any two majorities share a member, so a new chair always hears the last decision.",
        start_sec=873.0,
    ),
]

QUESTION = "Why must a leader wait for a majority?"
ANSWER = (
    "A leader only commits an entry once a majority has stored it. Any two majorities overlap "
    "in at least one node, and Raft's election rule makes voters refuse candidates with stale logs. "
    "So every new leader already holds every committed entry."
)


class DemoEngine:
    """Minimal stand-in for ``LectureEngine``: holds a status and fans events out to subscribers."""

    def __init__(self) -> None:
        self.status = DisplayStatus.SLEEPING  # a freshly launched app, before it starts listening
        self._listeners: list[Callable[[EngineEvent], None]] = []

    def subscribe(self, listener: Callable[[EngineEvent], None]) -> None:
        self._listeners.append(listener)

    def emit(self, event: EngineEvent) -> None:
        if isinstance(event, StatusChanged):
            self.status = event.status
        for listener in self._listeners:
            listener(event)

    def set_status(self, status: DisplayStatus) -> None:
        self.emit(StatusChanged(status))


def build_timeline(engine: DemoEngine, overlay: OverlayWidget) -> list[tuple[float, Callable[[], None]]]:
    """Return ``(time_sec, action)`` pairs describing the scripted session."""
    drawer = overlay._drawer
    events: list[tuple[float, Callable[[], None]]] = []

    # Act 1 and 2: click the launcher dot, the panel opens, then the transcript window appears.
    events.append((OPEN_START, overlay._dot.clicked.emit))  # same signal a real click emits
    events.append((OPEN_START + OPEN_DURATION, overlay._on_transcript_toggle))
    events.append((2.2, partial(engine.set_status, DisplayStatus.LISTENING)))

    # Act 3: transcript, then the insight pass: status flips to Thinking, cards arrive, back to Listening.
    for shown_at, start_sec, text in TRANSCRIPT_LINES:
        segment = TranscriptSegment(session_id=SESSION_ID, text=text, start_sec=start_sec, end_sec=start_sec + 4.0)
        events.append((shown_at, partial(engine.emit, TranscriptAdded(segment))))

    events.append((6.0, partial(engine.set_status, DisplayStatus.THINKING)))
    for shown_at, card in zip((6.6, 6.85, 7.1), INSIGHT_CARDS, strict=True):
        events.append((shown_at, partial(engine.emit, InsightAdded(card))))
    events.append((7.4, partial(engine.set_status, DisplayStatus.LISTENING)))

    # Quick Ask: open the drawer, type the question, then stream the grounded answer.
    events.append((7.8, overlay._on_ask_toggle))
    type_start, type_end = 8.0, 9.5
    for i in range(1, len(QUESTION) + 1):
        at = type_start + (type_end - type_start) * i / len(QUESTION)
        events.append((at, partial(drawer._input.setText, QUESTION[:i])))

    answer_start, answer_end = 9.8, 11.8
    tokens = _split_tokens(ANSWER)
    events.append((answer_start - 0.05, partial(engine.set_status, DisplayStatus.THINKING)))
    events.append((answer_start, drawer.begin_answer))
    for i, token in enumerate(tokens):
        at = answer_start + (answer_end - answer_start) * i / len(tokens)
        events.append((at, partial(drawer.append_token, token)))
    events.append((answer_end, drawer.end_answer))
    events.append((answer_end + 0.1, partial(engine.set_status, DisplayStatus.LISTENING)))
    return sorted(events, key=lambda item: item[0])


def _split_tokens(text: str, words_per_token: int = 3) -> list[str]:
    """Chop the answer into small chunks, keeping the spaces so the joined text matches ``text``."""
    words = text.split(" ")
    chunks = [" ".join(words[i : i + words_per_token]) for i in range(0, len(words), words_per_token)]
    return [chunk + " " for chunk in chunks[:-1]] + [chunks[-1]]


def ease_in_out(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 0.5 - 0.5 * math.cos(math.pi * t)


def ease_out_cubic(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1.0 - (1.0 - t) ** 3


def _backdrop() -> QImage:
    canvas = QImage(CANVAS_WIDTH, CANVAS_HEIGHT, QImage.Format.Format_RGB32)
    painter = QPainter(canvas)
    gradient = QLinearGradient(QPointF(0, 0), QPointF(0, CANVAS_HEIGHT))
    gradient.setColorAt(0.0, QColor("#161B2B"))
    gradient.setColorAt(1.0, QColor("#07080C"))
    painter.fillRect(canvas.rect(), QBrush(gradient))
    painter.end()
    return canvas


class Recorder:
    """Turns the live widgets into one canvas per frame, with the launch and unfold effects."""

    def __init__(self, overlay: OverlayWidget, transcript: TranscriptWindow) -> None:
        self._overlay = overlay
        self._transcript = transcript
        self._dot_frame: QImage | None = None  # the last grab taken while collapsed, used for the unfold

    def frame(self, now: float) -> QImage:
        overlay_frame = self._overlay.grab().toImage()
        if self._overlay.is_collapsed:
            self._dot_frame = overlay_frame

        canvas = _backdrop()
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if now < OPEN_START:
            painter.drawImage(DOT_X, DOT_Y, overlay_frame)
            self._draw_cursor(painter, now)
        elif now < OPEN_START + OPEN_DURATION and self._dot_frame is not None:
            progress = (now - OPEN_START) / OPEN_DURATION
            self._draw_unfold(painter, overlay_frame, self._dot_frame, ease_out_cubic(progress))
            self._draw_pulse(painter, now)
        else:
            if self._transcript.isVisible():
                painter.drawImage(TRANSCRIPT_X, PANELS_Y, self._transcript.grab().toImage())
            painter.drawImage(OVERLAY_X, PANELS_Y, overlay_frame)
        painter.end()
        return canvas

    @staticmethod
    def _draw_cursor(painter: QPainter, now: float) -> None:
        if now < CURSOR_IN:
            return
        t = (now - CURSOR_IN) / (CURSOR_ARRIVE - CURSOR_IN)
        pos = CURSOR_START + (DOT_CENTER - CURSOR_START) * ease_in_out(t)
        painter.save()
        painter.translate(pos)
        painter.setPen(QPen(QColor("#000000"), 1.2))
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawPolygon(CURSOR_SHAPE)
        painter.restore()

    @staticmethod
    def _draw_unfold(painter: QPainter, expanded: QImage, dot: QImage, eased: float) -> None:
        """Grow a rounded clip from the dot to the full panel, revealing the real expanded frame."""
        right = OVERLAY_X + OVERLAY_WIDTH
        width = LAUNCHER_SIZE + (OVERLAY_WIDTH - LAUNCHER_SIZE) * eased
        height = LAUNCHER_SIZE + (OVERLAY_HEIGHT - LAUNCHER_SIZE) * eased
        radius = LAUNCHER_SIZE / 2 + (PANEL_RADIUS - LAUNCHER_SIZE / 2) * eased
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(right - width, PANELS_Y, width, height), radius, radius)

        painter.save()
        painter.setClipPath(clip)
        painter.setOpacity(min(1.0, eased * 1.5))
        painter.drawImage(right - OVERLAY_WIDTH, PANELS_Y, expanded)
        painter.restore()

        painter.setOpacity(max(0.0, 1.0 - eased * 2.0))
        painter.drawImage(DOT_X, DOT_Y, dot)
        painter.setOpacity(1.0)

    @staticmethod
    def _draw_pulse(painter: QPainter, now: float) -> None:
        age = now - OPEN_START
        if not 0.0 <= age < PULSE_SEC:
            return
        fade = age / PULSE_SEC
        painter.setPen(QPen(QColor(TEAL.red(), TEAL.green(), TEAL.blue(), int(220 * (1 - fade))), 2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        radius = LAUNCHER_SIZE / 2 + 14 * fade
        painter.drawEllipse(DOT_CENTER, radius, radius)


def encode_gif(frame_dir: Path, output: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg is required to encode the GIF but was not found on PATH")
    filtergraph = (
        "[0:v]split[a][b];"
        "[a]palettegen=stats_mode=diff:max_colors=255[palette];"
        "[b][palette]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    )
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", str(FPS), "-i", str(frame_dir / "frame_%04d.png"),
            "-filter_complex", filtergraph,
            "-loop", "0", str(output),
        ],
        check=True,
    )


def main() -> None:
    app = QApplication.instance() or QApplication([])
    engine = DemoEngine()
    overlay = OverlayWidget(engine, on_quit=lambda: None)  # type: ignore[arg-type]  # structural fake
    # Starts collapsed to the launcher dot, as the app does; the transcript stays hidden until opened.
    overlay.show()
    app.processEvents()

    recorder = Recorder(overlay, overlay._transcript_window)
    timeline = build_timeline(engine, overlay)
    total_frames = round(DURATION_SEC * FPS)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="lauscher-demo-") as tmp:
        frame_dir = Path(tmp)
        pending = iter(timeline)
        next_event = next(pending, None)
        for index in range(total_frames):
            now = index / FPS
            while next_event is not None and next_event[0] <= now + 1e-9:
                next_event[1]()
                next_event = next(pending, None)
            app.processEvents()
            recorder.frame(now).save(str(frame_dir / f"frame_{index:04d}.png"), "PNG")
        encode_gif(frame_dir, OUTPUT_PATH)

    print(f"wrote {OUTPUT_PATH.relative_to(REPO_ROOT)} ({total_frames} frames at {FPS} fps, {DURATION_SEC:.1f}s)")


if __name__ == "__main__":
    main()

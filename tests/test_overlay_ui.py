"""Overlay widget tests on the offscreen Qt platform with a fake engine."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator, Callable

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from src.core.models import InsightCard, InsightCategory  # noqa: E402
from src.core.models import TranscriptSegment  # noqa: E402
from src.pipeline.engine import (  # noqa: E402
    DisplayStatus,
    EngineEvent,
    ErrorRaised,
    InsightAdded,
    StatusChanged,
    TranscriptAdded,
)
from src.ui.overlay import OverlayWidget  # noqa: E402
from src.ui.theme import COLLAPSED_WIDTH, OVERLAY_WIDTH  # noqa: E402
from src.ui.widgets import MAX_FEED_CARDS, InsightCardWidget  # noqa: E402


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


class FakeEngine:
    def __init__(self) -> None:
        self.status = DisplayStatus.SLEEPING
        self._listeners: list[Callable[[EngineEvent], None]] = []

    def subscribe(self, listener: Callable[[EngineEvent], None]) -> None:
        self._listeners.append(listener)

    def emit(self, event: EngineEvent) -> None:
        for listener in self._listeners:
            listener(event)

    async def set_paused(self, paused: bool) -> None:  # pragma: no cover - not triggered in these tests
        return None

    async def new_session(self, title: str = "") -> None:  # pragma: no cover
        return None

    async def ask(self, question: str) -> AsyncIterator[str]:  # pragma: no cover
        yield ""


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


@pytest.fixture
def quit_calls() -> list[None]:
    return []


@pytest.fixture
def overlay(qapp: QApplication, engine: FakeEngine, quit_calls: list[None]) -> OverlayWidget:
    widget = OverlayWidget(
        engine,  # type: ignore[arg-type]  # structural fake of LectureEngine
        on_quit=lambda: quit_calls.append(None),
    )
    yield widget
    widget.deleteLater()


def card(title: str, n: int = 0) -> InsightCard:
    return InsightCard(
        session_id="s1",
        category=InsightCategory.ANALOGY,
        title=title,
        body=f"body {n}",
        start_sec=65.0,
    )


def pill_text(overlay: OverlayWidget) -> str:
    labels = overlay._pill.findChildren(QLabel)  # noqa: SLF001 - inspecting our own child widget
    return labels[0].text()


def test_pill_and_pause_button_follow_engine_status(overlay: OverlayWidget, engine: FakeEngine) -> None:
    engine.emit(StatusChanged(DisplayStatus.LISTENING))
    assert "Listening" in pill_text(overlay)
    assert overlay._pause_btn.text() == "Pause"  # noqa: SLF001

    engine.emit(StatusChanged(DisplayStatus.PAUSED))
    assert "Paused" in pill_text(overlay)
    assert overlay._pause_btn.text() == "Wake"  # noqa: SLF001

    engine.emit(StatusChanged(DisplayStatus.OFFLINE))
    assert overlay._pause_btn.text() == "Wake"  # offline is also a "retry" state  # noqa: SLF001


def test_insight_cards_are_added_newest_first(overlay: OverlayWidget, engine: FakeEngine) -> None:
    engine.emit(InsightAdded(card("First", 1)))
    engine.emit(InsightAdded(card("Second", 2)))

    feed = overlay.feed
    assert feed.card_count == 2
    top = feed._layout.itemAt(0).widget()  # noqa: SLF001
    assert isinstance(top, InsightCardWidget)
    titles = [label.text() for label in top.findChildren(QLabel) if label.text() in {"First", "Second"}]
    assert titles == ["Second"]


def test_feed_is_capped_at_the_most_recent_cards(overlay: OverlayWidget, engine: FakeEngine) -> None:
    for i in range(MAX_FEED_CARDS + 5):
        engine.emit(InsightAdded(card(f"Card {i}", i)))
    assert overlay.feed.card_count == MAX_FEED_CARDS


def test_collapse_shows_only_the_pill_and_restores_the_panel(overlay: OverlayWidget) -> None:
    overlay.set_collapsed(True)
    assert overlay.is_collapsed
    assert overlay._body.isHidden()  # noqa: SLF001
    assert overlay.width() == COLLAPSED_WIDTH

    overlay.set_collapsed(False)
    assert not overlay.is_collapsed
    assert not overlay._body.isHidden()  # noqa: SLF001
    assert overlay.width() == OVERLAY_WIDTH


def test_engine_error_shows_the_banner(overlay: OverlayWidget, engine: FakeEngine) -> None:
    assert overlay._banner.isHidden()  # noqa: SLF001
    engine.emit(ErrorRaised("Audio server unreachable"))
    assert not overlay._banner.isHidden()  # noqa: SLF001
    assert overlay._banner.text() == "Audio server unreachable"  # noqa: SLF001


def test_streaming_answer_renders_on_completion(overlay: OverlayWidget) -> None:
    drawer = overlay._drawer  # noqa: SLF001
    drawer.begin_answer()
    for token in ["**Entropy**", " is ", "disorder."]:
        drawer.append_token(token)
    drawer.end_answer()
    assert "Entropy" in drawer._answer.toPlainText()  # noqa: SLF001

    drawer.begin_answer()
    drawer.end_answer(error="model offline")
    assert drawer._answer.toPlainText().endswith("model offline")  # noqa: SLF001


def test_clear_empties_the_feed_for_a_new_session(overlay: OverlayWidget, engine: FakeEngine) -> None:
    engine.emit(InsightAdded(card("Old")))
    overlay.feed.clear()
    assert overlay.feed.card_count == 0
    assert not overlay.feed._empty.isHidden()  # noqa: SLF001


def test_closing_the_window_requests_quit_instead_of_closing(
    overlay: OverlayWidget, quit_calls: list[None]
) -> None:
    from PySide6.QtGui import QCloseEvent

    event = QCloseEvent()
    overlay.closeEvent(event)
    assert quit_calls == [None]
    assert not event.isAccepted()  # the orderly shutdown in main decides when the window actually goes


def test_transcript_window_starts_hidden_and_follows_the_toggle(overlay: OverlayWidget) -> None:
    window = overlay._transcript_window
    overlay.show()
    assert not window.isVisible()  # opt-in: hidden until the user opens it
    overlay._on_transcript_toggle()
    assert window.isVisible()
    assert overlay._transcript_btn.text() == "Hide transcript"
    overlay._on_transcript_toggle()
    assert not window.isVisible()
    assert overlay._transcript_btn.text() == "Transcript"


def test_transcript_lines_reach_the_window_even_while_it_is_hidden(overlay: OverlayWidget, engine: FakeEngine) -> None:
    segment = TranscriptSegment(session_id="s", text="margin is maximized", start_sec=65.0, end_sec=67.0)
    engine.emit(TranscriptAdded(segment))
    overlay._on_transcript_toggle()  # opening later still shows what was said before
    assert "margin is maximized" in overlay._transcript_window._transcript.toPlainText()


def test_dismissing_the_transcript_window_resets_the_overlay_button(overlay: OverlayWidget) -> None:
    overlay.show()
    overlay._on_transcript_toggle()
    overlay._transcript_window._on_close_clicked()  # the window's own close button
    assert not overlay._transcript_window.isVisible()
    assert overlay._transcript_btn.text() == "Transcript"


def test_hiding_the_overlay_hides_the_transcript_window(overlay: OverlayWidget) -> None:
    overlay.show()
    overlay._on_transcript_toggle()
    overlay.hide()
    assert not overlay._transcript_window.isVisible()
    overlay.show()  # the user still wants it open, so it comes back with the overlay
    assert overlay._transcript_window.isVisible()

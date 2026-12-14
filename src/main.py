"""Application entrypoint: composes config, storage, Linux adapters, the lecture engine, and the overlay UI.

Run with ``python -m src.main`` from the project root (``config.toml`` and ``data/`` are resolved from the
working directory). Shortcuts: SIGUSR1 toggles overlay visibility (bind a desktop shortcut to
``pkill -USR1 -f src.main``); SIGINT/SIGTERM quit cleanly.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
from datetime import datetime

import qasync
from PySide6.QtCore import QTimer
from PySide6.QtGui import QGuiApplication, QScreen
from PySide6.QtWidgets import QApplication

from src.core.config import AppSettings, load_settings
from src.core.storage import LectureStorage
from src.pipeline.engine import LectureEngine
from src.pipeline.reasoner import LLMReasoner
from src.pipeline.transcriber import WhisperTranscriber
from src.pipeline.vad import SileroSpeechProbability, VadConfig
from src.platform.linux.audio import LinuxAudioLoopbackProvider
from src.platform.linux.window import QtOverlayWindowManager
from src.ui.overlay import OverlayWidget
from src.ui.theme import LAUNCHER_SIZE

logger = logging.getLogger("lauscher")

APP_ID = "lauscher-overlay"  # Wayland app_id / desktop file name; also the overlay WM_CLASS role
EDGE_MARGIN_PX = 24
SIGNAL_POLL_MS = 500  # lets Python run signal handlers while the Qt event loop is busy


def _configure_logging() -> None:
    level = os.environ.get("LAUSCHER_LOG", "INFO").upper()
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )


def _top_right(screen: QScreen | None) -> tuple[int, int]:
    """Top-left point for the launcher dot, which starts in the top-right corner of the work area."""
    if screen is None:
        return (EDGE_MARGIN_PX, EDGE_MARGIN_PX)
    area = screen.availableGeometry()
    return (area.right() - LAUNCHER_SIZE - EDGE_MARGIN_PX, area.top() + EDGE_MARGIN_PX)


def _build_engine(
    settings: AppSettings,
    storage: LectureStorage,
    audio: LinuxAudioLoopbackProvider,
    reasoner: LLMReasoner,
    detector: SileroSpeechProbability,
) -> LectureEngine:
    def make_transcriber(session_id: str) -> WhisperTranscriber:
        return WhisperTranscriber.from_settings(storage, session_id, settings)

    return LectureEngine(
        audio=audio,
        storage=storage,
        reasoner=reasoner,
        detector=detector,
        make_transcriber=make_transcriber,
        vad_config=VadConfig.from_settings(settings),
        insight_interval_sec=settings.insight_interval_sec,
    )


async def _run(app: QApplication, loop: asyncio.AbstractEventLoop, settings: AppSettings) -> int:
    # Quit is requested by resolving this future, never by calling app.quit() directly. qasync runs the
    # Qt event loop inside app.exec(), so async teardown has to happen here while the loop is still alive.
    quit_requested: asyncio.Future[None] = loop.create_future()

    def request_quit() -> None:
        if not quit_requested.done():
            quit_requested.set_result(None)

    storage = LectureStorage(settings.db_path)
    await storage.initialize()
    audio = LinuxAudioLoopbackProvider()
    reasoner = LLMReasoner.from_settings(settings)
    detector = await asyncio.to_thread(SileroSpeechProbability)  # loads the ONNX model off the UI loop
    engine = _build_engine(settings, storage, audio, reasoner, detector)

    manager = QtOverlayWindowManager()
    window = OverlayWidget(engine, on_quit=request_quit)
    manager.attach(window)
    manager.set_position(*_top_right(QGuiApplication.primaryScreen()))
    manager.show()

    def toggle_from_signal() -> None:
        manager.toggle_visibility()

    signal.signal(signal.SIGUSR1, lambda *_: loop.call_soon_threadsafe(toggle_from_signal))
    signal.signal(signal.SIGINT, lambda *_: loop.call_soon_threadsafe(request_quit))
    signal.signal(signal.SIGTERM, lambda *_: loop.call_soon_threadsafe(request_quit))
    heartbeat = QTimer()
    heartbeat.timeout.connect(lambda: None)
    heartbeat.start(SIGNAL_POLL_MS)

    title = f"Lecture {datetime.now():%Y-%m-%d %H:%M}"
    await engine.start(title)
    logger.info("Lauscher running. Toggle overlay with SIGUSR1; quit with Ctrl+C.")

    await quit_requested
    logger.info("Shutting down")
    heartbeat.stop()
    window.hide()
    await engine.shutdown()  # drains queued audio, folds the summary, and closes the session row
    await reasoner.close()
    await storage.close()
    return 0  # returning ends run_until_complete, which exits the Qt loop


def main() -> int:
    _configure_logging()
    settings = load_settings()

    # Qt derives the X11 WM_CLASS resource name from argv[0], so present the process under the overlay's role.
    app = QApplication.instance() or QApplication([APP_ID, *sys.argv[1:]])
    app.setApplicationName(APP_ID)
    app.setDesktopFileName(APP_ID)
    app.setQuitOnLastWindowClosed(False)  # the overlay's close routes through the orderly shutdown

    loop = qasync.QEventLoop(app)
    asyncio.set_event_loop(loop)
    with loop:
        return loop.run_until_complete(_run(app, loop, settings))


if __name__ == "__main__":
    raise SystemExit(main())

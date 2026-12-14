"""Lecture engine: capture -> VAD gate -> transcription -> rolling memory -> insights and Q&A.

The engine is UI-agnostic. Callers subscribe to :data:`EngineEvent` objects and drive it with
``start``, ``set_paused``, ``new_session``, ``ask``, and ``shutdown``.

Transcription runs on a single worker task fed by a bounded queue, so slow GPU passes never stall
audio reads (the capture loop only runs the cheap VAD). Each queued chunk carries the session it was
cut from, so a "New Session" press cannot leak old audio into the new session's memory.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from src.core.interfaces import AudioCaptureError, AudioLoopbackProvider
from src.core.models import InsightCard, QAMessage, SessionInfo, TranscriptSegment
from src.core.storage import LectureStorage
from src.pipeline.memory import MemoryConfig, RollingMemory
from src.pipeline.reasoner import InsightLoop
from src.pipeline.vad import AudioChunk, EventKind, SpeechDetector, VadChunker, VadConfig, VadEvent, VadState

logger = logging.getLogger(__name__)

QUEUE_MAX_CHUNKS = 64
TRANSCRIBE_DRAIN_TIMEOUT_SEC = 30.0
CAPTURE_READ_SAMPLES = 512


class DisplayStatus(StrEnum):
    """What the overlay pill shows. ``THINKING`` covers any LLM call, insight pass or answer."""

    SLEEPING = "Sleeping"
    LISTENING = "Listening"
    THINKING = "Thinking"
    PAUSED = "Paused"
    OFFLINE = "Offline"


@dataclass(frozen=True)
class StatusChanged:
    status: DisplayStatus


@dataclass(frozen=True)
class InsightAdded:
    card: InsightCard


@dataclass(frozen=True)
class ErrorRaised:
    message: str


@dataclass(frozen=True)
class TranscriptAdded:
    segment: TranscriptSegment


EngineEvent = StatusChanged | InsightAdded | ErrorRaised | TranscriptAdded
EventListener = Callable[[EngineEvent], None]


class Transcriber(Protocol):
    """Subset of :class:`WhisperTranscriber` the engine depends on."""

    async def transcribe_chunk(self, chunk: AudioChunk) -> list[Any]: ...

    async def unload(self) -> None: ...


class Reasoner(Protocol):
    """Subset of :class:`LLMReasoner` the engine depends on."""

    async def summarize(self, previous_summary: str, new_transcript: str) -> str: ...

    async def extract_insight(self, context: str, session_id: str) -> InsightCard | None: ...

    def answer_stream(
        self, question: str, context: str, history: list[QAMessage], **kwargs: Any
    ) -> AsyncIterator[str]: ...


TranscriberFactory = Callable[[str], Transcriber]


@dataclass
class _Session:
    info: SessionInfo
    transcriber: Transcriber
    memory: RollingMemory
    insights: InsightLoop
    qa: list[QAMessage] = field(default_factory=list)
    insight_seen_revision: int | None = None


class LectureEngine:
    """Coordinates one listening session at a time over the audio port and the local AI services."""

    def __init__(
        self,
        *,
        audio: AudioLoopbackProvider,
        storage: LectureStorage,
        reasoner: Reasoner,
        detector: SpeechDetector,
        make_transcriber: TranscriberFactory,
        vad_config: VadConfig | None = None,
        memory_config: MemoryConfig | None = None,
        insight_interval_sec: float = 20.0,
    ) -> None:
        if insight_interval_sec <= 0:
            raise ValueError("insight_interval_sec must be positive")
        self._audio = audio
        self._storage = storage
        self._reasoner = reasoner
        self._detector = detector
        self._make_transcriber = make_transcriber
        self._vad_cfg = vad_config or VadConfig()
        self._memory_cfg = memory_config or MemoryConfig()
        self._insight_interval = insight_interval_sec

        self._listeners: list[EventListener] = []
        self._session: _Session | None = None
        self._chunker: VadChunker | None = None
        self._queue: asyncio.Queue[tuple[_Session, AudioChunk]] = asyncio.Queue(maxsize=QUEUE_MAX_CHUNKS)
        self._capture_task: asyncio.Task[None] | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._insight_task: asyncio.Task[None] | None = None
        self._background: set[asyncio.Task[Any]] = set()

        self._running = False
        self._paused = False
        self._offline = False
        self._llm_busy = 0
        self._last_status: DisplayStatus | None = None

    # ------------------------------------------------------------------ public API

    @property
    def status(self) -> DisplayStatus:
        return self._compute_status()

    @property
    def session_info(self) -> SessionInfo | None:
        return self._session.info if self._session else None

    def subscribe(self, listener: EventListener) -> None:
        self._listeners.append(listener)

    async def start(self, title: str = "Untitled Lecture") -> None:
        """Open a session, start the workers, and begin capturing. Audio failures go to ``ErrorRaised``."""
        if self._running:
            return
        self._running = True
        await self._begin_session(title)
        self._worker_task = asyncio.create_task(self._transcribe_loop(), name="transcribe")
        self._insight_task = asyncio.create_task(self._insight_loop(), name="insights")
        await self._start_audio()

    async def set_paused(self, paused: bool) -> None:
        """Pause releases the capture device; resume (or retry after an audio error) reopens it."""
        if paused:
            if self._paused:
                return
            self._paused = True
            await self._stop_audio()
            if self._chunker is not None:
                for event in self._chunker.flush():
                    self._handle_vad_event(event)
                self._chunker = None
            self._publish_status()
            return

        if not self._paused and not self._offline:
            return
        self._paused = False
        self._chunker = self._new_chunker()
        await self._start_audio()

    async def new_session(self, title: str = "Untitled Lecture") -> None:
        """Close the current session in the background and begin a fresh one on the same capture stream."""
        old = self._session
        new_info_session = await self._open_session(title)

        # Everything below is synchronous, so no capture events slip between the flush and the swap.
        if self._chunker is not None:
            for event in self._chunker.flush():
                if event.kind is EventKind.CHUNK and event.chunk is not None and old is not None:
                    self._queue.put_nowait((old, event.chunk))
        self._session = new_info_session
        self._chunker = self._new_chunker() if self._running and not self._paused else None
        self._publish_status()

        if old is not None:
            self._spawn(self._finish_session(old))

    def ask(self, question: str) -> AsyncIterator[str]:
        """Stream an answer grounded in the current rolling context. Both turns are persisted."""
        return self._ask(question)

    async def shutdown(self) -> None:
        """Stop capture, let queued audio finish transcribing, then close the session cleanly."""
        if not self._running:
            return
        self._running = False
        await self._stop_audio()
        if self._chunker is not None:
            for event in self._chunker.flush():
                self._handle_vad_event(event)
            self._chunker = None

        try:
            await asyncio.wait_for(self._queue.join(), timeout=TRANSCRIBE_DRAIN_TIMEOUT_SEC)
        except TimeoutError:
            logger.warning("Transcription did not drain within %.0fs; discarding the rest", TRANSCRIBE_DRAIN_TIMEOUT_SEC)

        for task in (self._insight_task, self._worker_task):
            if task is not None:
                task.cancel()
        await asyncio.gather(*(t for t in (self._insight_task, self._worker_task) if t), return_exceptions=True)
        self._insight_task = self._worker_task = None

        if self._session is not None:
            await self._finish_session(self._session)
            self._session = None
        if self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)
        self._publish_status()

    # ------------------------------------------------------------------ capture

    async def _start_audio(self) -> None:
        try:
            await self._audio.start()
        except AudioCaptureError as exc:
            self._set_offline(str(exc))
            return
        except Exception as exc:
            logger.exception("Unexpected audio start failure")
            self._set_offline(f"Audio capture failed: {exc}")
            return
        self._offline = False
        self._capture_task = asyncio.create_task(self._capture_loop(), name="capture")
        self._publish_status()

    async def _stop_audio(self) -> None:
        if self._capture_task is not None:
            self._capture_task.cancel()
            await asyncio.gather(self._capture_task, return_exceptions=True)
            self._capture_task = None
        await self._audio.stop()

    async def _capture_loop(self) -> None:
        try:
            async for pcm in self._audio.stream_chunks(chunk_samples=CAPTURE_READ_SAMPLES):
                chunker = self._chunker
                if chunker is None:
                    return
                for event in chunker.feed(pcm):
                    self._handle_vad_event(event)
        except AudioCaptureError as exc:
            logger.error("Audio capture stopped: %s", exc)
            self._capture_task = None
            await self._audio.stop()
            self._set_offline(str(exc))
        except Exception as exc:
            # An unexpected VAD or chunker failure must not silently leave the pill claiming "Listening".
            logger.exception("Capture loop crashed")
            self._capture_task = None
            await self._audio.stop()
            self._set_offline(f"Capture stopped unexpectedly: {exc}")

    def _handle_vad_event(self, event: VadEvent) -> None:
        if event.kind is EventKind.CHUNK and event.chunk is not None:
            self._enqueue(event.chunk)
        elif event.kind is EventKind.SLEEP:
            # Release the Whisper model while the lecture is silent so no inference VRAM is held.
            if self._session is not None:
                self._spawn(self._session.transcriber.unload())
            self._publish_status()
        elif event.kind is EventKind.WAKE:
            self._publish_status()

    def _enqueue(self, chunk: AudioChunk) -> None:
        if self._session is None:
            return
        try:
            self._queue.put_nowait((self._session, chunk))
        except asyncio.QueueFull:
            logger.warning("Transcription queue full; dropping %.1fs of audio", chunk.end_sec - chunk.start_sec)
            self._emit(ErrorRaised("Transcription is falling behind; some speech was skipped."))

    def _new_chunker(self) -> VadChunker:
        self._detector.reset()
        return VadChunker(self._detector, self._vad_cfg)

    # ------------------------------------------------------------------ workers

    async def _transcribe_loop(self) -> None:
        while True:
            session, chunk = await self._queue.get()
            try:
                segments = await session.transcriber.transcribe_chunk(chunk)
                for segment in segments:
                    await session.memory.add_segment(segment)
                    if self._session is session:
                        self._emit(TranscriptAdded(segment))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Transcription failed for chunk at %.1fs", chunk.start_sec)
                self._emit(ErrorRaised(f"Transcription failed: {exc}"))
            finally:
                self._queue.task_done()

    async def _insight_loop(self) -> None:
        while True:
            await asyncio.sleep(self._insight_interval)
            session = self._session
            if session is None:
                continue
            revision = session.memory.revision
            if revision == session.insight_seen_revision:
                continue  # no new speech since the last pass: skip the LLM entirely
            session.insight_seen_revision = revision
            self._llm_begin()
            try:
                await session.insights.tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Insight pass failed")
                self._emit(ErrorRaised(f"Insight pass failed: {exc}"))
            finally:
                self._llm_end()

    async def _store_card(self, session_id: str, card: InsightCard) -> None:
        await self._storage.add_insight_card(card)
        if self._session is not None and self._session.info.id == session_id:
            self._emit(InsightAdded(card))

    # ------------------------------------------------------------------ sessions

    async def _open_session(self, title: str) -> _Session:
        audio_source = None
        try:
            audio_source = await self._audio.get_default_source_name()
        except Exception:
            logger.debug("Could not resolve audio source name for session metadata", exc_info=True)
        info = await self._storage.create_session(title=title, audio_source=audio_source)
        memory = RollingMemory(self._reasoner.summarize, self._memory_cfg)
        insights = InsightLoop(
            self._reasoner,
            memory,
            info.id,
            on_card=lambda card, sid=info.id: self._store_card(sid, card),
            interval_sec=self._insight_interval,
        )
        return _Session(info=info, transcriber=self._make_transcriber(info.id), memory=memory, insights=insights)

    async def _begin_session(self, title: str) -> None:
        """First-time session setup used by ``start``; later sessions go through ``new_session``."""
        self._session = await self._open_session(title)
        self._chunker = self._new_chunker()
        self._publish_status()

    async def _finish_session(self, session: _Session) -> None:
        """Wait for this session's queued audio, fold the summary, and persist the end time."""
        await self._queue.join()
        try:
            await session.memory.flush()
            await session.transcriber.unload()
            await self._storage.end_session(session.info.id)
        except Exception:
            logger.exception("Failed to finalise session %s", session.info.id)

    def _spawn(self, coro: Coroutine[Any, Any, Any]) -> None:
        task = asyncio.create_task(coro)
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    # ------------------------------------------------------------------ Q&A

    async def _ask(self, question: str) -> AsyncIterator[str]:
        session = self._session
        if session is None:
            raise RuntimeError("No active session.")
        question = question.strip()
        if not question:
            return

        user_turn = QAMessage(session_id=session.info.id, role="user", content=question)
        await self._storage.add_qa_message(user_turn)
        history = list(session.qa)
        session.qa.append(user_turn)
        context = session.memory.build_context()

        self._llm_begin()
        parts: list[str] = []
        try:
            async for token in self._reasoner.answer_stream(question, context, history):
                parts.append(token)
                yield token
        finally:
            self._llm_end()
            answer = "".join(parts).strip()
            if answer:
                assistant_turn = QAMessage(session_id=session.info.id, role="assistant", content=answer)
                session.qa.append(assistant_turn)
                await self._storage.add_qa_message(assistant_turn)

    # ------------------------------------------------------------------ status

    def _llm_begin(self) -> None:
        self._llm_busy += 1
        self._publish_status()

    def _llm_end(self) -> None:
        self._llm_busy = max(0, self._llm_busy - 1)
        self._publish_status()

    def _set_offline(self, reason: str) -> None:
        self._offline = True
        logger.error("Offline: %s", reason)
        self._emit(ErrorRaised(reason))
        self._publish_status()

    def _compute_status(self) -> DisplayStatus:
        if self._paused:
            return DisplayStatus.PAUSED
        if self._offline:
            return DisplayStatus.OFFLINE
        if self._llm_busy:
            return DisplayStatus.THINKING
        if self._chunker is not None and self._chunker.state is VadState.ACTIVE:
            return DisplayStatus.LISTENING
        return DisplayStatus.SLEEPING

    def _publish_status(self) -> None:
        status = self._compute_status()
        if status is not self._last_status:
            self._last_status = status
            self._emit(StatusChanged(status))

    def _emit(self, event: EngineEvent) -> None:
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception:
                logger.exception("Engine event listener raised")

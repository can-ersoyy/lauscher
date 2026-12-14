"""End-to-end engine tests over fake ports: audio, speech detector, transcriber, and LLM.

The real VAD chunker, rolling memory, insight loop, and SQLite storage run unmodified.
Speech is full-amplitude int16 and silence is zeros, matching the VAD test encoding.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.core.interfaces import AudioCaptureError, AudioLoopbackProvider
from src.core.models import InsightCard, InsightCategory, QAMessage, TranscriptSegment
from src.core.storage import LectureStorage
from src.pipeline.engine import (
    DisplayStatus,
    EngineEvent,
    ErrorRaised,
    InsightAdded,
    LectureEngine,
    StatusChanged,
)
from src.pipeline.vad import AudioChunk, VadConfig

SAMPLE_RATE = 16_000
SPEECH_AMPLITUDE = 8_000

# Short timings so a few hundred milliseconds of synthetic audio exercise the whole state machine.
FAST_VAD = VadConfig(
    wake_window_sec=0.5,
    wake_speech_sec=0.2,
    sleep_silence_sec=5.0,
    min_chunk_sec=0.5,
    max_chunk_sec=3.0,
    pause_sec=0.2,
)


def speech(seconds: float) -> bytes:
    return np.full(round(seconds * SAMPLE_RATE), SPEECH_AMPLITUDE, dtype=np.int16).tobytes()


def silence(seconds: float) -> bytes:
    return np.zeros(round(seconds * SAMPLE_RATE), dtype=np.int16).tobytes()


class FakeDetector:
    def __init__(self) -> None:
        self.resets = 0

    def __call__(self, frame: np.ndarray) -> float:
        return 0.95 if float(np.abs(frame).max()) > 0.1 else 0.05

    def reset(self) -> None:
        self.resets += 1


class FakeAudio(AudioLoopbackProvider):
    def __init__(self) -> None:
        self.frames: asyncio.Queue[bytes] = asyncio.Queue()
        self.starts = 0
        self.stops = 0
        self.fail_start: str | None = None
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    async def get_default_source_name(self) -> str | None:
        return "fake.monitor"

    async def start(self) -> None:
        if self.fail_start is not None:
            raise AudioCaptureError(self.fail_start)
        self.starts += 1
        self._running = True

    async def stop(self) -> None:
        self.stops += 1
        self._running = False

    async def stream_chunks(self, chunk_samples: int = 512) -> AsyncIterator[bytes]:
        while True:
            yield await self.frames.get()


class FakeTranscriber:
    """Stores one segment per chunk, labelled by its chunk number."""

    def __init__(self, storage: LectureStorage, session_id: str) -> None:
        self._storage = storage
        self._session_id = session_id
        self.chunks: list[AudioChunk] = []
        self.unloads = 0

    async def transcribe_chunk(self, chunk: AudioChunk) -> list[TranscriptSegment]:
        self.chunks.append(chunk)
        segment = TranscriptSegment(
            session_id=self._session_id,
            text=f"chunk {len(self.chunks)}",
            start_sec=chunk.start_sec,
            end_sec=chunk.end_sec,
        )
        return [await self._storage.add_transcript_segment(segment)]

    async def unload(self) -> None:
        self.unloads += 1


class FakeReasoner:
    def __init__(self) -> None:
        self.insight_calls = 0
        self.answer_tokens = ["Hello", " world"]

    async def summarize(self, previous_summary: str, new_transcript: str) -> str:
        return (previous_summary + " " + new_transcript).strip()

    async def extract_insight(self, context: str, session_id: str) -> InsightCard | None:
        self.insight_calls += 1
        return InsightCard(
            session_id=session_id,
            category=InsightCategory.DEFINITION,
            title=f"Card {self.insight_calls}",
            body="A short definition.",
        )

    async def answer_stream(self, question: str, context: str, history: Any, **kwargs: Any) -> AsyncIterator[str]:
        for token in self.answer_tokens:
            yield token

    async def close(self) -> None:
        return None


async def wait_until(predicate: Callable[[], bool], timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


async def wait_until_async(predicate: Callable[[], Awaitable[bool]], timeout: float = 3.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not await predicate():
        if loop.time() > deadline:
            raise AssertionError("condition not met in time")
        await asyncio.sleep(0.01)


@pytest.fixture
async def storage(tmp_path: Path) -> LectureStorage:
    store = LectureStorage(tmp_path / "engine.db")
    await store.initialize()
    yield store
    await store.close()


@pytest.fixture
def harness(storage: LectureStorage) -> dict[str, Any]:
    audio = FakeAudio()
    reasoner = FakeReasoner()
    transcribers: list[FakeTranscriber] = []

    def make_transcriber(session_id: str) -> FakeTranscriber:
        transcriber = FakeTranscriber(storage, session_id)
        transcribers.append(transcriber)
        return transcriber

    events: list[EngineEvent] = []
    engine = LectureEngine(
        audio=audio,
        storage=storage,
        reasoner=reasoner,  # type: ignore[arg-type]  # duck-typed fake of LLMReasoner
        detector=FakeDetector(),
        make_transcriber=make_transcriber,
        vad_config=FAST_VAD,
        insight_interval_sec=0.05,
    )
    engine.subscribe(events.append)
    return {
        "engine": engine,
        "audio": audio,
        "reasoner": reasoner,
        "transcribers": transcribers,
        "events": events,
    }


def statuses(events: list[EngineEvent]) -> list[DisplayStatus]:
    return [e.status for e in events if isinstance(e, StatusChanged)]


async def test_speech_is_transcribed_persisted_and_turned_into_an_insight(
    harness: dict[str, Any], storage: LectureStorage
) -> None:
    engine: LectureEngine = harness["engine"]
    audio: FakeAudio = harness["audio"]
    events: list[EngineEvent] = harness["events"]

    await engine.start("Physics 101")
    session_id = engine.session_info.id  # type: ignore[union-attr]
    await audio.frames.put(speech(2.0) + silence(0.5))

    await wait_until(lambda: any(isinstance(e, InsightAdded) for e in events))

    segments = await storage.get_transcript_segments(session_id)
    assert [s.text for s in segments] == ["chunk 1"]
    cards = await storage.get_insight_cards(session_id)
    assert [c.title for c in cards] == ["Card 1"]
    assert DisplayStatus.LISTENING in statuses(events)

    await engine.shutdown()


async def test_insight_pass_is_skipped_when_no_new_speech_arrived(harness: dict[str, Any]) -> None:
    engine: LectureEngine = harness["engine"]
    reasoner: FakeReasoner = harness["reasoner"]

    await engine.start("Silent lecture")
    await asyncio.sleep(0.3)  # several insight intervals with no audio at all

    assert reasoner.insight_calls == 0
    await engine.shutdown()


async def test_pause_releases_capture_and_resume_reopens_it(harness: dict[str, Any]) -> None:
    engine: LectureEngine = harness["engine"]
    audio: FakeAudio = harness["audio"]

    await engine.start()
    await engine.set_paused(True)
    assert engine.status is DisplayStatus.PAUSED
    assert audio.stops >= 1

    await engine.set_paused(False)
    assert audio.starts == 2
    assert engine.status is not DisplayStatus.PAUSED
    await engine.shutdown()


async def test_audio_failure_goes_offline_and_wake_retries(harness: dict[str, Any]) -> None:
    engine: LectureEngine = harness["engine"]
    audio: FakeAudio = harness["audio"]
    events: list[EngineEvent] = harness["events"]

    audio.fail_start = "No audio server reachable"
    await engine.start()
    assert engine.status is DisplayStatus.OFFLINE
    assert ErrorRaised("No audio server reachable") in events

    audio.fail_start = None
    await engine.set_paused(False)  # the overlay's "Wake" button after an outage
    assert engine.status is DisplayStatus.SLEEPING
    await engine.shutdown()


async def test_quick_ask_streams_tokens_and_persists_both_turns(
    harness: dict[str, Any], storage: LectureStorage
) -> None:
    engine: LectureEngine = harness["engine"]

    await engine.start()
    session_id = engine.session_info.id  # type: ignore[union-attr]
    tokens = [token async for token in engine.ask("What is a vector space?")]

    assert tokens == ["Hello", " world"]
    turns = await storage.get_qa_messages(session_id)
    assert [(t.role, t.content) for t in turns] == [
        ("user", "What is a vector space?"),
        ("assistant", "Hello world"),
    ]
    assert all(isinstance(t, QAMessage) for t in turns)
    await engine.shutdown()


async def test_new_session_keeps_old_audio_with_the_old_session(
    harness: dict[str, Any], storage: LectureStorage
) -> None:
    engine: LectureEngine = harness["engine"]
    audio: FakeAudio = harness["audio"]
    transcribers: list[FakeTranscriber] = harness["transcribers"]

    await engine.start("First lecture")
    first_id = engine.session_info.id  # type: ignore[union-attr]
    await audio.frames.put(speech(2.0) + silence(0.5))
    await wait_until(lambda: transcribers and transcribers[0].chunks)

    await engine.new_session("Second lecture")
    second_id = engine.session_info.id  # type: ignore[union-attr]
    assert second_id != first_id

    async def first_session_closed() -> bool:
        info = await storage.get_session(first_id)
        return info is not None and info.ended_at is not None

    await wait_until_async(first_session_closed)  # background finalisation drains and closes it
    assert [s.text for s in await storage.get_transcript_segments(first_id)] == ["chunk 1"]
    assert await storage.get_transcript_segments(second_id) == []
    await engine.shutdown()

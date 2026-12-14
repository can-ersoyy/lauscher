"""Tests for the Whisper transcriber: lazy load, release on sleep, timestamps, and persistence.

The faster-whisper model is replaced by a fake that records calls and returns scripted segments.
"""

from __future__ import annotations

import gc
import math
import weakref
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.core.storage import LectureStorage
from src.pipeline.transcriber import WhisperTranscriber
from src.pipeline.vad import AudioChunk


class FakeWhisperModel:
    def __init__(self, script: list[SimpleNamespace]) -> None:
        self._script = script
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, audio: np.ndarray, **kwargs: Any) -> tuple[Any, Any]:
        self.calls.append({"samples": audio.size, **kwargs})
        return iter(self._script), SimpleNamespace(language="en")


@dataclass
class FakeFactory:
    script: list[SimpleNamespace]
    built: list[FakeWhisperModel] = field(default_factory=list)
    refs: list[weakref.ref[FakeWhisperModel]] = field(default_factory=list)

    def __call__(self) -> FakeWhisperModel:
        model = FakeWhisperModel(self.script)
        self.built.append(model)
        self.refs.append(weakref.ref(model))
        return model


def pcm(seconds: float) -> bytes:
    return np.zeros(round(seconds * 16_000), dtype=np.int16).tobytes()


def seg(start: float, end: float, text: str, avg_logprob: float = -0.1) -> SimpleNamespace:
    return SimpleNamespace(start=start, end=end, text=text, avg_logprob=avg_logprob)


@pytest.fixture
async def storage() -> LectureStorage:
    async with LectureStorage(":memory:") as db:
        yield db


async def test_model_is_loaded_lazily_on_first_chunk(storage: LectureStorage) -> None:
    session = await storage.create_session(title="Lazy")
    factory = FakeFactory(script=[seg(0.0, 1.0, "hello")])
    transcriber = WhisperTranscriber(storage, session.id, model_factory=factory)

    assert not transcriber.is_loaded
    assert factory.built == []

    await transcriber.transcribe_chunk(AudioChunk(pcm(2.0), start_sec=0.0, end_sec=2.0))
    assert transcriber.is_loaded
    assert len(factory.built) == 1


async def test_explicit_load_on_wake_is_idempotent(storage: LectureStorage) -> None:
    session = await storage.create_session()
    factory = FakeFactory(script=[])
    transcriber = WhisperTranscriber(storage, session.id, model_factory=factory)

    await transcriber.load()
    await transcriber.load()
    assert len(factory.built) == 1
    assert transcriber.load_count == 1


async def test_unload_releases_the_model_and_next_chunk_reloads_it(storage: LectureStorage) -> None:
    session = await storage.create_session()
    factory = FakeFactory(script=[seg(0.0, 1.0, "again")])
    transcriber = WhisperTranscriber(storage, session.id, model_factory=factory)

    await transcriber.load()
    first_ref = factory.refs[0]
    factory.built.clear()  # drop the test's own strong reference so only the transcriber holds it
    await transcriber.unload()
    gc.collect()

    assert not transcriber.is_loaded
    assert first_ref() is None, "the model object should be garbage-collected after unload"

    await transcriber.unload()  # unloading twice is harmless
    await transcriber.transcribe_chunk(AudioChunk(pcm(1.0), start_sec=0.0, end_sec=1.0))
    assert transcriber.is_loaded
    assert len(factory.refs) == 2


async def test_segments_are_shifted_onto_stream_time_and_persisted(storage: LectureStorage) -> None:
    session = await storage.create_session(title="Timing")
    script = [
        seg(0.5, 2.0, "  Eigenvalues scale eigenvectors. "),
        seg(2.0, 3.5, "   "),  # whitespace-only: skipped
        seg(3.5, 5.0, "Remember the exam trap.", avg_logprob=-0.5),
    ]
    transcriber = WhisperTranscriber(storage, session.id, model_factory=FakeFactory(script))

    stored = await transcriber.transcribe_chunk(AudioChunk(pcm(6.0), start_sec=10.0, end_sec=16.0))

    assert [s.text for s in stored] == ["Eigenvalues scale eigenvectors.", "Remember the exam trap."]
    assert stored[0].start_sec == pytest.approx(10.5)
    assert stored[0].end_sec == pytest.approx(12.0)
    assert stored[1].start_sec == pytest.approx(13.5)
    assert stored[1].end_sec == pytest.approx(15.0)
    assert stored[1].confidence == pytest.approx(math.exp(-0.5))
    assert stored[0].language == "en"

    persisted = await storage.get_transcript_segments(session.id)
    assert [s.id for s in persisted] == [s.id for s in stored]


async def test_transcribe_passes_offline_options_to_the_model(storage: LectureStorage) -> None:
    session = await storage.create_session()
    factory = FakeFactory(script=[])
    transcriber = WhisperTranscriber(storage, session.id, model_factory=factory, beam_size=1)

    await transcriber.transcribe_chunk(AudioChunk(pcm(1.0), start_sec=0.0, end_sec=1.0))
    call = factory.built[0].calls[0]
    assert call["samples"] == 16_000
    assert call["vad_filter"] is False
    assert call["beam_size"] == 1
    assert call["language"] == "en"


async def test_empty_chunk_is_skipped_without_loading_the_model(storage: LectureStorage) -> None:
    session = await storage.create_session()
    factory = FakeFactory(script=[seg(0.0, 1.0, "never")])
    transcriber = WhisperTranscriber(storage, session.id, model_factory=factory)

    assert await transcriber.transcribe_chunk(AudioChunk(b"", start_sec=0.0, end_sec=0.0)) == []
    assert factory.built == []


async def test_missing_logprob_yields_no_confidence(storage: LectureStorage) -> None:
    session = await storage.create_session()
    script = [SimpleNamespace(start=0.0, end=1.0, text="no score")]
    transcriber = WhisperTranscriber(storage, session.id, model_factory=FakeFactory(script))

    stored = await transcriber.transcribe_chunk(AudioChunk(pcm(1.0), start_sec=0.0, end_sec=1.0))
    assert stored[0].confidence is None

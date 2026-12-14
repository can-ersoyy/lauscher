"""State-transition tests for the SLEEP/ACTIVE VAD chunker using synthetic PCM frames.

Mock audio encodes speech as a constant full-scale tone and silence as zeros. The fake
detector reads that encoding, so these tests exercise the state machine without loading
a real Silero model.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.pipeline.vad import (
    FRAME_SAMPLES,
    FRAME_SEC,
    SAMPLE_RATE,
    AudioChunk,
    EventKind,
    VadChunker,
    VadConfig,
    VadEvent,
    VadState,
)

SPEECH_AMPLITUDE = 8_000  # ~0.24 full-scale, well above the fake threshold


class FakeDetector:
    """Returns a high probability for frames carrying signal and a low one for silence."""

    def __init__(self) -> None:
        self.resets = 0

    def __call__(self, frame: np.ndarray) -> float:
        return 0.95 if float(np.abs(frame).max()) > 0.1 else 0.05

    def reset(self) -> None:
        self.resets += 1


def speech(seconds: float) -> bytes:
    return np.full(round(seconds * SAMPLE_RATE), SPEECH_AMPLITUDE, dtype=np.int16).tobytes()


def silence(seconds: float) -> bytes:
    return np.zeros(round(seconds * SAMPLE_RATE), dtype=np.int16).tobytes()


def kinds(events: list[VadEvent]) -> list[EventKind]:
    return [e.kind for e in events]


def chunks_of(events: list[VadEvent]) -> list[AudioChunk]:
    return [e.chunk for e in events if e.chunk is not None]


@pytest.fixture
def chunker() -> VadChunker:
    return VadChunker(FakeDetector(), VadConfig())


def test_starts_asleep_and_stays_silent_through_silence(chunker: VadChunker) -> None:
    events = chunker.feed(silence(60))
    assert events == []
    assert chunker.state is VadState.SLEEP


def test_two_and_a_half_seconds_of_speech_does_not_wake(chunker: VadChunker) -> None:
    assert chunker.feed(speech(2.5)) == []
    assert chunker.state is VadState.SLEEP


def test_wakes_once_speech_exceeds_three_seconds_within_window(chunker: VadChunker) -> None:
    events = chunker.feed(speech(3.5))
    assert kinds(events) == [EventKind.WAKE]
    assert chunker.state is VadState.ACTIVE
    assert 3.0 < events[0].at_sec <= 3.6


def test_speech_spread_wider_than_six_second_window_does_not_wake(chunker: VadChunker) -> None:
    assert chunker.feed(speech(2.0)) == []
    assert chunker.feed(silence(5.0)) == []  # first burst falls out of the 6 s window
    assert chunker.feed(speech(2.0)) == []
    assert chunker.state is VadState.SLEEP


def test_pre_roll_starts_at_most_six_seconds_before_wake(chunker: VadChunker) -> None:
    chunker.feed(silence(20.0))
    events = chunker.feed(speech(4.0) + silence(0.6))  # wake, then pause -> chunk not yet (short)
    assert kinds(events) == [EventKind.WAKE]
    # The pre-roll is exactly the 6 s wake window, so the chunk starts 188 frames before wake.
    flushed = chunker.flush()
    assert len(flushed) == 1
    chunk = flushed[0].chunk
    assert chunk is not None
    wake_at = events[0].at_sec
    assert chunk.start_sec == pytest.approx(wake_at - 188 * FRAME_SEC)
    assert chunk.start_sec <= 20.0  # includes the speech onset at t = 20 s


def test_chunk_is_cut_at_a_pause_between_min_and_max_length(chunker: VadChunker) -> None:
    events = chunker.feed(speech(9.0) + silence(1.0))
    emitted = chunks_of(events)
    assert len(emitted) == 1
    chunk = emitted[0]
    duration = chunk.end_sec - chunk.start_sec
    assert 8.0 <= duration <= 15.0
    # Cut shortly after the pause threshold (0.5 s of trailing silence), not at the 15 s limit.
    assert chunk.end_sec < 10.2
    assert chunk.start_sec == pytest.approx(0.0)


def test_continuous_speech_is_hard_cut_at_max_length() -> None:
    chunker = VadChunker(FakeDetector(), VadConfig())
    events = chunker.feed(speech(20.0))
    emitted = chunks_of(events)
    assert len(emitted) == 1
    max_frames = int(np.ceil(15.0 / FRAME_SEC - 1e-9))
    assert emitted[0].end_sec - emitted[0].start_sec == pytest.approx(max_frames * FRAME_SEC)


def test_short_utterance_is_held_until_minimum_chunk_length(chunker: VadChunker) -> None:
    events = chunker.feed(speech(3.5) + silence(2.0))  # 5.5 s total: below the 8 s minimum
    assert chunks_of(events) == []
    assert chunker.state is VadState.ACTIVE


def test_sleep_after_forty_five_seconds_of_silence_drops_silent_tail() -> None:
    detector = FakeDetector()
    chunker = VadChunker(detector, VadConfig())
    assert kinds(chunker.feed(speech(4.0))) == [EventKind.WAKE]

    # 4 s speech + silence reaches 8 s with a trailing pause, so the speech is cut at that pause.
    early = chunker.feed(silence(44.0))
    assert kinds(early) == [EventKind.CHUNK]
    assert EventKind.SLEEP not in kinds(early)
    assert chunker.state is VadState.ACTIVE

    # The remaining buffer is silence only: it must be discarded, not transcribed.
    events = chunker.feed(silence(1.5))
    assert kinds(events) == [EventKind.SLEEP]
    assert chunker.state is VadState.SLEEP
    assert detector.resets == 1


def test_sleep_event_is_not_emitted_for_silence_shorter_than_threshold(chunker: VadChunker) -> None:
    chunker.feed(speech(4.0))
    events = chunker.feed(silence(30.0) + speech(0.5) + silence(30.0))
    assert EventKind.SLEEP not in kinds(events)
    assert chunker.state is VadState.ACTIVE


def test_wake_requires_fresh_speech_after_a_sleep(chunker: VadChunker) -> None:
    chunker.feed(speech(4.0))
    chunker.feed(silence(46.0))
    assert chunker.state is VadState.SLEEP

    assert chunker.feed(speech(1.0)) == []  # stale speech must not count towards the new wake
    events = chunker.feed(speech(3.0))
    assert kinds(events) == [EventKind.WAKE]


def test_flush_emits_buffered_speech_and_clears_it(chunker: VadChunker) -> None:
    chunker.feed(speech(4.0))
    flushed = chunker.flush()
    assert kinds(flushed) == [EventKind.CHUNK]
    assert chunker.flush() == []


def test_frame_boundaries_do_not_change_the_result() -> None:
    stream = speech(3.0) + silence(0.7) + speech(10.0) + silence(1.0)

    whole = VadChunker(FakeDetector(), VadConfig()).feed(stream)

    piecewise_chunker = VadChunker(FakeDetector(), VadConfig())
    piecewise: list[VadEvent] = []
    step = 777 * 2  # deliberately not a multiple of the 512-sample frame
    for offset in range(0, len(stream), step):
        piecewise.extend(piecewise_chunker.feed(stream[offset : offset + step]))

    assert kinds(piecewise) == kinds(whole)
    assert [c.pcm for c in chunks_of(piecewise)] == [c.pcm for c in chunks_of(whole)]


def test_odd_byte_length_is_rejected(chunker: VadChunker) -> None:
    with pytest.raises(ValueError):
        chunker.feed(b"\x00\x01\x02")


def test_chunk_float32_conversion_is_normalised() -> None:
    chunk = AudioChunk(pcm=np.array([0, 16_384, -32_768], dtype=np.int16).tobytes(), start_sec=0.0, end_sec=0.0)
    audio = chunk.as_float32()
    assert audio.dtype == np.float32
    assert audio.tolist() == pytest.approx([0.0, 0.5, -1.0])


def test_frame_size_matches_silero_requirement() -> None:
    assert FRAME_SAMPLES == 512
    assert FRAME_SEC == pytest.approx(0.032)


@pytest.mark.parametrize(
    "overrides",
    [
        {"wake_speech_sec": 6.0},  # must be shorter than the wake window
        {"min_chunk_sec": 16.0},  # must be shorter than the maximum
        {"sleep_silence_sec": 0.0},
        {"speech_threshold": 1.0},
    ],
)
def test_invalid_config_is_rejected(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        VadConfig(**overrides)

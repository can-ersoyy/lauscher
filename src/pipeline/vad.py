"""Voice-activity gate and audio chunker with a SLEEP/ACTIVE power state machine.

The chunker consumes raw 16 kHz, 16-bit mono PCM (any frame size) from an
``AudioLoopbackProvider`` and:

* stays in ``SLEEP`` (no transcription, no buffering beyond a short pre-roll)
  until more than ``wake_speech_sec`` of speech occurs inside a sliding
  ``wake_window_sec`` window, then emits a ``WAKE`` event;
* in ``ACTIVE`` accumulates audio and emits ``CHUNK`` events cut at natural
  pauses, between ``min_chunk_sec`` and ``max_chunk_sec`` long;
* emits a ``SLEEP`` event after ``sleep_silence_sec`` of continuous silence.

Speech probability comes from an injected :class:`SpeechDetector`. The
production detector is :class:`SileroSpeechProbability` (Silero VAD, ONNX
Runtime on CPU); tests inject a fake detector so no model is needed.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from src.core.config import AppSettings

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512  # Silero's required window size at 16 kHz (32 ms)
FRAME_SEC = FRAME_SAMPLES / SAMPLE_RATE
INT16_SCALE = 32_768.0


class SpeechDetector(Protocol):
    """Maps one 512-sample float32 frame in [-1, 1] to a speech probability in [0, 1]."""

    def __call__(self, frame: np.ndarray) -> float: ...

    def reset(self) -> None:
        """Clear any recurrent model state (called when the pipeline goes to sleep)."""
        ...


class SileroSpeechProbability:
    """Silero VAD running through ONNX Runtime on the CPU (no GPU memory used)."""

    def __init__(self) -> None:
        from silero_vad import load_silero_vad

        self._model = load_silero_vad(onnx=True)

    def __call__(self, frame: np.ndarray) -> float:
        import torch

        if frame.shape != (FRAME_SAMPLES,):
            raise ValueError(f"Silero expects {FRAME_SAMPLES} samples per frame, got {frame.shape}")
        prob = self._model(torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32)), SAMPLE_RATE)
        return float(prob.item())

    def reset(self) -> None:
        self._model.reset_states()


class VadState(StrEnum):
    SLEEP = "sleep"
    ACTIVE = "active"


class EventKind(StrEnum):
    WAKE = "wake"
    SLEEP = "sleep"
    CHUNK = "chunk"


@dataclass(frozen=True)
class AudioChunk:
    """A contiguous run of 16 kHz, 16-bit mono PCM with its position on the stream timeline."""

    pcm: bytes
    start_sec: float
    end_sec: float

    def as_float32(self) -> np.ndarray:
        """Return the samples normalised to float32 in [-1, 1) (the format Whisper expects)."""
        return np.frombuffer(self.pcm, dtype=np.int16).astype(np.float32) / INT16_SCALE


@dataclass(frozen=True)
class VadEvent:
    kind: EventKind
    at_sec: float
    chunk: AudioChunk | None = None


@dataclass(frozen=True)
class VadConfig:
    speech_threshold: float = 0.5
    wake_window_sec: float = 6.0
    wake_speech_sec: float = 3.0
    sleep_silence_sec: float = 45.0
    min_chunk_sec: float = 8.0
    max_chunk_sec: float = 15.0
    pause_sec: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 < self.speech_threshold < 1.0:
            raise ValueError("speech_threshold must be in (0, 1)")
        if not 0.0 < self.wake_speech_sec < self.wake_window_sec:
            raise ValueError("wake_speech_sec must be positive and shorter than wake_window_sec")
        if self.sleep_silence_sec <= 0:
            raise ValueError("sleep_silence_sec must be positive")
        if not 0.0 < self.min_chunk_sec < self.max_chunk_sec:
            raise ValueError("min_chunk_sec must be positive and shorter than max_chunk_sec")
        if self.pause_sec <= 0:
            raise ValueError("pause_sec must be positive")

    @classmethod
    def from_settings(cls, settings: AppSettings) -> VadConfig:
        return cls(sleep_silence_sec=settings.silence_sleep_sec)


@dataclass
class _Frame:
    index: int
    pcm: np.ndarray  # int16, shape (FRAME_SAMPLES,)
    speech: bool


@dataclass
class _Counters:
    wake_window: int = 0
    wake_needed: int = 0
    sleep_frames: int = 0
    min_frames: int = 0
    max_frames: int = 0
    pause_frames: int = 0


def _frames_covering(seconds: float) -> int:
    """Smallest whole number of frames whose total duration is >= ``seconds``."""
    return math.ceil(seconds / FRAME_SEC - 1e-9)


@dataclass
class _State:
    mode: VadState = VadState.SLEEP
    preroll: deque[_Frame] = field(default_factory=deque)
    preroll_speech: int = 0
    buffer: list[_Frame] = field(default_factory=list)
    silence_run: int = 0


class VadChunker:
    """Speech-gated chunker implementing the SLEEP/ACTIVE state machine."""

    def __init__(self, detector: SpeechDetector, config: VadConfig | None = None) -> None:
        self._detector = detector
        self._cfg = config or VadConfig()
        self._residual = np.zeros(0, dtype=np.int16)
        self._next_index = 0

        self._frames = _Counters(
            wake_window=max(1, round(self._cfg.wake_window_sec / FRAME_SEC)),
            # Strictly more than wake_speech_sec of speech, measured in whole frames.
            wake_needed=math.floor(self._cfg.wake_speech_sec / FRAME_SEC) + 1,
            sleep_frames=_frames_covering(self._cfg.sleep_silence_sec),
            min_frames=_frames_covering(self._cfg.min_chunk_sec),
            max_frames=_frames_covering(self._cfg.max_chunk_sec),
            pause_frames=_frames_covering(self._cfg.pause_sec),
        )
        self._state = _State(preroll=deque(maxlen=self._frames.wake_window))

    @property
    def state(self) -> VadState:
        return self._state.mode

    @property
    def config(self) -> VadConfig:
        return self._cfg

    @property
    def stream_position_sec(self) -> float:
        """Stream time (seconds) covered by all frames processed so far."""
        return self._next_index * FRAME_SEC

    def feed(self, pcm: bytes | bytearray | memoryview | np.ndarray) -> list[VadEvent]:
        """Consume raw int16 PCM of any length and return the events it produced."""
        if isinstance(pcm, np.ndarray):
            samples = np.asarray(pcm, dtype=np.int16).reshape(-1)
        else:
            if len(pcm) % 2:
                raise ValueError("PCM byte length must be even for 16-bit samples")
            samples = np.frombuffer(bytes(pcm), dtype=np.int16)

        if self._residual.size:
            samples = np.concatenate([self._residual, samples])

        full = samples.size // FRAME_SAMPLES
        events: list[VadEvent] = []
        for i in range(full):
            start = i * FRAME_SAMPLES
            frame = samples[start : start + FRAME_SAMPLES].copy()
            events.extend(self._process_frame(frame))
        self._residual = samples[full * FRAME_SAMPLES :].copy()
        return events

    def flush(self) -> list[VadEvent]:
        """Emit any buffered speech at end of stream (e.g. when the user presses stop)."""
        events: list[VadEvent] = []
        chunk = self._emit_buffer()
        if chunk is not None:
            events.append(VadEvent(EventKind.CHUNK, chunk.end_sec, chunk))
        self._state.buffer.clear()
        return events

    # ------------------------------------------------------------------ internals

    def _process_frame(self, pcm: np.ndarray) -> list[VadEvent]:
        index = self._next_index
        self._next_index += 1
        prob = self._detector(pcm.astype(np.float32) / INT16_SCALE)
        frame = _Frame(index=index, pcm=pcm, speech=prob >= self._cfg.speech_threshold)

        if self._state.mode is VadState.SLEEP:
            return self._step_sleep(frame)
        return self._step_active(frame)

    def _step_sleep(self, frame: _Frame) -> list[VadEvent]:
        st, counters = self._state, self._frames
        if len(st.preroll) == counters.wake_window:
            if st.preroll[0].speech:
                st.preroll_speech -= 1
        st.preroll.append(frame)
        if frame.speech:
            st.preroll_speech += 1

        if st.preroll_speech < counters.wake_needed:
            return []

        # Wake: the pre-roll already contains the speech onset, so start the chunk there.
        st.mode = VadState.ACTIVE
        st.buffer = list(st.preroll)
        st.silence_run = _trailing_silence(st.buffer)
        st.preroll.clear()
        st.preroll_speech = 0
        return [VadEvent(EventKind.WAKE, at_sec=self._time_after(frame))]

    def _step_active(self, frame: _Frame) -> list[VadEvent]:
        st, counters = self._state, self._frames
        st.buffer.append(frame)
        st.silence_run = 0 if frame.speech else st.silence_run + 1

        if st.silence_run >= counters.sleep_frames:
            events: list[VadEvent] = []
            chunk = self._emit_buffer()
            if chunk is not None:
                events.append(VadEvent(EventKind.CHUNK, chunk.end_sec, chunk))
            events.append(VadEvent(EventKind.SLEEP, at_sec=self._time_after(frame)))
            st.mode = VadState.SLEEP
            st.buffer.clear()
            st.silence_run = 0
            self._detector.reset()
            return events

        duration = len(st.buffer)
        trailing = min(st.silence_run, duration)
        at_pause = duration >= counters.min_frames and trailing >= counters.pause_frames
        at_limit = duration >= counters.max_frames
        if at_pause or at_limit:
            chunk = self._emit_buffer()
            if chunk is not None:
                return [VadEvent(EventKind.CHUNK, chunk.end_sec, chunk)]
        return []

    def _emit_buffer(self) -> AudioChunk | None:
        """Cut the buffer into a chunk. Silence-only buffers are discarded, not transcribed."""
        buffer, self._state.buffer = self._state.buffer, []
        if not buffer or not any(f.speech for f in buffer):
            return None
        return AudioChunk(
            pcm=np.concatenate([f.pcm for f in buffer]).tobytes(),
            start_sec=buffer[0].index * FRAME_SEC,
            end_sec=(buffer[-1].index + 1) * FRAME_SEC,
        )

    @staticmethod
    def _time_after(frame: _Frame) -> float:
        return (frame.index + 1) * FRAME_SEC


def _trailing_silence(frames: Sequence[_Frame]) -> int:
    count = 0
    for frame in reversed(frames):
        if frame.speech:
            break
        count += 1
    return count

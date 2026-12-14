"""faster-whisper transcriber with lazy load on wake and release on sleep.

The model is loaded on demand (``load`` on wake, or implicitly by the first
``transcribe_chunk``) and released by ``unload`` on sleep so the process holds
no inference VRAM while the lecture is silent. Segment timestamps are shifted
onto the global stream timeline and persisted through :class:`LectureStorage`.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from src.core.models import TranscriptSegment
from src.core.storage import LectureStorage
from src.pipeline.vad import AudioChunk

if TYPE_CHECKING:
    from src.core.config import AppSettings

logger = logging.getLogger(__name__)

ModelFactory = Callable[[], Any]


def _default_model_factory(model_name: str, device: str, compute_type: str) -> ModelFactory:
    def build() -> Any:
        from faster_whisper import WhisperModel

        return WhisperModel(model_name, device=device, compute_type=compute_type)

    return build


class WhisperTranscriber:
    """Transcribes speech chunks with faster-whisper and stores the segments."""

    def __init__(
        self,
        storage: LectureStorage,
        session_id: str,
        *,
        model_name: str = "small.en",
        device: str = "cuda",
        compute_type: str = "int8",
        language: str = "en",
        beam_size: int = 1,
        model_factory: ModelFactory | None = None,
    ) -> None:
        self._storage = storage
        self._session_id = session_id
        self._language = language
        self._beam_size = beam_size
        self._factory = model_factory or _default_model_factory(model_name, device, compute_type)
        self._model: Any | None = None
        self._lock = asyncio.Lock()
        self.load_count = 0

    @classmethod
    def from_settings(
        cls,
        storage: LectureStorage,
        session_id: str,
        settings: AppSettings,
        *,
        model_factory: ModelFactory | None = None,
    ) -> WhisperTranscriber:
        return cls(
            storage,
            session_id,
            model_name=settings.whisper_model,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            model_factory=model_factory,
        )

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    async def load(self) -> None:
        """Load the Whisper model if it is not already resident. Idempotent."""
        async with self._lock:
            await self._load_locked()

    async def unload(self) -> None:
        """Drop the model reference and collect it so CUDA memory is returned."""
        async with self._lock:
            if self._model is None:
                return
            self._model = None
            await asyncio.to_thread(gc.collect)
            logger.info("Whisper model released")

    async def transcribe_chunk(self, chunk: AudioChunk) -> list[TranscriptSegment]:
        """Transcribe one chunk, persist its non-empty segments, and return them."""
        audio = chunk.as_float32()
        if audio.size == 0:
            return []

        async with self._lock:
            await self._load_locked()
            model = self._model
            assert model is not None
            raw_segments, info = await asyncio.to_thread(self._run_model, model, audio)

        language = getattr(info, "language", None) or self._language
        stored: list[TranscriptSegment] = []
        for seg in raw_segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            start = chunk.start_sec + max(0.0, float(seg.start))
            end = chunk.start_sec + max(float(seg.start), float(seg.end))
            segment = TranscriptSegment(
                session_id=self._session_id,
                text=text,
                start_sec=start,
                end_sec=end,
                language=language,
                confidence=_confidence_from_logprob(getattr(seg, "avg_logprob", None)),
            )
            stored.append(await self._storage.add_transcript_segment(segment))
        return stored

    # ------------------------------------------------------------------ internals

    async def _load_locked(self) -> None:
        if self._model is not None:
            return
        self._model = await asyncio.to_thread(self._factory)
        self.load_count += 1
        logger.info("Whisper model loaded (load #%d)", self.load_count)

    def _run_model(self, model: Any, audio: Any) -> tuple[list[Any], Any]:
        # Run the lazy generator to completion inside the worker thread.
        segments, info = model.transcribe(
            audio,
            language=self._language,
            beam_size=self._beam_size,
            vad_filter=False,  # Silero gate upstream already decided what is speech.
            condition_on_previous_text=False,
        )
        return list(segments), info


def _confidence_from_logprob(avg_logprob: float | None) -> float | None:
    if avg_logprob is None or math.isnan(avg_logprob):
        return None
    return min(1.0, max(0.0, math.exp(avg_logprob)))

"""Domain models for lecture transcripts, insight cards, Q&A turns, and session state."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def new_id() -> str:
    """Generate a compact unique identifier."""
    return uuid4().hex


class InsightCategory(StrEnum):
    """High-signal categories extracted from university-level spoken lectures."""

    ANALOGY = "analogy"
    CAVEAT = "caveat"
    EXAM_HINT = "exam_hint"
    DEFINITION = "definition"
    JARGON = "jargon"
    SUMMARY = "summary"


class EngineState(StrEnum):
    """Lifecycle and VRAM power states of the audio-first inference pipeline."""

    STOPPED = "stopped"
    ACTIVE = "active"
    IDLE_SLEEP = "idle_sleep"
    PAUSED = "paused"


class TranscriptSegment(BaseModel):
    """A single transcribed speech chunk from the lecture audio stream."""

    id: str = Field(default_factory=new_id)
    session_id: str
    text: str
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(ge=0.0)
    language: str = "en"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=utc_now)


class InsightCard(BaseModel):
    """A structured study insight distilled by the local LLM from recent lecture context."""

    id: str = Field(default_factory=new_id)
    session_id: str
    category: InsightCategory
    title: str
    body: str
    source_quote: str | None = None
    start_sec: float | None = Field(default=None, ge=0.0)
    end_sec: float | None = Field(default=None, ge=0.0)
    created_at: datetime = Field(default_factory=utc_now)


class QAMessage(BaseModel):
    """A user question or assistant answer grounded in the lecture's rolling context."""

    id: str = Field(default_factory=new_id)
    session_id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime = Field(default_factory=utc_now)


class SessionInfo(BaseModel):
    """Metadata describing a lecture listening session."""

    id: str = Field(default_factory=new_id)
    title: str = "Untitled Lecture"
    audio_source: str | None = None
    started_at: datetime = Field(default_factory=utc_now)
    ended_at: datetime | None = None


class SessionState(BaseModel):
    """In-memory snapshot of an active or resumed lecture session."""

    session: SessionInfo
    engine_state: EngineState = EngineState.STOPPED
    active_vram_mb: float = Field(default=0.0, ge=0.0)
    last_speech_at: datetime | None = None
    rolling_transcript: list[TranscriptSegment] = Field(default_factory=list)
    insights: list[InsightCard] = Field(default_factory=list)
    qa_history: list[QAMessage] = Field(default_factory=list)

    def rolling_context_text(self, max_segments: int = 30) -> str:
        """Format the most recent transcript segments as timestamped lecture context."""
        window = self.rolling_transcript[-max_segments:] if max_segments > 0 else []
        lines = [
            f"[{seg.start_sec:07.1f}s - {seg.end_sec:07.1f}s] {seg.text.strip()}"
            for seg in window
            if seg.text.strip()
        ]
        return "\n".join(lines)

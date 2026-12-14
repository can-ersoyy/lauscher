"""Audio-first processing pipeline: VAD gate, Whisper transcription, rolling memory, LLM reasoning, engine."""

from src.pipeline.engine import DisplayStatus, EngineEvent, ErrorRaised, InsightAdded, LectureEngine, StatusChanged
from src.pipeline.memory import MemoryConfig, RollingMemory, estimate_tokens
from src.pipeline.reasoner import (
    InsightLoop,
    LLMReasoner,
    ReasonerConfig,
    parse_insight_response,
)
from src.pipeline.transcriber import WhisperTranscriber
from src.pipeline.vad import (
    AudioChunk,
    EventKind,
    SileroSpeechProbability,
    SpeechDetector,
    VadChunker,
    VadConfig,
    VadEvent,
    VadState,
)

__all__ = [
    "AudioChunk",
    "DisplayStatus",
    "EngineEvent",
    "ErrorRaised",
    "EventKind",
    "InsightAdded",
    "InsightLoop",
    "LectureEngine",
    "LLMReasoner",
    "MemoryConfig",
    "ReasonerConfig",
    "RollingMemory",
    "SileroSpeechProbability",
    "SpeechDetector",
    "StatusChanged",
    "VadChunker",
    "VadConfig",
    "VadEvent",
    "VadState",
    "WhisperTranscriber",
    "estimate_tokens",
    "parse_insight_response",
]

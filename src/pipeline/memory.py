"""Two-tier rolling context: a verbatim recent window plus a compressed running summary.

Timeline of a transcript segment:

1. ``recent``   - kept verbatim while it is within ``verbatim_window_sec`` of the newest audio.
2. ``pending``  - evicted from the verbatim window but not yet folded into the summary.
3. ``summary``  - the running LLM-compressed digest of everything older.

Every ``summary_interval_sec`` of evicted audio, the pending text is sent to the
summarizer together with the previous summary, and the result replaces the
summary. ``build_context`` assembles the prompt context under
``prompt_token_budget`` tokens, reserving room for the summary first, then the
verbatim window (newest first), then whatever pending text still fits.
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass

from src.core.models import TranscriptSegment

logger = logging.getLogger(__name__)

TokenCounter = Callable[[str], int]
# (previous_summary, newly_evicted_transcript) -> updated summary
Summarizer = Callable[[str, str], Awaitable[str]]

_HEADER_RESERVE_TOKENS = 40  # section headings and separators in build_context


def estimate_tokens(text: str) -> int:
    """Cheap, tokenizer-free estimate: roughly four characters per token for English."""
    return math.ceil(len(text) / 4) if text else 0


@dataclass(frozen=True)
class MemoryConfig:
    verbatim_window_sec: float = 240.0
    summary_interval_sec: float = 240.0
    prompt_token_budget: int = 2500
    summary_token_budget: int = 600

    def __post_init__(self) -> None:
        if self.verbatim_window_sec <= 0 or self.summary_interval_sec <= 0:
            raise ValueError("memory windows must be positive")
        if self.summary_token_budget >= self.prompt_token_budget:
            raise ValueError("summary_token_budget must be smaller than prompt_token_budget")


def format_segment(segment: TranscriptSegment) -> str:
    minutes, seconds = divmod(int(segment.start_sec), 60)
    return f"[{minutes:02d}:{seconds:02d}] {segment.text.strip()}"


class RollingMemory:
    """Holds the lecture transcript at two resolutions and renders the prompt context."""

    def __init__(
        self,
        summarizer: Summarizer,
        config: MemoryConfig | None = None,
        token_counter: TokenCounter = estimate_tokens,
    ) -> None:
        self._summarizer = summarizer
        self._cfg = config or MemoryConfig()
        self._count = token_counter
        self._recent: deque[TranscriptSegment] = deque()
        self._pending: list[TranscriptSegment] = []
        self._summary = ""
        self._lock = asyncio.Lock()
        self._revision = 0

    @property
    def summary(self) -> str:
        return self._summary

    @property
    def recent_segments(self) -> tuple[TranscriptSegment, ...]:
        return tuple(self._recent)

    @property
    def pending_segments(self) -> tuple[TranscriptSegment, ...]:
        return tuple(self._pending)

    @property
    def revision(self) -> int:
        """Increments on every accepted segment, so callers can detect new speech cheaply."""
        return self._revision

    async def add_segment(self, segment: TranscriptSegment) -> None:
        """Add a transcribed segment, evict aged-out text, and compress when due."""
        if not segment.text.strip():
            return
        async with self._lock:
            self._recent.append(segment)
            self._revision += 1

            cutoff = segment.end_sec - self._cfg.verbatim_window_sec
            while self._recent and self._recent[0].end_sec < cutoff:
                self._pending.append(self._recent.popleft())

            if self._pending_span_sec() >= self._cfg.summary_interval_sec:
                await self._compress_locked()

    async def flush(self) -> None:
        """Fold any pending text into the summary now (e.g. at end of session)."""
        async with self._lock:
            if self._pending:
                await self._compress_locked()

    def build_context(self) -> str:
        """Render summary, pending, and recent transcript within the prompt token budget."""
        budget = self._cfg.prompt_token_budget - _HEADER_RESERVE_TOKENS
        used = 0

        summary = self._truncate(self._summary, min(self._cfg.summary_token_budget, budget))
        used += self._count(summary)

        recent_lines = [format_segment(s) for s in self._recent]
        recent, cost = _take_newest(recent_lines, budget - used, self._count)
        used += cost

        pending_lines = [format_segment(s) for s in self._pending]
        pending, _ = _take_newest(pending_lines, budget - used, self._count)

        sections: list[str] = []
        if summary:
            sections.append(f"Lecture summary so far:\n{summary}")
        if pending:
            sections.append("Earlier, not yet summarized:\n" + "\n".join(pending))
        if recent:
            sections.append("Recent transcript:\n" + "\n".join(recent))
        return "\n\n".join(sections)

    # ------------------------------------------------------------------ internals

    def _pending_span_sec(self) -> float:
        if not self._pending:
            return 0.0
        return self._pending[-1].end_sec - self._pending[0].start_sec

    async def _compress_locked(self) -> None:
        batch = list(self._pending)
        transcript = "\n".join(format_segment(s) for s in batch)
        try:
            updated = await self._summarizer(self._summary, transcript)
        except Exception:  # keep pending text so the next attempt can retry it
            logger.warning("Summary compression failed; keeping %d pending segments", len(batch), exc_info=True)
            return
        # Remove only the snapshot we summarized; segments added during the await stay pending.
        del self._pending[: len(batch)]
        self._summary = self._truncate(updated.strip(), self._cfg.summary_token_budget)

    def _truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        result = text
        while result and self._count(result) > max_tokens:
            keep = max(0, int(len(result) * max_tokens / max(self._count(result), 1)) - 1)
            result = result[:keep].rsplit(" ", 1)[0] if " " in result[:keep] else result[:keep]
        return result.rstrip()


def _take_newest(lines: Iterable[str], budget: int, count: TokenCounter) -> tuple[list[str], int]:
    """Keep the newest lines whose total token cost fits in ``budget``, in chronological order."""
    chosen: list[str] = []
    used = 0
    for line in reversed(list(lines)):
        cost = count(line) + 1  # +1 for the newline separator
        if used + cost > budget:
            break
        chosen.append(line)
        used += cost
    chosen.reverse()
    return chosen, used

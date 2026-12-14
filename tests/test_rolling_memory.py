"""Tests for the two-tier rolling memory manager, driven by a mock transcript stream."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from src.core.models import TranscriptSegment
from src.pipeline.memory import MemoryConfig, RollingMemory, estimate_tokens


@dataclass
class FakeSummarizer:
    """Records every call and returns a deterministic, growing summary."""

    calls: list[tuple[str, str]] = field(default_factory=list)
    fail_next: int = 0
    output_chars: int | None = None

    async def __call__(self, previous: str, transcript: str) -> str:
        self.calls.append((previous, transcript))
        if self.fail_next > 0:
            self.fail_next -= 1
            raise RuntimeError("LLM unavailable")
        if self.output_chars is not None:
            return "x" * self.output_chars
        return f"summary after {len(self.calls)} passes"


def seg(index: int, start: float, end: float, text: str | None = None) -> TranscriptSegment:
    return TranscriptSegment(
        session_id="s1",
        text=text if text is not None else f"seg-{index}",
        start_sec=start,
        end_sec=end,
    )


def spoken_texts(transcript: str) -> list[str]:
    """Strip the ``[mm:ss] `` prefix from each formatted transcript line."""
    return [line.split("] ", 1)[1] for line in transcript.splitlines()]


async def feed_stream(memory: RollingMemory, duration_sec: float, seconds_per_segment: float = 10.0) -> list[TranscriptSegment]:
    """Feed a mock transcript stream of uniform segments covering ``duration_sec``."""
    segments: list[TranscriptSegment] = []
    t = 0.0
    index = 0
    while t < duration_sec - 1e-9:
        s = seg(index, t, t + seconds_per_segment)
        segments.append(s)
        await memory.add_segment(s)
        t += seconds_per_segment
        index += 1
    return segments


async def test_verbatim_window_keeps_only_the_last_four_minutes() -> None:
    memory = RollingMemory(FakeSummarizer())
    await feed_stream(memory, duration_sec=600.0)

    newest_end = 600.0
    recent = memory.recent_segments
    assert recent, "recent window should not be empty"
    assert all(s.end_sec >= newest_end - 240.0 for s in recent)
    assert recent[-1].end_sec == pytest.approx(newest_end)
    # Everything older than the window has been evicted to pending or summarized.
    assert recent[0].end_sec - 10.0 < newest_end - 240.0


async def test_summary_is_compressed_roughly_every_four_minutes() -> None:
    summarizer = FakeSummarizer()
    memory = RollingMemory(summarizer)
    await feed_stream(memory, duration_sec=1200.0)

    # 20 minutes of audio with a 4-minute verbatim window -> several compression passes.
    assert len(summarizer.calls) >= 3
    for _, transcript in summarizer.calls:
        lines = transcript.splitlines()
        assert len(lines) >= 20  # batches of roughly 240 s of 10 s segments
    assert memory.summary == f"summary after {len(summarizer.calls)} passes"


async def test_each_segment_reaches_exactly_one_tier() -> None:
    summarizer = FakeSummarizer()
    memory = RollingMemory(summarizer)
    segments = await feed_stream(memory, duration_sec=900.0)

    summarized_texts = [text for _, transcript in summarizer.calls for text in spoken_texts(transcript)]
    pending_texts = [s.text for s in memory.pending_segments]
    recent_texts = [s.text for s in memory.recent_segments]
    combined = summarized_texts + pending_texts + recent_texts

    expected = [s.text for s in segments]
    assert len(combined) == len(expected)
    assert sorted(combined) == sorted(expected)


async def test_each_summary_pass_receives_the_previous_summary() -> None:
    summarizer = FakeSummarizer()
    memory = RollingMemory(summarizer)
    await feed_stream(memory, duration_sec=900.0)

    assert len(summarizer.calls) >= 2
    assert summarizer.calls[0][0] == ""
    for (_, _), (previous, _) in zip(summarizer.calls, summarizer.calls[1:], strict=False):
        assert previous.startswith("summary after")


async def test_context_is_sectioned_summary_then_pending_then_recent() -> None:
    memory = RollingMemory(FakeSummarizer())
    await feed_stream(memory, duration_sec=900.0)

    context = memory.build_context()
    summary_at = context.index("Lecture summary so far:")
    recent_at = context.index("Recent transcript:")
    assert summary_at < recent_at
    assert "[" in context  # timestamped lines


async def test_context_stays_within_prompt_token_budget_for_dense_speech() -> None:
    config = MemoryConfig(prompt_token_budget=2500, summary_token_budget=600)
    summarizer = FakeSummarizer(output_chars=10_000)  # far over the summary budget
    memory = RollingMemory(summarizer, config)

    # ~700 characters per 10 s segment is well above typical lecture pace (dense worst case).
    dense = "lorem ipsum dolor sit amet " * 27
    t = 0.0
    for i in range(120):
        await memory.add_segment(seg(i, t, t + 10.0, text=dense))
        t += 10.0

    context = memory.build_context()
    assert estimate_tokens(context) <= config.prompt_token_budget
    assert estimate_tokens(memory.summary) <= config.summary_token_budget


async def test_summary_is_truncated_to_its_budget() -> None:
    summarizer = FakeSummarizer(output_chars=20_000)
    memory = RollingMemory(summarizer, MemoryConfig(summary_token_budget=600))
    await feed_stream(memory, duration_sec=500.0)  # first compression pass happens near 480 s
    assert memory.summary
    assert estimate_tokens(memory.summary) <= 600


async def test_failed_summary_keeps_pending_text_for_retry() -> None:
    # Two consecutive passes fail (at ~480 s and ~490 s of audio); the third succeeds.
    summarizer = FakeSummarizer(fail_next=2)
    memory = RollingMemory(summarizer)
    await feed_stream(memory, duration_sec=495.0)

    assert memory.summary == ""
    assert "seg-0" in [s.text for s in memory.pending_segments]

    await memory.flush()
    assert memory.summary.startswith("summary after")
    assert memory.pending_segments == ()
    assert "seg-0" in spoken_texts(summarizer.calls[-1][1])  # the failed text was retried


async def test_flush_folds_remaining_pending_into_summary() -> None:
    summarizer = FakeSummarizer()
    memory = RollingMemory(summarizer)
    await feed_stream(memory, duration_sec=300.0)
    assert memory.pending_segments

    await memory.flush()
    assert memory.pending_segments == ()
    assert memory.summary


async def test_blank_segments_are_ignored_and_do_not_bump_revision() -> None:
    memory = RollingMemory(FakeSummarizer())
    await memory.add_segment(seg(0, 0.0, 4.0, text="   "))
    assert memory.revision == 0
    assert memory.recent_segments == ()

    await memory.add_segment(seg(1, 4.0, 8.0, text="real speech"))
    assert memory.revision == 1


async def test_revision_increments_for_every_accepted_segment() -> None:
    memory = RollingMemory(FakeSummarizer())
    await feed_stream(memory, duration_sec=50.0)
    assert memory.revision == 5


async def test_empty_memory_builds_empty_context() -> None:
    assert RollingMemory(FakeSummarizer()).build_context() == ""


def test_summary_budget_must_be_below_prompt_budget() -> None:
    with pytest.raises(ValueError):
        MemoryConfig(prompt_token_budget=500, summary_token_budget=600)

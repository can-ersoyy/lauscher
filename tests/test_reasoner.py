"""Tests for the OpenAI-compatible LLM reasoner, insight loop, and streaming Q&A.

The LLM server is replaced by ``httpx.MockTransport``; transcript input comes from a mock
segment stream fed into a real ``RollingMemory``.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from src.core.models import InsightCard, InsightCategory, QAMessage, TranscriptSegment
from src.pipeline.memory import RollingMemory
from src.pipeline.reasoner import (
    InsightLoop,
    LLMReasoner,
    ReasonerConfig,
    parse_insight_response,
    parse_sse_line,
)

Handler = Callable[[httpx.Request], httpx.Response]


def make_reasoner(handler: Handler, **overrides: Any) -> tuple[LLMReasoner, list[dict[str, Any]]]:
    requests: list[dict[str, Any]] = []

    def recording(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append({"url": str(request.url), "body": body})
        return handler(request)

    config = ReasonerConfig(
        base_url=overrides.pop("base_url", "http://localhost:11434"),
        model="test-model",
        num_ctx=4096,
        **overrides,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(recording))
    return LLMReasoner(config, client=client), requests


def chat_response(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": content}}]})


def sse_response(deltas: list[str]) -> httpx.Response:
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"role": "assistant"}}]}),
        *("data: " + json.dumps({"choices": [{"delta": {"content": d}}]}) for d in deltas),
        "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        "data: [DONE]",
        "",
    ]
    return httpx.Response(200, content="\n\n".join(lines).encode(), headers={"content-type": "text/event-stream"})


def seg(index: int, start: float, end: float, text: str) -> TranscriptSegment:
    return TranscriptSegment(session_id="s1", text=text, start_sec=start, end_sec=end)


class NullSummarizer:
    async def __call__(self, previous: str, transcript: str) -> str:
        return "summary"


# ---------------------------------------------------------------- endpoint and payload


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://localhost:11434", "http://localhost:11434/v1/chat/completions"),
        ("http://localhost:11434/", "http://localhost:11434/v1/chat/completions"),
        ("http://localhost:8080/v1", "http://localhost:8080/v1/chat/completions"),
    ],
)
def test_chat_url_targets_openai_compatible_route(base_url: str, expected: str) -> None:
    reasoner, _ = make_reasoner(lambda r: chat_response("x"), base_url=base_url)
    assert reasoner.chat_url == expected


async def test_complete_sends_openai_payload_with_num_ctx_and_returns_content() -> None:
    reasoner, requests = make_reasoner(lambda r: chat_response("  hello  "))
    text = await reasoner.complete([{"role": "user", "content": "hi"}], max_tokens=42)

    assert text == "  hello  "
    assert requests[0]["url"] == "http://localhost:11434/v1/chat/completions"
    body = requests[0]["body"]
    assert body["model"] == "test-model"
    assert body["stream"] is False
    assert body["max_tokens"] == 42
    assert body["options"] == {"num_ctx": 4096}
    assert body["messages"] == [{"role": "user", "content": "hi"}]


async def test_http_errors_are_raised_to_the_caller() -> None:
    reasoner, _ = make_reasoner(lambda r: httpx.Response(500, text="boom"))
    with pytest.raises(httpx.HTTPStatusError):
        await reasoner.complete([{"role": "user", "content": "hi"}], max_tokens=8)


# ---------------------------------------------------------------- SSE streaming


def test_parse_sse_line_extracts_content_deltas() -> None:
    assert parse_sse_line('data: {"choices":[{"delta":{"content":"Hi"}}]}') == "Hi"
    assert parse_sse_line('data: {"choices":[{"delta":{"role":"assistant"}}]}') is None
    assert parse_sse_line(": keep-alive") is None
    assert parse_sse_line("data: not-json") is None
    assert parse_sse_line("") is None


async def test_stream_yields_tokens_in_order_and_stops_at_done() -> None:
    reasoner, requests = make_reasoner(lambda r: sse_response(["Eigen", "values ", "scale."]))
    tokens = [t async for t in reasoner.stream([{"role": "user", "content": "q"}], max_tokens=64)]

    assert tokens == ["Eigen", "values ", "scale."]
    assert requests[0]["body"]["stream"] is True


async def test_answer_stream_grounds_question_in_context_and_recent_history() -> None:
    reasoner, requests = make_reasoner(lambda r: sse_response(["Because ", "det = 0."]))
    history = [QAMessage(session_id="s1", role="user", content=f"old question {i}") for i in range(8)]
    history.append(QAMessage(session_id="s1", role="assistant", content="previous answer"))

    answer = "".join(
        [
            t
            async for t in reasoner.answer_stream(
                "Why does det matter?",
                context="[00:10] The determinant tells us if A is singular.",
                history=history,
                max_history=2,
            )
        ]
    )

    assert answer == "Because det = 0."
    messages = requests[0]["body"]["messages"]
    assert messages[0]["role"] == "system"
    assert "determinant tells us" in messages[1]["content"]
    assert [m["content"] for m in messages[2:4]] == ["old question 7", "previous answer"]
    assert messages[-1] == {"role": "user", "content": "Why does det matter?"}


# ---------------------------------------------------------------- insight parsing


@pytest.mark.parametrize("reply", ["NONE", "  none  ", "NONE.", "**NONE**", ""])
def test_none_or_empty_reply_produces_no_card(reply: str) -> None:
    assert parse_insight_response(reply, "s1") is None


def test_structured_reply_becomes_a_card() -> None:
    reply = (
        "CATEGORY: analogy\n"
        "# Eigenvectors are axes that only stretch\n"
        "- Most vectors get rotated by A\n"
        "- Eigenvectors keep their direction"
    )
    card = parse_insight_response(reply, "s1")
    assert card is not None
    assert card.category is InsightCategory.ANALOGY
    assert card.title == "Eigenvectors are axes that only stretch"
    assert card.body.startswith("- Most vectors")
    assert card.session_id == "s1"


def test_unknown_category_falls_back_to_summary_and_first_line_becomes_title() -> None:
    card = parse_insight_response("CATEGORY: vibes\nWatch the sign convention\n- flip the sign", "s1")
    assert card is not None
    assert card.category is InsightCategory.SUMMARY
    assert card.title == "Watch the sign convention"
    assert card.body == "- flip the sign"


# ---------------------------------------------------------------- insight loop


def make_loop(
    reasoner: LLMReasoner, memory: RollingMemory, sink: list[InsightCard], interval: float = 25.0
) -> InsightLoop:
    async def on_card(card: InsightCard) -> None:
        sink.append(card)

    return InsightLoop(reasoner, memory, "s1", on_card, interval_sec=interval)


async def test_insight_tick_only_calls_llm_when_new_speech_arrived() -> None:
    card_reply = "CATEGORY: exam_hint\n# Watch the zero determinant\n- Check det(A - λI) = 0"
    reasoner, requests = make_reasoner(lambda r: chat_response(card_reply))
    memory = RollingMemory(NullSummarizer())
    sink: list[InsightCard] = []
    loop = make_loop(reasoner, memory, sink)

    assert await loop.tick() is None  # nothing spoken yet: no LLM call
    assert requests == []

    await memory.add_segment(seg(0, 0.0, 9.0, "This will definitely be on the exam."))
    card = await loop.tick()
    assert card is not None and card.category is InsightCategory.EXAM_HINT
    assert len(requests) == 1
    assert sink == [card]

    assert await loop.tick() is None  # same revision: silence costs no GPU work
    assert len(requests) == 1

    await memory.add_segment(seg(1, 9.0, 18.0, "Now let's talk about eigenvalues."))
    assert await loop.tick() is not None
    assert len(requests) == 2


async def test_insight_tick_survives_llm_failure_and_retries_same_revision() -> None:
    attempts = {"n": 0}

    def flaky(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(503, text="model loading")
        return chat_response("# Retry worked\n- ok")

    reasoner, _ = make_reasoner(flaky)
    memory = RollingMemory(NullSummarizer())
    sink: list[InsightCard] = []
    loop = make_loop(reasoner, memory, sink)
    await memory.add_segment(seg(0, 0.0, 9.0, "A caveat worth remembering."))

    assert await loop.tick() is None  # failure is logged, not raised
    card = await loop.tick()  # same revision, but the failed pass is retried
    assert card is not None and card.title == "Retry worked"
    assert attempts["n"] == 2


async def test_insight_tick_survives_connection_refused() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    reasoner, _ = make_reasoner(refuse)
    memory = RollingMemory(NullSummarizer())
    loop = make_loop(reasoner, memory, [])
    await memory.add_segment(seg(0, 0.0, 9.0, "Speech while the server is down."))
    assert await loop.tick() is None


async def test_insight_loop_runs_on_interval_until_stopped() -> None:
    reasoner, requests = make_reasoner(lambda r: chat_response("NONE"))
    memory = RollingMemory(NullSummarizer())
    loop = make_loop(reasoner, memory, [], interval=0.01)

    stop = asyncio.Event()
    task = asyncio.create_task(loop.run(stop))

    # Mock transcript stream: new speech arrives while the loop is running.
    for i in range(3):
        await memory.add_segment(seg(i, i * 9.0, (i + 1) * 9.0, f"sentence {i}"))
        await asyncio.sleep(0.03)

    stop.set()
    await asyncio.wait_for(task, timeout=2.0)
    assert 1 <= len(requests) <= 3  # one pass per new revision, never more than ticks


async def test_stop_event_ends_the_loop_without_waiting_for_a_full_interval() -> None:
    reasoner, _ = make_reasoner(lambda r: chat_response("NONE"))
    loop = make_loop(reasoner, RollingMemory(NullSummarizer()), [], interval=60.0)

    stop = asyncio.Event()
    task = asyncio.create_task(loop.run(stop))
    await asyncio.sleep(0)
    stop.set()
    await asyncio.wait_for(task, timeout=2.0)


def test_insight_interval_must_be_positive() -> None:
    reasoner, _ = make_reasoner(lambda r: chat_response("NONE"))
    with pytest.raises(ValueError):
        InsightLoop(reasoner, RollingMemory(NullSummarizer()), "s1", lambda c: asyncio.sleep(0), interval_sec=0)

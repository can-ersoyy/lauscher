"""OpenAI-compatible LLM reasoner for a local Ollama or llama.cpp server.

Three responsibilities:

* ``complete`` / ``stream``: low-level chat-completions calls.
* ``InsightLoop``: a background pass every ``interval_sec`` that asks the model
  for one high-signal study card, or ``NONE``. It skips the LLM entirely when no
  new speech has arrived since the last pass.
* ``answer_stream``: grounded, streaming answers to follow-up questions.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import httpx

from src.core.models import InsightCard, InsightCategory, QAMessage
from src.pipeline.memory import RollingMemory

if TYPE_CHECKING:
    from src.core.config import AppSettings

logger = logging.getLogger(__name__)


class ChatMessage(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


INSIGHT_SYSTEM_PROMPT = """You are a study companion listening to a university lecture.
You receive a transcript (a running summary, then the newest speech). Find ONE high-signal
point from the NEWEST speech that a student would want on a card: an intuitive analogy, a
verbal caveat not on the slides, an exam hint, a formal definition, or unpacked jargon.
Do not repeat anything already covered in the summary.

Reply with exactly one of:
NONE
or, when there is a point worth keeping, this format and nothing else:
CATEGORY: <analogy|caveat|exam_hint|definition|jargon|summary>
# <short title, at most 8 words>
<2 to 4 concise markdown bullet points>"""

QA_SYSTEM_PROMPT = """You are a study tutor helping a student follow a live university lecture.
Answer the student's question using the lecture context provided. If the context does not
contain the answer, say so briefly and then answer from general knowledge, labelled as such.
Be concise and use markdown."""


@dataclass(frozen=True)
class ReasonerConfig:
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen2.5:3b-instruct-q4_K_M"
    num_ctx: int = 4096
    timeout_sec: float = 60.0
    temperature: float = 0.3
    insight_max_tokens: int = 300
    answer_max_tokens: int = 512
    summary_max_tokens: int = 400


class LLMReasoner:
    """Async client for ``POST {base}/v1/chat/completions`` on a local server."""

    def __init__(self, config: ReasonerConfig, client: httpx.AsyncClient | None = None) -> None:
        self._cfg = config
        self._client = client or httpx.AsyncClient(timeout=config.timeout_sec)
        self._owns_client = client is None

    @classmethod
    def from_settings(cls, settings: AppSettings, client: httpx.AsyncClient | None = None) -> LLMReasoner:
        return cls(
            ReasonerConfig(
                base_url=settings.llm_base_url,
                model=settings.llm_model,
                num_ctx=settings.llm_num_ctx,
            ),
            client=client,
        )

    @property
    def config(self) -> ReasonerConfig:
        return self._cfg

    @property
    def chat_url(self) -> str:
        base = self._cfg.base_url.rstrip("/")
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    async def close(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def build_payload(
        self,
        messages: Sequence[ChatMessage],
        *,
        max_tokens: int,
        stream: bool,
    ) -> dict[str, Any]:
        return {
            "model": self._cfg.model,
            "messages": list(messages),
            "stream": stream,
            "temperature": self._cfg.temperature,
            "max_tokens": max_tokens,
            # Honoured by Ollama's native options; ignored by servers that do not know it.
            "options": {"num_ctx": self._cfg.num_ctx},
        }

    async def complete(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> str:
        payload = self.build_payload(messages, max_tokens=max_tokens, stream=False)
        response = await self._client.post(self.chat_url, json=payload)
        response.raise_for_status()
        data = response.json()
        return str(data["choices"][0]["message"]["content"])

    async def stream(self, messages: Sequence[ChatMessage], *, max_tokens: int) -> AsyncIterator[str]:
        payload = self.build_payload(messages, max_tokens=max_tokens, stream=True)
        async with self._client.stream("POST", self.chat_url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                delta = parse_sse_line(line)
                if delta is _STREAM_DONE:
                    return
                if delta:
                    yield delta

    async def summarize(self, previous_summary: str, new_transcript: str) -> str:
        """Fold newly evicted transcript into the running summary. Matches ``Summarizer``."""
        system = (
            "You maintain a running summary of a university lecture for a student. "
            "Merge the new transcript into the existing summary. Keep definitions, "
            "formulas, examples, and exam-relevant remarks. Plain text, at most 200 words."
        )
        user = f"Existing summary:\n{previous_summary or '(none yet)'}\n\nNew transcript:\n{new_transcript}"
        messages: list[ChatMessage] = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return await self.complete(messages, max_tokens=self._cfg.summary_max_tokens)

    async def answer_stream(
        self,
        question: str,
        context: str,
        history: Sequence[QAMessage] = (),
        *,
        max_history: int = 6,
    ) -> AsyncIterator[str]:
        """Stream an answer grounded in the rolling lecture context."""
        messages: list[ChatMessage] = [
            {"role": "system", "content": QA_SYSTEM_PROMPT},
            {"role": "system", "content": f"Lecture context:\n{context or '(no speech yet)'}"},
        ]
        for turn in list(history)[-max_history:]:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": question})
        async for token in self.stream(messages, max_tokens=self._cfg.answer_max_tokens):
            yield token

    async def extract_insight(self, context: str, session_id: str) -> InsightCard | None:
        """Ask the model for one study card from ``context``. Returns None for ``NONE``."""
        messages: list[ChatMessage] = [
            {"role": "system", "content": INSIGHT_SYSTEM_PROMPT},
            {"role": "user", "content": context},
        ]
        text = await self.complete(messages, max_tokens=self._cfg.insight_max_tokens)
        return parse_insight_response(text, session_id)


_STREAM_DONE = object()


def parse_sse_line(line: str) -> str | None | object:
    """Return the content delta in one SSE ``data:`` line, ``_STREAM_DONE``, or None."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[len("data:") :].strip()
    if payload == "[DONE]":
        return _STREAM_DONE
    try:
        event = json.loads(payload)
    except json.JSONDecodeError:
        logger.debug("Skipping malformed SSE payload: %r", payload[:120])
        return None
    choices = event.get("choices") or []
    if not choices:
        return None
    content = (choices[0].get("delta") or {}).get("content")
    return content if isinstance(content, str) else None


_NONE_RE = re.compile(r"^\W*NONE\W*$", re.IGNORECASE)
_CATEGORY_RE = re.compile(r"^\s*CATEGORY:\s*([A-Za-z_]+)\s*$", re.MULTILINE)
_HEADING_RE = re.compile(r"^\s*#{1,6}\s*(.+?)\s*$", re.MULTILINE)


def parse_insight_response(text: str, session_id: str) -> InsightCard | None:
    """Parse the model's reply into an InsightCard, or None if it said NONE or was empty."""
    body = text.strip()
    if not body or _NONE_RE.match(body):
        return None

    category = InsightCategory.SUMMARY
    category_match = _CATEGORY_RE.search(body)
    if category_match:
        try:
            category = InsightCategory(category_match.group(1).lower())
        except ValueError:
            logger.debug("Unknown insight category %r; using summary", category_match.group(1))
        body = (body[: category_match.start()] + body[category_match.end() :]).strip()

    heading_match = _HEADING_RE.search(body)
    if heading_match:
        title = heading_match.group(1)
        body = (body[: heading_match.start()] + body[heading_match.end() :]).strip()
    else:
        lines = body.splitlines()
        title = lines[0]
        body = "\n".join(lines[1:]).strip()

    title = title.strip(" *#")[:120] or "Study note"
    return InsightCard(
        session_id=session_id,
        category=category,
        title=title,
        body=body or title,
    )


CardSink = Callable[[InsightCard], Awaitable[None]]


class InsightLoop:
    """Background insight extraction that only calls the LLM when new speech has arrived."""

    def __init__(
        self,
        reasoner: LLMReasoner,
        memory: RollingMemory,
        session_id: str,
        on_card: CardSink,
        *,
        interval_sec: float = 25.0,
    ) -> None:
        if interval_sec <= 0:
            raise ValueError("interval_sec must be positive")
        self._reasoner = reasoner
        self._memory = memory
        self._session_id = session_id
        self._on_card = on_card
        self._interval = interval_sec
        self._last_revision: int | None = None

    async def tick(self) -> InsightCard | None:
        """Run one extraction pass. Never raises for LLM/network failures."""
        revision = self._memory.revision
        if revision == self._last_revision:
            return None
        context = self._memory.build_context()
        if not context.strip():
            return None

        try:
            card = await self._reasoner.extract_insight(context, self._session_id)
        except Exception:  # background pass: log and retry next tick rather than kill the loop
            logger.warning("Insight pass failed; will retry on the next tick", exc_info=True)
            return None

        # Only mark the revision as handled once the pass completed, so a failed pass is retried.
        self._last_revision = revision
        if card is not None:
            await self._on_card(card)
        return card

    async def run(self, stop: asyncio.Event) -> None:
        """Tick every ``interval_sec`` until ``stop`` is set."""
        while not stop.is_set():
            await self.tick()
            try:
                await asyncio.wait_for(stop.wait(), timeout=self._interval)
            except TimeoutError:
                continue

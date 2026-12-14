"""Unit tests for the core scaffold: config, models, interfaces, storage, and stubs."""

from __future__ import annotations

import pytest

from src.core import (
    AppSettings,
    AudioLoopbackProvider,
    EngineState,
    InsightCard,
    InsightCategory,
    LectureStorage,
    OverlayWindowManager,
    QAMessage,
    SessionState,
    TranscriptSegment,
    load_settings,
)
from src.platform.macos import MacOSAudioLoopbackProvider, MacOSOverlayWindowManager
from src.platform.windows import WindowsAudioLoopbackProvider, WindowsOverlayWindowManager


def test_settings_loads_config_toml_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = load_settings("config.toml")
    assert settings.whisper_model == "small.en"
    assert settings.whisper_device == "cuda"
    assert settings.whisper_compute_type == "int8_float16"
    assert settings.llm_base_url == "http://127.0.0.1:11434"
    assert settings.llm_num_ctx == 4096
    assert settings.insight_interval_sec == 20.0
    assert settings.silence_sleep_sec == 45.0

    monkeypatch.setenv("WHISPER_MODEL", "base.en")
    monkeypatch.setenv("LLM_NUM_CTX", "2048")
    overridden = AppSettings()
    assert overridden.whisper_model == "base.en"
    assert overridden.llm_num_ctx == 2048


def test_interfaces_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        AudioLoopbackProvider()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        OverlayWindowManager()  # type: ignore[abstract]


def test_platform_stubs_implement_abcs_and_raise_not_implemented() -> None:
    win_audio = WindowsAudioLoopbackProvider()
    win_win = WindowsOverlayWindowManager()
    mac_audio = MacOSAudioLoopbackProvider()
    mac_win = MacOSOverlayWindowManager()

    assert win_audio.sample_rate == 16_000
    assert mac_audio.channels == 1
    assert win_audio.is_running is False
    assert mac_audio.is_running is False
    assert win_win.is_visible is False
    assert mac_win.is_visible is False

    with pytest.raises(NotImplementedError):
        win_win.show()
    with pytest.raises(NotImplementedError):
        mac_win.hide()


def test_session_state_rolling_context() -> None:
    from src.core.models import SessionInfo

    session = SessionInfo(title="CS101 Lecture 1")
    state = SessionState(session=session, engine_state=EngineState.ACTIVE)
    state.rolling_transcript = [
        TranscriptSegment(session_id=session.id, text="First point.", start_sec=0.0, end_sec=4.2),
        TranscriptSegment(session_id=session.id, text="   ", start_sec=4.2, end_sec=5.0),
        TranscriptSegment(session_id=session.id, text="Second point.", start_sec=5.0, end_sec=10.5),
    ]
    ctx = state.rolling_context_text(max_segments=10)
    assert "First point." in ctx
    assert "Second point." in ctx
    assert len(ctx.splitlines()) == 2


@pytest.mark.asyncio
async def test_sqlite_storage_roundtrip() -> None:
    async with LectureStorage(":memory:") as storage:
        session = await storage.create_session(title="Linear Algebra", audio_source="alsa_output.monitor")
        fetched = await storage.get_session(session.id)
        assert fetched is not None
        assert fetched.title == "Linear Algebra"

        seg1 = await storage.add_transcript_segment(
            TranscriptSegment(
                session_id=session.id,
                text="Eigenvalues scale eigenvectors.",
                start_sec=1.0,
                end_sec=5.0,
            )
        )
        seg2 = await storage.add_transcript_segment(
            TranscriptSegment(
                session_id=session.id,
                text="Remember this is a common exam trap.",
                start_sec=5.5,
                end_sec=9.0,
            )
        )

        card = await storage.add_insight_card(
            InsightCard(
                session_id=session.id,
                category=InsightCategory.EXAM_HINT,
                title="Watch for zero determinant",
                body="Compute det(A - lambda I) = 0 carefully.",
                source_quote=seg2.text,
                start_sec=seg2.start_sec,
                end_sec=seg2.end_sec,
            )
        )

        await storage.add_qa_message(
            QAMessage(session_id=session.id, role="user", content="Why does det matter?")
        )
        await storage.add_qa_message(
            QAMessage(
                session_id=session.id,
                role="assistant",
                content="Non-trivial solutions exist only when the matrix is singular.",
            )
        )

        state = await storage.load_session_state(session.id)
        assert state is not None
        assert [s.id for s in state.rolling_transcript] == [seg1.id, seg2.id]
        assert [c.id for c in state.insights] == [card.id]
        assert len(state.qa_history) == 2

        await storage.end_session(session.id)
        ended = await storage.get_session(session.id)
        assert ended is not None and ended.ended_at is not None

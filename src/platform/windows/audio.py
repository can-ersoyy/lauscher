"""Windows WASAPI loopback audio adapter stub."""

from __future__ import annotations

from collections.abc import AsyncIterator

from src.core.interfaces import AudioLoopbackProvider


class WindowsAudioLoopbackProvider(AudioLoopbackProvider):
    """Stub adapter for Windows WASAPI desktop audio loopback capture.

    Planned implementation:
    - Capture default render endpoint via WASAPI loopback (e.g. PyAudioWPatch or soundcard).
    - Resample in memory to 16 kHz, 16-bit signed mono PCM without disk writes.
    """

    @property
    def is_running(self) -> bool:
        return False

    async def get_default_source_name(self) -> str | None:
        raise NotImplementedError("Windows WASAPI loopback adapter is not implemented yet.")

    async def start(self) -> None:
        raise NotImplementedError("Windows WASAPI loopback adapter is not implemented yet.")

    async def stop(self) -> None:
        raise NotImplementedError("Windows WASAPI loopback adapter is not implemented yet.")

    async def stream_chunks(self, chunk_samples: int = 512) -> AsyncIterator[bytes]:
        raise NotImplementedError("Windows WASAPI loopback adapter is not implemented yet.")
        yield b""  # pragma: no cover

"""macOS CoreAudio / ScreenCaptureKit audio loopback adapter stub."""

from __future__ import annotations

from collections.abc import AsyncIterator

from src.core.interfaces import AudioLoopbackProvider


class MacOSAudioLoopbackProvider(AudioLoopbackProvider):
    """Stub adapter for macOS system audio capture (CoreAudio Taps / ScreenCaptureKit).

    Planned implementation:
    - Capture system output audio via ScreenCaptureKit audio-only stream or CoreAudio
      process tap (macOS 14.2+), avoiding screen pixel capture.
    - Resample in memory to 16 kHz, 16-bit signed mono PCM without disk writes.
    """

    @property
    def is_running(self) -> bool:
        return False

    async def get_default_source_name(self) -> str | None:
        raise NotImplementedError("macOS audio loopback adapter is not implemented yet.")

    async def start(self) -> None:
        raise NotImplementedError("macOS audio loopback adapter is not implemented yet.")

    async def stop(self) -> None:
        raise NotImplementedError("macOS audio loopback adapter is not implemented yet.")

    async def stream_chunks(self, chunk_samples: int = 512) -> AsyncIterator[bytes]:
        raise NotImplementedError("macOS audio loopback adapter is not implemented yet.")
        yield b""  # pragma: no cover

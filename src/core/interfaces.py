"""Hexagonal port definitions (ABCs) for OS-level audio capture and overlay windowing."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any


class AudioCaptureError(RuntimeError):
    """Raised when system audio cannot be captured (missing tooling, no audio server, repeated failures)."""


class AudioLoopbackProvider(ABC):
    """Port for capturing system audio output (loopback/monitor) in memory.

    Implementations must stream raw 16 kHz, 16-bit signed little-endian mono PCM
    frames in memory without writing temporary audio files to disk.
    """

    TARGET_SAMPLE_RATE: int = 16_000
    TARGET_CHANNELS: int = 1
    TARGET_SAMPLE_WIDTH_BYTES: int = 2

    @property
    def sample_rate(self) -> int:
        """Return the output PCM sample rate in Hz (always 16000)."""
        return self.TARGET_SAMPLE_RATE

    @property
    def channels(self) -> int:
        """Return the output channel count (always 1 mono)."""
        return self.TARGET_CHANNELS

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Return True while the loopback audio stream is active."""

    @abstractmethod
    async def get_default_source_name(self) -> str | None:
        """Return the active OS loopback/monitor device name, if detectable."""

    @abstractmethod
    async def start(self) -> None:
        """Initialize and start capturing from the default system output sink."""

    @abstractmethod
    async def stop(self) -> None:
        """Stop capturing and release OS audio resources."""

    @abstractmethod
    def stream_chunks(self, chunk_samples: int = 512) -> AsyncIterator[bytes]:
        """Yield raw 16 kHz, 16-bit mono PCM byte chunks of ``chunk_samples`` frames."""


class OverlayWindowManager(ABC):
    """Port for managing floating overlay window behavior across OS compositors."""

    WINDOW_ROLE: str = "lauscher-overlay"

    @property
    @abstractmethod
    def is_visible(self) -> bool:
        """Return whether the overlay window is currently shown."""

    @property
    @abstractmethod
    def supports_native_pinning(self) -> bool:
        """Return True if the platform/compositor allows programmatic always-on-top."""

    @abstractmethod
    def attach(self, window: Any) -> None:
        """Bind a UI window instance (e.g. a PySide6 QWidget/QWindow) to this manager."""

    @abstractmethod
    def show(self) -> None:
        """Display the overlay window."""

    @abstractmethod
    def hide(self) -> None:
        """Hide the overlay window."""

    def toggle_visibility(self) -> bool:
        """Toggle visibility and return the resulting visibility state."""
        if self.is_visible:
            self.hide()
        else:
            self.show()
        return self.is_visible

    @abstractmethod
    def set_always_on_top(self, enabled: bool) -> None:
        """Request always-on-top / floating layer behavior when supported."""

    @abstractmethod
    def set_click_through(self, enabled: bool) -> None:
        """Enable or disable mouse input pass-through on the overlay window."""

    @abstractmethod
    def set_focusable(self, focusable: bool) -> None:
        """Control whether the overlay accepts keyboard focus (e.g. for Q&A input)."""

    @abstractmethod
    def set_position(self, x: int, y: int) -> None:
        """Move the overlay window to screen coordinates (x, y)."""

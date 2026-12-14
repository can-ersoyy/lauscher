"""Windows platform adapter stubs (WASAPI loopback & Win32 overlay)."""

from src.platform.windows.audio import WindowsAudioLoopbackProvider
from src.platform.windows.window import WindowsOverlayWindowManager

__all__ = [
    "WindowsAudioLoopbackProvider",
    "WindowsOverlayWindowManager",
]

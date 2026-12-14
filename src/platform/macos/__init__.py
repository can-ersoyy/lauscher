"""macOS platform adapter stubs (CoreAudio/ScreenCaptureKit & AppKit overlay)."""

from src.platform.macos.audio import MacOSAudioLoopbackProvider
from src.platform.macos.window import MacOSOverlayWindowManager

__all__ = [
    "MacOSAudioLoopbackProvider",
    "MacOSOverlayWindowManager",
]

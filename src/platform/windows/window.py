"""Windows floating overlay window manager stub."""

from __future__ import annotations

from typing import Any

from src.core.interfaces import OverlayWindowManager


class WindowsOverlayWindowManager(OverlayWindowManager):
    """Stub adapter for Windows floating overlay behavior (Win32 / Qt flags).

    Planned implementation:
    - Manage HWND_TOPMOST, WS_EX_TRANSPARENT (click-through), and WS_EX_NOACTIVATE.
    """

    @property
    def is_visible(self) -> bool:
        return False

    @property
    def supports_native_pinning(self) -> bool:
        return True

    def attach(self, window: Any) -> None:
        raise NotImplementedError("Windows overlay window manager is not implemented yet.")

    def show(self) -> None:
        raise NotImplementedError("Windows overlay window manager is not implemented yet.")

    def hide(self) -> None:
        raise NotImplementedError("Windows overlay window manager is not implemented yet.")

    def set_always_on_top(self, enabled: bool) -> None:
        raise NotImplementedError("Windows overlay window manager is not implemented yet.")

    def set_click_through(self, enabled: bool) -> None:
        raise NotImplementedError("Windows overlay window manager is not implemented yet.")

    def set_focusable(self, focusable: bool) -> None:
        raise NotImplementedError("Windows overlay window manager is not implemented yet.")

    def set_position(self, x: int, y: int) -> None:
        raise NotImplementedError("Windows overlay window manager is not implemented yet.")

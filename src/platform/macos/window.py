"""macOS AppKit / NSWindow floating overlay window manager stub."""

from __future__ import annotations

from typing import Any

from src.core.interfaces import OverlayWindowManager


class MacOSOverlayWindowManager(OverlayWindowManager):
    """Stub adapter for macOS floating overlay behavior (AppKit / NSWindow).

    Planned implementation:
    - Configure NSFloatingWindowLevel, ignoresMouseEvents (click-through), and
      NSWindowCollectionBehaviorCanJoinAllSpaces.
    """

    @property
    def is_visible(self) -> bool:
        return False

    @property
    def supports_native_pinning(self) -> bool:
        return True

    def attach(self, window: Any) -> None:
        raise NotImplementedError("macOS overlay window manager is not implemented yet.")

    def show(self) -> None:
        raise NotImplementedError("macOS overlay window manager is not implemented yet.")

    def hide(self) -> None:
        raise NotImplementedError("macOS overlay window manager is not implemented yet.")

    def set_always_on_top(self, enabled: bool) -> None:
        raise NotImplementedError("macOS overlay window manager is not implemented yet.")

    def set_click_through(self, enabled: bool) -> None:
        raise NotImplementedError("macOS overlay window manager is not implemented yet.")

    def set_focusable(self, focusable: bool) -> None:
        raise NotImplementedError("macOS overlay window manager is not implemented yet.")

    def set_position(self, x: int, y: int) -> None:
        raise NotImplementedError("macOS overlay window manager is not implemented yet.")

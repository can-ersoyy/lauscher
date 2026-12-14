"""Qt-based overlay window manager for Linux (X11 and Wayland).

The overlay is a frameless Qt window. What the manager can actually control depends on the Qt
platform plugin that is running:

* **X11 (``xcb``)**: always-on-top (``_NET_WM_STATE_ABOVE``), positioning, and click-through all work.
* **Wayland**: the compositor owns stacking and placement. Qt's ``StaysOnTopHint`` is ignored for
  ordinary toplevels, so pinning is not available; users on GNOME/KDE pin it from the window
  menu or toggle visibility with a desktop shortcut that sends SIGUSR1 (see ``src/main.py``).

``gtk4-layer-shell`` is intentionally not used: it only attaches GTK4 windows, and this UI is Qt.
Compositors that want a true layer-shell overlay (wlroots, KDE) would need LayerShellQt, which is a
separate integration not wired here.

The window title and the app identity are ``lauscher-overlay`` (``OverlayWindowManager.WINDOW_ROLE``).
"""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget

from src.core.interfaces import OverlayWindowManager

logger = logging.getLogger(__name__)

_X11_PLATFORM = "xcb"
_WAYLAND_PLATFORM = "wayland"


def current_platform() -> str:
    """Return the active Qt platform plugin name (``xcb``, ``wayland``, ``offscreen``, ...)."""
    if QGuiApplication.instance() is None:
        return "unknown"
    return QGuiApplication.platformName()


class QtOverlayWindowManager(OverlayWindowManager):
    """Applies overlay behaviour (stacking, click-through, focus, placement) to a Qt window."""

    def __init__(self) -> None:
        self._window: QWidget | None = None
        self._on_top = True
        self._click_through = False
        self._focusable = True
        self._position: tuple[int, int] | None = None
        self._placed = False

    @property
    def is_visible(self) -> bool:
        return self._window is not None and self._window.isVisible()

    @property
    def supports_native_pinning(self) -> bool:
        return current_platform() == _X11_PLATFORM

    def attach(self, window: Any) -> None:
        if not isinstance(window, QWidget):
            raise TypeError("QtOverlayWindowManager.attach expects a QWidget")
        self._window = window
        window.setWindowTitle(self.WINDOW_ROLE)
        window.setObjectName(self.WINDOW_ROLE)
        self._apply_flags()

    def show(self) -> None:
        window = self._require_window()
        # Apply the requested position only on first show. Later the window may have been moved or
        # resized by the UI (the launcher dot and the expanded panel share a corner), so keep its geometry.
        if self._position is not None and not self._placed:
            window.move(*self._position)
        self._placed = True
        window.show()

    def hide(self) -> None:
        self._require_window().hide()

    def set_always_on_top(self, enabled: bool) -> None:
        if enabled and not self.supports_native_pinning:
            logger.info("Always-on-top is compositor-controlled on %s; pin the window from the desktop.",
                        current_platform())
        self._on_top = enabled
        self._apply_flags()

    def set_click_through(self, enabled: bool) -> None:
        self._click_through = enabled
        self._apply_flags()

    def set_focusable(self, focusable: bool) -> None:
        self._focusable = focusable
        self._apply_flags()

    def set_position(self, x: int, y: int) -> None:
        self._position = (x, y)
        if self._window is None:
            return
        if current_platform() == _WAYLAND_PLATFORM:
            logger.debug("Wayland does not let clients place toplevels; position is a hint only.")
        self._window.move(x, y)

    # ------------------------------------------------------------------ internals

    def _require_window(self) -> QWidget:
        if self._window is None:
            raise RuntimeError("OverlayWindowManager has no window; call attach() first.")
        return self._window

    def _apply_flags(self) -> None:
        if self._window is None:
            return
        flags = Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
        if self._on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        if self._click_through:
            flags |= Qt.WindowType.WindowTransparentForInput
        if not self._focusable:
            flags |= Qt.WindowType.WindowDoesNotAcceptFocus
        was_visible = self._window.isVisible()
        # setWindowFlags() hides the widget, so re-show it when it was visible.
        self._window.setWindowFlags(flags)
        if was_visible:
            self._window.show()

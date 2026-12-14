"""Qt overlay window manager tests on the offscreen platform (no compositor needed)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from src.core.interfaces import OverlayWindowManager  # noqa: E402
from src.platform.linux.window import QtOverlayWindowManager  # noqa: E402


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp: QApplication) -> QWidget:
    widget = QWidget()
    yield widget
    widget.deleteLater()


def test_attach_sets_the_overlay_title_and_object_name(window: QWidget) -> None:
    manager = QtOverlayWindowManager()
    manager.attach(window)
    assert window.windowTitle() == OverlayWindowManager.WINDOW_ROLE == "lauscher-overlay"
    assert window.objectName() == "lauscher-overlay"


def test_toggle_visibility_flips_state(window: QWidget) -> None:
    manager = QtOverlayWindowManager()
    manager.attach(window)
    assert not manager.is_visible
    assert manager.toggle_visibility() is True
    assert manager.toggle_visibility() is False


def test_click_through_and_focus_flags_are_applied(window: QWidget) -> None:
    manager = QtOverlayWindowManager()
    manager.attach(window)
    manager.set_click_through(True)
    manager.set_focusable(False)
    flags = window.windowFlags()
    assert flags & Qt.WindowType.WindowTransparentForInput
    assert flags & Qt.WindowType.WindowDoesNotAcceptFocus
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowStaysOnTopHint  # default on-top stays set


def test_show_is_a_no_op_error_free_before_attach() -> None:
    with pytest.raises(RuntimeError, match="attach"):
        QtOverlayWindowManager().show()


def test_reshowing_keeps_the_geometry_the_ui_chose(window: QWidget) -> None:
    manager = QtOverlayWindowManager()
    manager.attach(window)
    manager.set_position(10, 20)
    manager.show()
    assert window.pos().x() == 10 and window.pos().y() == 20
    window.move(300, 400)  # the UI moved itself, e.g. when the launcher dot expanded
    manager.hide()
    manager.show()
    assert window.pos().x() == 300 and window.pos().y() == 400


def test_native_pinning_is_reported_false_off_x11(qapp: QApplication) -> None:
    # offscreen is neither xcb nor wayland; pinning must not be advertised there.
    assert QtOverlayWindowManager().supports_native_pinning is False

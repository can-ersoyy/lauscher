"""Dark translucent palette and stylesheet for the overlay."""

from __future__ import annotations

from src.pipeline.engine import DisplayStatus

OVERLAY_WIDTH = 380
OVERLAY_HEIGHT = 540
MIN_OVERLAY_WIDTH = 368  # the header row needs ~364px with its buttons; narrower would clip them
MIN_OVERLAY_HEIGHT = 220
MAX_OVERLAY_SIZE = 16777215  # Qt's QWIDGETSIZE_MAX
RESIZE_GRIP_PX = 14
LAUNCHER_SIZE = 44  # the round, collapsed trigger shown by default; clicking it opens the full overlay
PANEL_RGBA = (16, 18, 24, 226)
PANEL_RADIUS = 14

TEXT = "#E6E8EE"
TEXT_MUTED = "#8B93A7"
ACCENT = "#3B6FD8"

STATUS_COLOURS: dict[DisplayStatus, str] = {
    DisplayStatus.SLEEPING: "#6B7280",
    DisplayStatus.LISTENING: "#34D399",
    DisplayStatus.THINKING: "#FBBF24",
    DisplayStatus.PAUSED: "#9CA3AF",
    DisplayStatus.OFFLINE: "#F87171",
}

CATEGORY_COLOURS: dict[str, str] = {
    "analogy": "#A78BFA",
    "caveat": "#F59E0B",
    "exam_hint": "#F472B6",
    "definition": "#60A5FA",
    "jargon": "#2DD4BF",
    "summary": "#94A3B8",
}

STYLESHEET = f"""
QLabel {{ color: {TEXT}; font-size: 13px; background: transparent; }}
QLabel#muted {{ color: {TEXT_MUTED}; font-size: 11px; }}
QLabel#banner {{
    color: #FCA5A5; background: rgba(248, 113, 113, 28);
    border-radius: 8px; padding: 6px 8px; font-size: 12px;
}}
QFrame#pill {{ background: rgba(255, 255, 255, 22); border-radius: 11px; }}
QFrame#card {{ background: rgba(255, 255, 255, 12); border-radius: 10px; }}
QPushButton {{
    background: rgba(255, 255, 255, 18); color: {TEXT};
    border: none; border-radius: 8px; padding: 4px 9px; font-size: 12px;
}}
QPushButton:hover {{ background: rgba(255, 255, 255, 38); }}
QPushButton:disabled {{ color: #5B6175; }}
QPushButton#primary {{ background: {ACCENT}; }}
QPushButton#primary:hover {{ background: #4C7DE6; }}
QPushButton#flat {{ background: transparent; color: {TEXT_MUTED}; padding: 4px 6px; }}
QPushButton#flat:hover {{ color: {TEXT}; background: rgba(255, 255, 255, 18); }}
QLineEdit {{
    background: rgba(255, 255, 255, 18); color: {TEXT};
    border: 1px solid rgba(255, 255, 255, 30); border-radius: 8px;
    padding: 6px 8px; font-size: 13px; selection-background-color: {ACCENT};
}}
QTextBrowser {{
    background: rgba(255, 255, 255, 10); color: {TEXT};
    border: none; border-radius: 8px; padding: 6px; font-size: 13px;
}}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 6px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: rgba(255, 255, 255, 50); border-radius: 3px; min-height: 24px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
"""

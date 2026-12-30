"""Transparent, click-through Windows overlay for pre-action flash & approval boxes."""

from __future__ import annotations

import ctypes
import sys
from typing import Callable

from PySide6.QtCore import QRect, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QWidget

import config
from core.screen_capture import MonitorInfo, ScreenCaptureService

# Win32 constants for click-through + capture-excluded overlay
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011

FLASH_COLOR_ACTION = "#22C55E"     # Green: verified pre-action flash (~200ms)
HIGHLIGHT_COLOR_APPROVAL = "#A855F7"  # Purple: training / Tier 2 Quick Confirm
HIGHLIGHT_COLOR_WARNING = "#F59E0B"   # Amber: destructive action confirmation


class HighlightOverlay(QWidget):
    """Click-through transparent Windows overlay drawing a highlight border over a target box."""

    _PADDING = 28  # Extra room around the target box for label pill & glow

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._border_color = QColor(FLASH_COLOR_ACTION)
        self._label: str | None = None
        self._box_width = 0
        self._box_height = 0
        self._is_click_through = False
        self._is_capture_excluded = False

        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.timeout.connect(self._on_flash_finished)
        self._flash_callback: Callable[[], None] | None = None

        self._configure_window()

    @property
    def is_click_through(self) -> bool:
        return self._is_click_through

    @property
    def is_capture_excluded(self) -> bool:
        return self._is_capture_excluded

    def _configure_window(self) -> None:
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_win32_overlay_styles()

    def _apply_win32_overlay_styles(self) -> None:
        """Enforce Win32 click-through (WS_EX_TRANSPARENT) and screenshot exclusion."""
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            user32 = ctypes.windll.user32

            ex_style = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            new_style = (
                ex_style
                | WS_EX_LAYERED
                | WS_EX_TRANSPARENT
                | WS_EX_TOOLWINDOW
                | WS_EX_NOACTIVATE
            )
            user32.SetWindowLongW(hwnd, GWL_EXSTYLE, new_style)
            self._is_click_through = True

            res = user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
            self._is_capture_excluded = bool(res)
        except Exception:
            pass

    def _position_for_box(self, left: int, top: int, width: int, height: int) -> None:
        self._box_width = max(12, int(width))
        self._box_height = max(12, int(height))
        pad = self._PADDING
        self.setGeometry(
            int(left) - pad,
            int(top) - pad,
            self._box_width + pad * 2,
            self._box_height + pad * 2,
        )

    def flash_box(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
        duration_ms: int | None = None,
        color: str = FLASH_COLOR_ACTION,
        label: str | None = None,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        """Flash a colored click-through border for ~150-250ms, then hide automatically."""
        self._flash_timer.stop()
        self._flash_callback = on_finished
        self._border_color = QColor(color)
        self._label = label
        self._position_for_box(left, top, width, height)
        self.show()
        self.raise_()
        self.update()

        ms = duration_ms if duration_ms is not None else config.FLASH_HIGHLIGHT_DURATION_MS
        self._flash_timer.start(max(50, int(ms)))

    def flash_normalized(
        self,
        norm_x: float,
        norm_y: float,
        norm_w: float,
        norm_h: float,
        monitor: MonitorInfo,
        duration_ms: int | None = None,
        color: str = FLASH_COLOR_ACTION,
        label: str | None = None,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        """Flash a box specified in normalized [0.0, 1.0] monitor coordinates."""
        left, top, width, height = ScreenCaptureService.normalized_bbox_to_global(
            norm_x, norm_y, norm_w, norm_h, monitor
        )
        self.flash_box(
            left=left,
            top=top,
            width=width,
            height=height,
            duration_ms=duration_ms,
            color=color,
            label=label,
            on_finished=on_finished,
        )

    def show_approval_box(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
        label: str = "Approve target?",
        color: str = HIGHLIGHT_COLOR_APPROVAL,
    ) -> None:
        """Show a persistent highlight box for Training Mode or Tier 2 Quick Confirm."""
        self._flash_timer.stop()
        self._flash_callback = None
        self._border_color = QColor(color)
        self._label = label
        self._position_for_box(left, top, width, height)
        self.show()
        self.raise_()
        self.update()

    def show_approval_normalized(
        self,
        norm_x: float,
        norm_y: float,
        norm_w: float,
        norm_h: float,
        monitor: MonitorInfo,
        label: str = "Approve target?",
        color: str = HIGHLIGHT_COLOR_APPROVAL,
    ) -> None:
        """Show a persistent approval box using normalized [0.0, 1.0] monitor coordinates."""
        left, top, width, height = ScreenCaptureService.normalized_bbox_to_global(
            norm_x, norm_y, norm_w, norm_h, monitor
        )
        self.show_approval_box(
            left=left,
            top=top,
            width=width,
            height=height,
            label=label,
            color=color,
        )

    def clear(self) -> None:
        """Immediately hide the overlay and cancel any pending flash callback."""
        self._flash_timer.stop()
        self._flash_callback = None
        self.hide()

    def _on_flash_finished(self) -> None:
        callback = self._flash_callback
        self._flash_callback = None
        self.hide()
        if callback is not None:
            callback()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        pad = self._PADDING
        box_rect = QRect(pad, pad, self._box_width, self._box_height)

        # Subtle translucent interior tint
        fill = QColor(self._border_color)
        fill.setAlpha(36)
        painter.setBrush(fill)

        # Outer glow stroke
        glow = QColor(self._border_color)
        glow.setAlpha(95)
        painter.setPen(QPen(glow, 6))
        painter.drawRoundedRect(box_rect, 6, 6)

        # Crisp inner border
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(self._border_color, 3))
        painter.drawRoundedRect(box_rect, 6, 6)

        # Optional floating label pill above the box
        if self._label:
            font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            text_w = metrics.horizontalAdvance(self._label)
            text_h = metrics.height()
            pill_w = text_w + 16
            pill_h = text_h + 6
            pill_rect = QRect(pad, max(2, pad - pill_h - 4), pill_w, pill_h)

            pill_bg = QColor(15, 23, 42, 230)
            painter.setBrush(pill_bg)
            painter.setPen(QPen(self._border_color, 1.5))
            painter.drawRoundedRect(pill_rect, 8, 8)

            painter.setPen(QColor("#F8FAFC"))
            painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, self._label)

        painter.end()

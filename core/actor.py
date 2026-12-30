"""PyAutoGUI desktop automation with multi-monitor offset mapping & pre-action flash."""

from __future__ import annotations

import logging
import time
from typing import Callable

import pyautogui

from core.screen_capture import MonitorInfo, ScreenCaptureService
from core.training_mode import NormalizedBBox

logger = logging.getLogger("vsion.actor")

# Keep PyAutoGUI corner failsafe enabled as an extra safety net
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.05


class DesktopActor:
    """Executes verified mouse/keyboard actions with a pre-action click-through flash."""

    def __init__(
        self,
        flash_hook: Callable[[NormalizedBBox, MonitorInfo, str], None] | None = None,
    ) -> None:
        self._flash_hook = flash_hook

    @staticmethod
    def _center_of_box(bbox: NormalizedBBox, monitor: MonitorInfo) -> tuple[int, int]:
        left, top, width, height = ScreenCaptureService.normalized_bbox_to_global(
            bbox.norm_x, bbox.norm_y, bbox.norm_w, bbox.norm_h, monitor
        )
        return left + width // 2, top + height // 2

    def _flash(self, bbox: NormalizedBBox, monitor: MonitorInfo, label: str) -> None:
        if self._flash_hook is not None:
            self._flash_hook(bbox, monitor, label)

    def click_box(
        self,
        bbox: NormalizedBBox,
        monitor: MonitorInfo,
        label: str = "Click",
    ) -> tuple[int, int]:
        """Flash highlight (~200ms), then click the global center of the verified box."""
        cx, cy = self._center_of_box(bbox, monitor)
        self._flash(bbox, monitor, label)
        logger.info("Clicking (%d, %d) on %s [%s]", cx, cy, monitor.label, label)
        pyautogui.click(x=cx, y=cy)
        return cx, cy

    def type_in_box(
        self,
        bbox: NormalizedBBox,
        monitor: MonitorInfo,
        text: str,
        press_enter: bool = True,
        label: str = "Type",
    ) -> tuple[int, int]:
        """Flash highlight, click to focus the input, type text, and optionally press Enter."""
        cx, cy = self._center_of_box(bbox, monitor)
        self._flash(bbox, monitor, label)
        logger.info(
            "Focusing (%d, %d) and typing %d chars (enter=%s) [%s]",
            cx,
            cy,
            len(text),
            press_enter,
            label,
        )
        pyautogui.click(x=cx, y=cy)
        time.sleep(0.08)
        pyautogui.write(text, interval=0.015)
        if press_enter:
            pyautogui.press("enter")
        return cx, cy

    def press_hotkey(self, keys: list[str]) -> None:
        """Execute a keyboard shortcut such as ['ctrl', 't'] or ['win']."""
        cleaned = [k.strip().lower() for k in keys if k and k.strip()]
        if not cleaned:
            return
        logger.info("Pressing hotkey: %s", "+".join(cleaned))
        if len(cleaned) == 1:
            pyautogui.press(cleaned[0])
        else:
            pyautogui.hotkey(*cleaned)

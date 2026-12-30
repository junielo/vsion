"""Monitor enumeration, single-frame screen capture, and coordinate mapping."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import mss
from PIL import Image

import config


@dataclass(frozen=True)
class MonitorInfo:
    """Metadata for a physical Windows display monitor."""

    index: int  # 1-based mss monitor index (0 is virtual combined desktop)
    left: int
    top: int
    width: int
    height: int
    is_primary: bool

    @property
    def label(self) -> str:
        primary_tag = " [Primary]" if self.is_primary else ""
        return f"Monitor {self.index} ({self.width}x{self.height}){primary_tag}"

    @property
    def mss_region(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True)
class CapturedFrame:
    """A single static screenshot bound to its source monitor."""

    image: Image.Image
    monitor: MonitorInfo
    captured_at: datetime


class ScreenCaptureService:
    """Enumerates Windows monitors and captures single static frames via mss."""

    def list_monitors(self) -> list[MonitorInfo]:
        """Return all active physical monitors (excluding mss's virtual index 0)."""
        monitors: list[MonitorInfo] = []
        with mss.mss() as sct:
            for idx, mon in enumerate(sct.monitors[1:], start=1):
                monitors.append(
                    MonitorInfo(
                        index=idx,
                        left=int(mon["left"]),
                        top=int(mon["top"]),
                        width=int(mon["width"]),
                        height=int(mon["height"]),
                        is_primary=(int(mon["left"]) == 0 and int(mon["top"]) == 0),
                    )
                )
        return monitors

    def get_monitor(self, monitor_index: int = config.DEFAULT_MONITOR_INDEX) -> MonitorInfo:
        """Return a specific monitor by 1-based index, falling back to Monitor 1."""
        monitors = self.list_monitors()
        if not monitors:
            raise RuntimeError("No physical monitors detected by mss.")
        for mon in monitors:
            if mon.index == monitor_index:
                return mon
        return monitors[0]

    def capture_monitor(self, monitor_index: int = config.DEFAULT_MONITOR_INDEX) -> CapturedFrame:
        """Capture a single static RGB frame from the selected monitor."""
        monitor = self.get_monitor(monitor_index)
        with mss.mss() as sct:
            raw = sct.grab(monitor.mss_region)
            image = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        return CapturedFrame(
            image=image,
            monitor=monitor,
            captured_at=datetime.now(),
        )

    def save_capture(
        self,
        frame: CapturedFrame,
        filename: str | None = None,
        directory: Path | None = None,
    ) -> Path:
        """Save a CapturedFrame as a PNG file in data/screenshots/."""
        target_dir = directory or config.SCREENSHOTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        if not filename:
            stamp = frame.captured_at.strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"mon{frame.monitor.index}_{stamp}.png"
        output_path = target_dir / filename
        frame.image.save(output_path, format="PNG")
        return output_path

    @staticmethod
    def normalized_to_global(
        norm_x: float,
        norm_y: float,
        monitor: MonitorInfo,
    ) -> tuple[int, int]:
        """Map normalized [0.0, 1.0] monitor coordinates to global desktop pixels."""
        clamped_x = max(0.0, min(1.0, norm_x))
        clamped_y = max(0.0, min(1.0, norm_y))
        global_x = monitor.left + round(clamped_x * monitor.width)
        global_y = monitor.top + round(clamped_y * monitor.height)
        return global_x, global_y

    @staticmethod
    def normalized_bbox_to_global(
        norm_x: float,
        norm_y: float,
        norm_w: float,
        norm_h: float,
        monitor: MonitorInfo,
    ) -> tuple[int, int, int, int]:
        """Map normalized [x, y, w, h] box to global desktop (left, top, width, height)."""
        left = monitor.left + round(max(0.0, min(1.0, norm_x)) * monitor.width)
        top = monitor.top + round(max(0.0, min(1.0, norm_y)) * monitor.height)
        width = round(max(0.0, min(1.0, norm_w)) * monitor.width)
        height = round(max(0.0, min(1.0, norm_h)) * monitor.height)
        return left, top, width, height

    @staticmethod
    def global_to_normalized(
        global_x: int,
        global_y: int,
        monitor: MonitorInfo,
    ) -> tuple[float, float]:
        """Map global desktop pixel coordinates to normalized [0.0, 1.0] monitor space."""
        if monitor.width <= 0 or monitor.height <= 0:
            raise ValueError("Monitor dimensions must be positive.")
        norm_x = (global_x - monitor.left) / monitor.width
        norm_y = (global_y - monitor.top) / monitor.height
        return max(0.0, min(1.0, norm_x)), max(0.0, min(1.0, norm_y))

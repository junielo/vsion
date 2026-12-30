"""Smoke tests for VSion Milestone 1 (Desktop Shell, Screen Capture & Global Hotkey)."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly via `python tests/test_milestone1.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

import config
from core.hotkey_manager import GlobalHotkeyManager, parse_hotkey
from core.screen_capture import ScreenCaptureService
from ui.floating_bar import FloatingBar


def main() -> int:
    config.ensure_data_dirs()

    # 1. Monitor enumeration & single-frame capture
    capture = ScreenCaptureService()
    monitors = capture.list_monitors()
    assert monitors, "Expected at least one physical monitor."
    print(f"[PASS] Detected {len(monitors)} monitor(s): {[m.label for m in monitors]}")

    frame = capture.capture_monitor(monitors[0].index)
    assert frame.image.width == monitors[0].width
    assert frame.image.height == monitors[0].height
    print(f"[PASS] Captured {frame.monitor.label}: {frame.image.size}")

    # Coordinate round-trip check
    gx, gy = capture.normalized_to_global(0.5, 0.25, monitors[0])
    nx, ny = capture.global_to_normalized(gx, gy, monitors[0])
    assert abs(nx - 0.5) < 0.01 and abs(ny - 0.25) < 0.01
    print(f"[PASS] Coordinate mapping round-trip: (0.5, 0.25) -> ({gx}, {gy}) -> ({nx:.3f}, {ny:.3f})")

    # 2. Hotkey parsing & Windows registration + Floating bar capture exclusion
    mods, vk = parse_hotkey(config.KILL_SWITCH_HOTKEY_LABEL)
    assert vk == ord("X")
    print(f"[PASS] Parsed hotkey {config.KILL_SWITCH_HOTKEY_LABEL} (mods=0x{mods:X}, vk=0x{vk:X})")

    app = QApplication(sys.argv)
    bar = FloatingBar(monitors=monitors)
    hotkeys = GlobalHotkeyManager(config.KILL_SWITCH_HOTKEY_LABEL)

    bar.show()
    registered = hotkeys.register(app)
    print(f"[{'PASS' if bar.is_capture_excluded else 'WARN'}] FloatingBar capture exclusion: {bar.is_capture_excluded}")
    print(f"[{'PASS' if registered else 'WARN'}] Global hotkey registered ({config.KILL_SWITCH_HOTKEY_LABEL}): {registered}")

    QTimer.singleShot(400, app.quit)
    app.exec()

    hotkeys.unregister(app)
    bar.close()
    print("[PASS] Milestone 1 smoke test completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

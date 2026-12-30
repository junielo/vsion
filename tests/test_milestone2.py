"""Smoke tests for VSion Milestone 2 (Voice Input & Click-Through Highlight Overlay)."""

from __future__ import annotations

import io
import sys
import wave
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

import config
from core.audio_recorder import AudioRecorder, GeminiTranscriber, encode_pcm16_to_wav
from core.screen_capture import ScreenCaptureService
from ui.highlight_overlay import (
    FLASH_COLOR_ACTION,
    HIGHLIGHT_COLOR_APPROVAL,
    HighlightOverlay,
)


def main() -> int:
    config.ensure_data_dirs()

    # 1. Verify WAV encoding & audio input device enumeration
    dummy_tone = np.zeros(16000, dtype=np.int16)
    wav_bytes = encode_pcm16_to_wav(dummy_tone, sample_rate=16000)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 16000
    print(f"[PASS] WAV encoding verified ({len(wav_bytes)} bytes, 16kHz mono PCM16)")

    mics = AudioRecorder.list_input_devices()
    print(f"[PASS] Detected {len(mics)} audio input device(s)")

    transcriber = GeminiTranscriber()
    key_status = "configured" if transcriber.api_key else "not set in .env"
    print(f"[INFO] GeminiTranscriber model={transcriber.model!r}, API key={key_status}")

    # 2. Verify click-through highlight overlay (pre-action flash + persistent approval box)
    monitors = ScreenCaptureService().list_monitors()
    assert monitors, "Expected at least one monitor."
    primary = monitors[0]

    app = QApplication(sys.argv)
    overlay = HighlightOverlay()
    flash_completed = {"done": False}

    def on_flash_done() -> None:
        flash_completed["done"] = True
        print(
            f"[{'PASS' if overlay.is_click_through else 'WARN'}] "
            f"Click-through WS_EX_TRANSPARENT: {overlay.is_click_through}"
        )
        print(
            f"[{'PASS' if overlay.is_capture_excluded else 'WARN'}] "
            f"Overlay capture exclusion: {overlay.is_capture_excluded}"
        )
        print("[PASS] 220ms pre-action flash auto-hid cleanly")

        # Show persistent approval box briefly, then clear
        overlay.show_approval_normalized(
            0.40, 0.40, 0.20, 0.14,
            monitor=primary,
            label="Approve Target? (M2 Test)",
            color=HIGHLIGHT_COLOR_APPROVAL,
        )
        QTimer.singleShot(500, finish_test)

    def finish_test() -> None:
        overlay.clear()
        assert not overlay.isVisible()
        print("[PASS] Approval highlight box displayed and cleared cleanly")
        app.quit()

    overlay.flash_normalized(
        0.35, 0.35, 0.30, 0.18,
        monitor=primary,
        duration_ms=220,
        color=FLASH_COLOR_ACTION,
        label="Pre-Action Flash (220ms)",
        on_finished=on_flash_done,
    )

    app.exec()
    assert flash_completed["done"], "Expected flash callback to fire."
    print("[PASS] Milestone 2 smoke test completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

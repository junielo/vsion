"""VSion (Windows Screen 'Eye') — Application Entry Point."""

from __future__ import annotations

import logging
import signal
import sys

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import QApplication

import config
from core.audio_recorder import (
    AudioRecorder,
    GeminiTranscriber,
    MicDeviceInfo,
    RecordingResult,
)
from core.hotkey_manager import GlobalHotkeyManager
from core.screen_capture import CapturedFrame, ScreenCaptureService
from core.settings_store import SettingsStore, UserSettings
from ui.floating_bar import AgentStatus, FloatingBar
from ui.highlight_overlay import FLASH_COLOR_ACTION, HighlightOverlay

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("vsion")


class _TranscriptionWorker(QObject):
    """Runs Gemini Transcribe 1 off the Qt GUI thread so the floating bar stays responsive."""

    finished = Signal(str, object)
    failed = Signal(str)

    def __init__(
        self,
        transcriber: GeminiTranscriber,
        wav_bytes: bytes,
        frame: CapturedFrame,
    ) -> None:
        super().__init__()
        self._transcriber = transcriber
        self._wav_bytes = wav_bytes
        self._frame = frame
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @Slot()
    def run(self) -> None:
        try:
            transcript = self._transcriber.transcribe(self._wav_bytes)
            if not self._cancelled:
                self.finished.emit(transcript, self._frame)
        except Exception as exc:
            if not self._cancelled:
                self.failed.emit(str(exc))


class VSionApp(QObject):
    """Coordinates desktop shell, screen capture, voice input, highlight overlay, and kill switch."""

    def __init__(self) -> None:
        config.ensure_data_dirs()
        self.app = QApplication(sys.argv)
        super().__init__()
        self.app.setApplicationName(config.APP_NAME)

        self.settings_store = SettingsStore()
        self.settings: UserSettings = self.settings_store.load()

        self.capture_service = ScreenCaptureService()
        monitors = self.capture_service.list_monitors()
        logger.info("Detected %d monitor(s): %s", len(monitors), [m.label for m in monitors])

        self.audio_recorder = AudioRecorder()
        mics = self.audio_recorder.list_input_devices()
        logger.info("Detected %d mic(s): %s", len(mics), [f"{m.index}:{m.name}" for m in mics])

        initial_mic_index = self._resolve_saved_mic(mics)
        self.transcriber = GeminiTranscriber()
        self.overlay = HighlightOverlay()
        self.bar = FloatingBar(
            monitors=monitors,
            mics=mics,
            initial_monitor_index=self.settings.selected_monitor_index,
            initial_mic_index=initial_mic_index,
        )
        self.hotkey_manager = GlobalHotkeyManager(
            hotkey_label=config.KILL_SWITCH_HOTKEY_LABEL
        )

        self._stt_thread: QThread | None = None
        self._stt_worker: _TranscriptionWorker | None = None
        self._active_threads: set[QThread] = set()
        self._last_frame: CapturedFrame | None = None
        self._quitting: bool = False
        self._sigint_received: bool = False

        # 20 FPS timer polling real-time mic amplitude for the waveform graph
        self._wave_timer = QTimer()
        self._wave_timer.setInterval(50)
        self._wave_timer.timeout.connect(self._update_waveform)

        self._wire_signals()

    def _resolve_saved_mic(self, mics: list[MicDeviceInfo]) -> int | None:
        """Match saved mic by name first (survives USB re-indexing), then by index."""
        if not mics:
            return None
        if self.settings.selected_mic_name:
            for mic in mics:
                if mic.name == self.settings.selected_mic_name:
                    return mic.index
        if self.settings.selected_mic_index is not None:
            for mic in mics:
                if mic.index == self.settings.selected_mic_index:
                    return mic.index
        return mics[0].index

    def _wire_signals(self) -> None:
        self.bar.record_toggled.connect(self._on_record_toggled)
        self.bar.send_clicked.connect(self._on_send_clicked)
        self.bar.stop_clicked.connect(self._on_kill_switch)
        self.bar.monitor_changed.connect(self._on_monitor_changed)
        self.bar.mic_changed.connect(self._on_mic_changed)
        self.bar.memory_clicked.connect(self._on_memory_clicked)
        self.bar.close_requested.connect(self.quit)
        self.hotkey_manager.triggered.connect(self._on_kill_switch)

    def _update_waveform(self) -> None:
        if self.audio_recorder.is_recording:
            self.bar.push_audio_level(self.audio_recorder.current_level)
        else:
            self._wave_timer.stop()

    def _on_record_toggled(self, active: bool) -> None:
        if active:
            try:
                mic_idx = self.bar.selected_mic_index
                self.audio_recorder.start(device_index=mic_idx)
                self._wave_timer.start()
            except Exception as exc:
                self._wave_timer.stop()
                logger.exception("Failed to start microphone recording: %s", exc)
                self.bar.reset_to_idle(detail="Mic Err", tooltip=str(exc))
        else:
            self._wave_timer.stop()
            self.audio_recorder.cancel()
            logger.info("Microphone recording cancelled.")

    def _on_send_clicked(self, monitor_index: int) -> None:
        """Stop any active recording, capture active monitor, transcribe via Gemini, and flash."""
        self._wave_timer.stop()
        recording: RecordingResult | None = None
        if self.audio_recorder.is_recording:
            recording = self.audio_recorder.stop()

        self.bar.set_status(AgentStatus.THINKING, detail="Capturing...")
        try:
            frame = self.capture_service.capture_monitor(monitor_index)
            self._last_frame = frame
            saved_path = self.capture_service.save_capture(frame)
            logger.info(
                "Captured %s (%dx%d) -> %s",
                frame.monitor.label,
                frame.image.width,
                frame.image.height,
                saved_path,
            )
        except Exception as exc:
            logger.exception("Screen capture failed: %s", exc)
            self.bar.set_status(AgentStatus.PAUSED, detail="Capture Err", tooltip=str(exc))
            return

        if recording is None:
            # Quick Milestone 2 visual check: flash a click-through verification box
            self.overlay.flash_normalized(
                norm_x=0.35,
                norm_y=0.35,
                norm_w=0.30,
                norm_h=0.20,
                monitor=frame.monitor,
                color=FLASH_COLOR_ACTION,
                label="VSion Flash Ready",
            )
            self.bar.reset_to_idle(
                detail="Captured ✓",
                tooltip=f"Saved {saved_path.name} (no voice clip recorded)",
            )
            QTimer.singleShot(2000, lambda: self.bar.set_status(AgentStatus.IDLE))
            return

        logger.info(
            "Recorded %.2fs of audio (%d bytes WAV). Sending to %s...",
            recording.duration_sec,
            len(recording.wav_bytes),
            self.transcriber.model,
        )
        self.bar.set_status(AgentStatus.THINKING, detail="Transcribing...")
        self._start_transcription(recording.wav_bytes, frame)

    def _start_transcription(self, wav_bytes: bytes, frame: CapturedFrame) -> None:
        self._cancel_transcription()

        thread = QThread()
        worker = _TranscriptionWorker(self.transcriber, wav_bytes, frame)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        # Explicit QueuedConnection to QObject @Slot methods ensures GUI updates
        # and QTimers always execute on the main Qt GUI thread.
        worker.finished.connect(
            self._on_transcript_ready, Qt.ConnectionType.QueuedConnection
        )
        worker.failed.connect(
            self._on_transcript_failed, Qt.ConnectionType.QueuedConnection
        )
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(
            self._on_stt_thread_finished, Qt.ConnectionType.QueuedConnection
        )

        self._active_threads.add(thread)
        self._stt_thread = thread
        self._stt_worker = worker
        thread.start()

    @Slot()
    def _on_stt_thread_finished(self) -> None:
        thread = self.sender()
        if isinstance(thread, QThread):
            self._active_threads.discard(thread)
            if self._stt_thread is thread:
                self._stt_thread = None
                self._stt_worker = None
            thread.deleteLater()

    def _cancel_transcription(self) -> None:
        worker = self._stt_worker
        thread = self._stt_thread
        self._stt_worker = None
        self._stt_thread = None

        if worker is not None:
            try:
                worker.cancel()
            except RuntimeError:
                pass
        if thread is not None:
            try:
                if thread.isRunning():
                    thread.quit()
            except RuntimeError:
                pass

    @Slot(str, object)
    def _on_transcript_ready(self, transcript: str, frame: CapturedFrame) -> None:
        logger.info("Transcript: %r", transcript)
        preview = (transcript[:14] + "…") if len(transcript) > 15 else (transcript or "Empty")
        self.overlay.flash_normalized(
            norm_x=0.35,
            norm_y=0.35,
            norm_w=0.30,
            norm_h=0.20,
            monitor=frame.monitor,
            color=FLASH_COLOR_ACTION,
            label=f"Heard: {transcript[:40]}" if transcript else "Heard: (silence)",
        )
        self.bar.reset_to_idle(
            detail=preview,
            tooltip=f"Last command: {transcript}" if transcript else "No speech detected",
        )
        QTimer.singleShot(
            3500,
            self,
            lambda: (not self.audio_recorder.is_recording)
            and self.bar.set_status(AgentStatus.IDLE),
        )

    @Slot(str)
    def _on_transcript_failed(self, error_msg: str) -> None:
        logger.error("Gemini transcription failed: %s", error_msg)
        self.bar.reset_to_idle(detail="STT Err", tooltip=error_msg)
        QTimer.singleShot(
            3500,
            self,
            lambda: (not self.audio_recorder.is_recording)
            and self.bar.set_status(AgentStatus.IDLE),
        )

    def _on_kill_switch(self) -> None:
        logger.warning("EMERGENCY KILL SWITCH TRIGGERED — aborting & resetting to Idle.")
        self._wave_timer.stop()
        self.audio_recorder.cancel()
        self._cancel_transcription()
        self.overlay.clear()
        self.bar.reset_to_idle(detail="Stopped")
        QTimer.singleShot(
            1500,
            lambda: (not self.audio_recorder.is_recording)
            and self.bar.set_status(AgentStatus.IDLE),
        )

    def _on_monitor_changed(self, monitor_index: int) -> None:
        logger.info("Active target monitor changed to Monitor %d", monitor_index)
        self.settings.selected_monitor_index = monitor_index
        self.settings_store.save(self.settings)

    def _on_mic_changed(self, mic_index: int, mic_name: str) -> None:
        logger.info("Active microphone changed to [%d] %s", mic_index, mic_name)
        self.settings.selected_mic_index = mic_index
        self.settings.selected_mic_name = mic_name
        self.settings_store.save(self.settings)

    def _on_memory_clicked(self) -> None:
        logger.info("Memory Manager clicked (coming in Milestone 5).")
        self.bar.set_status(AgentStatus.IDLE, detail="Mem (M5)")
        QTimer.singleShot(1500, lambda: self.bar.set_status(AgentStatus.IDLE))

    def run(self) -> int:
        def _handle_sigint(*_args) -> None:
            self._sigint_received = True

        signal.signal(signal.SIGINT, _handle_sigint)
        keepalive = QTimer()
        keepalive.start(150)

        def _poll_sigint() -> None:
            if self._sigint_received:
                keepalive.stop()
                self.quit()

        keepalive.timeout.connect(_poll_sigint)

        self.bar.show()
        logger.info(
            "Floating bar shown (capture excluded: %s)", self.bar.is_capture_excluded
        )

        hotkey_ok = self.hotkey_manager.register(self.app)
        if hotkey_ok:
            logger.info(
                "Global kill-switch hotkey registered: %s", config.KILL_SWITCH_HOTKEY_LABEL
            )
        else:
            logger.warning(
                "Could not register global hotkey %s (may already be in use).",
                config.KILL_SWITCH_HOTKEY_LABEL,
            )

        try:
            return self.app.exec()
        finally:
            keepalive.stop()
            self.overlay.clear()
            self.audio_recorder.cancel()
            self._cancel_transcription()
            self.hotkey_manager.unregister(self.app)

    def quit(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        logger.info("Shutting down %s...", config.APP_NAME)
        try:
            self._wave_timer.stop()
            self.audio_recorder.cancel()
            self._cancel_transcription()
            self.overlay.clear()
            self.overlay.close()
            self.hotkey_manager.unregister(self.app)
            self.bar.close()
        finally:
            self.app.quit()


def main() -> int:
    vsion = VSionApp()
    return vsion.run()


if __name__ == "__main__":
    raise SystemExit(main())

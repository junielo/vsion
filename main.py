"""VSion (Windows Screen 'Eye') — Application Entry Point."""

from __future__ import annotations

import logging
import signal
import sys
import threading
import time

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import QApplication

import config
from core.actor import DesktopActor
from core.audio_recorder import (
    AudioRecorder,
    GeminiTranscriber,
    MicDeviceInfo,
    RecordingResult,
)
from core.hotkey_manager import GlobalHotkeyManager
from core.orchestrator import GeminiOrchestrator, OrchestratorResult
from core.screen_capture import CapturedFrame, MonitorInfo, ScreenCaptureService
from core.settings_store import SettingsStore, UserSettings
from core.training_mode import GeminiVisionLocalizer, NormalizedBBox
from core.vision_locator import VisionLocator
from memory.chroma_store import ChromaStore
from memory.sqlite_store import SQLiteStore
from ui.conversation_panel import ConversationPanel
from ui.floating_bar import AgentStatus, FloatingBar
from ui.highlight_overlay import (
    FLASH_COLOR_ACTION,
    HIGHLIGHT_COLOR_APPROVAL,
    HighlightOverlay,
)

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


class _OrchestratorWorker(QObject):
    """Runs the Gemini tool-calling Reason -> Act -> Observe loop off the Qt GUI thread."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        orchestrator: GeminiOrchestrator,
        transcript: str,
        monitor_index: int,
        cancel_event: threading.Event,
    ) -> None:
        super().__init__()
        self._orchestrator = orchestrator
        self._transcript = transcript
        self._monitor_index = monitor_index
        self._cancel_event = cancel_event

    @Slot()
    def run(self) -> None:
        try:
            result = self._orchestrator.handle_user_command(
                transcript=self._transcript,
                monitor_index=self._monitor_index,
                cancel_event=self._cancel_event,
            )
            self.finished.emit(result)
        except Exception as exc:
            if not self._cancel_event.is_set():
                self.failed.emit(str(exc))


class VSionApp(QObject):
    """Coordinates desktop shell, screen capture, voice input, orchestrator, and kill switch."""

    # Cross-thread bridges to safely trigger GUI updates from worker threads
    _flash_requested = Signal(object, object, str)
    _progress_reported = Signal(str, object)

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
        self.sqlite_store = SQLiteStore()
        self.chroma_store = ChromaStore()
        self.vision_localizer = GeminiVisionLocalizer()
        self.vision_locator = VisionLocator(
            sqlite_store=self.sqlite_store,
            gemini_localizer=self.vision_localizer,
        )
        self.actor = DesktopActor(flash_hook=self._worker_flash_hook)
        self.orchestrator = GeminiOrchestrator(
            capture_service=self.capture_service,
            sqlite_store=self.sqlite_store,
            chroma_store=self.chroma_store,
            vision_locator=self.vision_locator,
            gemini_localizer=self.vision_localizer,
            actor=self.actor,
            progress_hook=self._worker_progress_hook,
        )

        self.overlay = HighlightOverlay()
        self.chat = ConversationPanel()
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
        self._orch_thread: QThread | None = None
        self._orch_worker: _OrchestratorWorker | None = None
        self._orch_cancel = threading.Event()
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
        self.bar.chat_toggled.connect(self._on_chat_toggled)
        self.bar.memory_clicked.connect(self._on_memory_clicked)
        self.bar.moved.connect(self._reposition_chat)
        self.bar.close_requested.connect(self.quit)

        self.chat.approve_clicked.connect(self._on_quick_approve)
        self.chat.cancel_clicked.connect(self._on_quick_cancel)
        self.chat.closed.connect(self._on_chat_closed)

        self.hotkey_manager.triggered.connect(self._on_kill_switch)

        # Queued connections ensure worker hooks run on the main Qt GUI thread
        self._flash_requested.connect(
            self._on_flash_requested, Qt.ConnectionType.QueuedConnection
        )
        self._progress_reported.connect(
            self._on_orchestrator_progress, Qt.ConnectionType.QueuedConnection
        )

    # --- Thread-safe hooks invoked by DesktopActor / GeminiOrchestrator on worker thread ---

    def _worker_flash_hook(self, bbox: NormalizedBBox, monitor: MonitorInfo, label: str) -> None:
        self._flash_requested.emit(bbox, monitor, label)
        time.sleep((config.FLASH_HIGHLIGHT_DURATION_MS + 30) / 1000.0)

    def _worker_progress_hook(self, message: str, image) -> None:
        self._progress_reported.emit(message, image)

    @Slot(object, object, str)
    def _on_flash_requested(self, bbox: NormalizedBBox, monitor: MonitorInfo, label: str) -> None:
        self.overlay.flash_normalized(
            norm_x=bbox.norm_x,
            norm_y=bbox.norm_y,
            norm_w=bbox.norm_w,
            norm_h=bbox.norm_h,
            monitor=monitor,
            color=FLASH_COLOR_ACTION,
            label=label,
        )

    @Slot(str, object)
    def _on_orchestrator_progress(self, message: str, image) -> None:
        self._open_chat()
        self.chat.add_agent_message(message, screenshot=image)

    # --- Conversation Drawer helpers ---

    def _open_chat(self) -> None:
        self.chat.position_below(self.bar)
        self.chat.show()
        self.bar.set_chat_open(True)

    @Slot()
    def _reposition_chat(self) -> None:
        if self.chat.isVisible():
            self.chat.position_below(self.bar)

    @Slot(bool)
    def _on_chat_toggled(self, visible: bool) -> None:
        if visible:
            self._open_chat()
        else:
            self.chat.hide()
            self.bar.set_chat_open(False)

    @Slot()
    def _on_chat_closed(self) -> None:
        self.bar.set_chat_open(False)

    @Slot()
    def _on_quick_approve(self) -> None:
        if self.orchestrator.is_awaiting_confirm:
            self.overlay.clear()
            self.chat.set_approval_controls_visible(False)
            self.chat.add_user_message("Yes, approve & run")
            self.bar.set_status(AgentStatus.THINKING, detail="Running...")
            self._start_orchestrator("Yes, approve", self.bar.selected_monitor_index)

    @Slot()
    def _on_quick_cancel(self) -> None:
        if self.orchestrator.is_awaiting_confirm:
            self.overlay.clear()
            self.chat.set_approval_controls_visible(False)
            self.chat.add_user_message("Cancel")
            self._start_orchestrator("Cancel", self.bar.selected_monitor_index)

    # --- Audio Recording & Waveform ---

    def _update_waveform(self) -> None:
        if self.audio_recorder.is_recording:
            self.bar.push_audio_level(self.audio_recorder.current_level)
        else:
            self._wave_timer.stop()

    @Slot(bool)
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

    @Slot(int)
    def _on_send_clicked(self, monitor_index: int) -> None:
        """Stop recording, capture active monitor, transcribe via Gemini, and run orchestrator."""
        self._wave_timer.stop()
        recording: RecordingResult | None = None
        if self.audio_recorder.is_recording:
            recording = self.audio_recorder.stop()

        self.bar.set_status(AgentStatus.THINKING, detail="Capturing...")
        try:
            frame = self.capture_service.capture_monitor(monitor_index)
            self._last_frame = frame
        except Exception as exc:
            logger.exception("Screen capture failed: %s", exc)
            self.bar.set_status(AgentStatus.PAUSED, detail="Capture Err", tooltip=str(exc))
            return

        if recording is None:
            self.bar.reset_to_idle(detail="No Audio")
            return

        logger.info(
            "Recorded %.2fs of audio (%d bytes WAV). Sending to %s...",
            recording.duration_sec,
            len(recording.wav_bytes),
            self.transcriber.model,
        )
        self.bar.set_status(AgentStatus.THINKING, detail="Transcribing...")
        self._start_transcription(recording.wav_bytes, frame)

    # --- Transcription Worker (QThread + QueuedConnection) ---

    def _start_transcription(self, wav_bytes: bytes, frame: CapturedFrame) -> None:
        self._cancel_transcription()

        thread = QThread()
        worker = _TranscriptionWorker(self.transcriber, wav_bytes, frame)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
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
        self._open_chat()
        self.chat.add_user_message(transcript or "(no speech detected)")

        if not transcript.strip():
            self.bar.reset_to_idle(detail="Empty")
            return

        self.overlay.clear()
        self.chat.set_approval_controls_visible(False)
        self.bar.set_status(AgentStatus.THINKING, detail="Thinking...")
        self._start_orchestrator(transcript, frame.monitor.index)

    @Slot(str)
    def _on_transcript_failed(self, error_msg: str) -> None:
        logger.error("Gemini transcription failed: %s", error_msg)
        self._open_chat()
        self.chat.add_agent_message(f"Transcription error: {error_msg}", is_error=True)
        self.bar.reset_to_idle(detail="STT Err", tooltip=error_msg)

    # --- Orchestrator Worker (QThread + QueuedConnection) ---

    def _start_orchestrator(self, transcript: str, monitor_index: int) -> None:
        self._cancel_orchestrator()
        self._orch_cancel = threading.Event()

        thread = QThread()
        worker = _OrchestratorWorker(
            orchestrator=self.orchestrator,
            transcript=transcript,
            monitor_index=monitor_index,
            cancel_event=self._orch_cancel,
        )
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(
            self._on_orchestrator_result, Qt.ConnectionType.QueuedConnection
        )
        worker.failed.connect(
            self._on_orchestrator_failed, Qt.ConnectionType.QueuedConnection
        )
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(
            self._on_orch_thread_finished, Qt.ConnectionType.QueuedConnection
        )

        self._active_threads.add(thread)
        self._orch_thread = thread
        self._orch_worker = worker
        thread.start()

    @Slot()
    def _on_orch_thread_finished(self) -> None:
        thread = self.sender()
        if isinstance(thread, QThread):
            self._active_threads.discard(thread)
            if self._orch_thread is thread:
                self._orch_thread = None
                self._orch_worker = None
            thread.deleteLater()

    def _cancel_orchestrator(self) -> None:
        self._orch_cancel.set()
        thread = self._orch_thread
        self._orch_worker = None
        self._orch_thread = None
        if thread is not None:
            try:
                if thread.isRunning():
                    thread.quit()
            except RuntimeError:
                pass

    @Slot(object)
    def _on_orchestrator_result(self, result: OrchestratorResult) -> None:
        logger.info("Orchestrator [%s]: %s", result.status, result.message)
        self._open_chat()

        if result.status == "awaiting_confirm" and result.bbox and result.frame:
            self.overlay.show_approval_normalized(
                norm_x=result.bbox.norm_x,
                norm_y=result.bbox.norm_y,
                norm_w=result.bbox.norm_w,
                norm_h=result.bbox.norm_h,
                monitor=result.frame.monitor,
                label=f"Approve: {result.bbox.label or 'Target'}? (Say 'Yes')",
                color=HIGHLIGHT_COLOR_APPROVAL,
            )
            self.chat.add_agent_message(
                result.message,
                screenshot=result.frame.image,
                bbox=result.bbox,
                box_color=HIGHLIGHT_COLOR_APPROVAL,
            )
            self.chat.set_approval_controls_visible(True)
            self.bar.set_status(AgentStatus.PAUSED, detail="Confirm?", tooltip=result.message)
            return

        self.overlay.clear()
        self.chat.set_approval_controls_visible(False)

        if result.status == "paused":
            self.chat.add_agent_message(
                result.message,
                screenshot=result.frame.image if result.frame else None,
            )
            self.bar.set_status(AgentStatus.PAUSED, detail="User Action", tooltip=result.message)
        elif result.status == "completed":
            self.chat.add_agent_message(
                f"✓ {result.message}",
                screenshot=result.frame.image if result.frame else None,
            )
            self.bar.reset_to_idle(detail="Done ✓", tooltip=result.message)
        elif result.status == "failed":
            self.chat.add_agent_message(
                result.message,
                screenshot=result.frame.image if result.frame else None,
                is_error=True,
            )
            self.bar.reset_to_idle(detail="Failed", tooltip=result.message)
        else:
            self.chat.add_agent_message(result.message)
            self.bar.reset_to_idle(detail="Stopped")

    @Slot(str)
    def _on_orchestrator_failed(self, error_msg: str) -> None:
        logger.error("Orchestrator failed: %s", error_msg)
        self.overlay.clear()
        self.chat.set_approval_controls_visible(False)
        self._open_chat()
        self.chat.add_agent_message(f"Agent error: {error_msg}", is_error=True)
        self.bar.reset_to_idle(detail="Agent Err", tooltip=error_msg)

    # --- Kill Switch & Settings ---

    @Slot()
    def _on_kill_switch(self) -> None:
        logger.warning("EMERGENCY KILL SWITCH TRIGGERED — aborting & resetting to Idle.")
        self._wave_timer.stop()
        self.audio_recorder.cancel()
        self._cancel_transcription()
        self._cancel_orchestrator()
        self.orchestrator.reset()
        self.overlay.clear()
        self.chat.set_approval_controls_visible(False)
        self.bar.reset_to_idle(detail="Stopped")

    @Slot(int)
    def _on_monitor_changed(self, monitor_index: int) -> None:
        logger.info("Active target monitor changed to Monitor %d", monitor_index)
        self.settings.selected_monitor_index = monitor_index
        self.settings_store.save(self.settings)

    @Slot(int, str)
    def _on_mic_changed(self, mic_index: int, mic_name: str) -> None:
        logger.info("Active microphone changed to [%d] %s", mic_index, mic_name)
        self.settings.selected_mic_index = mic_index
        self.settings.selected_mic_name = mic_name
        self.settings_store.save(self.settings)

    @Slot()
    def _on_memory_clicked(self) -> None:
        logger.info("Memory Manager clicked (coming in Milestone 5).")
        self.bar.set_status(AgentStatus.IDLE, detail="Mem (M5)")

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
            self._cancel_orchestrator()
            self.hotkey_manager.unregister(self.app)

    @Slot()
    def quit(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        logger.info("Shutting down %s...", config.APP_NAME)
        try:
            self._wave_timer.stop()
            self.audio_recorder.cancel()
            self._cancel_transcription()
            self._cancel_orchestrator()
            self.overlay.clear()
            self.overlay.close()
            self.chat.close()
            self.hotkey_manager.unregister(self.app)
            self.bar.close()
        finally:
            self.app.quit()


def main() -> int:
    vsion = VSionApp()
    return vsion.run()


if __name__ == "__main__":
    raise SystemExit(main())

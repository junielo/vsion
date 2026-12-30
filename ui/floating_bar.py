"""Skydive-style always-on-top floating bar excluded from Windows screen capture."""

from __future__ import annotations

from collections import deque
import ctypes
from enum import Enum
import sys

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

import config
from core.audio_recorder import MicDeviceInfo
from core.screen_capture import MonitorInfo

# Windows SetWindowDisplayAffinity constant (Windows 10 2004+ / Windows 11)
WDA_EXCLUDEFROMCAPTURE = 0x00000011


class AgentStatus(str, Enum):
    IDLE = "Idle"
    LISTENING = "Listening"
    THINKING = "Thinking"
    TRAINING = "Training"
    PAUSED = "Paused"


_STATUS_COLORS: dict[AgentStatus, str] = {
    AgentStatus.IDLE: "#22C55E",       # Emerald
    AgentStatus.LISTENING: "#EF4444",  # Red
    AgentStatus.THINKING: "#38BDF8",   # Sky blue
    AgentStatus.TRAINING: "#A855F7",   # Purple
    AgentStatus.PAUSED: "#F59E0B",     # Amber
}


class AudioWaveWidget(QWidget):
    """Compact live scrolling audio waveform bars shown while recording."""

    def __init__(self, num_bars: int = 16, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._num_bars = num_bars
        self._levels: deque[float] = deque([0.08] * num_bars, maxlen=num_bars)
        self.setFixedSize(78, 24)

    def push_level(self, level: float) -> None:
        clamped = max(0.06, min(1.0, float(level)))
        self._levels.append(clamped)
        self.update()

    def reset(self) -> None:
        self._levels = deque([0.08] * self._num_bars, maxlen=self._num_bars)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Subtle dark capsule backdrop
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(30, 41, 59, 190))
        painter.drawRoundedRect(QRectF(0, 0, self.width(), self.height()), 10, 10)

        pad_x = 6.0
        pad_y = 4.0
        usable_w = self.width() - 2 * pad_x
        usable_h = self.height() - 2 * pad_y
        gap = 2.0
        bar_w = max(2.0, (usable_w - gap * (self._num_bars - 1)) / self._num_bars)
        mid_y = self.height() / 2.0

        for idx, level in enumerate(self._levels):
            bar_h = max(3.0, level * usable_h)
            x = pad_x + idx * (bar_w + gap)
            y = mid_y - bar_h / 2.0

            # Brighter red/rose on stronger voice peaks
            alpha = int(145 + 110 * level)
            color = QColor(248, 113, 113, alpha) if level < 0.55 else QColor(239, 68, 68, alpha)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(x, y, bar_w, bar_h), bar_w / 2.0, bar_w / 2.0)

        painter.end()


class FloatingBar(QWidget):
    """Compact, freely draggable floating overlay bar for VSion."""

    record_toggled = Signal(bool)       # True = started recording, False = stopped
    send_clicked = Signal(int)          # Emits selected monitor index
    stop_clicked = Signal()             # Emergency kill switch / cancel recording
    monitor_changed = Signal(int)       # Emits newly selected monitor index
    mic_changed = Signal(int, str)      # Emits (device_index, device_name)
    chat_toggled = Signal(bool)         # Show/hide Conversation & Teaching Drawer
    training_toggled = Signal(bool)     # Enter/exit HITL Training Mode
    memory_clicked = Signal()           # Opens hidden Memory Manager (Milestone 5)
    moved = Signal()                    # Emitted when dragged so drawer follows
    close_requested = Signal()          # Clean application exit

    def __init__(
        self,
        monitors: list[MonitorInfo],
        mics: list[MicDeviceInfo] | None = None,
        initial_monitor_index: int | None = None,
        initial_mic_index: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._monitors = monitors
        self._mics = mics or []
        self._drag_offset: QPoint | None = None
        self._is_recording = False
        self._status = AgentStatus.IDLE
        self._capture_excluded = False

        self._configure_window()
        self._build_ui()
        self._populate_monitors(monitors, initial_monitor_index)
        self._populate_mics(self._mics, initial_mic_index)
        self._apply_styles()
        self.set_status(AgentStatus.IDLE)
        self._position_default()

    @property
    def is_capture_excluded(self) -> bool:
        return self._capture_excluded

    @property
    def selected_monitor_index(self) -> int:
        data = self._monitor_combo.currentData()
        return int(data) if data is not None else config.DEFAULT_MONITOR_INDEX

    @property
    def selected_mic_index(self) -> int | None:
        data = self._mic_combo.currentData()
        return int(data) if isinstance(data, int) else None

    @property
    def selected_mic_name(self) -> str | None:
        idx = self.selected_mic_index
        for mic in self._mics:
            if mic.index == idx:
                return mic.name
        return None

    def _configure_window(self) -> None:
        self.setWindowTitle(config.APP_NAME)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_capture_exclusion()

    def _apply_capture_exclusion(self) -> None:
        """Exclude the floating bar from Windows screenshots via SetWindowDisplayAffinity."""
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            result = ctypes.windll.user32.SetWindowDisplayAffinity(
                hwnd, WDA_EXCLUDEFROMCAPTURE
            )
            self._capture_excluded = bool(result)
        except Exception:
            self._capture_excluded = False

    def _build_ui(self) -> None:
        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)

        self._pill = QFrame(self)
        self._pill.setObjectName("pillContainer")

        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(22)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(0, 0, 0, 130))
        self._pill.setGraphicsEffect(shadow)

        layout = QHBoxLayout(self._pill)
        layout.setContentsMargins(12, 7, 10, 7)
        layout.setSpacing(8)

        # Drag grip + Brand mark
        self._grip_label = QLabel("⋮⋮ VSion")
        self._grip_label.setObjectName("brandLabel")
        self._grip_label.setCursor(Qt.CursorShape.OpenHandCursor)
        layout.addWidget(self._grip_label)

        # Status dot + label
        self._status_dot = QLabel("●")
        self._status_dot.setObjectName("statusDot")
        layout.addWidget(self._status_dot)

        self._status_label = QLabel("Idle")
        self._status_label.setObjectName("statusLabel")
        self._status_label.setMinimumWidth(56)
        layout.addWidget(self._status_label)

        # Live waveform graph (visible only while recording)
        self._wave_widget = AudioWaveWidget(num_bars=16, parent=self._pill)
        self._wave_widget.hide()
        layout.addWidget(self._wave_widget)

        # Primary button: Record (when idle) -> morphs into Send (when recording)
        self._primary_btn = QPushButton("🎙 Record")
        self._primary_btn.setObjectName("recordBtn")
        self._primary_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._primary_btn.setToolTip("Start voice recording")
        self._primary_btn.clicked.connect(self._on_primary_clicked)
        layout.addWidget(self._primary_btn)

        # Stop button (appears while recording or actively running/thinking)
        self._stop_btn = QPushButton("■ Stop")
        self._stop_btn.setObjectName("stopBtn")
        self._stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._stop_btn.setToolTip(
            f"Stop / Emergency Kill Switch ({config.KILL_SWITCH_HOTKEY_LABEL})"
        )
        self._stop_btn.clicked.connect(self.stop_clicked.emit)
        self._stop_btn.hide()
        layout.addWidget(self._stop_btn)

        # Monitor Picker
        self._monitor_combo = QComboBox()
        self._monitor_combo.setObjectName("monitorCombo")
        self._monitor_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._monitor_combo.setToolTip("Select active target monitor")
        self._monitor_combo.currentIndexChanged.connect(self._on_monitor_index_changed)
        layout.addWidget(self._monitor_combo)

        # Microphone Picker
        self._mic_combo = QComboBox()
        self._mic_combo.setObjectName("micCombo")
        self._mic_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mic_combo.setToolTip("Select microphone input device")
        self._mic_combo.setMaximumWidth(155)
        self._mic_combo.currentIndexChanged.connect(self._on_mic_index_changed)
        layout.addWidget(self._mic_combo)

        # Conversation drawer toggle button
        self._chat_btn = QPushButton("💬")
        self._chat_btn.setObjectName("chatBtn")
        self._chat_btn.setCheckable(True)
        self._chat_btn.setFixedSize(30, 28)
        self._chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._chat_btn.setToolTip("Show/hide VSion Conversation")
        self._chat_btn.toggled.connect(self.chat_toggled.emit)
        layout.addWidget(self._chat_btn)

        # Training Mode toggle button (hidden — Gemini Vision + tool calling auto-trains on the fly)
        self._train_btn = QPushButton("🎓")
        self._train_btn.setObjectName("trainBtn")
        self._train_btn.setCheckable(True)
        self._train_btn.setFixedSize(30, 28)
        self._train_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._train_btn.setToolTip("Toggle HITL Training Mode")
        self._train_btn.toggled.connect(self.training_toggled.emit)
        self._train_btn.hide()
        layout.addWidget(self._train_btn)

        # Memory Icon button
        self._memory_btn = QPushButton("🧠")
        self._memory_btn.setObjectName("iconBtn")
        self._memory_btn.setFixedSize(30, 28)
        self._memory_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._memory_btn.setToolTip("Open Memory Manager")
        self._memory_btn.clicked.connect(self.memory_clicked.emit)
        layout.addWidget(self._memory_btn)

        # Close button
        self._close_btn = QPushButton("✕")
        self._close_btn.setObjectName("closeBtn")
        self._close_btn.setFixedSize(26, 26)
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.setToolTip("Quit VSion")
        self._close_btn.clicked.connect(self.close_requested.emit)
        layout.addWidget(self._close_btn)

        outer.addWidget(self._pill)

    def _populate_monitors(
        self,
        monitors: list[MonitorInfo],
        selected_index: int | None = None,
    ) -> None:
        self._monitor_combo.blockSignals(True)
        self._monitor_combo.clear()
        for mon in monitors:
            self._monitor_combo.addItem(f"🖥 Mon {mon.index} ({mon.width}×{mon.height})", mon.index)
        if selected_index is not None:
            idx = self._monitor_combo.findData(selected_index)
            if idx >= 0:
                self._monitor_combo.setCurrentIndex(idx)
        self._monitor_combo.blockSignals(False)

    def _populate_mics(
        self,
        mics: list[MicDeviceInfo],
        selected_index: int | None = None,
    ) -> None:
        self._mic_combo.blockSignals(True)
        self._mic_combo.clear()
        if not mics:
            self._mic_combo.addItem("🎤 No Mic Found", None)
        else:
            for mic in mics:
                short = mic.name if len(mic.name) <= 22 else mic.name[:21] + "…"
                self._mic_combo.addItem(f"🎤 {short}", mic.index)
                item_idx = self._mic_combo.count() - 1
                self._mic_combo.setItemData(item_idx, mic.name, Qt.ItemDataRole.ToolTipRole)
            if selected_index is not None:
                idx = self._mic_combo.findData(selected_index)
                if idx >= 0:
                    self._mic_combo.setCurrentIndex(idx)
        self._update_mic_tooltip()
        self._mic_combo.blockSignals(False)

    def _update_mic_tooltip(self) -> None:
        name = self.selected_mic_name
        self._mic_combo.setToolTip(f"Microphone: {name}" if name else "Select microphone input")

    def refresh_monitors(self, monitors: list[MonitorInfo]) -> None:
        current = self.selected_monitor_index
        self._monitors = monitors
        self._populate_monitors(monitors, selected_index=current)

    def set_chat_open(self, is_open: bool) -> None:
        self._chat_btn.blockSignals(True)
        self._chat_btn.setChecked(is_open)
        self._chat_btn.blockSignals(False)

    def set_training_active(self, active: bool) -> None:
        self._train_btn.blockSignals(True)
        self._train_btn.setChecked(active)
        self._train_btn.blockSignals(False)

    def push_audio_level(self, level: float) -> None:
        """Update the live waveform graph with the latest mic amplitude [0.0, 1.0]."""
        if self._is_recording:
            self._wave_widget.push_level(level)

    def _resize_preserving_center(self) -> None:
        old_center_x = self.x() + self.width() // 2
        self.adjustSize()
        if self.isVisible():
            self.move(old_center_x - self.width() // 2, self.y())

    def _sync_controls(self) -> None:
        """Update primary button mode, Stop button, and waveform visibility."""
        if self._is_recording:
            self._primary_btn.setText("➤ Send")
            self._primary_btn.setObjectName("sendBtn")
            self._primary_btn.setToolTip("Send voice command & capture active monitor")
            self._primary_btn.show()
            self._wave_widget.show()
            self._stop_btn.show()
        elif self._status == AgentStatus.THINKING:
            self._primary_btn.hide()
            self._wave_widget.hide()
            self._stop_btn.show()
        else:
            self._primary_btn.setText("🎙 Record")
            self._primary_btn.setObjectName("recordBtn")
            self._primary_btn.setToolTip("Start voice recording")
            self._primary_btn.show()
            self._wave_widget.hide()
            self._stop_btn.hide()

        # Re-polish primary button so QSS switches cleanly between #recordBtn and #sendBtn
        self._primary_btn.style().unpolish(self._primary_btn)
        self._primary_btn.style().polish(self._primary_btn)
        self._resize_preserving_center()

    def set_status(
        self,
        status: AgentStatus,
        detail: str | None = None,
        tooltip: str | None = None,
    ) -> None:
        self._status = status
        color = _STATUS_COLORS.get(status, "#94A3B8")
        self._status_dot.setStyleSheet(f"color: {color}; font-size: 11px;")
        self._status_label.setText(detail if detail else status.value)
        if tooltip is not None:
            self._status_label.setToolTip(tooltip)

        if status != AgentStatus.LISTENING and self._is_recording:
            self._is_recording = False
            self._wave_widget.reset()

        self._sync_controls()

    def reset_to_idle(
        self,
        detail: str | None = None,
        tooltip: str | None = None,
    ) -> None:
        self._is_recording = False
        self._wave_widget.reset()
        self.set_status(AgentStatus.IDLE, detail=detail, tooltip=tooltip)

    def _on_primary_clicked(self) -> None:
        if not self._is_recording:
            # Idle -> Start Recording (button becomes Send, Stop + Waveform appear)
            self._is_recording = True
            self._wave_widget.reset()
            self.set_status(AgentStatus.LISTENING)
            self.record_toggled.emit(True)
        else:
            # Recording -> Send command
            self._is_recording = False
            self._wave_widget.reset()
            self._sync_controls()
            self.send_clicked.emit(self.selected_monitor_index)

    def _on_monitor_index_changed(self, _index: int) -> None:
        self.monitor_changed.emit(self.selected_monitor_index)

    def _on_mic_index_changed(self, _index: int) -> None:
        self._update_mic_tooltip()
        mic_idx = self.selected_mic_index
        if mic_idx is not None:
            self.mic_changed.emit(mic_idx, self.selected_mic_name or "")

    def _position_default(self) -> None:
        self.adjustSize()
        screen = self.screen()
        if screen is not None:
            geo = screen.availableGeometry()
            x = geo.left() + (geo.width() - self.width()) // 2
            y = geo.top() + 24
            self.move(x, y)

    # --- Dragging support ---
    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self._grip_label.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            self.moved.emit()
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = None
            self._grip_label.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QFrame#pillContainer {
                background-color: rgba(17, 24, 39, 238);
                border: 1px solid rgba(148, 163, 184, 70);
                border-radius: 22px;
            }
            QLabel#brandLabel {
                color: #F8FAFC;
                font-family: "Segoe UI", sans-serif;
                font-size: 12px;
                font-weight: 700;
                padding-right: 4px;
            }
            QLabel#statusLabel {
                color: #CBD5E1;
                font-family: "Segoe UI", sans-serif;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton {
                font-family: "Segoe UI", sans-serif;
                font-size: 11px;
                font-weight: 600;
                border-radius: 12px;
                padding: 5px 11px;
                border: none;
            }
            QPushButton#recordBtn {
                background-color: rgba(239, 68, 68, 45);
                color: #FCA5A5;
                border: 1px solid rgba(239, 68, 68, 115);
            }
            QPushButton#recordBtn:hover {
                background-color: rgba(239, 68, 68, 85);
                color: #FFFFFF;
            }
            QPushButton#sendBtn {
                background-color: #2563EB;
                color: #FFFFFF;
                border: 1px solid #60A5FA;
            }
            QPushButton#sendBtn:hover {
                background-color: #3B82F6;
            }
            QPushButton#stopBtn {
                background-color: rgba(245, 158, 11, 35);
                color: #FCD34D;
                border: 1px solid rgba(245, 158, 11, 110);
            }
            QPushButton#stopBtn:hover {
                background-color: rgba(245, 158, 11, 80);
                color: #FFFFFF;
            }
            QComboBox#monitorCombo, QComboBox#micCombo {
                background-color: rgba(30, 41, 59, 220);
                color: #E2E8F0;
                border: 1px solid rgba(148, 163, 184, 70);
                border-radius: 10px;
                padding: 4px 8px;
                font-family: "Segoe UI", sans-serif;
                font-size: 11px;
            }
            QComboBox#monitorCombo {
                min-width: 118px;
            }
            QComboBox#micCombo {
                min-width: 120px;
            }
            QComboBox#monitorCombo QAbstractItemView, QComboBox#micCombo QAbstractItemView {
                background-color: #1E293B;
                color: #F8FAFC;
                selection-background-color: #2563EB;
                border: 1px solid #475569;
                min-width: 240px;
            }
            QPushButton#iconBtn, QPushButton#trainBtn, QPushButton#chatBtn {
                background-color: rgba(51, 65, 85, 180);
                color: #E2E8F0;
                border-radius: 12px;
                padding: 0px;
                font-size: 13px;
            }
            QPushButton#iconBtn:hover, QPushButton#trainBtn:hover, QPushButton#chatBtn:hover {
                background-color: rgba(71, 85, 105, 220);
            }
            QPushButton#chatBtn:checked {
                background-color: #2563EB;
                color: #FFFFFF;
                border: 1px solid #60A5FA;
            }
            QPushButton#trainBtn:checked {
                background-color: #7E22CE;
                color: #FFFFFF;
                border: 1px solid #C084FC;
            }
            QPushButton#closeBtn {
                background-color: transparent;
                color: #94A3B8;
                border-radius: 12px;
                padding: 0px;
                font-size: 12px;
            }
            QPushButton#closeBtn:hover {
                background-color: rgba(239, 68, 68, 180);
                color: #FFFFFF;
            }
            """
        )

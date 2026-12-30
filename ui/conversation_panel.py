"""Skydive-style collapsible conversation & visual teaching drawer for VSion."""

from __future__ import annotations

import ctypes
import sys

from PIL import Image, ImageDraw
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core.training_mode import NormalizedBBox

WDA_EXCLUDEFROMCAPTURE = 0x00000011


def _pil_to_pixmap(
    image: Image.Image,
    bbox: NormalizedBBox | None = None,
    box_color: str = "#A855F7",
    max_width: int = 330,
) -> QPixmap:
    """Convert a PIL Image (optionally with an overlaid bounding box) to a scaled QPixmap."""
    preview = image.convert("RGB").copy()
    if bbox is not None:
        draw = ImageDraw.Draw(preview)
        x1, y1, x2, y2 = bbox.to_pixel_box(preview.width, preview.height)
        stroke = max(3, round(preview.width / 260))
        for offset in range(stroke):
            draw.rectangle(
                [
                    max(0, x1 - offset),
                    max(0, y1 - offset),
                    min(preview.width - 1, x2 + offset),
                    min(preview.height - 1, y2 + offset),
                ],
                outline=box_color,
            )

    preview.thumbnail((max_width, 220), Image.Resampling.LANCZOS)
    data = preview.tobytes("raw", "RGB")
    qimg = QImage(
        data,
        preview.width,
        preview.height,
        preview.width * 3,
        QImage.Format.Format_RGB888,
    )
    return QPixmap.fromImage(qimg.copy())


class ConversationPanel(QWidget):
    """Floating conversational drawer anchored below the FloatingBar (capture-excluded)."""

    approve_clicked = Signal()
    cancel_clicked = Signal()
    closed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._capture_excluded = False
        self._configure_window()
        self._build_ui()
        self._apply_styles()

    def _configure_window(self) -> None:
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(400)
        self.setMaximumHeight(460)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._apply_capture_exclusion()

    def _apply_capture_exclusion(self) -> None:
        if sys.platform != "win32":
            return
        try:
            hwnd = int(self.winId())
            res = ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
            self._capture_excluded = bool(res)
        except Exception:
            self._capture_excluded = False

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 6, 10, 10)

        self._card = QFrame(self)
        self._card.setObjectName("panelCard")
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(24)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(0, 0, 0, 145))
        self._card.setGraphicsEffect(shadow)

        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(8)

        # Header
        header = QHBoxLayout()
        self._title = QLabel("💬 VSion Conversation")
        self._title.setObjectName("panelTitle")
        header.addWidget(self._title)
        header.addStretch()

        clear_btn = QPushButton("Clear")
        clear_btn.setObjectName("headerBtn")
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(self.clear_messages)
        header.addWidget(clear_btn)

        hide_btn = QPushButton("✕")
        hide_btn.setObjectName("headerBtn")
        hide_btn.setFixedSize(24, 22)
        hide_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        hide_btn.clicked.connect(self._on_hide_clicked)
        header.addWidget(hide_btn)
        card_layout.addLayout(header)

        # Scrollable chat feed
        self._scroll = QScrollArea(self._card)
        self._scroll.setObjectName("chatScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setMinimumHeight(240)
        self._scroll.setMaximumHeight(360)

        self._messages_host = QWidget()
        self._messages_host.setObjectName("messagesHost")
        self._messages_layout = QVBoxLayout(self._messages_host)
        self._messages_layout.setContentsMargins(2, 2, 6, 2)
        self._messages_layout.setSpacing(8)
        self._messages_layout.addStretch()

        self._scroll.setWidget(self._messages_host)
        card_layout.addWidget(self._scroll)

        # Contextual approval action bar (shown only when awaiting element approval)
        self._approval_bar = QFrame(self._card)
        self._approval_bar.setObjectName("approvalBar")
        ab_layout = QHBoxLayout(self._approval_bar)
        ab_layout.setContentsMargins(8, 6, 8, 6)
        ab_layout.setSpacing(8)

        ab_hint = QLabel("Say 'Yes' or correct by voice:")
        ab_hint.setObjectName("approvalHint")
        ab_layout.addWidget(ab_hint)
        ab_layout.addStretch()

        approve_btn = QPushButton("✓ Approve & Run")
        approve_btn.setObjectName("approveBtn")
        approve_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        approve_btn.clicked.connect(self.approve_clicked.emit)
        ab_layout.addWidget(approve_btn)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("cancelBtn")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.clicked.connect(self.cancel_clicked.emit)
        ab_layout.addWidget(cancel_btn)

        self._approval_bar.hide()
        card_layout.addWidget(self._approval_bar)

        outer.addWidget(self._card)

    def _on_hide_clicked(self) -> None:
        self.hide()
        self.closed.emit()

    def set_mode_title(self, training_active: bool) -> None:
        if training_active:
            self._title.setText("🎓 VSion — HITL Training Conversation")
        else:
            self._title.setText("💬 VSion Conversation")

    def set_approval_controls_visible(self, visible: bool) -> None:
        self._approval_bar.setVisible(visible)

    def position_below(self, anchor_widget: QWidget) -> None:
        """Align the conversation drawer cleanly beneath the floating bar."""
        self.adjustSize()
        geo = anchor_widget.frameGeometry()
        x = geo.left() + (geo.width() - self.width()) // 2
        y = geo.bottom() + 2
        self.move(x, y)

    def add_user_message(self, text: str) -> None:
        self._append_bubble(sender="You", text=text, is_user=True)

    def add_agent_message(
        self,
        text: str,
        screenshot: Image.Image | None = None,
        bbox: NormalizedBBox | None = None,
        box_color: str = "#A855F7",
        is_error: bool = False,
    ) -> None:
        self._append_bubble(
            sender="VSion",
            text=text,
            is_user=False,
            screenshot=screenshot,
            bbox=bbox,
            box_color=box_color,
            is_error=is_error,
        )

    def _append_bubble(
        self,
        sender: str,
        text: str,
        is_user: bool,
        screenshot: Image.Image | None = None,
        bbox: NormalizedBBox | None = None,
        box_color: str = "#A855F7",
        is_error: bool = False,
    ) -> None:
        row = QWidget(self._messages_host)
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)

        bubble = QFrame(row)
        if is_error:
            bubble.setObjectName("errorBubble")
        elif is_user:
            bubble.setObjectName("userBubble")
        else:
            bubble.setObjectName("agentBubble")

        b_layout = QVBoxLayout(bubble)
        b_layout.setContentsMargins(10, 7, 10, 7)
        b_layout.setSpacing(6)

        sender_lbl = QLabel(sender)
        sender_lbl.setObjectName("senderLabel")
        b_layout.addWidget(sender_lbl)

        text_lbl = QLabel(text)
        text_lbl.setObjectName("bubbleText")
        text_lbl.setWordWrap(True)
        text_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        b_layout.addWidget(text_lbl)

        if screenshot is not None:
            img_lbl = QLabel()
            img_lbl.setObjectName("previewImg")
            pix = _pil_to_pixmap(screenshot, bbox=bbox, box_color=box_color)
            img_lbl.setPixmap(pix)
            img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            b_layout.addWidget(img_lbl)

        if is_user:
            row_layout.addStretch()
            row_layout.addWidget(bubble)
        else:
            row_layout.addWidget(bubble)
            row_layout.addStretch()

        # Insert before the trailing stretch
        insert_idx = max(0, self._messages_layout.count() - 1)
        self._messages_layout.insertWidget(insert_idx, row)

        # Auto-scroll to newest message
        sb = self._scroll.verticalScrollBar()
        sb.setValue(sb.maximum())

    def clear_messages(self) -> None:
        while self._messages_layout.count() > 1:
            item = self._messages_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self._approval_bar.hide()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QFrame#panelCard {
                background-color: rgba(15, 23, 42, 242);
                border: 1px solid rgba(148, 163, 184, 75);
                border-radius: 16px;
            }
            QLabel#panelTitle {
                color: #F8FAFC;
                font-family: "Segoe UI", sans-serif;
                font-size: 12px;
                font-weight: 700;
            }
            QPushButton#headerBtn {
                background-color: rgba(51, 65, 85, 160);
                color: #CBD5E1;
                border: none;
                border-radius: 8px;
                padding: 2px 8px;
                font-family: "Segoe UI", sans-serif;
                font-size: 11px;
            }
            QPushButton#headerBtn:hover {
                background-color: rgba(71, 85, 105, 220);
                color: #FFFFFF;
            }
            QScrollArea#chatScroll, QWidget#messagesHost {
                background: transparent;
            }
            QFrame#userBubble {
                background-color: rgba(37, 99, 235, 210);
                border-radius: 12px;
                max-width: 310px;
            }
            QFrame#agentBubble {
                background-color: rgba(30, 41, 59, 230);
                border: 1px solid rgba(148, 163, 184, 55);
                border-radius: 12px;
                max-width: 345px;
            }
            QFrame#errorBubble {
                background-color: rgba(127, 29, 29, 215);
                border: 1px solid rgba(248, 113, 113, 130);
                border-radius: 12px;
                max-width: 345px;
            }
            QLabel#senderLabel {
                color: rgba(226, 232, 240, 180);
                font-family: "Segoe UI", sans-serif;
                font-size: 10px;
                font-weight: 700;
            }
            QLabel#bubbleText {
                color: #F8FAFC;
                font-family: "Segoe UI", sans-serif;
                font-size: 12px;
            }
            QLabel#previewImg {
                border: 1px solid rgba(148, 163, 184, 80);
                border-radius: 8px;
                background-color: #020617;
                padding: 2px;
            }
            QFrame#approvalBar {
                background-color: rgba(88, 28, 135, 120);
                border: 1px solid rgba(192, 132, 252, 110);
                border-radius: 10px;
            }
            QLabel#approvalHint {
                color: #E9D5FF;
                font-family: "Segoe UI", sans-serif;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton#approveBtn {
                background-color: #16A34A;
                color: #FFFFFF;
                border: none;
                border-radius: 8px;
                padding: 4px 10px;
                font-family: "Segoe UI", sans-serif;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton#approveBtn:hover {
                background-color: #22C55E;
            }
            QPushButton#cancelBtn {
                background-color: rgba(51, 65, 85, 200);
                color: #E2E8F0;
                border: none;
                border-radius: 8px;
                padding: 4px 10px;
                font-family: "Segoe UI", sans-serif;
                font-size: 11px;
            }
            QPushButton#cancelBtn:hover {
                background-color: rgba(239, 68, 68, 180);
                color: #FFFFFF;
            }
            """
        )

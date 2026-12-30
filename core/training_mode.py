"""Human-in-the-Loop (HITL) Training Mode with Gemini Vision grounding & voice-only correction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import io
import json
import logging
from pathlib import Path
import re
import uuid

from PIL import Image, ImageDraw

import config
from core.screen_capture import CapturedFrame, ScreenCaptureService
from memory.chroma_store import ChromaStore
from memory.sqlite_store import SQLiteStore

logger = logging.getLogger("vsion.training")


class TrainingPhase(str, Enum):
    IDLE = "idle"
    AWAITING_INPUT = "awaiting_input"
    AWAITING_APPROVAL = "awaiting_approval"


@dataclass(frozen=True)
class NormalizedBBox:
    """Normalized [0.0, 1.0] bounding box relative to the captured monitor screenshot."""

    norm_x: float
    norm_y: float
    norm_w: float
    norm_h: float
    label: str = ""
    action_type: str = "click"
    is_destructive: bool = False

    def clamped(self) -> NormalizedBBox:
        x = max(0.0, min(0.99, float(self.norm_x)))
        y = max(0.0, min(0.99, float(self.norm_y)))
        w = max(0.01, min(1.0 - x, float(self.norm_w)))
        h = max(0.01, min(1.0 - y, float(self.norm_h)))
        return NormalizedBBox(
            norm_x=x,
            norm_y=y,
            norm_w=w,
            norm_h=h,
            label=self.label,
            action_type=self.action_type,
            is_destructive=self.is_destructive,
        )

    def to_pixel_box(self, img_width: int, img_height: int) -> tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) pixel coordinates clamped to image dimensions."""
        b = self.clamped()
        x1 = max(0, min(img_width - 1, round(b.norm_x * img_width)))
        y1 = max(0, min(img_height - 1, round(b.norm_y * img_height)))
        x2 = max(x1 + 1, min(img_width, round((b.norm_x + b.norm_w) * img_width)))
        y2 = max(y1 + 1, min(img_height, round((b.norm_y + b.norm_h) * img_height)))
        return x1, y1, x2, y2


@dataclass(frozen=True)
class TrainingStepResult:
    """Outcome of a single voice turn in Training Mode for the UI to render."""

    action: str  # "saved_screen" | "show_approval" | "saved_element" | "not_found" | "cancelled"
    message: str
    bbox: NormalizedBBox | None = None
    frame: CapturedFrame | None = None
    screen_id: str | None = None
    element_id: str | None = None


def annotate_bbox_on_image(
    image: Image.Image,
    bbox: NormalizedBBox,
    color: str = "#A855F7",
) -> Image.Image:
    """Draw the previous highlight box onto a copy of the screenshot for Gemini correction."""
    annotated = image.convert("RGB").copy()
    draw = ImageDraw.Draw(annotated)
    x1, y1, x2, y2 = bbox.to_pixel_box(annotated.width, annotated.height)
    for offset in range(4):
        draw.rectangle(
            [max(0, x1 - offset), max(0, y1 - offset), min(annotated.width - 1, x2 + offset), min(annotated.height - 1, y2 + offset)],
            outline=color,
        )
    return annotated


def crop_template_from_image(
    image: Image.Image,
    bbox: NormalizedBBox,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> Path:
    """Crop the approved UI element template from the screenshot and save as PNG."""
    target_dir = output_dir or config.TEMPLATES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    x1, y1, x2, y2 = bbox.to_pixel_box(image.width, image.height)
    crop = image.crop((x1, y1, x2, y2))
    out_name = filename or f"tpl_{uuid.uuid4().hex[:12]}.png"
    out_path = target_dir / out_name
    crop.save(out_path, format="PNG")
    return out_path


_APPROVAL_PATTERNS = re.compile(
    r"\b(yes|yeah|yep|yup|approve|approved|save|save that|looks good|perfect|correct|that'?s it|confirm|ok|okay)\b",
    re.IGNORECASE,
)
_CANCEL_PATTERNS = re.compile(
    r"\b(cancel|abort|never\s*mind|stop training|exit training|discard)\b",
    re.IGNORECASE,
)
_SCREEN_TRAIN_PATTERNS = re.compile(
    r"^(save|train|remember|this is|mark)\s+(this\s+)?screen\b",
    re.IGNORECASE,
)


def classify_approval_reply(transcript: str) -> str:
    """Classify a user's voice reply while an approval highlight box is visible."""
    text = transcript.strip()
    if not text:
        return "correction"
    if _CANCEL_PATTERNS.search(text):
        return "cancel"
    # Only treat as approval if it doesn't start with a negation/correction like "no, ..."
    if not re.match(r"^(no|nope|not|wrong|move|shift|try)\b", text, re.IGNORECASE):
        if _APPROVAL_PATTERNS.search(text):
            return "approve"
    return "correction"


def is_screen_training_utterance(transcript: str) -> bool:
    """Detect whether the user wants to save/label the whole current screen."""
    return bool(_SCREEN_TRAIN_PATTERNS.search(transcript.strip()))


def _derive_short_name(description: str, max_len: int = 40) -> str:
    cleaned = re.sub(
        r"^(save|train|remember|this is|mark)\s+(this\s+)?screen(\s+as|\s*:)?\s*",
        "",
        description.strip(),
        flags=re.IGNORECASE,
    ).strip(" .,:;")
    if not cleaned:
        cleaned = "Trained Screen"
    return cleaned[:max_len]


class GeminiVisionLocalizer:
    """Uses Gemini Vision to localize UI elements and refine misses from annotated screenshots."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else config.GEMINI_API_KEY
        self.model = model or config.GEMINI_VISION_MODEL
        self._client = None

    def _get_client(self):
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=<your-key> to your .env file."
            )
        if self._client is None:
            from google import genai

            self._client = genai.Client(
                api_key=self.api_key,
                http_options={"api_version": "v1beta"},
            )
        return self._client

    @staticmethod
    def encode_image_for_gemini(
        image: Image.Image,
        max_width: int = 1280,
        quality: int = 78,
    ) -> bytes:
        """Downscale to <=1280px wide and JPEG-compress for fast Gemini Vision upload."""
        rgb = image.convert("RGB")
        if rgb.width > max_width:
            new_h = max(1, round(rgb.height * (max_width / float(rgb.width))))
            rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()

    @staticmethod
    def _parse_response_json(raw_text: str) -> NormalizedBBox | None:
        text = raw_text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
        data = json.loads(text)
        if not data.get("found", False):
            return None

        box_2d = data.get("box_2d")
        if isinstance(box_2d, list) and len(box_2d) == 4:
            ymin, xmin, ymax, xmax = [float(v) / 1000.0 for v in box_2d]
            norm_x = xmin
            norm_y = ymin
            norm_w = max(0.01, xmax - xmin)
            norm_h = max(0.01, ymax - ymin)
        else:
            norm_x = float(data["norm_x"])
            norm_y = float(data["norm_y"])
            norm_w = float(data["norm_w"])
            norm_h = float(data["norm_h"])

        return NormalizedBBox(
            norm_x=norm_x,
            norm_y=norm_y,
            norm_w=norm_w,
            norm_h=norm_h,
            label=str(data.get("label", "")).strip(),
            action_type=str(data.get("action_type", "click")).strip().lower(),
            is_destructive=bool(data.get("is_destructive", False)),
        ).clamped()

    def locate_element(
        self,
        screenshot: Image.Image,
        description: str,
    ) -> NormalizedBBox | None:
        """Ask Gemini Vision for the bounding box of the described UI element."""
        from google.genai import types

        client = self._get_client()
        prompt = (
            "You are a precise Windows UI element localizer. "
            f"Find the UI element matching the user's description: {description!r}.\n"
            "Return ONLY valid JSON with this exact schema:\n"
            '{"found": true/false, "box_2d": [ymin, xmin, ymax, xmax], '
            '"label": "short UI label", '
            '"action_type": "click|type|paste|checkbox", '
            '"is_destructive": true/false}\n'
            "Coordinates in box_2d MUST be integers on a 0 to 1000 scale "
            "(0 = top/left edge, 1000 = bottom/right edge). "
            "Set is_destructive=true only for high-impact actions like Submit, Send, Delete, or Purchase."
        )
        img_part = types.Part.from_bytes(
            data=self.encode_image_for_gemini(screenshot),
            mime_type="image/jpeg",
        )
        response = client.models.generate_content(
            model=self.model,
            contents=[img_part, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return self._parse_response_json(response.text or "{}")

    def refine_element(
        self,
        annotated_screenshot: Image.Image,
        original_description: str,
        previous_bbox: NormalizedBBox,
        correction_text: str,
    ) -> NormalizedBBox | None:
        """Send an annotated screenshot showing the previous miss + voice correction back to Gemini."""
        from google.genai import types

        client = self._get_client()
        prev_box_2d = [
            round(previous_bbox.norm_y * 1000),
            round(previous_bbox.norm_x * 1000),
            round((previous_bbox.norm_y + previous_bbox.norm_h) * 1000),
            round((previous_bbox.norm_x + previous_bbox.norm_w) * 1000),
        ]
        prompt = (
            "You are refining a Windows UI element bounding box. "
            f"The user originally asked for: {original_description!r}.\n"
            f"Your previous guess is drawn as a purple rectangle at box_2d={prev_box_2d}.\n"
            f"The user gave this voice correction: {correction_text!r}.\n"
            "Adjust the bounding box to match the exact target the user wants. "
            "Return ONLY valid JSON with this exact schema:\n"
            '{"found": true/false, "box_2d": [ymin, xmin, ymax, xmax], '
            '"label": "short UI label", '
            '"action_type": "click|type|paste|checkbox", '
            '"is_destructive": true/false}\n'
            "Coordinates in box_2d MUST be integers on a 0 to 1000 scale."
        )
        img_part = types.Part.from_bytes(
            data=self.encode_image_for_gemini(annotated_screenshot),
            mime_type="image/jpeg",
        )
        response = client.models.generate_content(
            model=self.model,
            contents=[img_part, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return self._parse_response_json(response.text or "{}")


class TrainingController:
    """Manages HITL screen & UI element training + voice-only correction loop."""

    def __init__(
        self,
        sqlite_store: SQLiteStore,
        chroma_store: ChromaStore,
        localizer: GeminiVisionLocalizer,
        capture_service: ScreenCaptureService,
    ) -> None:
        self.sqlite = sqlite_store
        self.chroma = chroma_store
        self.localizer = localizer
        self.capture_service = capture_service

        self.phase: TrainingPhase = TrainingPhase.IDLE
        self._active_screen_id: str | None = None
        self._pending_frame: CapturedFrame | None = None
        self._pending_description: str = ""
        self._pending_bbox: NormalizedBBox | None = None

    @property
    def is_active(self) -> bool:
        return self.phase != TrainingPhase.IDLE

    def enter_training_mode(self, screen_id: str | None = None) -> None:
        self.phase = TrainingPhase.AWAITING_INPUT
        self._active_screen_id = screen_id
        self._clear_pending()
        logger.info("Entered HITL Training Mode (active_screen_id=%s)", screen_id)

    def exit_training_mode(self) -> None:
        self.phase = TrainingPhase.IDLE
        self._active_screen_id = None
        self._clear_pending()
        logger.info("Exited HITL Training Mode.")

    def _clear_pending(self) -> None:
        self._pending_frame = None
        self._pending_description = ""
        self._pending_bbox = None

    def _save_screen_snapshot(self, frame: CapturedFrame, description: str) -> str:
        name = _derive_short_name(description)
        saved_path = self.capture_service.save_capture(frame)
        record = self.sqlite.create_screen(
            name=name,
            description=description,
            screenshot_path=saved_path,
            monitor_width=frame.monitor.width,
            monitor_height=frame.monitor.height,
        )
        self.chroma.upsert_screen(
            screen_id=record.id,
            name=record.name,
            description=record.description,
            image=frame.image,
        )
        self._active_screen_id = record.id
        logger.info("Trained Screen %s (%r) -> %s", record.id, record.name, saved_path)
        return record.id

    def handle_voice_input(
        self,
        transcript: str,
        frame: CapturedFrame,
    ) -> TrainingStepResult:
        """Process one voice command during Training Mode (runs on a worker thread)."""
        text = transcript.strip()
        if not text:
            return TrainingStepResult(
                action="not_found",
                message="Didn't catch that — try speaking again.",
                frame=frame,
            )

        # Case A: Waiting for verbal approval or voice correction of a highlighted box
        if self.phase == TrainingPhase.AWAITING_APPROVAL and self._pending_bbox is not None:
            intent = classify_approval_reply(text)
            if intent == "cancel":
                self._clear_pending()
                self.phase = TrainingPhase.AWAITING_INPUT
                return TrainingStepResult(
                    action="cancelled",
                    message="Cancelled target highlight.",
                )

            if intent == "approve":
                return self._commit_approved_element()

            # Voice-only correction loop: send annotated screenshot + correction back to Gemini
            assert self._pending_frame is not None
            annotated = annotate_bbox_on_image(self._pending_frame.image, self._pending_bbox)
            corrected = self.localizer.refine_element(
                annotated_screenshot=annotated,
                original_description=self._pending_description,
                previous_bbox=self._pending_bbox,
                correction_text=text,
            )
            if corrected is None:
                return TrainingStepResult(
                    action="not_found",
                    message="Couldn't find the corrected target. Try describing it again.",
                    frame=self._pending_frame,
                )

            self._pending_bbox = corrected
            return TrainingStepResult(
                action="show_approval",
                message=f"Updated: {corrected.label or self._pending_description} — Say 'Yes' to save",
                bbox=corrected,
                frame=self._pending_frame,
            )

        # Case B: Awaiting initial screen or UI element description
        if is_screen_training_utterance(text):
            screen_id = self._save_screen_snapshot(frame, text)
            return TrainingStepResult(
                action="saved_screen",
                message=f"Saved screen: {_derive_short_name(text)}",
                frame=frame,
                screen_id=screen_id,
            )

        # Ensure a parent screen record exists for this UI element
        if self._active_screen_id is None:
            self._save_screen_snapshot(frame, f"Screen for: {text}")

        bbox = self.localizer.locate_element(frame.image, text)
        if bbox is None:
            return TrainingStepResult(
                action="not_found",
                message="Element not found on screen. Try describing it differently.",
                frame=frame,
            )

        self._pending_frame = frame
        self._pending_description = text
        self._pending_bbox = bbox
        self.phase = TrainingPhase.AWAITING_APPROVAL

        return TrainingStepResult(
            action="show_approval",
            message=f"Approve '{bbox.label or text}'? Say 'Yes' or re-describe.",
            bbox=bbox,
            frame=frame,
        )

    def _commit_approved_element(self) -> TrainingStepResult:
        assert self._pending_frame is not None
        assert self._pending_bbox is not None
        assert self._active_screen_id is not None

        bbox = self._pending_bbox
        frame = self._pending_frame
        description = self._pending_description
        screen_id = self._active_screen_id

        template_path = crop_template_from_image(frame.image, bbox)
        elem = self.sqlite.create_ui_element(
            screen_id=screen_id,
            description=description,
            action_type=bbox.action_type,
            is_destructive=bbox.is_destructive,
            approved=True,
        )
        self.sqlite.add_element_template(
            element_id=elem.id,
            template_path=template_path,
            norm_x=bbox.norm_x,
            norm_y=bbox.norm_y,
            norm_w=bbox.norm_w,
            norm_h=bbox.norm_h,
            source="initial_training",
        )
        self.chroma.upsert_ui_element(
            element_id=elem.id,
            screen_id=screen_id,
            description=description,
            action_type=elem.action_type,
        )

        logger.info(
            "Committed approved UI element %s (%r) + template %s",
            elem.id,
            description,
            template_path,
        )
        self._clear_pending()
        self.phase = TrainingPhase.AWAITING_INPUT

        return TrainingStepResult(
            action="saved_element",
            message=f"Saved element: {bbox.label or description}",
            bbox=bbox,
            frame=frame,
            screen_id=screen_id,
            element_id=elem.id,
        )

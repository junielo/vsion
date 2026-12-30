"""Smoke tests for VSion Milestone 4 (3-Tier OpenCV/Gemini Locator, Actor & Orchestrator)."""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import threading
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PIL import Image, ImageDraw

from core.orchestrator import GeminiOrchestrator
from core.screen_capture import CapturedFrame, MonitorInfo, ScreenCaptureService
from core.training_mode import NormalizedBBox, crop_template_from_image
from core.vision_locator import VisionLocator
from memory.chroma_store import ChromaStore
from memory.sqlite_store import SQLiteStore


def _fake_text_embed(text: str) -> list[float]:
    vec = [0.0] * 16
    for token in text.lower().split():
        idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % 16
        vec[idx] += 1.0
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm > 0 else [1.0] + [0.0] * 15


def _fake_image_embed(image: Image.Image) -> list[float]:
    small = image.convert("RGB").resize((4, 4))
    raw = small.tobytes()
    vec = [(raw[i] + raw[i + 1] + raw[i + 2]) / (3.0 * 255.0) for i in range(0, len(raw), 3)]
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm > 0 else [1.0] + [0.0] * 15


def _make_screen_with_button(btn_x: int, btn_y: int) -> Image.Image:
    """Create a synthetic desktop frame with a distinctive multi-tone button."""
    img = Image.new("RGB", (640, 480), color=(18, 24, 38))
    draw = ImageDraw.Draw(img)
    draw.rectangle([btn_x, btn_y, btn_x + 120, btn_y + 40], fill=(37, 99, 235), outline=(147, 197, 253), width=3)
    draw.rectangle([btn_x + 12, btn_y + 12, btn_x + 42, btn_y + 28], fill=(250, 204, 21))
    draw.rectangle([btn_x + 54, btn_y + 15, btn_x + 106, btn_y + 25], fill=(248, 250, 252))
    return img


class _MockCapture(ScreenCaptureService):
    def __init__(self, frame: CapturedFrame) -> None:
        self.frame = frame

    def capture_monitor(self, monitor_index: int = 1) -> CapturedFrame:
        return self.frame


class _MockActor:
    def __init__(self) -> None:
        self.actions: list[tuple] = []

    def click_box(self, bbox, monitor, label="") -> tuple[int, int]:
        self.actions.append(("click", bbox, label))
        return (100, 100)

    def type_in_box(self, bbox, monitor, text, press_enter=True, label="") -> tuple[int, int]:
        self.actions.append(("type", text, press_enter, label))
        return (100, 100)

    def press_hotkey(self, keys: list[str]) -> None:
        self.actions.append(("hotkey", tuple(keys)))


class _MockLocalizer:
    def locate_element(self, screenshot: Image.Image, description: str) -> NormalizedBBox:
        return NormalizedBBox(
            norm_x=80 / 640,
            norm_y=120 / 480,
            norm_w=120 / 640,
            norm_h=40 / 480,
            label="Browser Button",
            action_type="click",
        )

    def refine_element(self, annotated_screenshot, original_description, previous_bbox, correction_text):
        return previous_bbox


class _ScriptedOrchestrator(GeminiOrchestrator):
    """Overrides only _decide_next_tool_call with a deterministic multi-step script."""

    def __init__(self, *args, script: list[tuple[str, dict]], **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._script = list(script)

    def _decide_next_tool_call(self, goal, frame, memory_context, history):
        if not self._script:
            return ("complete_goal", {"summary": "Done"})
        return self._script.pop(0)


def main() -> int:
    tmp_dir = Path(tempfile.mkdtemp(prefix="vsion_m4_test_"))
    import config

    orig_ss, orig_tpl = config.SCREENSHOTS_DIR, config.TEMPLATES_DIR
    config.SCREENSHOTS_DIR = tmp_dir / "screenshots"
    config.TEMPLATES_DIR = tmp_dir / "templates"

    try:
        sqlite = SQLiteStore(db_path=tmp_dir / "m4.db")
        chroma = ChromaStore(
            persist_dir=tmp_dir / "chroma",
            text_embedder=_fake_text_embed,
            image_embedder=_fake_image_embed,
        )
        localizer = _MockLocalizer()
        locator = VisionLocator(sqlite_store=sqlite, gemini_localizer=localizer, confidence_threshold=0.85)
        actor = _MockActor()

        monitor = MonitorInfo(index=1, left=0, top=0, width=640, height=480, is_primary=True)
        screen_initial = _make_screen_with_button(80, 120)
        frame1 = CapturedFrame(image=screen_initial, monitor=monitor, captured_at=datetime.now())
        capture = _MockCapture(frame1)

        # 1. Orchestrator runs a brand-new goal -> Tier 2 Gemini Vision Quick Confirm -> Auto-Trains & Runs!
        script = [
            ("click_element", {"target_description": "Blue browser button", "reason": "Open browser"}),
            ("press_hotkey", {"keys": ["ctrl", "t"], "reason": "Open new tab"}),
            ("complete_goal", {"summary": "Opened browser and created a new tab."}),
        ]
        orch = _ScriptedOrchestrator(
            capture_service=capture,
            sqlite_store=sqlite,
            chroma_store=chroma,
            vision_locator=locator,
            gemini_localizer=localizer,
            actor=actor,
            script=script,
        )
        cancel = threading.Event()

        res1 = orch.handle_user_command("Open a browser and new tab", 1, cancel)
        assert res1.status == "awaiting_confirm" and res1.bbox is not None
        print("[PASS] Tier 2 Gemini Vision paused for Quick Confirm on untrained target")

        res2 = orch.handle_user_command("Yes, approve", 1, cancel)
        assert res2.status == "completed"
        assert len(actor.actions) == 2
        assert actor.actions[0][0] == "click"
        assert actor.actions[1] == ("hotkey", ("ctrl", "t"))
        print("[PASS] Quick Confirm auto-trained memory, executed click + hotkey, and completed goal")

        # 2. Verify Tier 1 OpenCV finds the SAME button even after it MOVED on screen (no confirm needed!)
        screens = sqlite.list_screens(include_elements=True)
        assert screens and screens[0].elements
        saved_elem = screens[0].elements[0]
        assert saved_elem.approved and len(saved_elem.templates) == 1

        screen_moved = _make_screen_with_button(390, 280)
        located = locator.locate(screen_moved, "Blue browser button", element_id=saved_elem.id)
        assert located is not None
        assert located.tier == 1 and not located.needs_confirm and located.confidence >= 0.90
        assert abs(located.bbox.norm_x - (390 / 640)) < 0.02
        assert abs(located.bbox.norm_y - (280 / 480)) < 0.02
        print(f"[PASS] Tier 1 OpenCV matched moved button with confidence={located.confidence:.3f} (zero Gemini calls)")

    finally:
        config.SCREENSHOTS_DIR, config.TEMPLATES_DIR = orig_ss, orig_tpl
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("[PASS] Milestone 4 smoke test completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

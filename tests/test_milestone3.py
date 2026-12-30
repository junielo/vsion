"""Smoke tests for VSion Milestone 3 (SQLite + ChromaDB Hybrid Memory & HITL Training Mode)."""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from PIL import Image, ImageDraw

from core.screen_capture import CapturedFrame, MonitorInfo, ScreenCaptureService
from core.training_mode import (
    NormalizedBBox,
    TrainingController,
    TrainingPhase,
    classify_approval_reply,
    is_screen_training_utterance,
)
from memory.chroma_store import ChromaStore
from memory.sqlite_store import SQLiteStore


def _fake_text_embed(text: str) -> list[float]:
    """Deterministic 16-dim bag-of-words style vector for offline testing."""
    vec = [0.0] * 16
    for token in text.lower().split():
        idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % 16
        vec[idx] += 1.0
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm > 0 else [1.0] + [0.0] * 15


def _fake_image_embed(image: Image.Image) -> list[float]:
    """Deterministic 16-dim mean-color vector for offline testing."""
    small = image.convert("RGB").resize((4, 4))
    raw = small.tobytes()
    vec = [
        (raw[i] + raw[i + 1] + raw[i + 2]) / (3.0 * 255.0)
        for i in range(0, len(raw), 3)
    ]
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm > 0 else [1.0] + [0.0] * 15


class _MockVisionLocalizer:
    """Simulates initial slight miss followed by accurate voice-corrected refinement."""

    def __init__(self) -> None:
        self.locate_calls = 0
        self.refine_calls = 0

    def locate_element(self, screenshot: Image.Image, description: str) -> NormalizedBBox:
        self.locate_calls += 1
        return NormalizedBBox(
            norm_x=0.30,
            norm_y=0.10,
            norm_w=0.20,
            norm_h=0.08,
            label="Address Bar (initial)",
            action_type="type",
            is_destructive=False,
        )

    def refine_element(
        self,
        annotated_screenshot: Image.Image,
        original_description: str,
        previous_bbox: NormalizedBBox,
        correction_text: str,
    ) -> NormalizedBBox:
        self.refine_calls += 1
        return NormalizedBBox(
            norm_x=0.22,
            norm_y=0.10,
            norm_w=0.35,
            norm_h=0.06,
            label="Chrome Address Bar",
            action_type="type",
            is_destructive=False,
        )


def main() -> int:
    tmp_dir = Path(tempfile.mkdtemp(prefix="vsion_m3_test_"))
    try:
        sqlite = SQLiteStore(db_path=tmp_dir / "test_memory.db")
        chroma = ChromaStore(
            persist_dir=tmp_dir / "chroma_db",
            text_embedder=_fake_text_embed,
            image_embedder=_fake_image_embed,
        )
        localizer = _MockVisionLocalizer()
        capture = ScreenCaptureService()

        # Override screenshot/template dirs into tmp_dir for clean test isolation
        import config
        orig_ss_dir, orig_tpl_dir = config.SCREENSHOTS_DIR, config.TEMPLATES_DIR
        config.SCREENSHOTS_DIR = tmp_dir / "screenshots"
        config.TEMPLATES_DIR = tmp_dir / "templates"

        try:
            # Build a synthetic desktop screenshot
            img = Image.new("RGB", (800, 600), color=(24, 30, 42))
            draw = ImageDraw.Draw(img)
            draw.rectangle([176, 60, 456, 96], fill=(59, 130, 246))
            monitor = MonitorInfo(index=1, left=0, top=0, width=800, height=600, is_primary=True)
            frame = CapturedFrame(image=img, monitor=monitor, captured_at=datetime.now())

            # 1. Intent helper checks
            assert is_screen_training_utterance("Save this screen as Chrome New Tab")
            assert classify_approval_reply("Yes, save that") == "approve"
            assert classify_approval_reply("No, move it slightly to the left") == "correction"
            assert classify_approval_reply("Cancel") == "cancel"
            print("[PASS] Voice intent classification verified")

            # 2. Full HITL Training Mode flow: Screen -> Locate -> Voice Correction -> Approval
            trainer = TrainingController(sqlite, chroma, localizer, capture)
            trainer.enter_training_mode()

            res_screen = trainer.handle_voice_input("Save this screen as Chrome New Tab", frame)
            assert res_screen.action == "saved_screen" and res_screen.screen_id
            print(f"[PASS] Trained screen saved: {res_screen.screen_id}")

            res_locate = trainer.handle_voice_input("The Chrome address bar at the top", frame)
            assert res_locate.action == "show_approval"
            assert trainer.phase == TrainingPhase.AWAITING_APPROVAL
            assert localizer.locate_calls == 1
            print("[PASS] Initial element localization returned approval box")

            res_corr = trainer.handle_voice_input("No, move it slightly to the left and wider", frame)
            assert res_corr.action == "show_approval"
            assert localizer.refine_calls == 1
            assert abs(res_corr.bbox.norm_x - 0.22) < 1e-6
            print("[PASS] Voice-only correction loop refined bounding box")

            res_save = trainer.handle_voice_input("Yes, save that", frame)
            assert res_save.action == "saved_element" and res_save.element_id
            assert trainer.phase == TrainingPhase.AWAITING_INPUT
            print(f"[PASS] Approved UI element committed: {res_save.element_id}")

            # 3. Verify SQLite relational records + cropped template file
            elem = sqlite.get_ui_element(res_save.element_id)
            assert elem is not None and elem.approved is True and elem.action_type == "type"
            assert len(elem.templates) == 1
            assert elem.templates[0].source == "initial_training"
            assert Path(elem.templates[0].template_path).exists()
            print(f"[PASS] SQLite element & cropped template verified ({elem.templates[0].template_path})")

            # 4. Verify ChromaDB Dual Search (Goal Text + State Image)
            text_hits = chroma.search_goals_by_text("Chrome address bar", top_k=3)
            assert text_hits, "Expected Goal Search (Text) hits"
            img_hits = chroma.search_states_by_image(img, top_k=3)
            assert img_hits and img_hits[0].metadata["screen_id"] == res_screen.screen_id
            print("[PASS] ChromaDB Dual Search (Text + Image) verified")

            # 5. Verify clean cascade deletion
            deleted_files = sqlite.delete_screen(res_screen.screen_id)
            chroma.delete_screen(res_screen.screen_id)
            assert len(deleted_files) == 2  # screenshot + 1 template
            assert sqlite.get_screen(res_screen.screen_id) is None
            assert sqlite.get_ui_element(res_save.element_id) is None
            assert chroma.search_goals_by_text("Chrome", top_k=3) == []
            print("[PASS] Cascade delete verified across SQLite & ChromaDB")

        finally:
            config.SCREENSHOTS_DIR, config.TEMPLATES_DIR = orig_ss_dir, orig_tpl_dir
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print("[PASS] Milestone 3 smoke test completed cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

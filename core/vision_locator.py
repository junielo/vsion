"""3-Tier UI element localization: Tier 1 OpenCV Template Matching -> Tier 2 Gemini Vision."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import config
from core.training_mode import GeminiVisionLocalizer, NormalizedBBox
from memory.sqlite_store import ElementTemplateRecord, SQLiteStore

logger = logging.getLogger("vsion.locator")


@dataclass(frozen=True)
class LocatedTarget:
    """Verified UI target ready for execution or Quick Confirm."""

    bbox: NormalizedBBox
    tier: int  # 1 = OpenCV template match, 2 = Gemini Vision fallback/auto-train
    confidence: float
    needs_confirm: bool
    description: str
    element_id: str | None = None
    is_self_heal: bool = False


class VisionLocator:
    """Implements Zero-Blind-Clicks 3-tier localization."""

    def __init__(
        self,
        sqlite_store: SQLiteStore,
        gemini_localizer: GeminiVisionLocalizer,
        confidence_threshold: float | None = None,
    ) -> None:
        self.sqlite = sqlite_store
        self.gemini = gemini_localizer
        self.confidence_threshold = (
            confidence_threshold
            if confidence_threshold is not None
            else config.OPENCV_CONFIDENCE_THRESHOLD
        )

    @staticmethod
    def _pil_to_bgr(image: Image.Image) -> np.ndarray:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def match_templates_opencv(
        self,
        screenshot: Image.Image,
        templates: list[ElementTemplateRecord],
        label: str = "",
        action_type: str = "click",
        is_destructive: bool = False,
    ) -> tuple[NormalizedBBox, float] | None:
        """Tier 1: Run cv2.matchTemplate (TM_CCOEFF_NORMED) across all saved template crops."""
        if not templates:
            return None

        screen_bgr = self._pil_to_bgr(screenshot)
        screen_h, screen_w = screen_bgr.shape[:2]

        best_score = -1.0
        best_box: NormalizedBBox | None = None

        for tpl in templates:
            tpl_path = Path(tpl.template_path)
            if not tpl_path.exists():
                continue
            tpl_bgr = cv2.imread(str(tpl_path), cv2.IMREAD_COLOR)
            if tpl_bgr is None:
                continue
            th, tw = tpl_bgr.shape[:2]
            if th > screen_h or tw > screen_w or th < 4 or tw < 4:
                continue

            result = cv2.matchTemplate(screen_bgr, tpl_bgr, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            if max_val > best_score:
                best_score = float(max_val)
                x, y = max_loc
                best_box = NormalizedBBox(
                    norm_x=x / float(screen_w),
                    norm_y=y / float(screen_h),
                    norm_w=tw / float(screen_w),
                    norm_h=th / float(screen_h),
                    label=label,
                    action_type=action_type,
                    is_destructive=is_destructive,
                ).clamped()

        if best_box is not None and best_score >= self.confidence_threshold:
            logger.info("Tier 1 OpenCV match succeeded (score=%.3f) for %r", best_score, label)
            return best_box, best_score

        if best_score >= 0.0:
            logger.info(
                "Tier 1 OpenCV best score %.3f < %.2f for %r — falling back to Tier 2 Gemini Vision",
                best_score,
                self.confidence_threshold,
                label,
            )
        return None

    def locate(
        self,
        screenshot: Image.Image,
        description: str,
        element_id: str | None = None,
    ) -> LocatedTarget | None:
        """Resolve a target via Tier 1 OpenCV first, then Tier 2 Gemini Vision."""
        elem = self.sqlite.get_ui_element(element_id) if element_id else None

        # Tier 1: OpenCV Template Matching against saved variants
        if elem is not None and elem.approved and elem.templates:
            matched = self.match_templates_opencv(
                screenshot=screenshot,
                templates=elem.templates,
                label=elem.description,
                action_type=elem.action_type,
                is_destructive=elem.is_destructive,
            )
            if matched is not None:
                bbox, score = matched
                return LocatedTarget(
                    bbox=bbox,
                    tier=1,
                    confidence=score,
                    needs_confirm=elem.is_destructive,
                    description=elem.description,
                    element_id=elem.id,
                    is_self_heal=False,
                )

        # Tier 2: Gemini Vision fallback / on-the-fly auto-training
        query_desc = elem.description if elem is not None else description
        bbox = self.gemini.locate_element(screenshot, query_desc)
        if bbox is None:
            return None

        return LocatedTarget(
            bbox=bbox,
            tier=2,
            confidence=0.80,
            needs_confirm=True,  # Always Quick Confirm before auto-saving & acting
            description=query_desc,
            element_id=elem.id if elem is not None else None,
            is_self_heal=(elem is not None),
        )

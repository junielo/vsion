"""Dual Search + Gemini Thinking Orchestrator with Tool Calling & On-the-Fly Auto-Training."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
import re
import threading
import time
from typing import Callable

from PIL import Image

import config
from core.actor import DesktopActor
from core.screen_capture import CapturedFrame, ScreenCaptureService
from core.training_mode import (
    GeminiVisionLocalizer,
    NormalizedBBox,
    annotate_bbox_on_image,
    classify_approval_reply,
    crop_template_from_image,
)
from core.vision_locator import LocatedTarget, VisionLocator
from memory.chroma_store import ChromaStore
from memory.sqlite_store import SQLiteStore

logger = logging.getLogger("vsion.orchestrator")


@dataclass
class PendingConfirmedAction:
    """An action awaiting Quick Confirm (Tier 2 Gemini Vision auto-train / self-heal or destructive)."""

    action_kind: str  # "click" | "type"
    target: LocatedTarget
    frame: CapturedFrame
    text: str = ""
    press_enter: bool = True
    reason: str = ""


@dataclass(frozen=True)
class OrchestratorResult:
    """Outcome of a single orchestrator run/resume pass for the UI to display."""

    status: str  # "completed" | "awaiting_confirm" | "paused" | "stopped" | "failed"
    message: str
    frame: CapturedFrame | None = None
    bbox: NormalizedBBox | None = None
    step_count: int = 0


@dataclass
class _OrchestratorState:
    goal: str = ""
    monitor_index: int = config.DEFAULT_MONITOR_INDEX
    steps_taken: int = 0
    history: list[str] = field(default_factory=list)
    paused_reason: str | None = None
    pending_action: PendingConfirmedAction | None = None
    cached_goal_hits: list | None = None


_CONTINUE_PATTERN = re.compile(r"\b(continue|resume|proceed|go ahead|done)\b", re.IGNORECASE)


class GeminiOrchestrator:
    """Runs Dual Search + Gemini tool-calling Reason -> Act -> Observe loop with auto-training."""

    def __init__(
        self,
        capture_service: ScreenCaptureService,
        sqlite_store: SQLiteStore,
        chroma_store: ChromaStore,
        vision_locator: VisionLocator,
        gemini_localizer: GeminiVisionLocalizer,
        actor: DesktopActor,
        api_key: str | None = None,
        model: str | None = None,
        max_steps: int | None = None,
        progress_hook: Callable[[str, Image.Image | None], None] | None = None,
    ) -> None:
        self.capture = capture_service
        self.sqlite = sqlite_store
        self.chroma = chroma_store
        self.locator = vision_locator
        self.localizer = gemini_localizer
        self.actor = actor
        self.api_key = api_key if api_key is not None else config.GEMINI_API_KEY
        self.model = model or config.GEMINI_ORCHESTRATOR_MODEL
        self.max_steps = max_steps or config.MAX_EXECUTION_STEPS
        self._progress_hook = progress_hook

        self._client = None
        self._state = _OrchestratorState()

    @property
    def is_awaiting_confirm(self) -> bool:
        return self._state.pending_action is not None

    @property
    def is_paused(self) -> bool:
        return self._state.paused_reason is not None

    def reset(self) -> None:
        self._state = _OrchestratorState()

    def _emit_progress(self, message: str, image: Image.Image | None = None) -> None:
        logger.info("Orchestrator progress: %s", message)
        if self._progress_hook is not None:
            self._progress_hook(message, image)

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
    def _build_tools():
        from google.genai import types

        return [
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="click_element",
                        description=(
                            "Click a visible UI element on the active monitor. "
                            "Provide element_id if it matches a known trained element in memory; "
                            "otherwise leave element_id empty and describe the target clearly so "
                            "Gemini Vision can locate and auto-train it."
                        ),
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "target_description": {
                                    "type": "STRING",
                                    "description": "Clear visual description of the button/icon/link to click.",
                                },
                                "element_id": {
                                    "type": "STRING",
                                    "description": "Optional SQLite element_id from the known elements list.",
                                },
                                "reason": {
                                    "type": "STRING",
                                    "description": "Short explanation of why this click advances the goal.",
                                },
                            },
                            "required": ["target_description"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="type_text",
                        description=(
                            "Click a visible text field / address bar / search box and type text into it."
                        ),
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "target_description": {
                                    "type": "STRING",
                                    "description": "Clear visual description of the text box or address bar.",
                                },
                                "text": {
                                    "type": "STRING",
                                    "description": "Exact text or URL to type.",
                                },
                                "press_enter": {
                                    "type": "BOOLEAN",
                                    "description": "Whether to press Enter after typing (default true).",
                                },
                                "element_id": {
                                    "type": "STRING",
                                    "description": "Optional SQLite element_id from the known elements list.",
                                },
                                "reason": {
                                    "type": "STRING",
                                    "description": "Short explanation of why typing this advances the goal.",
                                },
                            },
                            "required": ["target_description", "text"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="press_hotkey",
                        description=(
                            "Press a Windows keyboard shortcut (e.g. ['ctrl', 't'] for a new browser tab, "
                            "['ctrl', 'l'] to focus the address bar, ['win'] to open Start)."
                        ),
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "keys": {
                                    "type": "ARRAY",
                                    "items": {"type": "STRING"},
                                    "description": "List of keys to press simultaneously, e.g. ['ctrl', 't'].",
                                },
                                "reason": {
                                    "type": "STRING",
                                    "description": "Short explanation of why this shortcut advances the goal.",
                                },
                            },
                            "required": ["keys"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="pause_for_user",
                        description=(
                            "Pause execution when a user-only obstacle appears (login screen, 2FA, CAPTCHA, "
                            "password prompt, or UAC dialog) and ask the user to resolve it and say 'Continue'."
                        ),
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "reason": {
                                    "type": "STRING",
                                    "description": "What the user needs to do before saying 'Continue'.",
                                }
                            },
                            "required": ["reason"],
                        },
                    ),
                    types.FunctionDeclaration(
                        name="complete_goal",
                        description="Call this once the live screenshot confirms the user's goal is already achieved.",
                        parameters={
                            "type": "OBJECT",
                            "properties": {
                                "summary": {
                                    "type": "STRING",
                                    "description": "Brief confirmation of what was accomplished.",
                                }
                            },
                            "required": ["summary"],
                        },
                    ),
                ]
            )
        ]

    def _dual_search_context(self, goal: str, image: Image.Image) -> str:
        """Run cached Goal Search (Text) + parallel State Search (Image) for fast context."""
        lines: list[str] = []

        def _fetch_text():
            try:
                return self.chroma.search_goals_by_text(goal, top_k=5)
            except Exception as exc:
                logger.debug("Goal Search skipped: %s", exc)
                return []

        def _fetch_image():
            try:
                return self.chroma.search_states_by_image(image, top_k=3)
            except Exception as exc:
                logger.debug("State Search skipped: %s", exc)
                return []

        if self._state.cached_goal_hits is None:
            # Step 1: run Goal Search + State Search concurrently
            with ThreadPoolExecutor(max_workers=2) as pool:
                f_text = pool.submit(_fetch_text)
                f_img = pool.submit(_fetch_image)
                text_hits = f_text.result()
                img_hits = f_img.result()
            self._state.cached_goal_hits = text_hits
        else:
            # Steps 2..N: reuse cached Goal Search, only refresh State Search
            text_hits = self._state.cached_goal_hits
            img_hits = _fetch_image()

        if text_hits:
            lines.append("Goal Search (Text) memory hits:")
            for h in text_hits:
                eid = h.metadata.get("element_id") or ""
                sid = h.metadata.get("screen_id") or ""
                lines.append(
                    f"- [{h.metadata.get('record_type')}] screen_id={sid} element_id={eid} "
                    f"(dist={h.distance:.2f}): {h.document}"
                )

        if img_hits:
            lines.append("State Search (Image) matching trained screens:")
            for h in img_hits:
                sid = h.metadata.get("screen_id") or ""
                lines.append(f"- screen_id={sid} (dist={h.distance:.2f}): {h.document}")
                if sid:
                    elems = self.sqlite.list_elements_for_screen(sid, approved_only=True)
                    for el in elems:
                        lines.append(
                            f"    * trained element_id={el.id} ({el.action_type}): {el.description}"
                        )

        return "\n".join(lines) if lines else "No trained screens or UI elements in memory yet."

    def _decide_next_tool_call(
        self,
        goal: str,
        frame: CapturedFrame,
        memory_context: str,
        history: list[str],
    ) -> tuple[str, dict] | None:
        """Ask Gemini thinking model for the next atomic tool call given the live screenshot."""
        from google.genai import types

        client = self._get_client()
        jpeg_bytes = GeminiVisionLocalizer.encode_image_for_gemini(frame.image)
        img_part = types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")

        history_str = "\n".join(f"{i+1}. {h}" for i, h in enumerate(history)) or "(none yet)"
        prompt = (
            "You are VSion, a teachable Windows desktop agent operating in a Reason -> Act -> Observe loop.\n"
            f"USER GOAL: {goal!r}\n"
            f"STEPS TAKEN SO FAR:\n{history_str}\n\n"
            f"RELEVANT MEMORY (SQLite + ChromaDB):\n{memory_context}\n\n"
            "Inspect the live screenshot carefully and call EXACTLY ONE tool:\n"
            "- If the goal is already met on screen, call complete_goal.\n"
            "- If a login, 2FA, CAPTCHA, or security prompt blocks progress, call pause_for_user.\n"
            "- Otherwise call click_element, type_text, or press_hotkey for the single best next step.\n"
            "- Prefer using a known trained element_id when it matches what you need on screen."
        )

        response = client.models.generate_content(
            model=self.model,
            contents=[img_part, prompt],
            config=types.GenerateContentConfig(
                tools=self._build_tools(),
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(mode="ANY")
                ),
                temperature=0.1,
            ),
        )

        # Extract the first function call from the response
        if getattr(response, "function_calls", None):
            fc = response.function_calls[0]
            return fc.name, dict(fc.args or {})

        for cand in getattr(response, "candidates", []) or []:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", []) or []:
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    return fc.name, dict(fc.args or {})
        return None

    def _auto_train_confirmed_target(self, pending: PendingConfirmedAction) -> str:
        """Persist a Quick-Confirmed Tier 2 target into SQLite + ChromaDB (initial or self-healed)."""
        target = pending.target
        frame = pending.frame
        bbox = target.bbox

        tpl_path = crop_template_from_image(frame.image, bbox)

        if target.element_id and target.is_self_heal:
            # Tier 2 Self-Healing: attach new visual variant to existing ui_element
            self.sqlite.add_element_template(
                element_id=target.element_id,
                template_path=tpl_path,
                norm_x=bbox.norm_x,
                norm_y=bbox.norm_y,
                norm_w=bbox.norm_w,
                norm_h=bbox.norm_h,
                source="self_healed",
            )
            logger.info("Self-healed element %s with new template %s", target.element_id, tpl_path)
            return target.element_id

        # Brand new element learned on the fly via Gemini Vision + Tool Calling
        saved_screen_path = self.capture.save_capture(frame)
        screen_name = f"Auto: {bbox.label or target.description}"[:40]
        screen = self.sqlite.create_screen(
            name=screen_name,
            description=f"Auto-learned while executing: {self._state.goal}",
            screenshot_path=saved_screen_path,
            monitor_width=frame.monitor.width,
            monitor_height=frame.monitor.height,
        )
        try:
            self.chroma.upsert_screen(
                screen_id=screen.id,
                name=screen.name,
                description=screen.description,
                image=frame.image,
            )
        except Exception as exc:
            logger.warning("Chroma screen upsert skipped during auto-train: %s", exc)

        action_type = "type" if pending.action_kind == "type" else bbox.action_type
        elem = self.sqlite.create_ui_element(
            screen_id=screen.id,
            description=target.description,
            action_type=action_type,
            is_destructive=bbox.is_destructive,
            approved=True,
        )
        self.sqlite.add_element_template(
            element_id=elem.id,
            template_path=tpl_path,
            norm_x=bbox.norm_x,
            norm_y=bbox.norm_y,
            norm_w=bbox.norm_w,
            norm_h=bbox.norm_h,
            source="initial_training",
        )
        try:
            self.chroma.upsert_ui_element(
                element_id=elem.id,
                screen_id=screen.id,
                description=elem.description,
                action_type=elem.action_type,
            )
        except Exception as exc:
            logger.warning("Chroma element upsert skipped during auto-train: %s", exc)

        logger.info("Auto-trained new element %s (%r) -> %s", elem.id, elem.description, tpl_path)
        return elem.id

    def _execute_action(
        self,
        action_kind: str,
        bbox: NormalizedBBox,
        frame: CapturedFrame,
        text: str = "",
        press_enter: bool = True,
        label: str = "",
    ) -> None:
        if action_kind == "type":
            self.actor.type_in_box(
                bbox=bbox,
                monitor=frame.monitor,
                text=text,
                press_enter=press_enter,
                label=label or f"Type: {text[:20]}",
            )
        else:
            self.actor.click_box(
                bbox=bbox,
                monitor=frame.monitor,
                label=label or "Click",
            )

    def handle_user_command(
        self,
        transcript: str,
        monitor_index: int,
        cancel_event: threading.Event,
    ) -> OrchestratorResult:
        """Entry point for every spoken command (new goal, Quick Confirm reply, or Resume)."""
        text = transcript.strip()
        if not text:
            return OrchestratorResult(status="stopped", message="No speech detected.")

        # 1. Handle Quick Confirm / Voice Correction if an action is awaiting approval
        if self._state.pending_action is not None:
            return self._handle_confirm_reply(text, cancel_event)

        # 2. Handle Obstacle Resume ("Continue")
        if self._state.paused_reason is not None and _CONTINUE_PATTERN.search(text):
            self._state.paused_reason = None
            self._emit_progress(f"Resuming goal: {self._state.goal}")
            return self._run_loop(cancel_event)

        # 3. Start a fresh goal
        self._state = _OrchestratorState(
            goal=text,
            monitor_index=monitor_index,
        )
        return self._run_loop(cancel_event)

    def _handle_confirm_reply(
        self,
        reply: str,
        cancel_event: threading.Event,
    ) -> OrchestratorResult:
        pending = self._state.pending_action
        assert pending is not None

        intent = classify_approval_reply(reply)
        if intent == "cancel":
            self.reset()
            return OrchestratorResult(status="stopped", message="Action cancelled.")

        if intent == "approve":
            # Auto-train (or self-heal) into SQLite + ChromaDB, execute, then resume loop!
            self._auto_train_confirmed_target(pending)
            if cancel_event.is_set():
                self.reset()
                return OrchestratorResult(status="stopped", message="Stopped before execution.")

            self._execute_action(
                action_kind=pending.action_kind,
                bbox=pending.target.bbox,
                frame=pending.frame,
                text=pending.text,
                press_enter=pending.press_enter,
                label=pending.target.bbox.label or pending.target.description,
            )
            step_desc = (
                f"{pending.action_kind} '{pending.target.description}'"
                + (f" with text {pending.text!r}" if pending.action_kind == "type" else "")
                + " (confirmed & saved to memory)"
            )
            self._state.history.append(step_desc)
            self._state.steps_taken += 1
            self._state.pending_action = None
            self._emit_progress(f"✓ Executed & learned: {pending.target.description}")

            # Small settle pause so the UI updates before the next observation frame
            time.sleep(0.55)
            return self._run_loop(cancel_event)

        # Voice correction: redraw previous purple box and ask Gemini Vision to refine it
        annotated = annotate_bbox_on_image(pending.frame.image, pending.target.bbox)
        corrected = self.localizer.refine_element(
            annotated_screenshot=annotated,
            original_description=pending.target.description,
            previous_bbox=pending.target.bbox,
            correction_text=reply,
        )
        if corrected is None:
            return OrchestratorResult(
                status="awaiting_confirm",
                message="Couldn't find the corrected target. Try describing it again or say 'Cancel'.",
                frame=pending.frame,
                bbox=pending.target.bbox,
                step_count=self._state.steps_taken,
            )

        pending.target = LocatedTarget(
            bbox=corrected,
            tier=2,
            confidence=0.85,
            needs_confirm=True,
            description=pending.target.description,
            element_id=pending.target.element_id,
            is_self_heal=pending.target.is_self_heal,
        )
        return OrchestratorResult(
            status="awaiting_confirm",
            message=(
                f"Updated highlight for '{corrected.label or pending.target.description}'. "
                "Say 'Yes' (or click ✓ Approve & Run) to save & execute, or correct again."
            ),
            frame=pending.frame,
            bbox=corrected,
            step_count=self._state.steps_taken,
        )

    def _run_loop(self, cancel_event: threading.Event) -> OrchestratorResult:
        """Reason -> Act -> Observe loop capped at max_steps."""
        last_frame: CapturedFrame | None = None

        while self._state.steps_taken < self.max_steps:
            if cancel_event.is_set():
                self.reset()
                return OrchestratorResult(status="stopped", message="Stopped by user.")

            frame = self.capture.capture_monitor(self._state.monitor_index)
            last_frame = frame
            memory_ctx = self._dual_search_context(self._state.goal, frame.image)

            decision = self._decide_next_tool_call(
                goal=self._state.goal,
                frame=frame,
                memory_context=memory_ctx,
                history=self._state.history,
            )
            if cancel_event.is_set():
                self.reset()
                return OrchestratorResult(status="stopped", message="Stopped by user.")

            if decision is None:
                self.reset()
                return OrchestratorResult(
                    status="failed",
                    message="Model did not return a tool action.",
                    frame=frame,
                    step_count=self._state.steps_taken,
                )

            tool_name, args = decision
            logger.info("Step %d tool call: %s(%s)", self._state.steps_taken + 1, tool_name, args)

            if tool_name == "complete_goal":
                summary = str(args.get("summary") or "Goal completed.")
                steps = self._state.steps_taken
                self.reset()
                return OrchestratorResult(
                    status="completed",
                    message=summary,
                    frame=frame,
                    step_count=steps,
                )

            if tool_name == "pause_for_user":
                reason = str(args.get("reason") or "User action required.")
                self._state.paused_reason = reason
                return OrchestratorResult(
                    status="paused",
                    message=f"Paused — {reason}\nResolve this on screen, then say 'Continue'.",
                    frame=frame,
                    step_count=self._state.steps_taken,
                )

            if tool_name == "press_hotkey":
                keys = list(args.get("keys") or [])
                reason = str(args.get("reason") or "")
                self.actor.press_hotkey(keys)
                desc = f"Pressed {'+'.join(keys)}" + (f" ({reason})" if reason else "")
                self._state.history.append(desc)
                self._state.steps_taken += 1
                self._emit_progress(desc)
                time.sleep(0.45)
                continue

            if tool_name in ("click_element", "type_text"):
                action_kind = "type" if tool_name == "type_text" else "click"
                target_desc = str(args.get("target_description") or "").strip()
                elem_id = str(args.get("element_id") or "").strip() or None
                text_val = str(args.get("text") or "")
                press_enter = bool(args.get("press_enter", True))
                reason = str(args.get("reason") or "")

                # If Gemini omitted element_id, check top semantic memory hits for a Tier 1 OpenCV match first
                if elem_id is None and self._state.cached_goal_hits:
                    desc_tokens = set(target_desc.lower().split())
                    for hit in self._state.cached_goal_hits:
                        cand_id = str(hit.metadata.get("element_id") or "").strip()
                        if cand_id and (desc_tokens & set(hit.document.lower().split())):
                            elem_id = cand_id
                            break

                located = self.locator.locate(
                    screenshot=frame.image,
                    description=target_desc,
                    element_id=elem_id,
                )
                if located is None:
                    self.reset()
                    return OrchestratorResult(
                        status="failed",
                        message=f"Couldn't locate '{target_desc}' on screen.",
                        frame=frame,
                        step_count=self._state.steps_taken,
                    )

                if located.needs_confirm:
                    self._state.pending_action = PendingConfirmedAction(
                        action_kind=action_kind,
                        target=located,
                        frame=frame,
                        text=text_val,
                        press_enter=press_enter,
                        reason=reason,
                    )
                    verb = f"type {text_val!r} into" if action_kind == "type" else "click"
                    tag = "Self-heal" if located.is_self_heal else "New target"
                    return OrchestratorResult(
                        status="awaiting_confirm",
                        message=(
                            f"[{tag} • Tier 2 Gemini Vision] I want to {verb} '{located.bbox.label or target_desc}'.\n"
                            "Say 'Yes' (or click ✓ Approve & Run) to save it to memory & execute, "
                            "or correct the purple highlight by voice."
                        ),
                        frame=frame,
                        bbox=located.bbox,
                        step_count=self._state.steps_taken,
                    )

                # Tier 1 OpenCV verified match -> execute immediately with pre-action flash
                self._execute_action(
                    action_kind=action_kind,
                    bbox=located.bbox,
                    frame=frame,
                    text=text_val,
                    press_enter=press_enter,
                    label=f"OpenCV ✓ {located.description[:24]}",
                )
                desc = f"⚡ Tier 1 OpenCV (score={located.confidence:.2f}) {action_kind} '{located.description}'" + (
                    f" ({text_val!r})" if action_kind == "type" else ""
                )
                self._state.history.append(desc)
                self._state.steps_taken += 1
                self._emit_progress(desc)
                time.sleep(0.5)
                continue

        steps = self._state.steps_taken
        self.reset()
        return OrchestratorResult(
            status="stopped",
            message=f"Stopped after reaching the {self.max_steps}-step safety cap.",
            frame=last_frame,
            step_count=steps,
        )

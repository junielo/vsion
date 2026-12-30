# Windows Screen "Eye" — Project Blueprint

## 1. Introduction

This document is our living blueprint for building a custom, Windows-based screen-aware assistant—an **"eye" for your Windows screen**—inspired by **OpenAI's Skydive**.

Like Skydive, the core idea is to give a program real-time visibility into your desktop so it can act as a live copilot. Depending on how we design it, this system combines fast Windows screen capture and **OpenCV** (for template matching, visual overlays, and element verification) with multimodal AI models, semantic memory, and desktop automation.

As we finalize decisions about the features, tech stack, and architecture, we will update this document to capture the complete solution.

## 2. Discovery Questions: What & How to Build This

* **Question 1 (Core Purpose, Trigger & Execution Loop):** ✅ *Finalized — see Section 3.1.*
* **Question 2 (Tech Stack, Knowledge Base Storage & Voice Input):** ✅ *Finalized — see Section 3.2.*
* **Question 3 (Visual Grounding & Highlight-to-Approve Mechanics):** ✅ *Finalized — see Section 3.3.*
* **Question 4 (Desktop UI Overlay & Training Data Viewer):** ✅ *Finalized — see Section 3.4.*
* **Question 5 (Safety Guardrails, Error Handling & Screen Scope):** ✅ *Finalized — see Section 3.5.*
* **Action Verification & Self-Healing:** ✅ *Finalized — see Section 3.6.*
* **Next Step:** Begin coding Milestone 1 from Section 4.

## 3. Architecture & Solution

### 3.1 Core Concept & Execution Pipeline (Finalized)

* **Agent Type:** A **Teachable, Voice-Controlled Desktop Agent (Observer + Actor)** built as a RAG-backed GUI agent with **Human-in-the-Loop (HITL) training**.
* **Trigger Mechanism (Voice-First, On-Demand):**
  * No continuous video recording.
  * Flow: **Hit Record** (speak command, e.g., *"Open localhost"*) → **Click Send** → **Pipeline Runs**.
  * The app captures **one static screenshot per decision cycle** (on Send, and a fresh screenshot after each action to verify the result).

#### Runtime Execution Loop (Dual Search + Thinking Model)

1. **Voice Capture & Transcription:** The user's spoken command is transcribed into text.
2. **Dual Search (Text + Image Semantic Search & Reranking):**
   * **Goal Search (Text):** The transcribed command is embedded and matched via semantic search against the trained knowledge base (saved screenshots + descriptions). A **Gemini decision model** reranks the retrieved candidates to identify the target reference (e.g., the `localhost` page).
   * **State Search (Image):** A single live screenshot of the Windows screen is captured, embedded (multimodal embedding), and matched/reranked against trained data to identify the current screen state and its known UI elements.
3. **State Verification & Dynamic Orchestration:**
   * A fast multimodal **Gemini thinking model** inspects the live screenshot against the target reference to verify whether the goal is already met (e.g., *"Is the screen already on `localhost`?"*).
   * If not, the model operates in a **Reason → Act → Observe** loop, dynamically deciding the next step using reusable, atomic UI targets (e.g., `click`, `type_text`, `verify_screen`, or `enter_training_mode`) rather than rigid hardcoded macros.
4. **Guardrails:**
   * **Zero Blind Clicks:** The agent never clicks static coordinates without live visual verification (see Section 3.6).
   * **Step Cap:** Automatically stops after $N$ actions (e.g., 5–8 steps) if the goal is not verified, preventing infinite loops.
   * **Action Safety:** High-impact actions (e.g., Submit, Send, Delete) require confirmation before execution.

#### Human-in-the-Loop (HITL) Training Phase

Triggered automatically whenever the agent lacks a trained reference for a target screen or UI element:

1. **Screen / State Training:** The user navigates to the target screen (e.g., `localhost`) and speaks a brief description. The app captures the screenshot, transcribes the description, generates embeddings, and saves them to the knowledge base.
2. **UI Element Training & Approval:** For interactive elements (buttons, textboxes, checkboxes, etc.), the user shows the screen and describes what/where to click or type. The agent **highlights the detected target area on screen** and asks for approval. The target is **only saved once the user approves**, after which the user can re-run the voice command.

### 3.2 Tech Stack, Storage & Voice Input (Finalized)

* **Programming Language:** **Python** (for OpenCV, Windows screen capture/automation, and Gemini SDK integration).
* **Knowledge Base Storage (Local Hybrid Architecture):**
  * **ChromaDB:** Dedicated local vector store for **Dual Search** (separate collections for text description embeddings and multimodal screenshot embeddings).
  * **SQLite:** Local relational source of truth storing structured screen records, child UI elements (bounding-box coordinates, cropped template image paths, visual variants, action types), and user approval status, linked to ChromaDB via `screen_id` / `element_id`.
  * **Local File System:** Stores raw screenshots and cropped UI element templates referenced by SQLite.
* **Voice-to-Text (STT):** **Gemini Transcribe 1** via the Gemini API (keeps everything under one API key with strong accuracy on technical terms like *"localhost"*).

### 3.3 Visual Grounding & Highlight-to-Approve Mechanics (Finalized)

* **Element Localization (Option A — Vision Model Bounding Box):**
  * During Training Mode, the app sends the current screenshot along with the user's transcribed description to the Gemini vision model.
  * Gemini returns the normalized bounding box (`[x, y, width, height]`) of the target UI element.
  * The app converts these coordinates to screen pixels and renders a transparent highlight box directly over that region on the Windows desktop.
* **Voice-Only Correction Loop (100% Voice-Controlled):**
  * If the highlight box misses the intended button or textbox, the user simply **re-describes it by voice** (e.g., *"No, move it slightly to the left"* or *"The blue button below that"*).
  * The app sends the annotated screenshot (showing the previous highlight box) plus the new voice correction back to Gemini so it can visually see its miss and output a corrected bounding box.
  * Once the user gives verbal approval (e.g., *"Yes, save that"*), the bounding box, cropped template image, and description are committed to SQLite and ChromaDB.

### 3.4 Desktop UI Overlay & Training Data Viewer (Finalized)

* **Skydive-Style Floating Bar (Always-On-Top):**
  * A compact, freely draggable floating widget that stays out of the way of active apps.
  * Automatically hidden or excluded from Windows screen capture (`SetWindowDisplayAffinity` / temporary hide) so the agent never sees its own UI.
  * **Controls & Status:** `Record`, `Send`, `Stop` (instant kill switch), compact live status indicator (*Idle / Listening / Thinking / Training / Paused*), a monitor selector, and a small **Memory** icon.
* **Hidden Memory Manager (On-Demand):**
  * Stays completely hidden during normal use and only opens when the user clicks the **Memory** icon on the floating bar.
  * Displays a visual gallery of saved screenshots with their approved bounding boxes overlaid, alongside their transcribed descriptions.
  * Supports one-click **Delete** (cleanly removing the image, SQLite record, and ChromaDB embeddings) and **Re-train** for stale UI elements or privacy cleanup.

### 3.5 Safety Guardrails, Error Handling & Screen Scope (Finalized)

* **Monitor Selection & Coordinate Mapping:**
  * The user can select **one active target monitor** from the floating bar (e.g., Monitor 1, Monitor 2).
  * All bounding boxes returned by Gemini and saved in SQLite are stored in **normalized screenshot coordinates** ($[0.0, 1.0]$) relative to that captured monitor's image.
  * At execution time, the app maps screenshot coordinates to global Windows desktop coordinates using the selected monitor's `(left, top, width, height)` offset so clicks always land accurately regardless of multi-monitor layout.
* **User-Obstacle Pause & Voice Resume:**
  * If the thinking model encounters an obstacle that only the user can resolve (e.g., a login screen, 2FA prompt, CAPTCHA, or unexpected security dialog), it immediately pauses the execution loop and sets the floating bar status to *Paused — User Action Needed*.
  * Once the user resolves the obstacle, they simply say **"Continue"** (Record → Send), and the agent takes a fresh screenshot and resumes the original goal.
* **Global Emergency Kill Switch:**
  * In addition to the **Stop** button on the floating bar, a **global emergency hotkey** (e.g., `Ctrl + Shift + X`) immediately aborts any active click/typing loop, cancels pending API actions, and resets the agent to *Idle*.

### 3.6 Action Verification, Flash Highlight & 3-Tier Self-Healing (Finalized)

To enforce a strict **zero blind clicks** policy while minimizing manual re-training when UI elements change (e.g., app updates, dark/light mode switches, or moved windows), every click or paste/type action follows a 3-tier localization pipeline:

1. **Tier 1 — OpenCV Template Matching (Fast & Free):**
   * OpenCV runs `cv2.matchTemplate` (`cv2.TM_CCOEFF_NORMED`) against the live screenshot using all saved cropped templates for that UI element.
   * If a match meets the confidence threshold (default $\ge 0.85$), OpenCV returns the exact live bounding box `(x, y, w, h)`.
2. **Tier 2 — Gemini Vision Fallback with Quick Confirm (Self-Healing):**
   * If OpenCV cannot find a confident match, the app sends the live screenshot + the saved element's description (and previous crop as reference) to Gemini Vision to locate the updated bounding box.
   * **Quick Confirm Gate:** The app draws the highlight border over the newly found location and prompts the user to confirm. Once the user approves by voice (e.g., *"Yes"*), the agent executes the action **and** saves the newly cropped region to SQLite as an additional visual variant—so Tier 1 OpenCV handles it instantly next time.
3. **Tier 3 — Human Training Phase (Last Resort):**
   * Triggered only if Gemini Vision confirms the element is not visible on screen, or if the user rejects the Tier 2 highlight.
4. **Pre-Action Flash Highlight (Click-Through Overlay):**
   * Before Python executes any click or paste/type, a transparent, **click-through** Windows overlay flashes a colored border around the verified bounding box for **~150–250ms** (visible to the human eye) and disappears immediately after the action completes.

---

## 4. MVP Build Plan, Folder Structure & Database Schema

### 4.1 Python Project Folder Structure

```text
windows_screen_eye/
├── main.py                      # App entry point (starts UI, hotkeys, and agent loop)
├── config.py                    # API keys, OpenCV confidence threshold, step cap, hotkey config
├── requirements.txt             # Dependencies (google-genai, opencv-python, mss, chromadb, PySide6, etc.)
├── ui/
│   ├── floating_bar.py          # Skydive-style always-on-top floating widget (Record/Send/Stop/Monitor)
│   ├── highlight_overlay.py     # Transparent click-through Windows overlay for flash & approval boxes
│   └── memory_manager.py        # Hidden on-demand gallery viewer (inspect, delete, re-train)
├── core/
│   ├── screen_capture.py        # Monitor enumeration & single-frame capture via mss
│   ├── audio_recorder.py        # Microphone recording (Record -> Send) + Gemini Transcribe 1 client
│   ├── vision_locator.py        # Tier 1 OpenCV template matching + Tier 2 Gemini Vision fallback
│   ├── actor.py                 # PyAutoGUI click/type/paste with monitor offset + flash highlight
│   ├── orchestrator.py          # Dual Search, reranker, Gemini thinking model loop & obstacle pause
│   └── training_mode.py         # HITL screen & UI element training + voice-only correction loop
├── memory/
│   ├── sqlite_store.py          # SQLite CRUD for screens, UI elements, and template variants
│   └── chroma_store.py          # ChromaDB collections for Dual Search (text + image embeddings)
└── data/                        # Local runtime data (gitignored)
    ├── agent_memory.db          # SQLite database file
    ├── chroma_db/               # ChromaDB persistent index
    ├── screenshots/             # Full-screen reference images
    └── templates/               # Cropped UI element images (including self-healed variants)
```

### 4.2 Database Schema (SQLite + ChromaDB Hybrid)

#### SQLite Tables (`data/agent_memory.db`)

* **`screens`**: Stores high-level trained screen states (e.g., `localhost`, `Windows Desktop`, `Chrome New Tab`).
  * `id` (TEXT, PK — UUID)
  * `name` (TEXT — short label)
  * `description` (TEXT — user's transcribed description)
  * `screenshot_path` (TEXT — path in `data/screenshots/`)
  * `monitor_width` (INTEGER), `monitor_height` (INTEGER)
  * `created_at` (TIMESTAMP)
* **`ui_elements`**: Stores logical interactive targets belonging to a screen (e.g., `Chrome Address Bar`, `Browser Icon`).
  * `id` (TEXT, PK — UUID)
  * `screen_id` (TEXT, FK → `screens.id`)
  * `description` (TEXT — user's transcribed description of what/where to click or type)
  * `action_type` (TEXT — `click`, `type`, `paste`, `checkbox`)
  * `is_destructive` (BOOLEAN — flags high-impact actions like Submit/Delete)
  * `approved` (BOOLEAN — must be `TRUE` before runtime use)
  * `created_at` (TIMESTAMP)
* **`element_templates`**: Stores one or more cropped visual variants per `ui_element` (supports Tier 2 Self-Healing).
  * `id` (TEXT, PK — UUID)
  * `element_id` (TEXT, FK → `ui_elements.id`)
  * `template_path` (TEXT — path to cropped image in `data/templates/`)
  * `norm_x`, `norm_y`, `norm_w`, `norm_h` (REAL — normalized $[0.0, 1.0]$ bounding box)
  * `source` (TEXT — `initial_training` or `self_healed`)
  * `created_at` (TIMESTAMP)

#### ChromaDB Collections (`data/chroma_db/`)

* **`screen_text_embeddings`**: Stores text embeddings of `screens.description` and `ui_elements.description` (metadata: `screen_id`, `element_id`, `record_type`). Used for **Goal Search (Text)**.
* **`screen_image_embeddings`**: Stores multimodal image embeddings of `screens.screenshot_path` (metadata: `screen_id`). Used for **State Search (Image)**.

### 4.3 Phased MVP Build Plan

* **Milestone 1 — Desktop Shell & Screen Capture:**
  * Build the draggable **Skydive-style floating bar** (`PySide6` or `Tkinter` + `SetWindowDisplayAffinity` so it's invisible to screenshots).
  * Implement monitor selection, single-frame capture (`mss`), and the global emergency kill-switch hotkey (`Ctrl + Shift + X`).
* **Milestone 2 — Voice Input & Click-Through Highlight Overlay:**
  * Wire up **Record → Send** audio capture and **Gemini Transcribe 1**.
  * Build the transparent, click-through Windows overlay (`highlight_overlay.py`) and verify the ~200ms pre-action flash border and approval highlight box.
* **Milestone 3 — Local Hybrid Memory & HITL Training Mode:**
  * Implement `sqlite_store.py` and `chroma_store.py`.
  * Build the **Training Phase** (screen capture + description + Gemini bounding box + voice-only correction loop + approval save).
* **Milestone 4 — 3-Tier Locator & Dynamic Orchestrator:**
  * Build `vision_locator.py` (Tier 1 OpenCV template matching → Tier 2 Gemini Vision + Quick Confirm → Tier 3 Training fallback).
  * Build `orchestrator.py` (Dual Search + reranker + Gemini thinking model loop + obstacle pause/voice *"Continue"*).
* **Milestone 5 — Memory Manager & End-to-End Test (`"Open localhost"`):**
  * Build the hidden **Memory Manager** gallery (view screenshots with bounding boxes, delete, re-train).
  * Run the full end-to-end `"Open localhost"` scenario from a blank database (training → execution → moved-window OpenCV test → self-healing Quick Confirm test).
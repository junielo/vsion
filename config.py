"""Central configuration for VSion (Windows Screen 'Eye')."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# Project directories
BASE_DIR: Path = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR: Path = BASE_DIR / "data"
SCREENSHOTS_DIR: Path = DATA_DIR / "screenshots"
TEMPLATES_DIR: Path = DATA_DIR / "templates"
CHROMA_DB_DIR: Path = DATA_DIR / "chroma_db"
SQLITE_DB_PATH: Path = DATA_DIR / "agent_memory.db"
SETTINGS_PATH: Path = BASE_DIR / "settings.json"

# Gemini API & Models
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_STT_MODEL: str = os.getenv("VSION_STT_MODEL", "gemini-transcribe-1")
GEMINI_ORCHESTRATOR_MODEL: str = os.getenv("VSION_ORCHESTRATOR_MODEL", "gemini-3.8-flash")
GEMINI_VISION_MODEL: str = os.getenv("VSION_VISION_MODEL", "gemini-3.5-flash-lite")
GEMINI_TEXT_EMBEDDING_MODEL: str = os.getenv("VSION_TEXT_EMBEDDING_MODEL", "gemini-embedding-001")
GEMINI_IMAGE_EMBEDDING_MODEL: str = os.getenv("VSION_IMAGE_EMBEDDING_MODEL", "gemini-embedding-2-preview")

# Action Verification & Guardrails
OPENCV_CONFIDENCE_THRESHOLD: float = float(os.getenv("VSION_OPENCV_CONFIDENCE", "0.85"))
MAX_EXECUTION_STEPS: int = int(os.getenv("VSION_MAX_STEPS", "8"))
FLASH_HIGHLIGHT_DURATION_MS: int = int(os.getenv("VSION_FLASH_DURATION_MS", "200"))

# Global Emergency Kill-Switch Hotkey
KILL_SWITCH_HOTKEY_LABEL: str = os.getenv("VSION_KILL_HOTKEY", "Ctrl+Shift+X")

# UI Settings
APP_NAME: str = "VSion"
DEFAULT_MONITOR_INDEX: int = 1


def ensure_data_dirs() -> None:
    """Create local runtime data directories if they do not exist."""
    for directory in (DATA_DIR, SCREENSHOTS_DIR, TEMPLATES_DIR, CHROMA_DB_DIR):
        directory.mkdir(parents=True, exist_ok=True)

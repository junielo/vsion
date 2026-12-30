"""Persistent local user settings stored in settings.json."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path

import config

logger = logging.getLogger("vsion.settings")


@dataclass
class UserSettings:
    """Saved hardware selections so monitor and mic persist across launches."""

    selected_monitor_index: int = config.DEFAULT_MONITOR_INDEX
    selected_mic_index: int | None = None
    selected_mic_name: str | None = None


class SettingsStore:
    """Loads and saves UserSettings to settings.json."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or config.SETTINGS_PATH

    def load(self) -> UserSettings:
        """Load settings from disk, creating settings.json with defaults if missing."""
        if not self.path.exists():
            defaults = UserSettings()
            self.save(defaults)
            return defaults

        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return UserSettings(
                selected_monitor_index=int(
                    raw.get("selected_monitor_index", config.DEFAULT_MONITOR_INDEX)
                ),
                selected_mic_index=(
                    int(raw["selected_mic_index"])
                    if raw.get("selected_mic_index") is not None
                    else None
                ),
                selected_mic_name=raw.get("selected_mic_name"),
            )
        except Exception as exc:
            logger.warning("Could not parse %s (%s); using defaults.", self.path, exc)
            return UserSettings()

    def save(self, settings: UserSettings) -> None:
        """Write settings cleanly to settings.json."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(asdict(settings), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("Failed to save settings to %s: %s", self.path, exc)

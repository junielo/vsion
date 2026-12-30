"""SQLite relational source of truth for VSion screens, UI elements, and templates."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import uuid

import config

VALID_ACTION_TYPES = frozenset({"click", "type", "paste", "checkbox"})
VALID_TEMPLATE_SOURCES = frozenset({"initial_training", "self_healed"})


@dataclass(frozen=True)
class ElementTemplateRecord:
    id: str
    element_id: str
    template_path: str
    norm_x: float
    norm_y: float
    norm_w: float
    norm_h: float
    source: str
    created_at: str


@dataclass(frozen=True)
class UIElementRecord:
    id: str
    screen_id: str
    description: str
    action_type: str
    is_destructive: bool
    approved: bool
    created_at: str
    templates: list[ElementTemplateRecord] = field(default_factory=list)


@dataclass(frozen=True)
class ScreenRecord:
    id: str
    name: str
    description: str
    screenshot_path: str
    monitor_width: int
    monitor_height: int
    created_at: str
    elements: list[UIElementRecord] = field(default_factory=list)


class SQLiteStore:
    """Manages screens, ui_elements, and element_templates tables in data/agent_memory.db."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else config.SQLITE_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS screens (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    screenshot_path TEXT NOT NULL,
                    monitor_width INTEGER NOT NULL,
                    monitor_height INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS ui_elements (
                    id TEXT PRIMARY KEY,
                    screen_id TEXT NOT NULL,
                    description TEXT NOT NULL,
                    action_type TEXT NOT NULL DEFAULT 'click',
                    is_destructive INTEGER NOT NULL DEFAULT 0,
                    approved INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (screen_id) REFERENCES screens(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS element_templates (
                    id TEXT PRIMARY KEY,
                    element_id TEXT NOT NULL,
                    template_path TEXT NOT NULL,
                    norm_x REAL NOT NULL,
                    norm_y REAL NOT NULL,
                    norm_w REAL NOT NULL,
                    norm_h REAL NOT NULL,
                    source TEXT NOT NULL DEFAULT 'initial_training',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (element_id) REFERENCES ui_elements(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_ui_elements_screen_id
                    ON ui_elements(screen_id);
                CREATE INDEX IF NOT EXISTS idx_element_templates_element_id
                    ON element_templates(element_id);
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    # --- Screens CRUD ---

    def create_screen(
        self,
        name: str,
        description: str,
        screenshot_path: str | Path,
        monitor_width: int,
        monitor_height: int,
        screen_id: str | None = None,
    ) -> ScreenRecord:
        sid = screen_id or str(uuid.uuid4())
        created_at = self._now_iso()
        path_str = str(screenshot_path)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO screens (
                    id, name, description, screenshot_path,
                    monitor_width, monitor_height, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (sid, name.strip(), description.strip(), path_str, int(monitor_width), int(monitor_height), created_at),
            )
        return ScreenRecord(
            id=sid,
            name=name.strip(),
            description=description.strip(),
            screenshot_path=path_str,
            monitor_width=int(monitor_width),
            monitor_height=int(monitor_height),
            created_at=created_at,
        )

    def get_screen(self, screen_id: str, include_elements: bool = False) -> ScreenRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM screens WHERE id = ?", (screen_id,)).fetchone()
        if row is None:
            return None
        elements = self.list_elements_for_screen(screen_id) if include_elements else []
        return ScreenRecord(
            id=row["id"],
            name=row["name"],
            description=row["description"],
            screenshot_path=row["screenshot_path"],
            monitor_width=int(row["monitor_width"]),
            monitor_height=int(row["monitor_height"]),
            created_at=row["created_at"],
            elements=elements,
        )

    def list_screens(self, include_elements: bool = False) -> list[ScreenRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM screens ORDER BY created_at DESC").fetchall()
        screens: list[ScreenRecord] = []
        for row in rows:
            elements = self.list_elements_for_screen(row["id"]) if include_elements else []
            screens.append(
                ScreenRecord(
                    id=row["id"],
                    name=row["name"],
                    description=row["description"],
                    screenshot_path=row["screenshot_path"],
                    monitor_width=int(row["monitor_width"]),
                    monitor_height=int(row["monitor_height"]),
                    created_at=row["created_at"],
                    elements=elements,
                )
            )
        return screens

    def delete_screen(self, screen_id: str) -> list[str]:
        """Delete a screen and cascade-delete its elements/templates. Returns file paths to clean up."""
        screen = self.get_screen(screen_id, include_elements=True)
        if screen is None:
            return []
        file_paths = [screen.screenshot_path]
        for elem in screen.elements:
            for tpl in elem.templates:
                file_paths.append(tpl.template_path)
        with self._connect() as conn:
            conn.execute("DELETE FROM screens WHERE id = ?", (screen_id,))
        return file_paths

    # --- UI Elements CRUD ---

    def create_ui_element(
        self,
        screen_id: str,
        description: str,
        action_type: str = "click",
        is_destructive: bool = False,
        approved: bool = False,
        element_id: str | None = None,
    ) -> UIElementRecord:
        act = action_type.strip().lower()
        if act not in VALID_ACTION_TYPES:
            act = "click"
        eid = element_id or str(uuid.uuid4())
        created_at = self._now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ui_elements (
                    id, screen_id, description, action_type,
                    is_destructive, approved, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, screen_id, description.strip(), act, int(bool(is_destructive)), int(bool(approved)), created_at),
            )
        return UIElementRecord(
            id=eid,
            screen_id=screen_id,
            description=description.strip(),
            action_type=act,
            is_destructive=bool(is_destructive),
            approved=bool(approved),
            created_at=created_at,
        )

    def get_ui_element(self, element_id: str) -> UIElementRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM ui_elements WHERE id = ?", (element_id,)).fetchone()
        if row is None:
            return None
        return UIElementRecord(
            id=row["id"],
            screen_id=row["screen_id"],
            description=row["description"],
            action_type=row["action_type"],
            is_destructive=bool(row["is_destructive"]),
            approved=bool(row["approved"]),
            created_at=row["created_at"],
            templates=self.list_templates_for_element(row["id"]),
        )

    def list_elements_for_screen(
        self,
        screen_id: str,
        approved_only: bool = False,
    ) -> list[UIElementRecord]:
        sql = "SELECT * FROM ui_elements WHERE screen_id = ?"
        if approved_only:
            sql += " AND approved = 1"
        sql += " ORDER BY created_at ASC"
        with self._connect() as conn:
            rows = conn.execute(sql, (screen_id,)).fetchall()
        return [
            UIElementRecord(
                id=row["id"],
                screen_id=row["screen_id"],
                description=row["description"],
                action_type=row["action_type"],
                is_destructive=bool(row["is_destructive"]),
                approved=bool(row["approved"]),
                created_at=row["created_at"],
                templates=self.list_templates_for_element(row["id"]),
            )
            for row in rows
        ]

    def set_element_approved(self, element_id: str, approved: bool = True) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE ui_elements SET approved = ? WHERE id = ?",
                (int(bool(approved)), element_id),
            )

    def delete_ui_element(self, element_id: str) -> list[str]:
        """Delete a UI element and its templates. Returns template file paths to clean up."""
        elem = self.get_ui_element(element_id)
        if elem is None:
            return []
        file_paths = [tpl.template_path for tpl in elem.templates]
        with self._connect() as conn:
            conn.execute("DELETE FROM ui_elements WHERE id = ?", (element_id,))
        return file_paths

    # --- Element Templates CRUD ---

    def add_element_template(
        self,
        element_id: str,
        template_path: str | Path,
        norm_x: float,
        norm_y: float,
        norm_w: float,
        norm_h: float,
        source: str = "initial_training",
        template_id: str | None = None,
    ) -> ElementTemplateRecord:
        src = source if source in VALID_TEMPLATE_SOURCES else "initial_training"
        tid = template_id or str(uuid.uuid4())
        created_at = self._now_iso()
        path_str = str(template_path)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO element_templates (
                    id, element_id, template_path,
                    norm_x, norm_y, norm_w, norm_h, source, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    tid,
                    element_id,
                    path_str,
                    float(norm_x),
                    float(norm_y),
                    float(norm_w),
                    float(norm_h),
                    src,
                    created_at,
                ),
            )
        return ElementTemplateRecord(
            id=tid,
            element_id=element_id,
            template_path=path_str,
            norm_x=float(norm_x),
            norm_y=float(norm_y),
            norm_w=float(norm_w),
            norm_h=float(norm_h),
            source=src,
            created_at=created_at,
        )

    def list_templates_for_element(self, element_id: str) -> list[ElementTemplateRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM element_templates WHERE element_id = ? ORDER BY created_at ASC",
                (element_id,),
            ).fetchall()
        return [
            ElementTemplateRecord(
                id=row["id"],
                element_id=row["element_id"],
                template_path=row["template_path"],
                norm_x=float(row["norm_x"]),
                norm_y=float(row["norm_y"]),
                norm_w=float(row["norm_w"]),
                norm_h=float(row["norm_h"]),
                source=row["source"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

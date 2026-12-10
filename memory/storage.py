"""SQLite-backed local storage for SVA conversation history."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List, Optional, Tuple, Union


class LocalStorage:
    """Persists and retrieves `(role, text)` conversation turns using `sqlite3`."""

    def __init__(self, db_path: Union[str, Path] = "memory/sva_memory.db") -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL DEFAULT 'default',
                    role TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def save_turn(self, role: str, text: str, session_id: str = "default") -> int:
        """Insert a conversation turn and return its row ID."""
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO turns (session_id, role, text) VALUES (?, ?, ?)",
                (session_id, role, text),
            )
            conn.commit()
            return int(cur.lastrowid)

    def get_turns(
        self,
        session_id: str = "default",
        limit: Optional[int] = None,
    ) -> List[Tuple[str, str]]:
        """Retrieve `(role, text)` turns for `session_id` in chronological order."""
        with self._connect() as conn:
            if limit is not None:
                rows = conn.execute(
                    """
                    SELECT role, text FROM (
                        SELECT id, role, text FROM turns
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                    ) ORDER BY id ASC
                    """,
                    (session_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT role, text FROM turns WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                ).fetchall()
        return [(r, t) for r, t in rows]

    def clear_session(self, session_id: str = "default") -> None:
        """Delete all turns for `session_id`."""
        with self._connect() as conn:
            conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
            conn.commit()

"""Local SQLite checkpointing for Sherlock's LangGraph workflows."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from langgraph.checkpoint.sqlite import SqliteSaver

logger = logging.getLogger(__name__)


class SherlockCheckpointer:
    """Manages local SQLite checkpoint persistence for LangGraph StateGraph."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.saver = SqliteSaver(self._conn)
        self.saver.setup()

    def get_config(self, analysis_id: str, recursion_limit: int = 25) -> Dict[str, Any]:
        """Build a LangGraph runnable config isolated by analysis_id."""
        if not analysis_id or not isinstance(analysis_id, str):
            raise ValueError("analysis_id must be a non-empty string.")
        return {
            "configurable": {"thread_id": analysis_id},
            "recursion_limit": recursion_limit,
        }

    def has_checkpoint(self, analysis_id: str) -> bool:
        """Return True if at least one checkpoint exists for analysis_id."""
        if not analysis_id:
            return False
        try:
            tuple_val = self.saver.get_tuple({"configurable": {"thread_id": analysis_id}})
            return tuple_val is not None
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to check checkpoint for %s: %s", analysis_id, exc)
            return False

    def get_latest_state(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        """Return the latest saved channel_values for analysis_id, or None."""
        if not analysis_id:
            return None
        try:
            tuple_val = self.saver.get_tuple({"configurable": {"thread_id": analysis_id}})
            if tuple_val is None or not tuple_val.checkpoint:
                return None
            return dict(tuple_val.checkpoint.get("channel_values", {}))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load checkpoint for %s: %s", analysis_id, exc)
            return None

    def list_checkpoints(self, analysis_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """List saved checkpoint metadata for an analysis thread."""
        if not analysis_id:
            return []
        try:
            items = list(
                self.saver.list({"configurable": {"thread_id": analysis_id}}, limit=limit)
            )
            return [
                {
                    "checkpoint_id": item.checkpoint.get("id"),
                    "step": (item.metadata or {}).get("step"),
                    "source": (item.metadata or {}).get("source"),
                }
                for item in items
            ]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to list checkpoints for %s: %s", analysis_id, exc)
            return []

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

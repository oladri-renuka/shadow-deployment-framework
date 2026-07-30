import sqlite3
from typing import Optional, Dict, Any, List
from datetime import datetime
from pathlib import Path
from ..logging_setup import get_logger

log = get_logger("rollback_manager")


class RollbackHistory:
    """SQLite database for rollback events."""

    def __init__(self, db_path: str = "rollback_history.db"):
        self.db_path = Path(db_path)
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rollbacks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    metrics_summary TEXT,
                    test_results TEXT,
                    champion_version TEXT,
                    challenger_version TEXT,
                    detection_latency_ms REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def record_rollback(
        self,
        reason: str,
        metrics_summary: str,
        test_results: str,
        champion_version: Optional[str] = None,
        challenger_version: Optional[str] = None,
        detection_latency_ms: Optional[float] = None,
    ) -> int:
        """Record a rollback event."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO rollbacks
                    (timestamp, reason, metrics_summary, test_results,
                     champion_version, challenger_version, detection_latency_ms)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        datetime.utcnow().isoformat(),
                        reason,
                        metrics_summary,
                        test_results,
                        champion_version,
                        challenger_version,
                        detection_latency_ms,
                    ),
                )
                conn.commit()
                return cursor.lastrowid
        except Exception as e:
            log.error("record_rollback_failed", error=str(e))
            return -1

    def get_rollback_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Get recent rollback events."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    "SELECT * FROM rollbacks ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                )
                return [dict(row) for row in cursor.fetchall()]
        except Exception as e:
            log.error("get_rollback_history_failed", error=str(e))
            return []

    def get_rollback_count(self, hours: int = 24) -> int:
        """Get rollback count in last N hours."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    """
                    SELECT COUNT(*) as count FROM rollbacks
                    WHERE created_at > datetime('now', ? || ' hours')
                    """,
                    (f"-{hours}",),
                )
                result = cursor.fetchone()
                return result[0] if result else 0
        except Exception as e:
            log.error("get_rollback_count_failed", error=str(e))
            return 0


class RollbackManager:
    """Manages rollback state and recovery."""

    def __init__(self, history_db: RollbackHistory):
        self.history = history_db
        self.pending_rollback = False
        self.last_rollback_time: Optional[datetime] = None

    def trigger_rollback(
        self,
        reason: str,
        metrics_summary: str,
        test_results: str,
        champion_version: Optional[str] = None,
        challenger_version: Optional[str] = None,
        detection_latency_ms: Optional[float] = None,
    ) -> bool:
        """Trigger a rollback."""
        try:
            rollback_id = self.history.record_rollback(
                reason=reason,
                metrics_summary=metrics_summary,
                test_results=test_results,
                champion_version=champion_version,
                challenger_version=challenger_version,
                detection_latency_ms=detection_latency_ms,
            )

            if rollback_id > 0:
                self.pending_rollback = True
                self.last_rollback_time = datetime.utcnow()
                log.info(
                    "rollback_triggered",
                    rollback_id=rollback_id,
                    reason=reason,
                    detection_latency_ms=detection_latency_ms,
                )
                return True
            return False
        except Exception as e:
            log.error("trigger_rollback_failed", error=str(e))
            return False

    def acknowledge_rollback(self) -> None:
        """Mark rollback as acknowledged by server."""
        self.pending_rollback = False
        log.info("rollback_acknowledged")

    def get_status(self) -> Dict[str, Any]:
        """Get current rollback status."""
        return {
            "pending_rollback": self.pending_rollback,
            "last_rollback_time": self.last_rollback_time.isoformat()
            if self.last_rollback_time
            else None,
            "recent_rollback_count_24h": self.history.get_rollback_count(24),
        }

from typing import Optional, Dict, Any
from datetime import datetime
from .base import ModelServer
from ..logging_setup import get_logger

log = get_logger("model_registry")


class ModelRegistry:
    """Manages champion and challenger models."""

    def __init__(self):
        self._champion: Optional[ModelServer] = None
        self._challenger: Optional[ModelServer] = None
        self._lock_champion_at: Optional[datetime] = None

    def set_champion(self, model: ModelServer) -> None:
        """Set or update champion model."""
        old_version = self._champion.version if self._champion else None
        self._champion = model
        log.info("champion_updated", old_version=old_version, new_version=model.version)

    def set_challenger(self, model: ModelServer) -> None:
        """Set or update challenger model."""
        old_version = self._challenger.version if self._challenger else None
        self._challenger = model
        self._lock_champion_at = datetime.utcnow()
        log.info("challenger_updated", old_version=old_version, new_version=model.version)

    def get_champion(self) -> Optional[ModelServer]:
        """Get current champion model."""
        return self._champion

    def get_challenger(self) -> Optional[ModelServer]:
        """Get current challenger model."""
        return self._challenger

    def promote_challenger(self) -> bool:
        """Promote challenger to champion (manual promotion)."""
        if self._challenger is None:
            log.warning("promote_challenger_failed", reason="no_challenger_loaded")
            return False

        self.set_champion(self._challenger)
        self._challenger = None
        log.info("challenger_promoted")
        return True

    def has_challenger(self) -> bool:
        """Check if challenger is loaded."""
        return self._challenger is not None

    def get_state(self) -> Dict[str, Any]:
        """Get current deployment state."""
        return {
            "champion": self._champion.metadata.model_dump() if self._champion else None,
            "challenger": self._challenger.metadata.model_dump() if self._challenger else None,
            "challenger_locked_at": self._lock_champion_at.isoformat()
            if self._lock_champion_at
            else None,
        }

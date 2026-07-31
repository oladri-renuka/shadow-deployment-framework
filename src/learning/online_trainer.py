"""
Online learning: Collect data during shadow deployment and retrain models.
"""

from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
import json
import asyncio
from ..storage.redis import RedisClient
from ..logging_setup import get_logger

log = get_logger("online_trainer")


class ShadowDataCollector:
    """Collects predictions from shadow deployment for model retraining."""

    def __init__(self, redis_client: RedisClient, retention_days: int = 7):
        self.redis = redis_client
        self.retention_days = retention_days
        self.collection_key = "shadow_data:collected"

    async def collect_from_predictions(
        self,
        predictions: List[Dict[str, Any]],
        labels: Optional[List[float]] = None,
    ) -> int:
        """
        Store predictions with optional ground truth labels.

        predictions: List of dicts with champion_pred, challenger_pred, latency, etc.
        labels: Optional list of true labels (for supervised learning)

        Returns: Number of samples stored
        """
        if not predictions:
            return 0

        try:
            stored_count = 0
            for i, pred in enumerate(predictions):
                record = {
                    "timestamp": datetime.utcnow().isoformat(),
                    "champion_pred": pred.get("champion_pred"),
                    "challenger_pred": pred.get("challenger_pred"),
                    "champion_latency_ms": pred.get("champion_latency_ms"),
                    "challenger_latency_ms": pred.get("challenger_latency_ms"),
                    "features_hash": pred.get("features_hash"),
                }

                # Add label if available
                if labels and i < len(labels):
                    record["label"] = labels[i]

                # Store in Redis
                key = f"{self.collection_key}:{datetime.utcnow().timestamp()}:{i}"
                self.redis.client.setex(
                    key,
                    timedelta(days=self.retention_days),
                    json.dumps(record),
                )
                stored_count += 1

            log.info("shadow_data_collected", count=stored_count)
            return stored_count

        except Exception as e:
            log.error("collection_failed", error=str(e))
            return 0

    async def get_collected_data(
        self,
        limit: int = 10000,
        min_age_seconds: int = 60,
    ) -> List[Dict[str, Any]]:
        """
        Fetch collected predictions older than min_age_seconds.
        (To avoid using fresh predictions in retraining)
        """
        try:
            keys = self.redis.client.keys(f"{self.collection_key}:*")
            cutoff_time = datetime.utcnow() - timedelta(seconds=min_age_seconds)

            records = []
            for key in keys[-limit:]:
                try:
                    timestamp_str = key.split(b":")[1].decode()
                    timestamp = float(timestamp_str)
                    record_time = datetime.fromtimestamp(timestamp)

                    if record_time >= cutoff_time:
                        continue

                    data_str = self.redis.client.get(key)
                    if data_str:
                        records.append(json.loads(data_str))
                except (ValueError, IndexError, json.JSONDecodeError):
                    continue

            log.info("shadow_data_retrieved", count=len(records))
            return records

        except Exception as e:
            log.error("retrieval_failed", error=str(e))
            return []


class ModelRetrainingScheduler:
    """Schedule and manage model retraining based on collected data."""

    def __init__(
        self,
        redis_client: RedisClient,
        retraining_interval_hours: int = 24,
        min_samples_for_retraining: int = 1000,
    ):
        self.redis = redis_client
        self.retraining_interval_hours = retraining_interval_hours
        self.min_samples_for_retraining = min_samples_for_retraining
        self.last_retraining_time: Optional[datetime] = None
        self.collector = ShadowDataCollector(redis_client)

    async def should_retrain(self) -> bool:
        """Check if retraining should be triggered."""
        # Check time since last retraining
        if self.last_retraining_time:
            elapsed = (datetime.utcnow() - self.last_retraining_time).total_seconds()
            if elapsed < self.retraining_interval_hours * 3600:
                return False

        # Check minimum samples available
        collected_data = await self.collector.get_collected_data(limit=self.min_samples_for_retraining)
        if len(collected_data) < self.min_samples_for_retraining:
            log.debug(
                "insufficient_samples_for_retraining",
                available=len(collected_data),
                required=self.min_samples_for_retraining,
            )
            return False

        return True

    async def prepare_retraining_data(self) -> Dict[str, Any]:
        """
        Prepare data for model retraining.

        Returns metrics about collected data:
        - champion_predictions: List of champion model predictions
        - challenger_predictions: List of challenger model predictions
        - performance_gaps: Where challenger differed from champion
        - confidence_scores: How confident we are in each prediction
        """
        collected_data = await self.collector.get_collected_data()

        if not collected_data:
            return {"status": "no_data"}

        champion_preds = []
        challenger_preds = []
        labels = []
        performance_gaps = []

        for record in collected_data:
            champ = record.get("champion_pred")
            chal = record.get("challenger_pred")

            if champ is not None:
                champion_preds.append(float(champ))

            if chal is not None:
                challenger_preds.append(float(chal))
                if champ is not None:
                    gap = abs(float(chal) - float(champ))
                    performance_gaps.append(gap)

            if "label" in record:
                labels.append(record["label"])

        return {
            "status": "ready",
            "total_samples": len(collected_data),
            "champion_predictions": champion_preds,
            "challenger_predictions": challenger_preds,
            "performance_gaps": performance_gaps,
            "mean_performance_gap": float(np.mean(performance_gaps)) if performance_gaps else 0.0,
            "max_performance_gap": float(np.max(performance_gaps)) if performance_gaps else 0.0,
            "labels_available": len(labels) > 0,
            "labels": labels if labels else None,
        }

    def record_retraining_completion(self, metrics: Dict[str, Any]) -> None:
        """Record that retraining was completed."""
        self.last_retraining_time = datetime.utcnow()
        log.info("retraining_completed", metrics=metrics)


import numpy as np

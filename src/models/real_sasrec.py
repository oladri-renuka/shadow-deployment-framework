"""
Real SASRec model wrapper from recsys project for shadow deployment validation.
Loads pretrained weights from /Users/renukaoladri/Claude/Projects/recsys/results/best_model.pt
"""

import sys
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Any
from .base import ModelServer, PredictionResult

# Add recsys to path to import model
RECSYS_PATH = "/Users/renukaoladri/Claude/Projects/recsys"
if RECSYS_PATH not in sys.path:
    sys.path.insert(0, RECSYS_PATH)

# Import the SASRec model class
import importlib.util
spec = importlib.util.spec_from_file_location("model", f"{RECSYS_PATH}/model.py")
model_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(model_module)
SASRec = model_module.SASRec


class RealSASRecServer(ModelServer):
    """SASRec model server using real pretrained weights."""

    def __init__(
        self,
        version: str,
        model_path: str = "/Users/renukaoladri/Claude/Projects/recsys/results/best_model.pt",
        num_items: int = 3416,  # ml-1m dataset
        device: str = "cpu",
    ):
        super().__init__(version, model_type="SASRec")
        self.device = torch.device(device)
        self.num_items = num_items
        self.model_path = model_path

        # Load model
        self.model = SASRec(
            num_items=num_items,
            d_model=50,
            num_blocks=2,
            num_heads=1,
            dropout=0.2,
            max_len=200
        )

        # Load pretrained weights
        if Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint)
        else:
            raise FileNotFoundError(f"Model weights not found at {model_path}")

        self.model.to(self.device)
        self.model.eval()

    def predict(self, features: Dict[str, Any]) -> PredictionResult:
        """
        Score candidates given user history.

        features should contain:
        - user_history: List[int] - item IDs in sequence
        - candidate_ids: List[int] - items to score
        """
        import time
        start_time = time.time()

        try:
            user_history = features.get("user_history", [])
            candidate_ids = features.get("candidate_ids", list(range(1, 201)))

            if not user_history:
                raise ValueError("user_history cannot be empty")

            # Prepare input (same as original SASRec)
            max_len = self.model.max_len
            history = user_history[-max_len:]
            pad_len = max_len - len(history)
            padded_seq = [0] * pad_len + history
            mask = [0.0] * pad_len + [1.0] * len(history)

            input_ids = torch.tensor([padded_seq], dtype=torch.long, device=self.device)
            attention_mask = torch.tensor([mask], dtype=torch.float32, device=self.device)

            with torch.no_grad():
                logits = self.model(input_ids, attention_mask)

            # Extract scores for candidates (last position)
            last_logits = logits[0, -1, :].cpu().numpy()
            scores = [
                (int(item_id), float(last_logits[min(item_id, self.num_items - 1)]))
                for item_id in candidate_ids
            ]
            scores.sort(key=lambda x: x[1], reverse=True)

            # Return mean score of top-10
            prediction_value = float(np.mean([s[1] for s in scores[:10]]))

            latency_ms = (time.time() - start_time) * 1000
            self._record_prediction(latency_ms)

            return PredictionResult(
                value=prediction_value,
                latency_ms=latency_ms,
                metadata={
                    "model_type": self.model_type,
                    "version": self.version,
                    "top_10_items": [s[0] for s in scores[:10]],
                },
                is_null=False,
            )

        except Exception as e:
            import time
            latency_ms = (time.time() - start_time) * 1000
            self._record_prediction(latency_ms)
            return PredictionResult(
                value=None,
                latency_ms=latency_ms,
                metadata={"error": str(e)},
                is_null=True,
            )

    def _get_feature_count(self) -> int:
        return self.model.d_model


class DegradedSASRecServer(RealSASRecServer):
    """Real SASRec with deliberate degradation for testing."""

    def __init__(
        self,
        version: str,
        model_path: str = "/Users/renukaoladri/Claude/Projects/recsys/results/best_model.pt",
        degradation_type: str = "noise",  # noise, drop, shuffle
        degradation_amount: float = 0.2,
        device: str = "cpu",
    ):
        super().__init__(version, model_path=model_path, device=device)
        self.degradation_type = degradation_type
        self.degradation_amount = degradation_amount

    def predict(self, features: Dict[str, Any]) -> PredictionResult:
        """Run prediction with degradation applied."""
        result = super().predict(features)

        if self.degradation_type == "latency":
            # Add actual latency (observable by detector)
            import time
            time.sleep(self.degradation_amount / 1000)  # Sleep in seconds
            result.latency_ms += (self.degradation_amount * 1000)  # Add to measured latency

        elif self.degradation_type == "drop":
            # Randomly return null (affects null rate metric)
            if np.random.random() < self.degradation_amount:
                result.value = None
                result.is_null = True

        elif self.degradation_type == "combined":
            # Both null rate increase AND latency (realistic failure mode)
            # degradation_amount controls how much impact: 30 = 15% null rate + 30ms latency
            null_rate = self.degradation_amount * 0.5 / 100.0  # 30 -> 15% null rate
            if np.random.random() < null_rate:
                result.value = None
                result.is_null = True
            else:
                # Add latency in milliseconds
                import time
                latency_add_ms = self.degradation_amount
                time.sleep(latency_add_ms / 1000.0)
                result.latency_ms += latency_add_ms

        elif result.value is not None:
            if self.degradation_type == "noise":
                # Add Gaussian noise to scores
                noise = np.random.normal(0, self.degradation_amount * abs(result.value))
                result.value = float(result.value + noise)

            elif self.degradation_type == "shuffle":
                # Reduce ranking quality
                result.value = float(result.value * (1 + np.random.uniform(-self.degradation_amount, self.degradation_amount)))

        return result

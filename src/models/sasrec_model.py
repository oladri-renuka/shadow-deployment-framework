"""
SASRec recommendation model wrapper for shadow deployment validation.

SASRec: Self-Attentive Sequential Recommendation
Takes a user's interaction history and scores candidate items.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Dict, Any
from .base import ModelServer, PredictionResult


class SimpleSASRec(nn.Module):
    """Simplified SASRec for validation (not a full implementation)."""

    def __init__(self, num_items: int = 3416, d_model: int = 50, max_len: int = 200):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.num_items = num_items

        # Item embeddings
        self.item_embed = nn.Embedding(num_items, d_model, padding_idx=0)

        # Positional embeddings
        self.pos_embed = nn.Embedding(max_len, d_model)

        # Transformer encoder
        self.transformer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=128,
            batch_first=True,
            dropout=0.1,
        )

        # Output projection
        self.output_proj = nn.Linear(d_model, num_items)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            input_ids: (batch_size, seq_len) padded sequences
            attention_mask: (batch_size, seq_len) mask for padding

        Returns:
            logits: (batch_size, seq_len, num_items)
        """
        # Embeddings
        x = self.item_embed(input_ids)  # (batch, seq_len, d_model)

        # Add positional embeddings
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        x = x + self.pos_embed(positions)

        # Convert mask to attention mask for transformer
        # attention_mask: 1 = valid, 0 = padding
        src_key_padding_mask = (attention_mask == 0)

        # Transformer
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        # Project to item logits
        logits = self.output_proj(x)  # (batch, seq_len, num_items)

        return logits


class SASRecServer(ModelServer):
    """SASRec model server for recommendation ranking."""

    def __init__(
        self,
        version: str,
        model: SimpleSASRec = None,
        num_items: int = 3416,
        device: str = "cpu",
    ):
        super().__init__(version, model_type="SASRec")
        self.device = torch.device(device)
        self.num_items = num_items

        if model is None:
            # Create default model
            self.model = SimpleSASRec(num_items=num_items)
        else:
            self.model = model

        self.model.to(self.device)
        self.model.eval()

    def predict(self, features: Dict[str, Any]) -> PredictionResult:
        """
        Rank candidates given user history.

        features should contain:
        - user_history: List[int] - item IDs in sequence
        - candidate_ids: List[int] - items to score
        """
        start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        if start_time:
            start_time.record()

        try:
            user_history = features.get("user_history", [])
            candidate_ids = features.get("candidate_ids", list(range(1, 201)))

            if not user_history:
                raise ValueError("user_history cannot be empty")

            # Prepare input
            max_len = self.model.max_len
            history = user_history[-max_len:]
            pad_len = max_len - len(history)
            padded_seq = [0] * pad_len + history
            mask = [0.0] * pad_len + [1.0] * len(history)

            input_ids = torch.tensor([padded_seq], dtype=torch.long, device=self.device)
            attention_mask = torch.tensor([mask], dtype=torch.float32, device=self.device)

            with torch.no_grad():
                logits = self.model(input_ids, attention_mask)

            # Extract scores for candidates
            last_logits = logits[0, -1, :].cpu().numpy()
            scores = [(int(item_id), float(last_logits[min(item_id, self.num_items - 1)]))
                      for item_id in candidate_ids]
            scores.sort(key=lambda x: x[1], reverse=True)

            # Return top-10 as a single prediction value (mean rank score)
            prediction_value = float(np.mean([s[1] for s in scores[:10]]))

            if start_time and torch.cuda.is_available():
                end_time = torch.cuda.Event(enable_timing=True)
                end_time.record()
                torch.cuda.synchronize()
                latency_ms = start_time.elapsed_time(end_time)
            else:
                import time
                latency_ms = (time.time() - (features.get("_start_time", time.time()))) * 1000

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
            latency_ms = (time.time() - (features.get("_start_time", time.time()))) * 1000
            self._record_prediction(latency_ms)
            return PredictionResult(
                value=None,
                latency_ms=latency_ms,
                metadata={"error": str(e)},
                is_null=True,
            )

    def _get_feature_count(self) -> int:
        return self.model.d_model


class DegradedSASRecServer(SASRecServer):
    """SASRec with deliberate degradation for testing."""

    def __init__(
        self,
        version: str,
        base_model: SimpleSASRec,
        degradation_type: str = "noise",  # noise, drop, quantize
        degradation_amount: float = 0.2,  # amount of degradation
        device: str = "cpu",
    ):
        super().__init__(version, model=base_model, device=device)
        self.degradation_type = degradation_type
        self.degradation_amount = degradation_amount

    def predict(self, features: Dict[str, Any]) -> PredictionResult:
        """Run prediction with degradation applied."""
        result = super().predict(features)

        if result.value is not None:
            if self.degradation_type == "noise":
                # Add Gaussian noise to scores
                noise = np.random.normal(0, self.degradation_amount * result.value)
                result.value = float(result.value + noise)

            elif self.degradation_type == "drop":
                # Randomly drop candidate items (increase null rate)
                if np.random.random() < self.degradation_amount:
                    result.value = None
                    result.is_null = True

            elif self.degradation_type == "quantize":
                # Reduce precision (simulate model compression artifact)
                bits = max(1, int(8 * (1 - self.degradation_amount)))
                max_val = 2 ** bits - 1
                result.value = float(np.round(result.value * max_val) / max_val)

            elif self.degradation_type == "latency":
                # Artificially increase latency
                result.latency_ms *= (1 + self.degradation_amount)

        return result

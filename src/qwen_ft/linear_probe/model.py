from collections.abc import Sequence
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from ..common.batching import SplitTruncationStats
from ..common.data_utils import CodeSample
from .backbone import QwenFrozenBackbone

logger = logging.getLogger(__name__)


class LinearClassificationHead(nn.Module):
    """Trainable linear classification head mounted atop frozen Qwen hidden states."""

    def __init__(
        self,
        hidden_size: int,
        dropout: float,
        prior_prob: float | None,
    ):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}")

        self.hidden_size = hidden_size
        self.dropout_rate = dropout
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.classifier = nn.Linear(hidden_size, 1)

        nn.init.normal_(self.classifier.weight, mean=0.0, std=0.02)
        if prior_prob is not None and 0.0 < prior_prob < 1.0:
            nn.init.constant_(self.classifier.bias, math.log(prior_prob / (1.0 - prior_prob)))
        else:
            nn.init.zeros_(self.classifier.bias)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Maps `(batch_size, hidden_size)` embeddings to `(batch_size,)` float32 logits."""
        x = embeddings.to(dtype=torch.float32)
        x = self.dropout(x)
        return self.classifier(x).squeeze(-1)

    def save_checkpoint(
        self,
        path: Path,
        model_id: str,
        max_tokens: int,
        metadata: dict[str, Any] | None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": {k: v.cpu() for k, v in self.state_dict().items()},
            "hidden_size": self.hidden_size,
            "dropout": self.dropout_rate,
            "model_id": model_id,
            "max_tokens": max_tokens,
            "metadata": metadata if metadata is not None else {},
        }
        torch.save(payload, path)
        logger.info("Saved linear classification head checkpoint to %s", path)

    @classmethod
    def load_checkpoint(cls, path: Path, device: str) -> "LinearClassificationHead":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        head = cls(
            hidden_size=int(payload["hidden_size"]),
            dropout=float(payload["dropout"]),
            prior_prob=None,
        )
        head.load_state_dict(payload["state_dict"])
        resolved_device = (
            device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        )
        head.to(resolved_device).eval()
        logger.info("Loaded linear classification head checkpoint from %s", path)
        return head


class LinearProbeScorer:
    """Adapter implementing `VulnerabilityScorer` via frozen Qwen backbone + linear probe head."""

    def __init__(
        self,
        backbone: QwenFrozenBackbone,
        head: LinearClassificationHead,
        device: str,
        eval_batch_size: int,
    ):
        if backbone.hidden_size != head.hidden_size:
            raise ValueError(
                f"Backbone hidden_size ({backbone.hidden_size}) != head hidden_size ({head.hidden_size})"
            )
        if eval_batch_size <= 0:
            raise ValueError(f"eval_batch_size must be positive, got {eval_batch_size}")

        self._backbone = backbone
        self._device = (
            device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        )
        self._head = head.to(self._device).eval()
        self._eval_batch_size = eval_batch_size

    @property
    def truncation_history(self) -> list[SplitTruncationStats]:
        return self._backbone.truncation_history

    @property
    def total_truncation_events(self) -> int:
        return self._backbone.total_truncation_events

    @property
    def unique_truncated_indices(self) -> list[int]:
        return self._backbone.unique_truncated_indices

    @torch.inference_mode()
    def score_probabilities(
        self, samples: Sequence[CodeSample], split_name: str
    ) -> np.ndarray:
        if not samples:
            return np.empty(0, dtype=np.float64)

        features = self._backbone.extract_features(
            samples, split_name=split_name, record_truncation=True
        )
        self._head.eval()

        num_samples = features.embeddings.size(0)
        probs = np.empty(num_samples, dtype=np.float64)
        for start in range(0, num_samples, self._eval_batch_size):
            end = min(start + self._eval_batch_size, num_samples)
            chunk = features.embeddings[start:end].to(self._device)
            logits = self._head(chunk)
            probs[start:end] = torch.sigmoid(logits).cpu().numpy().astype(np.float64)

        return probs
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .data_utils import CodeSample


@dataclass(frozen=True)
class SplitTruncationStats:
    """Head-and-Tail truncation summary for a single scored dataset split."""

    split_name: str
    total_samples: int
    truncated_count: int
    truncated_indices: list[int]


class VulnerabilityScorer(Protocol):
    """Contract for scorers mapping C/C++ code samples to vulnerability probabilities."""

    @property
    def truncation_history(self) -> list[SplitTruncationStats]:
        ...

    @property
    def total_truncation_events(self) -> int:
        ...

    @property
    def unique_truncated_indices(self) -> list[int]:
        ...

    def score_probabilities(
        self, samples: Sequence[CodeSample], split_name: str
    ) -> np.ndarray:
        ...


class TokenBudgetBatcher:
    """Sorts sequences by length and packs them into token-bounded rectangular batches."""

    def __init__(
        self,
        max_batch_tokens: int,
        max_batch_size: int,
        max_seq_tokens: int,
    ):
        if max_batch_tokens <= 0 or max_batch_size <= 0 or max_seq_tokens <= 0:
            raise ValueError("Batcher token and batch size limits must be positive integers.")
        self._max_batch_tokens = max_batch_tokens
        self._max_batch_size = max_batch_size
        self._max_seq_tokens = max_seq_tokens

    def aligned_length(self, raw_length: int) -> int:
        """Rounds positive sequence length up to a multiple of 64 without exceeding `max_seq_tokens`."""
        if raw_length <= 0:
            raise ValueError(f"Sequence length must be positive, got {raw_length}")
        aligned = ((raw_length + 63) // 64) * 64
        return min(self._max_seq_tokens, aligned) if raw_length <= self._max_seq_tokens else aligned

    def build_batches(self, lengths: Sequence[int]) -> list[list[int]]:
        sorted_indices = sorted(range(len(lengths)), key=lengths.__getitem__)
        batches: list[list[int]] = []
        current: list[int] = []

        for idx in sorted_indices:
            padded_len = self.aligned_length(lengths[idx])
            projected_tokens = (len(current) + 1) * padded_len

            if current and (
                projected_tokens > self._max_batch_tokens
                or len(current) >= self._max_batch_size
            ):
                batches.append(current)
                current = [idx]
            else:
                current.append(idx)

        if current:
            batches.append(current)
        return batches
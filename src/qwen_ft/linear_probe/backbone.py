from collections.abc import Sequence
from dataclasses import dataclass
import hashlib
import importlib.util
import inspect
import logging
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerBase

from ..common.batching import SplitTruncationStats, TokenBudgetBatcher
from ..common.data_utils import CCodeCleaner, CodeSample

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EncodedSequence:
    """Tokenized raw C/C++ sequence alongside Head-and-Tail truncation metadata."""

    sample_idx: int
    input_ids: list[int]
    was_truncated: bool
    original_code_tokens: int
    kept_code_tokens: int


@dataclass(frozen=True)
class CachedSplitFeatures:
    """Extracted final-token backbone embeddings and truncation metadata for a split."""

    embeddings: torch.Tensor
    targets: np.ndarray
    truncation_stats: SplitTruncationStats


class RawCodeEncoder:
    """Tokenizes cleaned C/C++ code directly for pretrained base models (no chat template)."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, max_tokens: int):
        if max_tokens < 64:
            raise ValueError(f"max_tokens must be >= 64, got {max_tokens}")
        self._tokenizer = tokenizer
        self._max_tokens = max_tokens
        self._fallback_token_id = self._resolve_fallback_token_id(tokenizer)

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def encode(self, sample: CodeSample) -> EncodedSequence:
        cleaned = CCodeCleaner.clean(sample.func)
        code_ids = self._tokenizer(cleaned, add_special_tokens=False, truncation=False)["input_ids"]
        if not code_ids:
            # Guarantee at least one valid token if comment stripping empties the function.
            code_ids = [self._fallback_token_id]

        original_len = len(code_ids)
        truncated_ids, was_truncated = self._head_tail_truncate(code_ids)
        return EncodedSequence(
            sample_idx=sample.idx,
            input_ids=truncated_ids,
            was_truncated=was_truncated,
            original_code_tokens=original_len,
            kept_code_tokens=len(truncated_ids),
        )

    def _head_tail_truncate(self, token_ids: list[int]) -> tuple[list[int], bool]:
        if len(token_ids) <= self._max_tokens:
            return token_ids, False
        half = self._max_tokens // 2
        truncated = token_ids[:half] + token_ids[-(self._max_tokens - half) :]
        return truncated, True

    @staticmethod
    def _resolve_fallback_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
        for candidate in (tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.unk_token_id):
            if candidate is not None:
                return int(candidate)
        raise ValueError("Tokenizer defines none of eos_token_id, pad_token_id, or unk_token_id.")


class EmbeddingCacheStore:
    """Persists and reloads frozen backbone embeddings using `weights_only=True` tensors."""

    def __init__(self, cache_dir: Path | None):
        self._cache_dir = cache_dir
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_fingerprint(
        model_id: str, max_tokens: int, samples: Sequence[CodeSample]
    ) -> str:
        """Computes a content-addressed fingerprint over model config and sample contents."""
        hasher = hashlib.sha256()
        hasher.update(f"{model_id}:{max_tokens}:{len(samples)}".encode("utf-8"))
        for sample in samples:
            hasher.update(f"\0{sample.idx}:{sample.target}:".encode("utf-8"))
            hasher.update(sample.func.encode("utf-8"))
        return hasher.hexdigest()[:16]

    def load(
        self,
        model_id: str,
        max_tokens: int,
        split_name: str,
        fingerprint: str,
    ) -> CachedSplitFeatures | None:
        cache_path = self._resolve_path(model_id, max_tokens, split_name, fingerprint)
        if cache_path is None or not cache_path.is_file():
            return None

        logger.info("[%s] Loading cached backbone embeddings from %s", split_name, cache_path)
        payload = torch.load(cache_path, map_location="cpu", weights_only=True)
        raw_stats = payload["truncation_stats"]
        stats = SplitTruncationStats(
            split_name=str(raw_stats["split_name"]),
            total_samples=int(raw_stats["total_samples"]),
            truncated_count=int(raw_stats["truncated_count"]),
            truncated_indices=[int(i) for i in raw_stats["truncated_indices"]],
        )
        return CachedSplitFeatures(
            embeddings=payload["embeddings"],
            targets=payload["targets"].numpy().astype(np.int64),
            truncation_stats=stats,
        )

    def save(
        self,
        model_id: str,
        max_tokens: int,
        split_name: str,
        fingerprint: str,
        features: CachedSplitFeatures,
    ) -> None:
        cache_path = self._resolve_path(model_id, max_tokens, split_name, fingerprint)
        if cache_path is None:
            return

        stats = features.truncation_stats
        torch.save(
            {
                "embeddings": features.embeddings.cpu(),
                "targets": torch.from_numpy(features.targets).to(dtype=torch.int64),
                "truncation_stats": {
                    "split_name": stats.split_name,
                    "total_samples": stats.total_samples,
                    "truncated_count": stats.truncated_count,
                    "truncated_indices": list(stats.truncated_indices),
                },
            },
            cache_path,
        )
        logger.info("[%s] Saved backbone embeddings to %s", split_name, cache_path)

    def _resolve_path(
        self,
        model_id: str,
        max_tokens: int,
        split_name: str,
        fingerprint: str,
    ) -> Path | None:
        if self._cache_dir is None:
            return None
        safe_model = model_id.replace("/", "__")
        return self._cache_dir / f"{safe_model}_{split_name}_t{max_tokens}_{fingerprint}.pt"


class QwenFrozenBackbone:
    """Frozen Qwen2.5-Coder base model extracting final-token hidden states with left-padding."""

    def __init__(
        self,
        model_id: str,
        max_tokens: int,
        max_batch_tokens: int,
        max_batch_size: int,
        attn_implementation: str,
        device: str,
        cache_dir: Path | None,
    ):
        self._model_id = model_id
        self._max_tokens = max_tokens
        self._device = self._resolve_device(device)
        resolved_attn = self._resolve_attn_implementation(attn_implementation, self._device)
        model_dtype = torch.bfloat16 if self._device.startswith("cuda") else torch.float32

        logger.info(
            "Loading frozen base backbone '%s' (device=%s, dtype=%s, attn=%s, max_tokens=%d)",
            model_id,
            self._device,
            model_dtype,
            resolved_attn,
            max_tokens,
        )
        self._tokenizer = self._load_tokenizer(model_id)
        # AutoModel loads Qwen2Model directly without allocating the LM vocabulary head.
        self._model = AutoModel.from_pretrained(
            model_id,
            torch_dtype=model_dtype,
            attn_implementation=resolved_attn,
        ).to(self._device)
        self._model.requires_grad_(False)
        self._model.eval()

        self._hidden_size = int(self._model.config.hidden_size)
        self._forward_kwargs = self._detect_forward_kwargs()
        self._encoder = RawCodeEncoder(self._tokenizer, max_tokens=max_tokens)
        self._batcher = TokenBudgetBatcher(
            max_batch_tokens=max_batch_tokens,
            max_batch_size=max_batch_size,
            max_seq_tokens=max_tokens,
        )
        self._disk_cache = EmbeddingCacheStore(cache_dir)
        self._memory_cache: dict[tuple[str, str], CachedSplitFeatures] = {}
        self._truncation_history: list[SplitTruncationStats] = []

        logger.info(
            "Frozen backbone ready (hidden_size=%d, max_tokens=%d, forward_kwargs=%s)",
            self._hidden_size,
            self._max_tokens,
            self._forward_kwargs,
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def hidden_size(self) -> int:
        return self._hidden_size

    @property
    def truncation_history(self) -> list[SplitTruncationStats]:
        return list(self._truncation_history)

    @property
    def total_truncation_events(self) -> int:
        return sum(stat.truncated_count for stat in self._truncation_history)

    @property
    def unique_truncated_indices(self) -> list[int]:
        unique_ids = {
            idx for stat in self._truncation_history for idx in stat.truncated_indices
        }
        return sorted(unique_ids)

    def reset_truncation_history(self) -> None:
        self._truncation_history.clear()

    @torch.inference_mode()
    def extract_features(
        self,
        samples: Sequence[CodeSample],
        split_name: str,
        record_truncation: bool,
    ) -> CachedSplitFeatures:
        """Extracts or retrieves cached `(N, hidden_size)` final-token embeddings for a split."""
        if not samples:
            empty_stats = SplitTruncationStats(split_name, 0, 0, [])
            if record_truncation:
                self._truncation_history.append(empty_stats)
            return CachedSplitFeatures(
                embeddings=torch.empty((0, self._hidden_size), dtype=torch.float32),
                targets=np.empty(0, dtype=np.int64),
                truncation_stats=empty_stats,
            )

        fingerprint = EmbeddingCacheStore.compute_fingerprint(
            self._model_id, self._max_tokens, samples
        )
        mem_key = (split_name, fingerprint)
        cached = self._memory_cache.get(mem_key)
        if cached is None:
            cached = self._disk_cache.load(
                self._model_id, self._max_tokens, split_name, fingerprint
            )
            if cached is not None:
                self._memory_cache[mem_key] = cached

        if cached is not None:
            if record_truncation:
                self._record_split_stats(cached.truncation_stats)
            return cached

        encoded_seqs, stats = self._encode_split(samples, split_name)
        seq_ids = [seq.input_ids for seq in encoded_seqs]
        batches = self._batcher.build_batches([len(ids) for ids in seq_ids])

        logger.info(
            "[%s] Extracting final-token hidden states for %d functions across %d batches",
            split_name,
            len(samples),
            len(batches),
        )

        store_dtype = torch.bfloat16 if self._device.startswith("cuda") else torch.float32
        embeddings = torch.empty((len(samples), self._hidden_size), dtype=store_dtype)

        for batch_indices in tqdm(batches, desc=f"Embedding [{split_name}]", leave=False):
            batch_seqs = [seq_ids[idx] for idx in batch_indices]
            batch_embs = self._embed_batch(batch_seqs).to(dtype=store_dtype, device="cpu")
            for row, orig_idx in enumerate(batch_indices):
                embeddings[orig_idx] = batch_embs[row]

        targets = np.array([sample.target for sample in samples], dtype=np.int64)
        features = CachedSplitFeatures(
            embeddings=embeddings,
            targets=targets,
            truncation_stats=stats,
        )
        self._memory_cache[mem_key] = features
        self._disk_cache.save(
            self._model_id, self._max_tokens, split_name, fingerprint, features
        )

        if record_truncation:
            self._record_split_stats(stats)
        return features

    def _encode_split(
        self, samples: Sequence[CodeSample], split_name: str
    ) -> tuple[list[EncodedSequence], SplitTruncationStats]:
        encoded_seqs: list[EncodedSequence] = []
        truncated_indices: list[int] = []

        for sample in samples:
            encoded = self._encoder.encode(sample)
            encoded_seqs.append(encoded)
            if encoded.was_truncated:
                truncated_indices.append(encoded.sample_idx)
                logger.info(
                    "[%s] Head-and-Tail truncation applied to function idx=%d (%d -> %d code tokens)",
                    split_name,
                    encoded.sample_idx,
                    encoded.original_code_tokens,
                    encoded.kept_code_tokens,
                )

        stats = SplitTruncationStats(
            split_name=split_name,
            total_samples=len(samples),
            truncated_count=len(truncated_indices),
            truncated_indices=truncated_indices,
        )
        return encoded_seqs, stats

    def _record_split_stats(self, stats: SplitTruncationStats) -> None:
        self._truncation_history.append(stats)
        logger.info(
            "[%s] Total truncated functions in split: %d / %d (unique across splits=%d) | truncated idxs=%s",
            stats.split_name,
            stats.truncated_count,
            stats.total_samples,
            len(self.unique_truncated_indices),
            stats.truncated_indices,
        )

    def _embed_batch(self, batch_seqs: list[list[int]]) -> torch.Tensor:
        input_ids, attention_mask = self._left_pad_batch(batch_seqs)
        if self._device.startswith("cuda"):
            input_ids = input_ids.pin_memory().to(self._device, non_blocking=True)
            attention_mask = attention_mask.pin_memory().to(self._device, non_blocking=True)
        else:
            input_ids = input_ids.to(self._device)
            attention_mask = attention_mask.to(self._device)

        outputs = self._model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **self._forward_kwargs,
        )
        # With left-padding on a causal decoder, index -1 is always each sequence's final token.
        return outputs.last_hidden_state[:, -1, :]

    def _left_pad_batch(self, batch_seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        raw_max = max(len(seq) for seq in batch_seqs)
        max_len = self._batcher.aligned_length(raw_max)
        pad_id = self._tokenizer.pad_token_id

        input_ids = torch.full((len(batch_seqs), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch_seqs), max_len), dtype=torch.long)

        for row, seq in enumerate(batch_seqs):
            if not seq:
                raise ValueError("Cannot left-pad an empty token sequence.")
            input_ids[row, -len(seq) :] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row, -len(seq) :] = 1

        return input_ids, attention_mask

    @staticmethod
    def _load_tokenizer(model_id: str) -> PreTrainedTokenizerBase:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        return tokenizer

    def _detect_forward_kwargs(self) -> dict[str, bool]:
        params = inspect.signature(self._model.forward).parameters
        kwargs: dict[str, bool] = {}
        if "use_cache" in params:
            kwargs["use_cache"] = False
        return kwargs

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested (%s) but unavailable; falling back to 'cpu'.", requested)
            return "cpu"
        return requested

    @staticmethod
    def _resolve_attn_implementation(requested: str, device: str) -> str:
        if requested != "flash_attention_2" or not device.startswith("cuda"):
            return "sdpa" if requested == "flash_attention_2" else requested
        has_flash = importlib.util.find_spec("flash_attn") is not None
        major_cc = torch.cuda.get_device_capability(torch.device(device))[0]
        if not has_flash or major_cc < 8:
            logger.warning(
                "flash_attention_2 unavailable (installed=%s, SM=%d.x); falling back to 'sdpa'.",
                has_flash,
                major_cc,
            )
            return "sdpa"
        return "flash_attention_2"
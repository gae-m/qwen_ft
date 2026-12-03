from collections.abc import Sequence
from dataclasses import dataclass
import importlib.util
import inspect
import logging
from typing import Protocol

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from data_utils import CCodeCleaner, CodeSample

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EncodedPrompt:
    """Encoded prompt sequence alongside Head-and-Tail truncation metadata."""

    sample_idx: int
    input_ids: list[int]
    was_truncated: bool
    original_code_tokens: int
    kept_code_tokens: int


@dataclass(frozen=True)
class SplitTruncationStats:
    """Head-and-Tail truncation summary for a single scored dataset split."""

    split_name: str
    total_samples: int
    truncated_count: int
    truncated_indices: list[int]


class VulnerabilityScorer(Protocol):
    """Abstraction for models mapping C/C++ code samples to vulnerability probabilities."""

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
        self, samples: Sequence[CodeSample], split_name: str = "unknown"
    ) -> np.ndarray:
        ...


class TokenBudgetBatcher:
    """Sorts sequences by length and packs them into token-bounded rectangular batches."""

    def __init__(
        self,
        max_batch_tokens: int = 32768,
        max_batch_size: int = 32,
        max_seq_tokens: int = 8192,
    ):
        if max_batch_tokens <= 0 or max_batch_size <= 0 or max_seq_tokens <= 0:
            raise ValueError("Batcher token and batch size limits must be positive integers.")
        self._max_batch_tokens = max_batch_tokens
        self._max_batch_size = max_batch_size
        self._max_seq_tokens = max_seq_tokens

    def aligned_length(self, raw_length: int) -> int:
        """Rounds up to a multiple of 64 without ever exceeding `max_seq_tokens`."""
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


class ZeroShotPromptBuilder:
    """Encodes chat wrapper once and truncates C/C++ function tokens via Head-and-Tail."""

    _SYSTEM_PROMPT = (
        "You are a C/C++ security auditor. Analyze the provided function for memory "
        "corruption, integer overflow, null pointer dereference, race conditions, or "
        "injection vulnerabilities. Respond with exactly one word: Yes or No."
    )
    _SENTINEL = "<<<PRIMEVUL_CODE_SLOT>>>"

    def __init__(self, tokenizer: PreTrainedTokenizerBase, max_tokens: int = 8192):
        self._tokenizer = tokenizer
        self._prefix_ids, self._suffix_ids = self._encode_template()
        overhead = len(self._prefix_ids) + len(self._suffix_ids)
        if max_tokens <= overhead + 16:
            raise ValueError(
                f"max_tokens ({max_tokens}) must exceed prompt template overhead ({overhead} tokens)."
            )
        self._max_code_tokens = max_tokens - overhead

    @property
    def max_code_tokens(self) -> int:
        return self._max_code_tokens

    def build(self, sample: CodeSample) -> EncodedPrompt:
        cleaned = CCodeCleaner.clean(sample.func)
        code_ids = self._tokenizer(cleaned, add_special_tokens=False, truncation=False)["input_ids"]
        original_len = len(code_ids)
        truncated_ids, was_truncated = self._head_tail_truncate(code_ids)

        return EncodedPrompt(
            sample_idx=sample.idx,
            input_ids=self._prefix_ids + truncated_ids + self._suffix_ids,
            was_truncated=was_truncated,
            original_code_tokens=original_len,
            kept_code_tokens=len(truncated_ids),
        )

    def _encode_template(self) -> tuple[list[int], list[int]]:
        messages = [
            {"role": "system", "content": self._SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Is the following C/C++ function vulnerable?\n\n```c\n{self._SENTINEL}\n```",
            },
        ]
        rendered = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if rendered.count(self._SENTINEL) != 1:
            raise ValueError("Chat template failed to preserve single code slot sentinel.")

        prefix, suffix = rendered.split(self._SENTINEL)
        prefix_ids = self._tokenizer(prefix, add_special_tokens=False, truncation=False)["input_ids"]
        suffix_ids = self._tokenizer(suffix, add_special_tokens=False, truncation=False)["input_ids"]
        return prefix_ids, suffix_ids

    def _head_tail_truncate(self, token_ids: list[int]) -> tuple[list[int], bool]:
        if len(token_ids) <= self._max_code_tokens:
            return token_ids, False
        half = self._max_code_tokens // 2
        truncated = token_ids[:half] + token_ids[-(self._max_code_tokens - half) :]
        return truncated, True


class QwenZeroShotScorer:
    """Zero-shot vulnerability scorer using `log P(Yes) - log P(No)` next-token log-odds."""

    def __init__(
        self,
        model_id: str,
        max_tokens: int = 8192,
        max_batch_tokens: int = 32768,
        max_batch_size: int = 32,
        attn_implementation: str = "flash_attention_2",
        device: str = "cuda",
    ):
        self._device = self._resolve_device(device)
        resolved_attn = self._resolve_attn_implementation(attn_implementation, self._device)
        model_dtype = torch.bfloat16 if self._device.startswith("cuda") else torch.float32

        logger.info(
            "Loading zero-shot model '%s' (device=%s, dtype=%s, attn=%s, max_tokens=%d)",
            model_id,
            self._device,
            model_dtype,
            resolved_attn,
            max_tokens,
        )
        self._tokenizer = self._load_tokenizer(model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=model_dtype,
            attn_implementation=resolved_attn,
        ).to(self._device).eval()

        self._yes_ids = self._collect_single_token_ids(
            ("Yes", "yes", "YES", " Yes", " yes", " YES")
        )
        self._no_ids = self._collect_single_token_ids(
            ("No", "no", "NO", " No", " no", " NO")
        )
        if not self._yes_ids or not self._no_ids:
            raise ValueError(f"Tokenizer for {model_id} lacks single-token Yes/No IDs.")

        self._forward_kwargs = self._detect_forward_kwargs()
        self._prompt_builder = ZeroShotPromptBuilder(self._tokenizer, max_tokens=max_tokens)
        self._batcher = TokenBudgetBatcher(
            max_batch_tokens=max_batch_tokens,
            max_batch_size=max_batch_size,
            max_seq_tokens=max_tokens,
        )
        self._truncation_history: list[SplitTruncationStats] = []

        logger.info(
            "Scorer ready (yes_ids=%s, no_ids=%s, max_code_tokens=%d, forward_kwargs=%s)",
            self._yes_ids,
            self._no_ids,
            self._prompt_builder.max_code_tokens,
            self._forward_kwargs,
        )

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

    @torch.inference_mode()
    def score_probabilities(
        self, samples: Sequence[CodeSample], split_name: str = "unknown"
    ) -> np.ndarray:
        if not samples:
            return np.empty(0, dtype=np.float64)

        encoded_prompts = self._encode_and_log_truncations(samples, split_name)
        prompt_ids = [ep.input_ids for ep in encoded_prompts]
        batches = self._batcher.build_batches([len(seq) for seq in prompt_ids])

        logger.info(
            "[%s] Scoring %d functions across %d token-budget batches",
            split_name,
            len(samples),
            len(batches),
        )

        log_odds = np.zeros(len(prompt_ids), dtype=np.float64)
        for batch_indices in tqdm(batches, desc=f"Scoring [{split_name}]", leave=False):
            batch_seqs = [prompt_ids[idx] for idx in batch_indices]
            scores = self._score_batch(batch_seqs)
            for orig_idx, score in zip(batch_indices, scores):
                log_odds[orig_idx] = score

        return 1.0 / (1.0 + np.exp(-np.clip(log_odds, -60.0, 60.0)))

    def _encode_and_log_truncations(
        self, samples: Sequence[CodeSample], split_name: str
    ) -> list[EncodedPrompt]:
        encoded_prompts: list[EncodedPrompt] = []
        truncated_indices: list[int] = []

        for sample in samples:
            encoded = self._prompt_builder.build(sample)
            encoded_prompts.append(encoded)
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
        self._truncation_history.append(stats)

        logger.info(
            "[%s] Total truncated functions in split: %d / %d (unique across splits=%d) | truncated idxs=%s",
            split_name,
            stats.truncated_count,
            stats.total_samples,
            len(self.unique_truncated_indices),
            truncated_indices,
        )
        return encoded_prompts

    def _score_batch(self, batch_seqs: list[list[int]]) -> list[float]:
        input_ids, attention_mask = self._left_pad_batch(batch_seqs)
        if self._device.startswith("cuda"):
            input_ids = input_ids.pin_memory().to(self._device, non_blocking=True)
            attention_mask = attention_mask.pin_memory().to(self._device, non_blocking=True)
        else:
            input_ids = input_ids.to(self._device)
            attention_mask = attention_mask.to(self._device)

        logits = self._model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **self._forward_kwargs,
        ).logits[:, -1, :].float()

        log_probs = torch.log_softmax(logits, dim=-1)
        log_p_yes = torch.logsumexp(log_probs[:, self._yes_ids], dim=-1)
        log_p_no = torch.logsumexp(log_probs[:, self._no_ids], dim=-1)
        return (log_p_yes - log_p_no).cpu().tolist()

    def _left_pad_batch(self, batch_seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        raw_max = max(len(seq) for seq in batch_seqs)
        max_len = self._batcher.aligned_length(raw_max)
        pad_id = self._tokenizer.pad_token_id

        input_ids = torch.full((len(batch_seqs), max_len), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(batch_seqs), max_len), dtype=torch.long)

        for row, seq in enumerate(batch_seqs):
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

    def _collect_single_token_ids(self, variants: tuple[str, ...]) -> list[int]:
        ids: set[int] = set()
        for word in variants:
            encoded = self._tokenizer.encode(word, add_special_tokens=False)
            if len(encoded) == 1:
                ids.add(encoded[0])
        return sorted(ids)

    def _detect_forward_kwargs(self) -> dict[str, int | bool]:
        params = inspect.signature(self._model.forward).parameters
        kwargs: dict[str, int | bool] = {}
        if "use_cache" in params:
            kwargs["use_cache"] = False
        if "logits_to_keep" in params:
            kwargs["logits_to_keep"] = 1
        elif "num_logits_to_keep" in params:
            kwargs["num_logits_to_keep"] = 1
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
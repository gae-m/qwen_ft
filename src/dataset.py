# Matches string/char literals first (preserved), then single/multi-line comments (stripped)
from collections import defaultdict
import torch
import re
from typing import Any

_C_COMMENT_OR_STRING_RE = re.compile(
    r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/)'
)


def strip_comments_keep_layout(code: str) -> str:
    """Strips C/C++ comments while keeping string literals and line indentation intact."""
    def _replacer(match: re.Match[str]) -> str:
        token = match.group(0)
        return token if token.startswith(('"', "'")) else ""

    cleaned = _C_COMMENT_OR_STRING_RE.sub(_replacer, code)
    return "\n".join(line.rstrip() for line in cleaned.splitlines() if line.strip())


def tokenize_function_with_eos(
    code: str,
    tokenizer,
    max_tokens: int = 8192,
) -> list[int]:
    """
    Tokenizes a full C/C++ function as one sequence ending with `eos_token_id`.
    Uses Head-and-Tail truncation only if the function exceeds `max_tokens`.
    """
    eos_id = tokenizer.eos_token_id
    max_body = max_tokens - 1

    ids: list[int] = tokenizer(code, add_special_tokens=False, truncation=False)["input_ids"]
    if len(ids) > max_body:
        half = max_body // 2
        ids = ids[:half] + ids[-(max_body - half) :]

    return ids + [eos_id]


def build_paired_primevul_dataset(
    raw_paired_records: list[dict[str, Any]],
    tokenizer,
    max_tokens: int = 8192,
) -> list[dict[str, Any]]:
    """
    Groups records by `commit_id` (order-independent) and matches each vulnerable
    function (`target=1`) 1-to-1 with its patched twin (`target=0`) via lexical similarity.
    """
    by_commit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in raw_paired_records:
        cid = rec.get("commit_id")
        if cid is not None:
            by_commit[cid].append(rec)

    paired_examples: list[dict[str, Any]] = []

    for cid, records in by_commit.items():
        vulns = [r for r in records if r["target"] == 1]
        patches = [r for r in records if r["target"] == 0]
        used_patch_indices: set[int] = set()

        for v_rec in vulns:
            v_clean = strip_comments_keep_layout(v_rec["func"])
            best_idx = -1
            best_ratio = 0.0

            # Find the best-matching patched twin within the same commit
            for p_idx, p_rec in enumerate(patches):
                if p_idx in used_patch_indices:
                    continue
                p_clean = strip_comments_keep_layout(p_rec["func"])
                ratio = difflib.SequenceMatcher(None, v_clean[:1024], p_clean[:1024]).quick_ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_idx = p_idx

            if best_idx == -1 or best_ratio < 0.5:
                continue

            used_patch_indices.add(best_idx)
            p_clean = strip_comments_keep_layout(patches[best_idx]["func"])

            # Skip comment-only patches or pairs that become identical after truncation
            if v_clean == p_clean:
                continue

            vuln_ids = tokenize_function_with_eos(v_clean, tokenizer, max_tokens=max_tokens)
            patch_ids = tokenize_function_with_eos(p_clean, tokenizer, max_tokens=max_tokens)
            if vuln_ids == patch_ids:
                continue

            paired_examples.append(
                {
                    "vuln_input_ids": vuln_ids,
                    "patch_input_ids": patch_ids,
                    "length": max(len(vuln_ids), len(patch_ids)),
                }
            )

    return paired_examples


def paired_sequence_collator(
    features: list[dict[str, Any]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Unpacks `P` pairs into `2 * P` right-padded sequences `[vuln_0, patch_0, ...]`."""
    sequences: list[list[int]] = []
    labels: list[float] = []

    for item in features:
        sequences.append(item["vuln_input_ids"])
        labels.append(1.0)

        sequences.append(item["patch_input_ids"])
        labels.append(0.0)

    batch_size = len(sequences)
    raw_max_len = max(len(seq) for seq in sequences)
    max_seq_len = ((raw_max_len + 63) // 64) * 64

    input_ids = torch.full((batch_size, max_seq_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.long)

    for idx, seq in enumerate(sequences):
        seq_len = len(seq)
        input_ids[idx, :seq_len] = torch.tensor(seq, dtype=torch.long)
        attention_mask[idx, :seq_len] = 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": torch.tensor(labels, dtype=torch.float32),
        "is_paired": torch.ones(batch_size, dtype=torch.bool),
    }
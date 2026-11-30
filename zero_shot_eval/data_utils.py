from collections import defaultdict
from dataclasses import dataclass
import difflib
import json
import logging
from pathlib import Path
import re
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CodeSample:
    """Single C/C++ function record from PrimeVul (`idx` uses dataset `idx` or 0-based line index)."""

    idx: int
    func: str
    target: int
    commit_id: str | None = None


@dataclass(frozen=True)
class CodePair:
    """Matched `(vulnerable, patched)` function pair."""

    vulnerable: CodeSample
    patched: CodeSample


class CCodeCleaner:
    """Strips C/C++ comments while keeping string literals and indentation intact."""

    _TOKEN_PATTERN = re.compile(
        r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/)'
    )

    @classmethod
    def clean(cls, code: str) -> str:
        def _keep_strings_only(match: re.Match[str]) -> str:
            token = match.group(0)
            return token if token.startswith(('"', "'")) else ""

        stripped = cls._TOKEN_PATTERN.sub(_keep_strings_only, code)
        return "\n".join(line.rstrip() for line in stripped.splitlines() if line.strip())


class PrimeVulLoader:
    """Loads unpaired samples and extracts 1-to-1 function pairs from PrimeVul JSONL files."""

    # def __init__(self, similarity_threshold: float = 0.50):
    #     self._similarity_threshold = similarity_threshold

    def load_samples(self, path: Path) -> list[CodeSample]:
        logger.info("Loading samples from %s", path)
        samples: list[CodeSample] = []

        with open(path, "r", encoding="utf-8") as handle:
            for line_idx, line in enumerate(handle):
                if line.strip():
                    samples.append(self._parse_record(json.loads(line), line_idx))

        pos_count = sum(1 for s in samples if s.target == 1)
        logger.info(
            "Loaded %d samples from %s (vulnerable=%d, benign=%d)",
            len(samples),
            path.name,
            pos_count,
            len(samples) - pos_count,
        )
        return samples

    # def load_pairs(self, path: Path) -> list[CodePair]:
    #     samples = self.load_samples(path)
    #     adjacent_pairs, consumed = self._match_adjacent_pairs(samples, require_commit_id=True)
    #     remaining = [s for idx, s in enumerate(samples) if idx not in consumed]

    #     keyed = [s for s in remaining if s.commit_id is not None]
    #     unkeyed = [s for s in remaining if s.commit_id is None]

    #     grouped_pairs = self._match_grouped_pairs(keyed)
    #     unkeyed_pairs, _ = self._match_adjacent_pairs(unkeyed, require_commit_id=False)

    #     all_pairs = adjacent_pairs + grouped_pairs + unkeyed_pairs
    #     unmatched_records = len(samples) - (2 * len(all_pairs))
    #     logger.info(
    #         "Extracted %d pairs from %s (adjacent=%d, commit_grouped=%d, unkeyed=%d, unmatched_records=%d)",
    #         len(all_pairs),
    #         path.name,
    #         len(adjacent_pairs),
    #         len(grouped_pairs),
    #         len(unkeyed_pairs),
    #         unmatched_records,
    #     )
    #     return all_pairs

    def load_pairs(self, path: Path) -> list[CodePair]:
        samples = self.load_samples(path)
        if len(samples) % 2 != 0:
            raise ValueError(
                f"Paired dataset {path} contains an odd number of records ({len(samples)}); "
                "expected consecutive (vulnerable, patched) pairs."
            )

        pairs = [
            self._build_consecutive_pair(samples[idx], samples[idx + 1], idx, path)
            for idx in range(0, len(samples), 2)
        ]
        logger.info("Loaded %d consecutive pairs from %s", len(pairs), path.name)
        return pairs

    @staticmethod
    def _build_consecutive_pair(
        first: CodeSample,
        second: CodeSample,
        row_offset: int,
        path: Path,
    ) -> CodePair:
        if {first.target, second.target} != {0, 1}:
            raise ValueError(
                f"Invalid consecutive pair at rows ({row_offset}, {row_offset + 1}) in {path}: "
                f"expected opposite targets {{0, 1}}, got ({first.target}, {second.target}) "
                f"for sample idxs ({first.idx}, {second.idx})."
            )

        if (
            first.commit_id is not None
            and second.commit_id is not None
            and first.commit_id != second.commit_id
        ):
            raise ValueError(
                "Consecutive pair at rows (%d, %d) in %s has mismatched commit_ids (%s != %s)",
                row_offset,
                row_offset + 1,
                path.name,
                first.commit_id,
                second.commit_id,
            )

        vuln, patch = (first, second) if first.target == 1 else (second, first)
        return CodePair(vulnerable=vuln, patched=patch)

    @staticmethod
    def flatten_pairs(pairs: list[CodePair]) -> tuple[list[CodeSample], np.ndarray]:
        """Flattens pairs into `[vuln_0..vuln_n, patch_0..patch_n]` preserving each sample's `idx`."""
        samples = [p.vulnerable for p in pairs] + [p.patched for p in pairs]
        labels = np.concatenate(
            [np.ones(len(pairs), dtype=np.int64), np.zeros(len(pairs), dtype=np.int64)]
        )
        return samples, labels

    @staticmethod
    def _parse_record(raw: dict[str, Any], fallback_idx: int) -> CodeSample:
        raw_idx = raw.get("idx")
        sample_idx = int(raw_idx) if raw_idx is not None else fallback_idx
        return CodeSample(
            idx=sample_idx,
            func=raw.get("func") or "",
            target=int(raw["target"]),
            commit_id=raw.get("commit_id"),
        )

    # def _compute_similarity(self, clean_a: str, clean_b: str) -> float:
    #     """Uses `quick_ratio()` as an O(N) upper-bound pre-filter before exact sequence `ratio()`."""
    #     matcher = difflib.SequenceMatcher(None, clean_a, clean_b)
    #     if matcher.quick_ratio() < self._similarity_threshold:
    #         return 0.0
    #     return matcher.ratio()

    # def _is_same_function(self, sample_a: CodeSample, sample_b: CodeSample) -> bool:
    #     clean_a = CCodeCleaner.clean(sample_a.func)[:1024]
    #     clean_b = CCodeCleaner.clean(sample_b.func)[:1024]
    #     return self._compute_similarity(clean_a, clean_b) >= self._similarity_threshold

    # def _match_adjacent_pairs(
    #     self,
    #     samples: list[CodeSample],
    #     require_commit_id: bool,
    # ) -> tuple[list[CodePair], set[int]]:
    #     pairs: list[CodePair] = []
    #     consumed: set[int] = set()
    #     idx = 0

    #     while idx < len(samples) - 1:
    #         first, second = samples[idx], samples[idx + 1]
    #         commit_ok = (
    #             (first.commit_id is not None and first.commit_id == second.commit_id)
    #             if require_commit_id
    #             else (first.commit_id == second.commit_id)
    #         )
    #         opposite_labels = {first.target, second.target} == {0, 1}

    #         if commit_ok and opposite_labels and self._is_same_function(first, second):
    #             vuln, patch = (first, second) if first.target == 1 else (second, first)
    #             pairs.append(CodePair(vulnerable=vuln, patched=patch))
    #             consumed.update((idx, idx + 1))
    #             idx += 2
    #         else:
    #             idx += 1

    #     return pairs, consumed

    # def _match_grouped_pairs(self, samples: list[CodeSample]) -> list[CodePair]:
    #     by_commit: dict[str, list[CodeSample]] = defaultdict(list)
    #     for sample in samples:
    #         if sample.commit_id is not None:
    #             by_commit[sample.commit_id].append(sample)

    #     pairs: list[CodePair] = []
    #     for group in by_commit.values():
    #         vulns = [s for s in group if s.target == 1]
    #         patches = [s for s in group if s.target == 0]
    #         used_patches: set[int] = set()

    #         for vuln in vulns:
    #             best_idx = self._find_best_patch_index(vuln, patches, used_patches)
    #             if best_idx is not None:
    #                 used_patches.add(best_idx)
    #                 pairs.append(CodePair(vulnerable=vuln, patched=patches[best_idx]))

    #     return pairs

    # def _find_best_patch_index(
    #     self,
    #     vuln: CodeSample,
    #     patches: list[CodeSample],
    #     used_indices: set[int],
    # ) -> int | None:
    #     clean_vuln = CCodeCleaner.clean(vuln.func)[:1024]
    #     best_idx: int | None = None
    #     best_ratio = self._similarity_threshold

    #     for idx, patch in enumerate(patches):
    #         if idx in used_indices:
    #             continue
    #         clean_patch = CCodeCleaner.clean(patch.func)[:1024]
    #         ratio = self._compute_similarity(clean_vuln, clean_patch)
    #         if ratio >= best_ratio:
    #             best_ratio = ratio
    #             best_idx = idx

    #     return best_idx
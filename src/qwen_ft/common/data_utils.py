from dataclasses import dataclass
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
    commit_id: str | None


@dataclass(frozen=True)
class CodePair:
    """Matched `(vulnerable, patched)` function pair from consecutive dataset rows."""

    vulnerable: CodeSample
    patched: CodeSample


class CCodeCleaner:
    """Strips C/C++ comments while preserving string literals and indentation."""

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
    """Loads unpaired samples and consecutive `(2k, 2k+1)` function pairs from PrimeVul JSONL files."""

    def load_samples(self, path: Path) -> list[CodeSample]:
        logger.info("Loading samples from %s", path)
        samples: list[CodeSample] = []

        with open(path, "r", encoding="utf-8") as handle:
            for line_idx, line in enumerate(handle):
                if line.strip():
                    samples.append(self._parse_record(json.loads(line), line_idx, path))

        pos_count = sum(1 for s in samples if s.target == 1)
        logger.info(
            "Loaded %d samples from %s (vulnerable=%d, benign=%d)",
            len(samples),
            path.name,
            pos_count,
            len(samples) - pos_count,
        )
        return samples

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
    def flatten_pairs(pairs: list[CodePair]) -> tuple[list[CodeSample], np.ndarray]:
        """Flattens pairs into `[vuln_0..vuln_n, patch_0..patch_n]` preserving each sample's `idx`."""
        samples = [p.vulnerable for p in pairs] + [p.patched for p in pairs]
        labels = np.concatenate(
            [np.ones(len(pairs), dtype=np.int64), np.zeros(len(pairs), dtype=np.int64)]
        )
        return samples, labels

    @staticmethod
    def _parse_record(raw: dict[str, Any], fallback_idx: int, path: Path) -> CodeSample:
        if "target" not in raw:
            raise ValueError(f"Missing required 'target' field at record {fallback_idx} in {path}")

        target = int(raw["target"])
        if target not in (0, 1):
            raise ValueError(
                f"Invalid 'target' value ({target}) at record {fallback_idx} in {path}; expected 0 or 1."
            )

        raw_idx = raw.get("idx")
        sample_idx = int(raw_idx) if raw_idx is not None else fallback_idx
        return CodeSample(
            idx=sample_idx,
            func=raw.get("func") or "",
            target=target,
            commit_id=raw.get("commit_id"),
        )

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
            logger.warning(
                "Consecutive pair at rows (%d, %d) in %s has mismatched commit_ids (%s != %s)",
                row_offset,
                row_offset + 1,
                path.name,
                first.commit_id,
                second.commit_id,
            )

        vuln, patch = (first, second) if first.target == 1 else (second, first)
        return CodePair(vulnerable=vuln, patched=patch)
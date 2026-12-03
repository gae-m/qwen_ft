from pathlib import Path
from typing import Protocol


class EvaluationSettings(Protocol):
    """Structural contract required by `PrimeVulEvaluationPipeline` (ISP/DIP)."""

    @property
    def model_id(self) -> str:
        ...

    @property
    def valid_file(self) -> Path | None:
        ...

    @property
    def test_file(self) -> Path:
        ...

    @property
    def valid_paired_file(self) -> Path | None:
        ...

    @property
    def test_paired_file(self) -> Path:
        ...

    @property
    def max_fpr(self) -> float:
        ...

    @property
    def default_threshold(self) -> float:
        ...


def parse_optional_path(value: str) -> Path | None:
    """Converts CLI string flags ('none', 'null', or empty) to `None`, otherwise `Path`."""
    return None if value.strip().lower() in ("", "none", "null") else Path(value)
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


class EvaluationSettings(Protocol):
    """Structural contract required by `ZeroShotEvaluationPipeline` (ISP/DIP)."""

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


@dataclass(frozen=True)
class EvaluationConfig:
    """Single source of truth for zero-shot PrimeVul evaluation configuration."""

    model_id: str = "Qwen/Qwen2.5-Coder-3B-Instruct"
    valid_file: Path | None = None
    test_file: Path = Path("data/primevul_test.jsonl")
    valid_paired_file: Path | None = None
    test_paired_file: Path = Path("data/primevul_test_paired.jsonl")
    output_json: Path = Path("zeroshot_eval_results.json")
    log_file: Path = Path("zeroshot_eval.log")
    log_level: str = "INFO"
    max_tokens: int = 16834
    max_batch_tokens: int = 32768
    max_batch_size: int = 32
    max_fpr: float = 0.005
    default_threshold: float = 0.50
    attn_implementation: str = "flash_attention_2"
    device: str = "cuda"
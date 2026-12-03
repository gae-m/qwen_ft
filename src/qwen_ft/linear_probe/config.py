from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProbePipelineConfig:
    """Single source of truth for Phase 2 frozen-backbone linear probe training and evaluation."""

    model_id: str = "Qwen/Qwen2.5-Coder-3B"
    train_file: Path = Path("data/primevul_train.jsonl")
    valid_file: Path = Path("data/primevul_valid.jsonl")
    test_file: Path = Path("data/primevul_test.jsonl")
    valid_paired_file: Path | None = Path("data/primevul_valid_paired.jsonl")
    test_paired_file: Path = Path("data/primevul_test_paired.jsonl")
    cache_dir: Path | None = Path("cache/qwen3b_embeddings")
    checkpoint_path: Path = Path("checkpoints/qwen3b_bce_linear_head.pt")
    output_json: Path = Path("probe_bce_eval_results.json")
    log_file: Path = Path("probe_bce_eval.log")
    log_level: str = "INFO"
    max_tokens: int = 16834
    max_batch_tokens: int = 32768
    max_batch_size: int = 32
    eval_batch_size: int = 4096
    max_fpr: float = 0.005
    default_threshold: float = 0.50
    attn_implementation: str = "flash_attention_2"
    device: str = "cuda"
    # Linear probe training hyperparameters
    epochs: int = 25
    train_batch_size: int = 256
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    dropout: float = 0.0
    pos_weight_mode: str = "sqrt"
    grad_clip_norm: float = 1.0
    seed: int = 42
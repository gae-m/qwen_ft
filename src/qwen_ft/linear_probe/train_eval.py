import argparse
from dataclasses import replace
import logging
from pathlib import Path

from ..common.config import parse_optional_path
from ..common.data_utils import PrimeVulLoader
from ..common.logging_utils import LoggingConfigurator
from ..common.pipeline import PrimeVulEvaluationPipeline
from ..common.reporting import ConsoleReporter, JsonReporter
from .backbone import QwenFrozenBackbone
from .config import ProbePipelineConfig
from .model import LinearProbeScorer
from .trainer import BCEProbeTrainer, ProbeTrainingConfig

logger = logging.getLogger(__name__)


def validate_all_inputs(config: ProbePipelineConfig) -> None:
    """Verifies training and evaluation dataset paths exist before loading the model."""
    if not config.train_file.is_file():
        raise FileNotFoundError(f"Configured --train_file does not exist: {config.train_file}")
    if not config.valid_file.is_file():
        raise FileNotFoundError(f"Configured --valid_file does not exist: {config.valid_file}")
    PrimeVulEvaluationPipeline.validate_inputs(config)


def parse_args() -> ProbePipelineConfig:
    """Builds ProbePipelineConfig from defaults, overriding only flags passed on the CLI."""
    defaults = ProbePipelineConfig()
    parser = argparse.ArgumentParser(
        description="Phase 2: Train and Evaluate a Linear Probe on Frozen Qwen2.5-Coder-3B",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--model_id", type=str, help=f"Base model ID (default: {defaults.model_id})")
    parser.add_argument("--train_file", type=Path, help=f"Path to primevul_train.jsonl (default: {defaults.train_file})")
    parser.add_argument("--valid_file", type=Path, help=f"Path to primevul_valid.jsonl (default: {defaults.valid_file})")
    parser.add_argument("--test_file", type=Path, help=f"Path to primevul_test.jsonl (default: {defaults.test_file})")
    parser.add_argument("--valid_paired_file", type=parse_optional_path, help=f"Path to primevul_valid_paired.jsonl or 'none' (default: {defaults.valid_paired_file})")
    parser.add_argument("--test_paired_file", type=Path, help=f"Path to primevul_test_paired.jsonl (default: {defaults.test_paired_file})")
    parser.add_argument("--cache_dir", type=parse_optional_path, help=f"Directory to cache extracted embeddings or 'none' (default: {defaults.cache_dir})")
    parser.add_argument("--checkpoint_path", type=Path, help=f"Path to save trained linear head (default: {defaults.checkpoint_path})")
    parser.add_argument("--output_json", type=Path, help=f"Output JSON report path (default: {defaults.output_json})")
    parser.add_argument("--log_file", type=Path, help=f"Output log file path (default: {defaults.log_file})")
    parser.add_argument("--log_level", type=str, choices=["DEBUG", "INFO", "WARNING", "ERROR"], help=f"Logging level (default: {defaults.log_level})")
    parser.add_argument("--max_tokens", type=int, help=f"Max sequence tokens before Head-and-Tail truncation (default: {defaults.max_tokens})")
    parser.add_argument("--max_batch_tokens", type=int, help=f"Max padded tokens per backbone batch (default: {defaults.max_batch_tokens})")
    parser.add_argument("--max_batch_size", type=int, help=f"Max sequences per backbone batch (default: {defaults.max_batch_size})")
    parser.add_argument("--eval_batch_size", type=int, help=f"Batch size for scoring cached embeddings through the probe head (default: {defaults.eval_batch_size})")
    parser.add_argument("--max_fpr", type=float, help=f"Max tolerated FPR for VD-S operating point (default: {defaults.max_fpr})")
    parser.add_argument("--default_threshold", type=float, help=f"Fallback decision threshold (default: {defaults.default_threshold})")
    parser.add_argument("--attn_impl", dest="attn_implementation", type=str, help=f"Attention backend (default: {defaults.attn_implementation})")
    parser.add_argument("--device", type=str, help=f"Target compute device (default: {defaults.device})")
    parser.add_argument("--epochs", type=int, help=f"Linear probe training epochs (default: {defaults.epochs})")
    parser.add_argument("--train_batch_size", type=int, help=f"Linear probe training batch size (default: {defaults.train_batch_size})")
    parser.add_argument("--learning_rate", type=float, help=f"AdamW learning rate (default: {defaults.learning_rate})")
    parser.add_argument("--weight_decay", type=float, help=f"AdamW weight decay (default: {defaults.weight_decay})")
    parser.add_argument("--dropout", type=float, help=f"Dropout before linear layer (default: {defaults.dropout})")
    parser.add_argument("--pos_weight_mode", type=str, help=f"Positive class weighting: 'none', 'sqrt', 'balanced', or float (default: {defaults.pos_weight_mode})")
    parser.add_argument("--grad_clip_norm", type=float, help=f"Gradient clipping max norm (default: {defaults.grad_clip_norm})")
    parser.add_argument("--seed", type=int, help=f"Random seed (default: {defaults.seed})")

    cli_overrides = vars(parser.parse_args())
    return replace(defaults, **cli_overrides)


def main() -> None:
    config = parse_args()
    LoggingConfigurator.configure(log_file=config.log_file, level_name=config.log_level)
    validate_all_inputs(config)

    loader = PrimeVulLoader()
    backbone = QwenFrozenBackbone(
        model_id=config.model_id,
        max_tokens=config.max_tokens,
        max_batch_tokens=config.max_batch_tokens,
        max_batch_size=config.max_batch_size,
        attn_implementation=config.attn_implementation,
        device=config.device,
        cache_dir=config.cache_dir,
    )

    # 1. Extract (or reload cached) final-token representations for train and validation splits.
    train_samples = loader.load_samples(config.train_file)
    train_features = backbone.extract_features(
        train_samples, split_name=config.train_file.stem, record_truncation=False
    )

    valid_samples = loader.load_samples(config.valid_file)
    valid_features = backbone.extract_features(
        valid_samples, split_name=config.valid_file.stem, record_truncation=False
    )

    # 2. Train only the linear classification head with BCEWithLogitsLoss.
    train_cfg = ProbeTrainingConfig(
        epochs=config.epochs,
        batch_size=config.train_batch_size,
        eval_batch_size=config.eval_batch_size,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        dropout=config.dropout,
        pos_weight_mode=config.pos_weight_mode,
        grad_clip_norm=config.grad_clip_norm,
        max_fpr=config.max_fpr,
        seed=config.seed,
    )
    trainer = BCEProbeTrainer(config=train_cfg, device=config.device)
    trained_head, summary = trainer.train(
        train_features=train_features,
        valid_features=valid_features,
        model_id=config.model_id,
        max_tokens=config.max_tokens,
        checkpoint_path=config.checkpoint_path,
    )
    logger.info(
        "Linear probe training complete (best_epoch=%d, best_val_pr_auc=%.4f, best_val_roc_auc=%.4f, best_val_f1=%.4f)",
        summary.best_epoch,
        summary.best_valid_pr_auc,
        summary.best_valid_roc_auc,
        summary.best_valid_f1,
    )

    # 3. Evaluate on Step 1 (Unpaired) and Step 2 (Paired) using the shared evaluation pipeline.
    scorer = LinearProbeScorer(
        backbone=backbone,
        head=trained_head,
        device=config.device,
        eval_batch_size=config.eval_batch_size,
    )
    eval_config = replace(config, model_id=f"{config.model_id} [linear-probe:bce]")
    eval_pipeline = PrimeVulEvaluationPipeline(
        config=eval_config,
        scorer=scorer,
        loader=loader,
    )
    report = eval_pipeline.run()
    ConsoleReporter.print_report(report)
    JsonReporter.save(report, config.output_json)


if __name__ == "__main__":
    main()
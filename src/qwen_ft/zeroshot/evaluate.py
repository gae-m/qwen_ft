import argparse
from dataclasses import replace
from pathlib import Path

from ..common.config import parse_optional_path
from ..common.data_utils import PrimeVulLoader
from ..common.logging_utils import LoggingConfigurator
from ..common.pipeline import PrimeVulEvaluationPipeline
from ..common.reporting import ConsoleReporter, JsonReporter
from .config import ZeroShotConfig
from .scorer import QwenZeroShotScorer


def parse_args() -> ZeroShotConfig:
    """Builds ZeroShotConfig from defaults, overriding only flags passed via CLI."""
    defaults = ZeroShotConfig()
    parser = argparse.ArgumentParser(
        description="Phase 1: Two-Step Zero-Shot PrimeVul Evaluation",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--model_id",
        type=str,
        help=f"Hugging Face instruct model ID (default: {defaults.model_id})",
    )
    parser.add_argument(
        "--valid_file",
        type=parse_optional_path,
        help=f"Path to primevul_valid.jsonl or 'none' (default: {defaults.valid_file})",
    )
    parser.add_argument(
        "--test_file",
        type=Path,
        help=f"Path to primevul_test.jsonl (default: {defaults.test_file})",
    )
    parser.add_argument(
        "--valid_paired_file",
        type=parse_optional_path,
        help=f"Path to primevul_valid_paired.jsonl or 'none' (default: {defaults.valid_paired_file})",
    )
    parser.add_argument(
        "--test_paired_file",
        type=Path,
        help=f"Path to primevul_test_paired.jsonl (default: {defaults.test_paired_file})",
    )
    parser.add_argument(
        "--output_json",
        type=Path,
        help=f"Output JSON report path (default: {defaults.output_json})",
    )
    parser.add_argument(
        "--log_file",
        type=Path,
        help=f"Output log file path (default: {defaults.log_file})",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help=f"Logging level (default: {defaults.log_level})",
    )
    parser.add_argument(
        "--max_tokens",
        type=int,
        help=f"Maximum total prompt tokens before Head-and-Tail truncation (default: {defaults.max_tokens})",
    )
    parser.add_argument(
        "--max_batch_tokens",
        type=int,
        help=f"Maximum padded tokens per inference batch (default: {defaults.max_batch_tokens})",
    )
    parser.add_argument(
        "--max_batch_size",
        type=int,
        help=f"Maximum sequences per inference batch (default: {defaults.max_batch_size})",
    )
    parser.add_argument(
        "--max_fpr",
        type=float,
        help=f"Maximum tolerated FPR for VD-S operating point (default: {defaults.max_fpr})",
    )
    parser.add_argument(
        "--default_threshold",
        type=float,
        help=f"Fallback decision threshold when validation splits are omitted (default: {defaults.default_threshold})",
    )
    parser.add_argument(
        "--attn_impl",
        dest="attn_implementation",
        type=str,
        help=f"Attention backend implementation (default: {defaults.attn_implementation})",
    )
    parser.add_argument(
        "--device",
        type=str,
        help=f"Target compute device, e.g. 'cuda', 'cuda:0', or 'cpu' (default: {defaults.device})",
    )

    cli_overrides = vars(parser.parse_args())
    return replace(defaults, **cli_overrides)


def main() -> None:
    config = parse_args()
    LoggingConfigurator.configure(log_file=config.log_file, level_name=config.log_level)
    PrimeVulEvaluationPipeline.validate_inputs(config)

    scorer = QwenZeroShotScorer(
        model_id=config.model_id,
        max_tokens=config.max_tokens,
        max_batch_tokens=config.max_batch_tokens,
        max_batch_size=config.max_batch_size,
        attn_implementation=config.attn_implementation,
        device=config.device,
    )
    pipeline = PrimeVulEvaluationPipeline(
        config=config,
        scorer=scorer,
        loader=PrimeVulLoader(),
    )

    report = pipeline.run()
    ConsoleReporter.print_report(report)
    JsonReporter.save(report, config.output_json)


if __name__ == "__main__":
    main()
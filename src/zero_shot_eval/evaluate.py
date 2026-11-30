import argparse
import logging
from pathlib import Path

import numpy as np

from config import EvaluationConfig
from data_utils import PrimeVulLoader
from logging_utils import LoggingConfigurator
from metrics import (
    CalibrationResult,
    PairedEvaluator,
    ThresholdCalibrator,
    UnpairedEvaluator,
)
from reporting import (
    ConsoleReporter,
    EvaluationReport,
    JsonReporter,
    PairedEvaluationResult,
    UnpairedEvaluationResult,
)
from scorer import QwenZeroShotScorer, VulnerabilityScorer

logger = logging.getLogger(__name__)


class ZeroShotEvaluationPipeline:
    """Orchestrates Step 1 (Unpaired) and Step 2 (Paired + Unpaired) zero-shot evaluation."""

    def __init__(
        self,
        config: EvaluationConfig,
        scorer: VulnerabilityScorer,
        loader: PrimeVulLoader,
    ):
        self._config = config
        self._scorer = scorer
        self._loader = loader
        self._calibrator = ThresholdCalibrator(max_fpr=config.max_fpr)
        self._unpaired_evaluator = UnpairedEvaluator(max_fpr=config.max_fpr)
        self._paired_evaluator = PairedEvaluator()

    @staticmethod
    def validate_inputs(config: EvaluationConfig) -> None:
        """Verifies all configured dataset paths exist before loading the model onto GPU."""
        paths_to_check = [
            ("test_file", config.test_file),
            ("test_paired_file", config.test_paired_file),
            ("valid_file", config.valid_file),
            ("valid_paired_file", config.valid_paired_file),
        ]
        for flag_name, path in paths_to_check:
            if path is not None and not path.is_file():
                raise FileNotFoundError(f"Configured --{flag_name} does not exist: {path}")

    def run(self) -> EvaluationReport:
        logger.info("Starting Step 1: Unpaired Evaluation")
        step1_result = self._run_unpaired_step()

        logger.info("Starting Step 2: Paired Evaluation")
        step2_result = self._run_paired_step()

        unique_idxs = self._scorer.unique_truncated_indices
        total_events = self._scorer.total_truncation_events
        logger.info(
            "Completed full evaluation pipeline (unique_truncated_functions=%d, total_truncation_events=%d)",
            len(unique_idxs),
            total_events,
        )
        return EvaluationReport(
            model_id=self._config.model_id,
            total_truncation_events=total_events,
            unique_truncated_functions=len(unique_idxs),
            unique_truncated_indices=unique_idxs,
            truncation_by_split=self._scorer.truncation_history,
            step1_unpaired_test=step1_result,
            step2_paired_test=step2_result,
        )

    def _run_unpaired_step(self) -> UnpairedEvaluationResult:
        calibration = self._calibrate_unpaired_split()
        test_samples = self._loader.load_samples(self._config.test_file)
        y_test = np.array([s.target for s in test_samples], dtype=np.int64)
        probs_test = self._scorer.score_probabilities(
            test_samples, split_name=self._config.test_file.stem
        )

        unpaired_metrics = self._unpaired_evaluator.evaluate(y_test, probs_test, calibration)
        return UnpairedEvaluationResult(
            calibration=calibration,
            unpaired_metrics=unpaired_metrics,
        )

    def _run_paired_step(self) -> PairedEvaluationResult:
        calibration = self._calibrate_paired_split()
        test_pairs = self._loader.load_pairs(self._config.test_paired_file)
        if not test_pairs:
            raise ValueError(f"No valid pairs extracted from {self._config.test_paired_file}")

        all_samples, y_all = self._loader.flatten_pairs(test_pairs)
        all_probs = self._scorer.score_probabilities(
            all_samples, split_name=self._config.test_paired_file.stem
        )

        num_pairs = len(test_pairs)
        vuln_probs = all_probs[:num_pairs]
        patch_probs = all_probs[num_pairs:]

        unpaired_metrics = self._unpaired_evaluator.evaluate(y_all, all_probs, calibration)
        paired_calibrated = self._paired_evaluator.evaluate(
            vuln_probs, patch_probs, calibration.tau_f1
        )
        paired_default = self._paired_evaluator.evaluate(
            vuln_probs, patch_probs, self._config.default_threshold
        )

        return PairedEvaluationResult(
            calibration=calibration,
            unpaired_metrics=unpaired_metrics,
            paired_metrics_calibrated=paired_calibrated,
            paired_metrics_default=paired_default,
        )

    def _calibrate_unpaired_split(self) -> CalibrationResult:
        if self._config.valid_file is None:
            logger.warning(
                "No --valid_file supplied; falling back to default threshold %.2f",
                self._config.default_threshold,
            )
            return self._default_calibration("default_threshold")

        valid_samples = self._loader.load_samples(self._config.valid_file)
        y_valid = np.array([s.target for s in valid_samples], dtype=np.int64)
        probs_valid = self._scorer.score_probabilities(
            valid_samples, split_name=self._config.valid_file.stem
        )
        return self._calibrator.calibrate(y_valid, probs_valid, self._config.valid_file.name)

    def _calibrate_paired_split(self) -> CalibrationResult:
        if self._config.valid_paired_file is None:
            logger.warning(
                "No --valid_paired_file supplied; falling back to default threshold %.2f",
                self._config.default_threshold,
            )
            return self._default_calibration("default_threshold")

        valid_pairs = self._loader.load_pairs(self._config.valid_paired_file)
        if not valid_pairs:
            raise ValueError(f"No valid pairs extracted from {self._config.valid_paired_file}")

        all_samples, y_valid = self._loader.flatten_pairs(valid_pairs)
        probs_valid = self._scorer.score_probabilities(
            all_samples, split_name=self._config.valid_paired_file.stem
        )
        return self._calibrator.calibrate(y_valid, probs_valid, self._config.valid_paired_file.name)

    def _default_calibration(self, source_name: str) -> CalibrationResult:
        tau = self._config.default_threshold
        return CalibrationResult(
            tau_f1=tau,
            valid_f1=0.0,
            tau_vds=tau,
            is_calibrated=False,
            calibration_source=source_name,
        )


def parse_args() -> EvaluationConfig:
    parser = argparse.ArgumentParser(description="Two-Step Zero-Shot PrimeVul Evaluation")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-Coder-3B-Instruct")
    parser.add_argument("--valid_file", type=Path, default=None, help="Path to primevul_valid.jsonl")
    parser.add_argument("--test_file", type=Path, required=True, help="Path to primevul_test.jsonl")
    parser.add_argument("--valid_paired_file", type=Path, default=None, help="Path to primevul_valid_paired.jsonl")
    parser.add_argument("--test_paired_file", type=Path, required=True, help="Path to primevul_test_paired.jsonl")
    parser.add_argument("--output_json", type=Path, default=Path("zeroshot_eval_results.json"))
    parser.add_argument("--log_file", type=Path, default=Path("zeroshot_eval.log"))
    parser.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--max_batch_tokens", type=int, default=32768)
    parser.add_argument("--max_batch_size", type=int, default=32)
    parser.add_argument("--max_fpr", type=float, default=0.005)
    parser.add_argument("--attn_impl", type=str, default="flash_attention_2")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    return EvaluationConfig(
        model_id=args.model_id,
        valid_file=args.valid_file,
        test_file=args.test_file,
        valid_paired_file=args.valid_paired_file,
        test_paired_file=args.test_paired_file,
        output_json=args.output_json,
        log_file=args.log_file,
        log_level=args.log_level,
        max_tokens=args.max_tokens,
        max_batch_tokens=args.max_batch_tokens,
        max_batch_size=args.max_batch_size,
        max_fpr=args.max_fpr,
        attn_implementation=args.attn_impl,
        device=args.device,
    )


def main() -> None:
    config = parse_args()
    LoggingConfigurator.configure(log_file=config.log_file, level_name=config.log_level)
    ZeroShotEvaluationPipeline.validate_inputs(config)

    scorer = QwenZeroShotScorer(
        model_id=config.model_id,
        max_tokens=config.max_tokens,
        max_batch_tokens=config.max_batch_tokens,
        max_batch_size=config.max_batch_size,
        attn_implementation=config.attn_implementation,
        device=config.device,
    )
    pipeline = ZeroShotEvaluationPipeline(
        config=config,
        scorer=scorer,
        # loader=PrimeVulLoader(similarity_threshold=config.similarity_threshold),
        loader=PrimeVulLoader(),
    )

    report = pipeline.run()
    ConsoleReporter.print_report(report)
    JsonReporter.save(report, config.output_json)


if __name__ == "__main__":
    main()
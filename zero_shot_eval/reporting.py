from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path
from typing import Any

from metrics import CalibrationResult, PairedMetrics, UnpairedMetrics
from scorer import SplitTruncationStats

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UnpairedEvaluationResult:
    """Results for Step 1 (`primevul_test` calibrated on `primevul_valid`)."""

    calibration: CalibrationResult
    unpaired_metrics: UnpairedMetrics


@dataclass(frozen=True)
class PairedEvaluationResult:
    """Results for Step 2 (`primevul_test_paired` calibrated on `primevul_valid_paired`)."""

    calibration: CalibrationResult
    unpaired_metrics: UnpairedMetrics
    paired_metrics_calibrated: PairedMetrics
    paired_metrics_default: PairedMetrics


@dataclass(frozen=True)
class EvaluationReport:
    """Complete two-step zero-shot PrimeVul evaluation report."""

    model_id: str
    total_truncation_events: int
    unique_truncated_functions: int
    unique_truncated_indices: list[int]
    truncation_by_split: list[SplitTruncationStats]
    step1_unpaired_test: UnpairedEvaluationResult
    step2_paired_test: PairedEvaluationResult


class ConsoleReporter:
    """Logs a readable summary of both evaluation steps to stdout and the log file."""

    @staticmethod
    def print_report(report: EvaluationReport) -> None:
        s1 = report.step1_unpaired_test
        s2 = report.step2_paired_test

        logger.info("Final Two-Step Evaluation Report:")
        lines = [
            "=" * 82,
            f"ZERO-SHOT PRIMEVUL EVALUATION: {report.model_id}",
            (
                f"Head-and-Tail Truncation Summary: unique_functions={report.unique_truncated_functions} "
                f"(total_events_across_splits={report.total_truncation_events})"
            ),
            "=" * 82,
            "[Step 1: Unpaired Evaluation -> primevul_test (calibrated on primevul_valid)]",
            ConsoleReporter._format_calibration(s1.calibration),
            ConsoleReporter._format_unpaired_block(s1.unpaired_metrics),
            "-" * 82,
            "[Step 2: Paired Evaluation -> primevul_test_paired (calibrated on primevul_valid_paired)]",
            ConsoleReporter._format_calibration(s2.calibration),
            ConsoleReporter._format_unpaired_block(s2.unpaired_metrics),
            ConsoleReporter._format_paired_row("At tau_F1", s2.paired_metrics_calibrated),
            ConsoleReporter._format_paired_row("At tau=0.50", s2.paired_metrics_default),
            "=" * 82,
        ]
        for line in lines:
            logger.info("%s", line)

    @staticmethod
    def _format_calibration(cal: CalibrationResult) -> str:
        status = f"Valid F1={cal.valid_f1 * 100:.2f}%" if cal.is_calibrated else "Default"
        return (
            f"  Calibration ({cal.calibration_source} | {status}): "
            f"tau_F1={cal.tau_f1:.4f} | tau_VDS={cal.tau_vds:.4f}"
        )

    @staticmethod
    def _format_unpaired_block(u: UnpairedMetrics) -> str:
        return (
            f"  Unpaired Metrics (n={u.num_samples}, tau={u.threshold:.4f}):\n"
            f"    F1: {u.f1 * 100:5.2f}% | Precision: {u.precision * 100:5.2f}% | Recall: {u.recall * 100:5.2f}%\n"
            f"    ROC-AUC: {u.roc_auc:.4f} | PR-AUC: {u.pr_auc:.4f}\n"
            f"    VD-S (calibrated): {u.vds_calibrated * 100:5.2f}% (FPR={u.fpr_at_vds_calibrated * 100:.2f}%) | "
            f"VD-S (operating point): {u.vds_operating_point * 100:5.2f}%"
        )

    @staticmethod
    def _format_paired_row(label: str, m: PairedMetrics) -> str:
        return (
            f"  Paired Metrics [{label:<11} | pairs={m.num_pairs} | tau={m.threshold:.4f}]:\n"
            f"    P-C: {m.p_c * 100:5.1f}% | P-V: {m.p_v * 100:5.1f}% | "
            f"P-B: {m.p_b * 100:5.1f}% | P-R: {m.p_r * 100:5.1f}% | "
            f"RankAcc: {m.pairwise_rank_acc * 100:5.1f}% | Margin: {m.mean_prob_margin:+.4f}"
        )


class JsonReporter:
    """Exports the evaluation report as strict RFC 8259 JSON (`NaN`/`Inf` -> `null`)."""

    @classmethod
    def save(cls, report: EvaluationReport, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = cls._sanitize_floats(asdict(report))
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, allow_nan=False)
        logger.info("Saved evaluation report to %s", output_path)

    @classmethod
    def _sanitize_floats(cls, value: Any) -> Any:
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: cls._sanitize_floats(v) for k, v in value.items()}
        if isinstance(value, list):
            return [cls._sanitize_floats(item) for item in value]
        return value
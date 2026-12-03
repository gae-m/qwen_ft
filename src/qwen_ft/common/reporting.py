from dataclasses import asdict, dataclass
import json
import logging
import math
from pathlib import Path
from typing import Any

from .batching import SplitTruncationStats
from .metrics import CalibrationResult, PairedMetrics, UnpairedMetrics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UnpairedEvaluationResult:
    """Results container for Step 1 unpaired evaluation."""

    calibration: CalibrationResult
    unpaired_metrics: UnpairedMetrics


@dataclass(frozen=True)
class PairedEvaluationResult:
    """Results container for Step 2 paired evaluation (including unpaired metrics)."""

    calibration: CalibrationResult
    unpaired_metrics: UnpairedMetrics
    paired_metrics_calibrated: PairedMetrics
    paired_metrics_default: PairedMetrics


@dataclass(frozen=True)
class EvaluationReport:
    """Top-level structured evaluation report across Step 1 and Step 2."""

    model_id: str
    total_truncation_events: int
    unique_truncated_functions: int
    unique_truncated_indices: list[int]
    truncation_by_split: list[SplitTruncationStats]
    step1_unpaired_test: UnpairedEvaluationResult
    step2_paired_test: PairedEvaluationResult


class ConsoleReporter:
    """Formats evaluation results to the active logger."""

    @staticmethod
    def print_report(report: EvaluationReport) -> None:
        s1 = report.step1_unpaired_test.unpaired_metrics
        s2_unpaired = report.step2_paired_test.unpaired_metrics
        s2_cal = report.step2_paired_test.paired_metrics_calibrated
        s2_def = report.step2_paired_test.paired_metrics_default

        logger.info("=" * 72)
        logger.info("EVALUATION SUMMARY | Model: %s", report.model_id)
        logger.info(
            "Head-and-Tail Truncation: %d unique functions (%d total events across splits)",
            report.unique_truncated_functions,
            report.total_truncation_events,
        )
        logger.info("-" * 72)
        logger.info(
            "[Step 1 - Unpaired Test] (N=%d, tau=%.4f) | P=%.4f | R=%.4f | F1=%.4f | ROC-AUC=%.4f | PR-AUC=%.4f | VD-S(cal)=%.4f (FPR=%.4f) | VD-S(op)=%.4f",
            s1.num_samples,
            s1.threshold,
            s1.precision,
            s1.recall,
            s1.f1,
            s1.roc_auc,
            s1.pr_auc,
            s1.vds_calibrated,
            s1.fpr_at_vds_calibrated,
            s1.vds_operating_point,
        )
        logger.info(
            "[Step 2 - Paired Unpaired-View] (N=%d, tau=%.4f) | P=%.4f | R=%.4f | F1=%.4f | ROC-AUC=%.4f | PR-AUC=%.4f | VD-S(cal)=%.4f | VD-S(op)=%.4f",
            s2_unpaired.num_samples,
            s2_unpaired.threshold,
            s2_unpaired.precision,
            s2_unpaired.recall,
            s2_unpaired.f1,
            s2_unpaired.roc_auc,
            s2_unpaired.pr_auc,
            s2_unpaired.vds_calibrated,
            s2_unpaired.vds_operating_point,
        )
        logger.info(
            "[Step 2 - Paired (Calibrated tau=%.4f)] (Pairs=%d) | P-C=%.4f | P-V=%.4f | P-B=%.4f | P-R=%.4f | RankAcc=%.4f | Margin=%.5f",
            s2_cal.threshold,
            s2_cal.num_pairs,
            s2_cal.p_c,
            s2_cal.p_v,
            s2_cal.p_b,
            s2_cal.p_r,
            s2_cal.pairwise_rank_acc,
            s2_cal.mean_prob_margin,
        )
        logger.info(
            "[Step 2 - Paired (Default tau=%.4f)]    (Pairs=%d) | P-C=%.4f | P-V=%.4f | P-B=%.4f | P-R=%.4f | RankAcc=%.4f | Margin=%.5f",
            s2_def.threshold,
            s2_def.num_pairs,
            s2_def.p_c,
            s2_def.p_v,
            s2_def.p_b,
            s2_def.p_r,
            s2_def.pairwise_rank_acc,
            s2_def.mean_prob_margin,
        )
        logger.info("=" * 72)


class JsonReporter:
    """Serializes `EvaluationReport` into strict RFC 8259 JSON (converting NaN/Inf to null)."""

    @classmethod
    def save(cls, report: EvaluationReport, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sanitized = cls._sanitize(asdict(report))
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(sanitized, handle, indent=2, allow_nan=False)
        logger.info("Saved evaluation JSON report to %s", output_path)

    @classmethod
    def _sanitize(cls, obj: Any) -> Any:
        if isinstance(obj, float):
            return None if (math.isnan(obj) or math.isinf(obj)) else obj
        if isinstance(obj, dict):
            return {k: cls._sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [cls._sanitize(v) for v in obj]
        return obj
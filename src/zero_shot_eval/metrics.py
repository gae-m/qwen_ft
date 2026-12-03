from dataclasses import dataclass
import logging

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CalibrationResult:
    """Operating thresholds calibrated on a validation split."""

    tau_f1: float
    valid_f1: float
    tau_vds: float
    is_calibrated: bool
    calibration_source: str


@dataclass(frozen=True)
class UnpairedMetrics:
    """Standard and VD-S classification metrics on an unpaired evaluation set."""

    num_samples: int
    threshold: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    vds_calibrated: float
    fpr_at_vds_calibrated: float
    vds_operating_point: float


@dataclass(frozen=True)
class PairedMetrics:
    """Official PrimeVul paired evaluation metrics (`P-C`, `P-V`, `P-B`, `P-R`, rank accuracy)."""

    num_pairs: int
    threshold: float
    p_c: float
    p_v: float
    p_b: float
    p_r: float
    pairwise_rank_acc: float
    mean_prob_margin: float


class ThresholdCalibrator:
    """Selects optimal F1 and low-FPR VD-S decision thresholds on validation predictions."""

    def __init__(self, max_fpr: float):
        if not (0.0 < max_fpr < 1.0):
            raise ValueError(f"max_fpr must be in (0.0, 1.0), got {max_fpr}")
        self._max_fpr = max_fpr

    def calibrate(
        self, y_true: np.ndarray, probs: np.ndarray, source_name: str
    ) -> CalibrationResult:
        precisions, recalls, pr_thresholds = precision_recall_curve(y_true, probs)
        f1_scores = np.where(
            (precisions[:-1] + recalls[:-1]) > 0.0,
            2.0 * precisions[:-1] * recalls[:-1] / (precisions[:-1] + recalls[:-1]),
            0.0,
        )
        best_idx = int(np.argmax(f1_scores))
        tau_f1 = float(pr_thresholds[best_idx])
        best_f1 = float(f1_scores[best_idx])

        fpr, _, roc_thresholds = roc_curve(y_true, probs)
        valid_mask = fpr <= self._max_fpr
        if np.any(valid_mask):
            last_valid_idx = int(np.where(valid_mask)[0][-1])
            tau_vds = float(roc_thresholds[last_valid_idx])
        else:
            tau_vds = float(np.max(probs)) + 1e-6

        logger.info(
            "Calibrated thresholds on %s: tau_f1=%.6f (valid_F1=%.4f), tau_vds=%.6f (max_fpr=%.4f)",
            source_name,
            tau_f1,
            best_f1,
            tau_vds,
            self._max_fpr,
        )
        return CalibrationResult(
            tau_f1=tau_f1,
            valid_f1=best_f1,
            tau_vds=tau_vds,
            is_calibrated=True,
            calibration_source=source_name,
        )


class UnpairedEvaluator:
    """Computes classification metrics and PrimeVul VD-S at the configured `max_fpr` cap."""

    def __init__(self, max_fpr: float):
        if not (0.0 < max_fpr < 1.0):
            raise ValueError(f"max_fpr must be in (0.0, 1.0), got {max_fpr}")
        self._max_fpr = max_fpr

    def evaluate(
        self,
        y_true: np.ndarray,
        probs: np.ndarray,
        calibration: CalibrationResult,
    ) -> UnpairedMetrics:
        preds = (probs >= calibration.tau_f1).astype(np.int64)
        precision = float(precision_score(y_true, preds, zero_division=0))
        recall = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        roc_auc = float(roc_auc_score(y_true, probs))
        pr_auc = float(average_precision_score(y_true, probs))

        vds_cal, fpr_cal = self._compute_vds_at_threshold(y_true, probs, calibration.tau_vds)
        vds_op = self._compute_operating_point_vds(y_true, probs)

        return UnpairedMetrics(
            num_samples=int(len(y_true)),
            threshold=calibration.tau_f1,
            precision=precision,
            recall=recall,
            f1=f1,
            roc_auc=roc_auc,
            pr_auc=pr_auc,
            vds_calibrated=vds_cal,
            fpr_at_vds_calibrated=fpr_cal,
            vds_operating_point=vds_op,
        )

    @staticmethod
    def _compute_vds_at_threshold(
        y_true: np.ndarray, probs: np.ndarray, threshold: float
    ) -> tuple[float, float]:
        preds = (probs >= threshold).astype(np.int64)
        pos_mask = y_true == 1
        neg_mask = y_true == 0
        fnr = float(np.mean(preds[pos_mask] == 0)) if np.any(pos_mask) else 0.0
        fpr = float(np.mean(preds[neg_mask] == 1)) if np.any(neg_mask) else 0.0
        return fnr, fpr

    def _compute_operating_point_vds(self, y_true: np.ndarray, probs: np.ndarray) -> float:
        fpr, tpr, _ = roc_curve(y_true, probs)
        valid_indices = np.where(fpr <= self._max_fpr)[0]
        if len(valid_indices) == 0:
            return 1.0
        best_tpr = float(tpr[valid_indices[-1]])
        return 1.0 - best_tpr


class PairedEvaluator:
    """Computes PrimeVul pairwise outcome distributions (`P-C`, `P-V`, `P-B`, `P-R`) and rank accuracy."""

    def evaluate(
        self,
        vuln_probs: np.ndarray,
        patch_probs: np.ndarray,
        threshold: float,
    ) -> PairedMetrics:
        if len(vuln_probs) != len(patch_probs):
            raise ValueError("vuln_probs and patch_probs must have identical length.")

        vuln_pred = vuln_probs >= threshold
        patch_pred = patch_probs >= threshold

        p_c = float(np.mean(vuln_pred & ~patch_pred))
        p_v = float(np.mean(vuln_pred & patch_pred))
        p_b = float(np.mean(~vuln_pred & ~patch_pred))
        p_r = float(np.mean(~vuln_pred & patch_pred))

        rank_acc = float(np.mean(vuln_probs > patch_probs))
        mean_margin = float(np.mean(vuln_probs - patch_probs))

        return PairedMetrics(
            num_pairs=int(len(vuln_probs)),
            threshold=threshold,
            p_c=p_c,
            p_v=p_v,
            p_b=p_b,
            p_r=p_r,
            pairwise_rank_acc=rank_acc,
            mean_prob_margin=mean_margin,
        )
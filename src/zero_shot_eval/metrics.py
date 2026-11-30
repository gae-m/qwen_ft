from dataclasses import dataclass
import logging

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CalibrationResult:
    """Validation-calibrated operating thresholds."""

    tau_f1: float
    valid_f1: float
    tau_vds: float
    is_calibrated: bool
    calibration_source: str


@dataclass(frozen=True)
class UnpairedMetrics:
    """Standard classification and VD-S metrics on an unpaired evaluation set."""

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
    """Official PrimeVul pairwise metrics (`P-C`, `P-V`, `P-B`, `P-R`) and ranking accuracy."""

    num_pairs: int
    threshold: float
    p_c: float
    p_v: float
    p_b: float
    p_r: float
    pairwise_rank_acc: float
    mean_prob_margin: float


class ThresholdCalibrator:
    """Finds tie-safe F1 and low-FPR (VD-S) probability thresholds on a validation split."""

    def __init__(self, max_fpr: float = 0.005):
        self._max_fpr = max_fpr

    def calibrate(
        self, y_true: np.ndarray, probs: np.ndarray, source_name: str
    ) -> CalibrationResult:
        if len(y_true) == 0:
            raise ValueError(f"Cannot calibrate thresholds on empty dataset: {source_name}")

        p_sorted, tp, fp, total_pos, total_neg = self._cumulative_boundary_counts(y_true, probs)
        tau_f1, valid_f1 = self._find_best_f1_threshold(p_sorted, tp, fp, total_pos)
        tau_vds = self._find_vds_threshold(p_sorted, fp, total_neg)

        logger.info(
            "Calibrated thresholds on %s -> tau_F1=%.4f (Valid F1=%.2f%%), tau_VDS=%.4f (target FPR<=%.2f%%)",
            source_name,
            tau_f1,
            valid_f1 * 100.0,
            tau_vds,
            self._max_fpr * 100.0,
        )
        return CalibrationResult(
            tau_f1=tau_f1,
            valid_f1=valid_f1,
            tau_vds=tau_vds,
            is_calibrated=True,
            calibration_source=source_name,
        )

    @staticmethod
    def _cumulative_boundary_counts(
        y_true: np.ndarray, probs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        order = np.argsort(-probs)
        p_sorted = probs[order]
        y_sorted = y_true[order]

        distinct = np.append(p_sorted[:-1] != p_sorted[1:], True)
        boundary_idx = np.where(distinct)[0]

        tp = np.cumsum(y_sorted)[boundary_idx]
        fp = np.cumsum(1 - y_sorted)[boundary_idx]
        total_pos = max(int(y_true.sum()), 1)
        total_neg = max(int((1 - y_true).sum()), 1)
        return p_sorted[boundary_idx], tp, fp, total_pos, total_neg

    @staticmethod
    def _find_best_f1_threshold(
        thresholds: np.ndarray, tp: np.ndarray, fp: np.ndarray, total_pos: int
    ) -> tuple[float, float]:
        precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
        recall = tp / total_pos
        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(precision),
            where=(precision + recall) > 0,
        )
        best_idx = int(np.argmax(f1))
        return float(thresholds[best_idx]), float(f1[best_idx])

    def _find_vds_threshold(
        self, thresholds: np.ndarray, fp: np.ndarray, total_neg: int
    ) -> float:
        fpr = fp / total_neg
        feasible = np.where(fpr <= self._max_fpr)[0]
        if len(feasible) == 0:
            return float(np.max(thresholds) + 1e-6)
        return float(thresholds[int(feasible[-1])])


class UnpairedEvaluator:
    """Computes classification and VD-S metrics across individual C/C++ functions."""

    def __init__(self, max_fpr: float = 0.005):
        self._max_fpr = max_fpr

    def evaluate(
        self,
        y_true: np.ndarray,
        probs: np.ndarray,
        calibration: CalibrationResult,
    ) -> UnpairedMetrics:
        if len(y_true) == 0:
            raise ValueError("Cannot evaluate unpaired metrics on an empty sample list.")

        preds = (probs >= calibration.tau_f1).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, preds, average="binary", zero_division=0
        )
        vds_cal, fpr_cal = self._compute_calibrated_vds(y_true, probs, calibration.tau_vds)
        vds_op = self._compute_operating_point_vds(y_true, probs)
        has_both_classes = int(y_true.sum()) > 0 and int((1 - y_true).sum()) > 0

        return UnpairedMetrics(
            num_samples=int(len(y_true)),
            threshold=calibration.tau_f1,
            precision=float(prec),
            recall=float(rec),
            f1=float(f1),
            roc_auc=float(roc_auc_score(y_true, probs)) if has_both_classes else float("nan"),
            pr_auc=float(average_precision_score(y_true, probs)) if has_both_classes else float("nan"),
            vds_calibrated=vds_cal,
            fpr_at_vds_calibrated=fpr_cal,
            vds_operating_point=vds_op,
        )

    @staticmethod
    def _compute_calibrated_vds(
        y_true: np.ndarray, probs: np.ndarray, tau_vds: float
    ) -> tuple[float, float]:
        preds = (probs >= tau_vds).astype(int)
        total_pos = max(int(y_true.sum()), 1)
        total_neg = max(int((1 - y_true).sum()), 1)

        fp = int(((preds == 1) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        return fn / total_pos, fp / total_neg

    def _compute_operating_point_vds(self, y_true: np.ndarray, probs: np.ndarray) -> float:
        order = np.argsort(-probs)
        p_sorted = probs[order]
        y_sorted = y_true[order]

        distinct = np.append(p_sorted[:-1] != p_sorted[1:], True)
        boundary_idx = np.where(distinct)[0]

        total_pos = max(int(y_true.sum()), 1)
        total_neg = max(int((1 - y_true).sum()), 1)

        fpr_curve = np.cumsum(1 - y_sorted)[boundary_idx] / total_neg
        fnr_curve = (total_pos - np.cumsum(y_sorted)[boundary_idx]) / total_pos
        feasible = np.where(fpr_curve <= self._max_fpr)[0]
        return float(fnr_curve[feasible[-1]]) if len(feasible) > 0 else 1.0


class PairedEvaluator:
    """Computes official PrimeVul pairwise metrics (`P-C`, `P-V`, `P-B`, `P-R`) and ranking accuracy."""

    @staticmethod
    def evaluate(
        vuln_probs: np.ndarray,
        patch_probs: np.ndarray,
        threshold: float,
    ) -> PairedMetrics:
        if len(vuln_probs) == 0:
            raise ValueError("Cannot evaluate paired metrics on an empty pair list.")

        v_pred = vuln_probs >= threshold
        p_pred = patch_probs >= threshold

        return PairedMetrics(
            num_pairs=int(len(vuln_probs)),
            threshold=float(threshold),
            p_c=float(np.mean(v_pred & (~p_pred))),
            p_v=float(np.mean(v_pred & p_pred)),
            p_b=float(np.mean((~v_pred) & (~p_pred))),
            p_r=float(np.mean((~v_pred) & p_pred)),
            pairwise_rank_acc=float(np.mean(vuln_probs > patch_probs)),
            mean_prob_margin=float(np.mean(vuln_probs - patch_probs)),
        )
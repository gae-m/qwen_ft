from dataclasses import dataclass
import logging
import math
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ..common.metrics import ThresholdCalibrator
from .backbone import CachedSplitFeatures
from .model import LinearClassificationHead

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProbeTrainingConfig:
    """Hyperparameters for training the linear classification head with BCE loss."""

    epochs: int
    batch_size: int
    eval_batch_size: int
    learning_rate: float
    weight_decay: float
    dropout: float
    pos_weight_mode: str
    grad_clip_norm: float
    max_fpr: float
    seed: int

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        if self.batch_size <= 0 or self.eval_batch_size <= 0:
            raise ValueError("batch_size and eval_batch_size must be positive integers.")
        if self.learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.weight_decay < 0.0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")
        if self.grad_clip_norm < 0.0:
            raise ValueError(f"grad_clip_norm must be >= 0, got {self.grad_clip_norm}")


@dataclass(frozen=True)
class EpochMetrics:
    """Training and validation metrics recorded at the end of a single epoch."""

    epoch: int
    train_bce_loss: float
    valid_bce_loss: float
    valid_roc_auc: float
    valid_pr_auc: float
    valid_f1: float
    valid_tau_f1: float


@dataclass(frozen=True)
class TrainingSummary:
    """Final summary of linear probe optimization and best validation checkpoint."""

    best_epoch: int
    best_valid_pr_auc: float
    best_valid_roc_auc: float
    best_valid_f1: float
    pos_weight_used: float | None
    history: list[EpochMetrics]


class BCEProbeTrainer:
    """Trains a `LinearClassificationHead` on frozen embeddings using `BCEWithLogitsLoss`."""

    def __init__(self, config: ProbeTrainingConfig, device: str):
        self._config = config
        self._device = (
            device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
        )
        self._calibrator = ThresholdCalibrator(max_fpr=config.max_fpr)

    def train(
        self,
        train_features: CachedSplitFeatures,
        valid_features: CachedSplitFeatures,
        model_id: str,
        max_tokens: int,
        checkpoint_path: Path,
    ) -> tuple[LinearClassificationHead, TrainingSummary]:
        self._seed_everything(self._config.seed)

        num_train, hidden_size = train_features.embeddings.shape
        pos_count = int(train_features.targets.sum())
        neg_count = num_train - pos_count
        if pos_count == 0 or neg_count == 0:
            raise ValueError(
                f"Training split must contain both classes (pos={pos_count}, neg={neg_count})."
            )

        num_valid = len(valid_features.targets)
        valid_pos = int(valid_features.targets.sum())
        valid_neg = num_valid - valid_pos
        if valid_pos == 0 or valid_neg == 0:
            raise ValueError(
                f"Validation split must contain both classes (pos={valid_pos}, neg={valid_neg})."
            )

        pos_weight_val = self._resolve_pos_weight(pos_count, neg_count)
        prior_prob = (pos_count / num_train) if pos_weight_val is None else None

        head = LinearClassificationHead(
            hidden_size=hidden_size,
            dropout=self._config.dropout,
            prior_prob=prior_prob,
        ).to(self._device)

        criterion = self._build_loss_fn(pos_weight_val)
        optimizer = torch.optim.AdamW(
            head.parameters(),
            lr=self._config.learning_rate,
            weight_decay=self._config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self._config.epochs
        )

        train_dataset = TensorDataset(
            train_features.embeddings,
            torch.from_numpy(train_features.targets).to(dtype=torch.float32),
        )
        generator = torch.Generator().manual_seed(self._config.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self._config.batch_size,
            shuffle=True,
            generator=generator,
        )

        logger.info(
            "Starting BCE probe training (samples=%d, pos=%d, neg=%d, pos_weight=%s, epochs=%d, batch_size=%d, lr=%.2e)",
            num_train,
            pos_count,
            neg_count,
            f"{pos_weight_val:.4f}" if pos_weight_val is not None else "None",
            self._config.epochs,
            self._config.batch_size,
            self._config.learning_rate,
        )

        best_pr_auc = -1.0
        best_metrics: EpochMetrics | None = None
        best_state: dict[str, torch.Tensor] = {}
        history: list[EpochMetrics] = []

        for epoch in range(1, self._config.epochs + 1):
            train_loss = self._train_one_epoch(head, train_loader, criterion, optimizer)
            scheduler.step()

            epoch_metrics = self._evaluate_validation(
                epoch=epoch,
                train_loss=train_loss,
                head=head,
                valid_features=valid_features,
                criterion=criterion,
            )
            history.append(epoch_metrics)

            is_best = epoch_metrics.valid_pr_auc > best_pr_auc
            if is_best:
                best_pr_auc = epoch_metrics.valid_pr_auc
                best_metrics = epoch_metrics
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

            logger.info(
                "Epoch %02d/%02d | train_bce=%.5f | val_bce=%.5f | val_roc_auc=%.4f | val_pr_auc=%.4f | val_f1=%.4f (tau=%.4f)%s",
                epoch,
                self._config.epochs,
                epoch_metrics.train_bce_loss,
                epoch_metrics.valid_bce_loss,
                epoch_metrics.valid_roc_auc,
                epoch_metrics.valid_pr_auc,
                epoch_metrics.valid_f1,
                epoch_metrics.valid_tau_f1,
                "  [BEST]" if is_best else "",
            )

        if best_metrics is None:
            raise RuntimeError("Training completed without recording any validation checkpoint.")

        head.load_state_dict(best_state)
        head.to(self._device).eval()

        head.save_checkpoint(
            path=checkpoint_path,
            model_id=model_id,
            max_tokens=max_tokens,
            metadata={
                "best_epoch": best_metrics.epoch,
                "best_valid_pr_auc": best_metrics.valid_pr_auc,
                "best_valid_roc_auc": best_metrics.valid_roc_auc,
                "best_valid_f1": best_metrics.valid_f1,
                "pos_weight": pos_weight_val,
            },
        )

        summary = TrainingSummary(
            best_epoch=best_metrics.epoch,
            best_valid_pr_auc=best_metrics.valid_pr_auc,
            best_valid_roc_auc=best_metrics.valid_roc_auc,
            best_valid_f1=best_metrics.valid_f1,
            pos_weight_used=pos_weight_val,
            history=history,
        )
        return head, summary

    def compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        criterion: nn.Module,
    ) -> torch.Tensor:
        """Loss computation hook (extensible for adding paired contrastive ranking loss later)."""
        return criterion(logits, targets)

    def _train_one_epoch(
        self,
        head: LinearClassificationHead,
        loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        head.train()
        total_loss = 0.0
        total_samples = 0

        for batch_embs, batch_targets in loader:
            batch_embs = batch_embs.to(self._device)
            batch_targets = batch_targets.to(self._device)

            optimizer.zero_grad(set_to_none=True)
            logits = head(batch_embs)
            loss = self.compute_loss(logits, batch_targets, criterion)
            loss.backward()

            if self._config.grad_clip_norm > 0.0:
                nn.utils.clip_grad_norm_(head.parameters(), max_norm=self._config.grad_clip_norm)
            optimizer.step()

            batch_size = batch_targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

        return total_loss / max(1, total_samples)

    @torch.inference_mode()
    def _evaluate_validation(
        self,
        epoch: int,
        train_loss: float,
        head: LinearClassificationHead,
        valid_features: CachedSplitFeatures,
        criterion: nn.Module,
    ) -> EpochMetrics:
        """Evaluates weighted BCE loss, ROC-AUC, PR-AUC, and calibrated F1 on validation split."""
        head.eval()
        num_valid = valid_features.embeddings.size(0)
        targets_tensor = torch.from_numpy(valid_features.targets).to(dtype=torch.float32)

        total_loss = 0.0
        probs = np.empty(num_valid, dtype=np.float64)
        chunk_size = self._config.eval_batch_size

        for start in range(0, num_valid, chunk_size):
            end = min(start + chunk_size, num_valid)
            emb_chunk = valid_features.embeddings[start:end].to(self._device)
            tgt_chunk = targets_tensor[start:end].to(self._device)

            logits = head(emb_chunk)
            chunk_loss = float(self.compute_loss(logits, tgt_chunk, criterion).item())
            total_loss += chunk_loss * (end - start)
            probs[start:end] = torch.sigmoid(logits).cpu().numpy().astype(np.float64)

        y_true = valid_features.targets
        roc_auc = float(roc_auc_score(y_true, probs))
        pr_auc = float(average_precision_score(y_true, probs))
        cal = self._calibrator.calibrate(y_true, probs, source_name="valid_epoch")

        return EpochMetrics(
            epoch=epoch,
            train_bce_loss=train_loss,
            valid_bce_loss=total_loss / max(1, num_valid),
            valid_roc_auc=roc_auc,
            valid_pr_auc=pr_auc,
            valid_f1=cal.valid_f1,
            valid_tau_f1=cal.tau_f1,
        )

    def _resolve_pos_weight(self, pos_count: int, neg_count: int) -> float | None:
        mode = self._config.pos_weight_mode.strip().lower()
        if mode == "none":
            return None
        if mode == "sqrt":
            return math.sqrt(neg_count / pos_count)
        if mode == "balanced":
            return neg_count / pos_count
        try:
            weight = float(mode)
        except ValueError as exc:
            raise ValueError(
                f"Invalid pos_weight_mode '{self._config.pos_weight_mode}'. "
                "Expected 'none', 'sqrt', 'balanced', or a positive float."
            ) from exc
        if weight <= 0.0:
            raise ValueError(f"pos_weight must be positive, got {weight}")
        return weight

    def _build_loss_fn(self, pos_weight_val: float | None) -> nn.BCEWithLogitsLoss:
        if pos_weight_val is None:
            return nn.BCEWithLogitsLoss()
        weight_tensor = torch.tensor([pos_weight_val], dtype=torch.float32, device=self._device)
        return nn.BCEWithLogitsLoss(pos_weight=weight_tensor)

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
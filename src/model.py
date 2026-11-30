import torch
import torch.nn as nn
import torch.nn.functional as F

class PairedQwenVulnerabilityDetector(nn.Module):
    """
    Qwen2.5-Coder-3B vulnerability detector with last-token (EOS) pooling,
    returning detached `bce_loss` and `rank_loss` components during training.
    """

    def __init__(
        self,
        encoder: nn.Module,
        hidden_size: int = 2048,
        classifier_hidden_dim: int = 512,
        rank_loss_weight: float = 1.0,
    ):
        super().__init__()
        self.encoder = encoder
        if hasattr(self.encoder, "config"):
            self.encoder.config.use_cache = False

        self.rank_loss_weight = rank_loss_weight
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(classifier_hidden_dim, 1),
        )
        self.bce_loss_fn = nn.BCEWithLogitsLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        is_paired: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)

        # Pool hidden state at the final EOS token of each right-padded sequence
        last_token_indices = (attention_mask.sum(dim=1) - 1).clamp(min=0)
        batch_indices = torch.arange(input_ids.size(0), device=input_ids.device)
        eos_embeddings = outputs.last_hidden_state[batch_indices, last_token_indices].float()

        logits = self.classifier(eos_embeddings).squeeze(-1)

        loss = None
        bce_loss = None
        rank_loss = None

        if labels is not None:
            bce_loss = self.bce_loss_fn(logits, labels.float())
            rank_loss = torch.zeros((), device=logits.device, dtype=torch.float32)

            if (
                self.training
                and is_paired is not None
                and bool(is_paired.all())
                and (logits.size(0) % 2 == 0)
            ):
                pair_logits = logits.view(-1, 2)
                z_vuln, z_patch = pair_logits[:, 0], pair_logits[:, 1]
                rank_loss = F.softplus(-(z_vuln - z_patch)).mean()

            loss = bce_loss + self.rank_loss_weight * rank_loss

        output: dict[str, torch.Tensor | None] = {
            "loss": loss,
            "logits": logits,
        }

        # Only expose extra scalar metrics in `train()` mode so `trainer.predict()` / `evaluate()`
        # never attempt to concatenate scalar metrics across evaluation batches
        if self.training and bce_loss is not None and rank_loss is not None:
            output["bce_loss"] = bce_loss.detach()
            output["rank_loss"] = rank_loss.detach()

        return output
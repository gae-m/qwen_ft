from collections import defaultdict
import difflib
import re
from functools import partial
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoTokenizer, Trainer, TrainingArguments


# Matches string/char literals first (preserved), then single/multi-line comments (stripped)
_C_COMMENT_OR_STRING_RE = re.compile(
    r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/)'
)


def strip_comments_keep_layout(code: str) -> str:
    """Strips C/C++ comments while keeping string literals and line indentation intact."""
    def _replacer(match: re.Match[str]) -> str:
        token = match.group(0)
        return token if token.startswith(('"', "'")) else ""

    cleaned = _C_COMMENT_OR_STRING_RE.sub(_replacer, code)
    return "\n".join(line.rstrip() for line in cleaned.splitlines() if line.strip())


def tokenize_function_with_eos(
    code: str,
    tokenizer,
    max_tokens: int = 8192,
) -> list[int]:
    """
    Tokenizes a full C/C++ function as one sequence ending with `eos_token_id`.
    Uses Head-and-Tail truncation only if the function exceeds `max_tokens`.
    """
    eos_id = tokenizer.eos_token_id
    max_body = max_tokens - 1

    ids: list[int] = tokenizer(code, add_special_tokens=False, truncation=False)["input_ids"]
    if len(ids) > max_body:
        half = max_body // 2
        ids = ids[:half] + ids[-(max_body - half) :]

    return ids + [eos_id]


def build_paired_primevul_dataset(
    raw_paired_records: list[dict[str, Any]],
    tokenizer,
    max_tokens: int = 8192,
) -> list[dict[str, Any]]:
    """
    Groups records by `commit_id` (order-independent) and matches each vulnerable
    function (`target=1`) 1-to-1 with its patched twin (`target=0`) via lexical similarity.
    """
    by_commit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in raw_paired_records:
        cid = rec.get("commit_id")
        if cid is not None:
            by_commit[cid].append(rec)

    paired_examples: list[dict[str, Any]] = []

    for cid, records in by_commit.items():
        vulns = [r for r in records if r["target"] == 1]
        patches = [r for r in records if r["target"] == 0]
        used_patch_indices: set[int] = set()

        for v_rec in vulns:
            v_clean = strip_comments_keep_layout(v_rec["func"])
            best_idx = -1
            best_ratio = 0.0

            # Find the best-matching patched twin within the same commit
            for p_idx, p_rec in enumerate(patches):
                if p_idx in used_patch_indices:
                    continue
                p_clean = strip_comments_keep_layout(p_rec["func"])
                ratio = difflib.SequenceMatcher(None, v_clean[:1024], p_clean[:1024]).quick_ratio()
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_idx = p_idx

            if best_idx == -1 or best_ratio < 0.5:
                continue

            used_patch_indices.add(best_idx)
            p_clean = strip_comments_keep_layout(patches[best_idx]["func"])

            # Skip comment-only patches or pairs that become identical after truncation
            if v_clean == p_clean:
                continue

            vuln_ids = tokenize_function_with_eos(v_clean, tokenizer, max_tokens=max_tokens)
            patch_ids = tokenize_function_with_eos(p_clean, tokenizer, max_tokens=max_tokens)
            if vuln_ids == patch_ids:
                continue

            paired_examples.append(
                {
                    "vuln_input_ids": vuln_ids,
                    "patch_input_ids": patch_ids,
                    "length": max(len(vuln_ids), len(patch_ids)),
                }
            )

    return paired_examples


def paired_sequence_collator(
    features: list[dict[str, Any]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Unpacks `P` pairs into `2 * P` right-padded sequences `[vuln_0, patch_0, ...]`."""
    sequences: list[list[int]] = []
    labels: list[float] = []

    for item in features:
        sequences.append(item["vuln_input_ids"])
        labels.append(1.0)

        sequences.append(item["patch_input_ids"])
        labels.append(0.0)

    batch_size = len(sequences)
    raw_max_len = max(len(seq) for seq in sequences)
    max_seq_len = ((raw_max_len + 63) // 64) * 64

    input_ids = torch.full((batch_size, max_seq_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.long)

    for idx, seq in enumerate(sequences):
        seq_len = len(seq)
        input_ids[idx, :seq_len] = torch.tensor(seq, dtype=torch.long)
        attention_mask[idx, :seq_len] = 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": torch.tensor(labels, dtype=torch.float32),
        "is_paired": torch.ones(batch_size, dtype=torch.bool),
    }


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


class PairedLossLoggingTrainer(Trainer):
    """
    1. Applies differential learning rates (`head_lr` for classifier, `learning_rate` for LoRA).
    2. Accumulates `bce_loss` and `rank_loss` across micro-steps and logs their exact
       window averages alongside `Trainer`'s total `loss` on every `logging_steps`.
    """

    def __init__(self, *args, head_lr: float = 5e-4, **kwargs):
        super().__init__(*args, **kwargs)
        self.head_lr = head_lr
        self._bce_loss_sum = 0.0
        self._rank_loss_sum = 0.0
        self._loss_micro_steps = 0

    def create_optimizer(self):
        if self.optimizer is None:
            decay_params = set(self.get_decay_parameter_names(self.model))
            lora_decay, lora_no_decay, head_decay, head_no_decay = [], [], [], []

            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                # Substring check remains safe even if wrapped by DDP or torch.compile
                is_head = "classifier." in name
                is_decay = name in decay_params
                if is_head and is_decay:
                    head_decay.append(param)
                elif is_head:
                    head_no_decay.append(param)
                elif is_decay:
                    lora_decay.append(param)
                else:
                    lora_no_decay.append(param)

            optimizer_grouped_parameters = [
                {"params": lora_decay, "weight_decay": self.args.weight_decay, "lr": self.args.learning_rate},
                {"params": lora_no_decay, "weight_decay": 0.0, "lr": self.args.learning_rate},
                {"params": head_decay, "weight_decay": self.args.weight_decay, "lr": self.head_lr},
                {"params": head_no_decay, "weight_decay": 0.0, "lr": self.head_lr},
            ]
            optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        loss = outputs["loss"]

        # Accumulate detached Python floats during training micro-steps (zero graph retention)
        if model.training and "bce_loss" in outputs and "rank_loss" in outputs:
            self._bce_loss_sum += outputs["bce_loss"].float().item()
            self._rank_loss_sum += outputs["rank_loss"].float().item()
            self._loss_micro_steps += 1

        return (loss, outputs) if return_outputs else loss

    def log(self, logs: dict[str, float], *args, **kwargs) -> None:
        # Inject averaged components only on training step logs (which always contain `"loss"`)
        if "loss" in logs and self._loss_micro_steps > 0:
            avg_bce = self._bce_loss_sum / self._loss_micro_steps
            avg_rank = self._rank_loss_sum / self._loss_micro_steps
            rank_weight = getattr(self.accelerator.unwrap_model(self.model), "rank_loss_weight", 1.0)

            logs["bce_loss"] = round(avg_bce, 4)
            logs["rank_loss"] = round(avg_rank, 4)
            logs["rank_loss_weighted"] = round(avg_rank * rank_weight, 4)

            self._bce_loss_sum = 0.0
            self._rank_loss_sum = 0.0
            self._loss_micro_steps = 0

        super().log(logs, *args, **kwargs)


# --- Initialization & Training Launch ---
MODEL_ID = "Qwen/Qwen2.5-Coder-3B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token

base_encoder = AutoModel.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",  # Switch to "sdpa" if `flash-attn` is not installed
)
base_encoder.config.use_cache = False
base_encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
lora_encoder = get_peft_model(base_encoder, lora_config)

model = PairedQwenVulnerabilityDetector(
    encoder=lora_encoder,
    hidden_size=base_encoder.config.hidden_size,  # 2048
    classifier_hidden_dim=512,
    rank_loss_weight=1.0,
)

paired_train_ds = build_paired_primevul_dataset(
    raw_paired_records=raw_primevul_train_paired,
    tokenizer=tokenizer,
    max_tokens=8192,
)

training_args = TrainingArguments(
    output_dir="./qwen25-coder-3b-primevul-paired",
    num_train_epochs=4,
    per_device_train_batch_size=2,       # 2 pairs = 4 functions per forward pass
    gradient_accumulation_steps=8,       # Effective batch = 16 pairs (32 functions)
    learning_rate=1e-4,                  # LoRA LR (classifier uses `head_lr=5e-4`)
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    weight_decay=0.01,
    bf16=True,
    group_by_length=True,
    length_column_name="length",
    dataloader_num_workers=4,
    dataloader_pin_memory=True,
    eval_strategy="no",
    save_strategy="epoch",
    save_total_limit=1,
    logging_steps=25,                    # Logs `loss`, `bce_loss`, `rank_loss`, `rank_loss_weighted`
    remove_unused_columns=False,
)

trainer = PairedLossLoggingTrainer(
    model=model,
    args=training_args,
    train_dataset=paired_train_ds,
    data_collator=partial(paired_sequence_collator, pad_token_id=tokenizer.pad_token_id),
    head_lr=5e-4,
)

trainer.train()
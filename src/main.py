import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from functools import partial
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, AutoTokenizer, TrainingArguments
import torch

if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8:
    torch.set_float32_matmul_precision('high')

from dataset import build_paired_primevul_dataset, paired_sequence_collator
from model import PairedQwenVulnerabilityDetector
from trainer import PairedLossLoggingTrainer


# --- Initialization & Training Launch ---
MODEL_ID = "Qwen/Qwen2.5-Coder-3B"

def finetuning(data_path: str, output_dir: str, model_id: str):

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
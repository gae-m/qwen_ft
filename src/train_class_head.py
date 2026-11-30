
from transformers import AutoModel
import torch

from model import PairedQwenVulnerabilityDetector


def train(model_id: str, dataset):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_encoder = AutoModel.from_pretrained(
        "Qwen/Qwen2.5-Coder-3B",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    # Freeze the entire 3B backbone; train only the 2-layer MLP head (~1.05M parameters)
    for param in base_encoder.parameters():
        param.requires_grad = False

    model = PairedQwenVulnerabilityDetector(
        encoder=base_encoder,
        hidden_size=base_encoder.config.hidden_size,
        classifier_hidden_dim=512,
        rank_loss_weight=1.0,
    )

    paired_train_ds = build_paired_primevul_dataset(
        raw_paired_records=raw_primevul_train_paired,
        tokenizer=tokenizer,
        max_tokens=8192,
    )
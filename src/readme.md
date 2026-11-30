# Long-Context Paired C/C++ Vulnerability Detection with Qwen2.5-Coder-3B

A single-pass, long-context C/C++ vulnerability detection pipeline built on **`Qwen/Qwen2.5-Coder-3B`**, **FlashAttention-2**, and **PEFT/LoRA**, trained on the paired **PrimeVul** benchmark using a hybrid **Pointwise BCE + Pairwise Logistic Ranking** objective.

---

## 1. Overview & Motivation

Previous iterations of this project relied on `codesage-large-v2` (2,048-token learned absolute positional limit, eager $O(L^2)$ attention) wrapped in a chunked Attention-MIL architecture. Splitting C/C++ functions into independent chunks introduced heavy engineering overhead and broke cross-chunk data-flow attention (e.g., an allocation in chunk 0 and an unchecked write in chunk 5).

This version eliminates chunking completely by migrating to a native **32,768-token RoPE** code foundation model with **FlashAttention-2**:

* **Full-Function Context (`8,192` tokens default, up to `32,768`):** Processes ~99.5% of PrimeVul functions in a single pass so every pointer, bounds check, and lock interacts directly.
* **Twin Co-Batching (`[vuln, patch]`):** Groups each vulnerable function and its patched commit counterpart into the same gradient step so shared boilerplate gradients cancel out while security-critical patch diffs reinforce each other.
* **Hybrid Calibration + Ranking Objective:** Combines standard `BCEWithLogitsLoss` (anchoring calibrated probabilities for unpaired test inference) with a smooth pairwise ranking loss pushing $z_{\text{vuln}} > z_{\text{patch}}$.
* **Memory-Efficient 80 GB GPU Execution:** Uses `bfloat16`, FlashAttention-2, non-reentrant gradient checkpointing, and 64-token length bucketing—running at **~18–22 GiB peak VRAM** on an 80 GB A100/H100 GPU.

---

## 2. Architecture & Training Objective

```text
  Paired PrimeVul Commit (target=1, target=0)
                     │
       String-Safe Comment Stripping
     + Full-Function Tokenization + <EOS>
                     │
   ┌─────────────────┴─────────────────┐
   ▼                                   ▼
 [vuln_ids]                       [patch_ids]   ──► Collator (Right-Pad to Multiple of 64)
   │                                   │
   └─────────────────┬─────────────────┘
                     ▼
     Qwen2.5-Coder-3B (bf16 + FlashAttention-2)
       + LoRA (r=16, alpha=32, all-linear)
                     │
       Last-Token (<EOS>) Hidden State (2048-d)
                     │
     2-Layer GELU Classifier Head (2048 → 512 → 1)
                     │
         Logits: (z_vuln, z_patch)
                     │
     L_total = L_BCE(z, y) + λ · softplus(-(z_vuln - z_patch))
```

### Loss Function
For each co-batched pair $(z_{\text{vuln}}, z_{\text{patch}})$ with ground-truth labels $y \in \{1, 0\}$:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{BCE}}(z, y) + \lambda_{\text{rank}} \cdot \operatorname{softplus}\big(-(z_{\text{vuln}} - z_{\text{patch}})\big)$$

* **Pointwise BCE ($\mathcal{L}_{\text{BCE}}$):** Prevents logit drift and keeps output scores calibrated around the `0.0` decision boundary when evaluating unpaired functions at test time.
* **Pairwise Logistic Ranking ($\mathcal{L}_{\text{rank}}$):** Smoothly penalizes cases where the vulnerable function does not score strictly higher than its nearly identical patched twin ($\lambda_{\text{rank}} = 1.0$).

---

## 3. Repository Structure

```text
├── dataset.py          # Comment-safe C/C++ cleaner, commit-level 1-to-1 pair matcher, bucketed collators
├── model.py            # PairedQwenVulnerabilityDetector (EOS pooling + hybrid BCE/ranking loss)
├── trainer.py          # PairedLossLoggingTrainer (differential LRs + micro-step loss breakdown logging)
├── train.py            # End-to-end training entrypoint for 80 GB GPUs
├── evaluate.py         # Validation threshold calibration & PrimeVul metrics (F1, P-C, P-V, P-B, P-R, VD-S)
└── requirements.txt    # PyTorch, Transformers, PEFT, FlashAttention-2 dependencies
```

---

## 4. Installation

Requires Python $\ge 3.10$, CUDA $\ge 12.1$, and PyTorch $\ge 2.2$.

* CUDA(13.2):
    ```bash
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
    pip install -r requirements-gpu.txt
    pip install flash-attn --no-build-isolation
    ```

* CPU:
    ```bash
    pip install torch torchvision
    pip install -r requirements.txt
    ```

*(If `flash-attn` is unavailable in your environment, set `attn_implementation="sdpa"` when loading `AutoModel` to use PyTorch's native scaled dot-product attention.)*

---

## 5. Data Preparation (PrimeVul)

Download the official PrimeVul JSONL splits (`primevul_train_paired.jsonl`, `primevul_valid.jsonl`, `primevul_test.jsonl`, `primevul_test_paired.jsonl`).

During preprocessing (`build_paired_primevul_dataset`):
1. **Order-Independent Commit Grouping:** Records are grouped by `commit_id` and matched 1-to-1 between `target=1` and `target=0` using lexical similarity (`SequenceMatcher.quick_ratio() >= 0.5`) so multi-function commits never mispair unrelated functions.
2. **String-Safe Comment Stripping:** Removes `//` and `/* ... */` comments while preserving string/character literals (`"http://..."`, `"/* %s */"`) and natural code indentation.
3. **Noise Filtering:** Skips comment-only patches and pairs that become identical after Head-and-Tail truncation (`max_tokens=8192`).
4. **EOS Termination:** Appends `tokenizer.eos_token_id` (`151643`) to every sequence so causal last-token pooling aggregates across the full function.

---

## 6. Training Configuration & Hyperparameters

| Parameter | Value | Purpose |
| :--- | :--- | :--- |
| **Backbone** | `Qwen/Qwen2.5-Coder-3B` | 3B causal code LM (`hidden_size=2048`, 36 layers, 32K RoPE) |
| **Precision & Attention** | `bfloat16` + `flash_attention_2` | Linear memory scaling over long C/C++ functions |
| **Checkpointing** | `use_reentrant=False` | Caps peak VRAM at **~18–22 GiB** on 8,192-token batches |
| **LoRA Config** | `r=16`, `lora_alpha=32`, `dropout=0.05` | Applied to `q, k, v, o, gate, up, down_proj` (~29.9M params) |
| **Learning Rates** | LoRA: `1e-4` / Head: `5e-4` | Differential LR accelerates convergence of the random MLP head |
| **Batching** | `batch_size=2` pairs, `grad_accum=8` | 4 functions/forward pass; effective batch = 16 pairs (32 functions) |
| **Sequence Padding** | `group_by_length=True`, multiple of `64` | Minimizes padding waste and prevents CUDA allocator fragmentation |
| **Loss Weights** | `bce_loss` (`1.0`) + `rank_loss` (`1.0`) | Jointly optimizes probability calibration and pairwise separation |

### Custom Loss Logging
`PairedLossLoggingTrainer` accumulates detached micro-step losses across `gradient_accumulation_steps` and logs four metrics every `logging_steps`:

* `loss`: Total combined objective (`bce_loss + rank_loss_weighted`)
* `bce_loss`: Pointwise binary cross-entropy loss
* `rank_loss`: Unweighted pairwise softplus ranking loss
* `rank_loss_weighted`: Scaled ranking contribution (`rank_loss * rank_loss_weight`)

---

## 7. Evaluation & Threshold Calibration

Because `primevul_train_paired.jsonl` has a **50% positive class ratio** while realistic evaluation splits (`primevul_valid.jsonl`, `primevul_test.jsonl`) have a **~2.7% positive ratio**, raw probabilities from a 50/50-trained model will over-predict positives if thresholded at `0.50`.

1. **Threshold Calibration:** Tune the probability threshold $\tau$ on `primevul_valid.jsonl` (optimizing F1 or targeting $\text{FPR} \le 0.5\%$) before scoring `primevul_test.jsonl`.
2. **Official PrimeVul Metrics:**
   * **Unpaired Split (`primevul_test.jsonl`):** Precision, Recall, F1, and **VD-S** (False Negative Rate at $\text{FPR} \le 0.5\%$).
   * **Paired Split (`primevul_test_paired.jsonl`):**
     * **P-C (Pairwise Correctly Predicted):** Both `vuln` and `patch` classified accurately ($p_{\text{vuln}} \ge \tau$ and $p_{\text{patch}} < \tau$).
     * **P-V (Pairwise Vulnerable):** Both predicted vulnerable ($p_{\text{vuln}} \ge \tau$ and $p_{\text{patch}} \ge \tau$).
     * **P-B (Pairwise Benign):** Both predicted benign ($p_{\text{vuln}} < \tau$ and $p_{\text{patch}} < \tau$).
     * **P-R (Pairwise Reversed):** Predictions inverted ($p_{\text{vuln}} < \tau$ and $p_{\text{patch}} \ge \tau$).
3. **Checkpoint Loading Note:** Because the `bfloat16` model (~6.18 GB) exceeds Hugging Face's default 5 GB shard size, checkpoints are saved as sharded safetensors (`model-00001-of-00002.safetensors`, `model-00002-of-00002.safetensors`) and should be loaded via `transformers.modeling_utils.load_sharded_checkpoint` or `safetensors.torch.load_file` across shards.

---

## 8. References

* **PrimeVul:** Ding et al., *Vulnerability Detection with Code Language Models: How Far Are We?* (2024). [arXiv:2403.18624](https://arxiv.org/abs/2403.18624)
* **Qwen2.5-Coder:** Hui et al., *Qwen2.5-Coder Technical Report* (2024). [arXiv:2409.12186](https://arxiv.org/abs/2409.12186)
* **FlashAttention-2:** Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning* (2023). [arXiv:2307.08691](https://arxiv.org/abs/2307.08691)
* **LoRA:** Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021). [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
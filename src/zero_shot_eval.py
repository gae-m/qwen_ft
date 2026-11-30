import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import Dataset

INSTRUCT_MODEL_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"

def build_zero_shot_prompt(tokenizer, system_prompt: str, code: str, max_code_tokens: int = 7900) -> str:
    """Truncates the function body *before* wrapping in the chat template so closing tags stay intact."""
    code_ids = tokenizer.encode(code, add_special_tokens=False)
    if len(code_ids) > max_code_tokens:
        half = max_code_tokens // 2
        code_ids = code_ids[:half] + code_ids[-(max_code_tokens - half) :]
        code = tokenizer.decode(code_ids, skip_special_tokens=True)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Is the following C/C++ function vulnerable?\n\n```c\n{code}\n```"},
    ]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.inference_mode()
def score_functions_zero_shot(tokenizer, model, yes_ids, no_ids, system_prompt: str, codes: list[str], batch_size: int = 8) -> torch.Tensor:
    """
    Returns continuous vulnerability log-odds scores `log P(Yes) - log P(No)` for each function.
    Apply `torch.sigmoid(scores)` to obtain calibrated probabilities.
    """
    all_scores: list[torch.Tensor] = []

    for start in range(0, len(codes), batch_size):
        prompts = [build_zero_shot_prompt(tokenizer, system_prompt, c) for c in codes[start : start + batch_size]]
        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            pad_to_multiple_of=64,
        ).to("cuda")

        # Next-token logits at the final prompt position (`-1` due to left-padding)
        next_token_logits = model(**inputs).logits[:, -1, :].float()
        log_probs = torch.log_softmax(next_token_logits, dim=-1)

        log_p_yes = torch.logsumexp(log_probs[:, yes_ids], dim=-1)
        log_p_no = torch.logsumexp(log_probs[:, no_ids], dim=-1)
        all_scores.append((log_p_yes - log_p_no).cpu())

    return torch.cat(all_scores, dim=0)


def evaluation(model_id: str, dataset: Dataset, batch_size: int):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Left-padding is required for batched causal generation / last-position logit extraction
    tokenizer.padding_side = "left"

    attn_impl = "flash_attention_2" if torch.cuda.is_available() and torch.cuda.get_device_properties(0).major >= 8 else "sdpa"

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
    ).cuda().eval()

    # Collect single-token IDs for Yes/No variants (no leading space, since prompt ends at `\n`)
    yes_ids = list({
        tokenizer.encode(w, add_special_tokens=False)[0]
        for w in ("Yes", "yes", "YES")
        if len(tokenizer.encode(w, add_special_tokens=False)) == 1
    })
    no_ids = list({
        tokenizer.encode(w, add_special_tokens=False)[0]
        for w in ("No", "no", "NO")
        if len(tokenizer.encode(w, add_special_tokens=False)) == 1
    })

    if not yes_ids or not no_ids:
        raise ValueError("Failed to find single-token IDs for Yes/No variants in the tokenizer vocabulary.")

    system_prompt = (
        "You are a C/C++ security auditor. Analyze the provided function for memory corruption, "
        "integer overflow, null pointer dereference, race conditions, or injection vulnerabilities. "
        'Respond with exactly one word: "Yes" or "No".'
    )

    score_functions_zero_shot(
        tokenizer=tokenizer,
        model=model,
        yes_ids=yes_ids,
        no_ids=no_ids,
        system_prompt=system_prompt,
        codes=dataset,
        batch_size=batch_size
    )


def main():
    evaluation(INSTRUCT_MODEL_ID)
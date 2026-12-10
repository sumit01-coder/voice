"""Autoregressive text generation for SVA-Brain."""

from typing import Any

import torch
import torch.nn.functional as F


@torch.no_grad()
def generate_text(
    model: torch.nn.Module,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
) -> str:
    """Generate text autoregressively from a prompt using `model` and `tokenizer`."""
    was_training = model.training
    model.eval()
    try:
        device = next(model.parameters()).device
        prompt_ids = tokenizer.encode(prompt)
        if not prompt_ids:
            bos_id = getattr(tokenizer, "bos_id", None)
            prompt_ids = [bos_id if bos_id is not None else 0]

        idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        max_seq_len = getattr(model, "max_seq_len", idx.size(1) + max_new_tokens)

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -max_seq_len:]
            logits, _ = model(idx_cond)
            logits = logits[:, -1, :]

            if temperature <= 0.0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    values, _ = torch.topk(logits, k)
                    logits = logits.masked_fill(
                        logits < values[:, [-1]], float("-inf")
                    )
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat([idx, next_token], dim=1)

        return tokenizer.decode(idx[0].tolist())
    finally:
        if was_training:
            model.train()

"""Decoder-only Transformer blocks and SVA-Brain language model."""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.brain.attention import CausalSelfAttention
from models.brain.embedding import TokenAndPositionalEmbedding


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


class TransformerBlock(nn.Module):
    """Pre-norm decoder-only Transformer block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        max_seq_len: int,
        dropout: float = 0.1,
        qkv_bias: bool = False,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
            qkv_bias=qkv_bias,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply self-attention and feed-forward sublayers with residual connections."""
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class SVABrainLM(nn.Module):
    """Custom decoder-only Transformer language model for SVA-Brain."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        vocab_size = int(_cfg_get(config, "vocab_size"))
        n_layers = int(_cfg_get(config, "n_layers"))
        n_heads = int(_cfg_get(config, "n_heads"))
        d_model = int(_cfg_get(config, "d_model"))
        d_ff = int(_cfg_get(config, "d_ff"))
        max_seq_len = int(_cfg_get(config, "max_seq_len"))
        dropout = float(_cfg_get(config, "dropout", 0.1))
        qkv_bias = bool(_cfg_get(config, "qkv_bias", False))

        self.max_seq_len = max_seq_len
        self.embedding = TokenAndPositionalEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout=dropout,
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    max_seq_len=max_seq_len,
                    dropout=dropout,
                    qkv_bias=qkv_bias,
                )
                for _ in range(n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.token_emb.weight

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token logits and optional cross-entropy loss."""
        x = self.embedding(idx)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    def num_parameters(self, only_trainable: bool = True) -> int:
        """Return total number of parameters in the model."""
        return sum(
            p.numel()
            for p in self.parameters()
            if (not only_trainable or p.requires_grad)
        )

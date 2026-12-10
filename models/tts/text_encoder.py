import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn


DEFAULT_VOCAB: List[str] = [
    "<pad>", "<unk>", " ",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
    ".", ",", "!", "?", "'", "-",
]


def build_vocab_map(vocab: Optional[List[str]] = None) -> Dict[str, int]:
    """Build character-to-id mapping from vocabulary list."""
    tokens = vocab if vocab is not None else DEFAULT_VOCAB
    return {tok: idx for idx, tok in enumerate(tokens)}


def encode_text(text: str, vocab_map: Dict[str, int]) -> torch.Tensor:
    """Convert an English text string into a 1D tensor of token IDs."""
    unk_id = vocab_map.get("<unk>", 1)
    ids = [vocab_map.get(ch, unk_id) for ch in text.lower()]
    if not ids:
        ids = [unk_id]
    return torch.tensor(ids, dtype=torch.long)


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TextEncoder(nn.Module):
    """Character/phoneme embedding + positional encoding + Transformer encoder."""

    def __init__(
        self,
        vocab_size: int = len(DEFAULT_VOCAB),
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        max_len: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        token_ids: torch.Tensor,
        src_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode token IDs [B, T_text] -> [B, T_text, d_model]."""
        x = self.embedding(token_ids)
        x = self.pos_encoding(x)
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        return self.norm(x)

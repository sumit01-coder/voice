"""Acoustic encoder with Conv2d subsampling and Transformer encoder layers."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding for sequence inputs (B, T, D)."""

    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class Conv2dSubsampling(nn.Module):
    """2x2 strided Conv2d subsampling (reduces time and freq dimensions by 4x)."""

    def __init__(self, n_mels: int, d_model: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(d_model, d_model, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )
        subsampled_freq = ((n_mels + 1) // 2 + 1) // 2
        self.out_proj = nn.Linear(d_model * subsampled_freq, d_model)

    def forward(
        self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (B, n_mels, T)
            lengths: optional (B,) frame lengths
        Returns:
            out: (B, T', d_model)
            out_lengths: optional (B,)
        """
        x = x.unsqueeze(1).transpose(2, 3)  # (B, 1, T, n_mels)
        x = self.conv(x)  # (B, d_model, T', F')
        b, c, t, f = x.size()
        x = x.permute(0, 2, 1, 3).contiguous().view(b, t, c * f)
        x = self.out_proj(x)

        if lengths is not None:
            lengths = ((lengths + 1) // 2 + 1) // 2
        return x, lengths


class AcousticEncoder(nn.Module):
    """Conv2d subsampling followed by Transformer encoder layers."""

    def __init__(
        self,
        n_mels: int = 80,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.subsampling = Conv2dSubsampling(n_mels=n_mels, d_model=d_model)
        self.pos_enc = SinusoidalPositionalEncoding(d_model=d_model)
        self.dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Log-Mel spectrogram of shape (B, n_mels, T).
            lengths: Optional frame lengths of shape (B,).

        Returns:
            encoded: Tensor of shape (B, T', d_model).
            out_lengths: Optional subsampled lengths of shape (B,).
        """
        x, out_lengths = self.subsampling(x, lengths)
        x = self.dropout(self.pos_enc(x))

        src_key_padding_mask = None
        if out_lengths is not None:
            max_t = x.size(1)
            arange = torch.arange(max_t, device=x.device).unsqueeze(0)
            src_key_padding_mask = arange >= out_lengths.unsqueeze(1)

        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        return self.norm(x), out_lengths

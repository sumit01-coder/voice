from typing import Optional, Tuple

import torch
import torch.nn as nn


class DurationPredictor(nn.Module):
    """Predicts log-duration per text token [B, T_text]."""

    def __init__(self, d_model: int = 256, kernel_size: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.net = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=padding),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.proj = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T_text, d_model] -> log_durations: [B, T_text]."""
        h = self.net(x.transpose(1, 2)).transpose(1, 2)
        return self.proj(h).squeeze(-1)


class LengthRegulator(nn.Module):
    """Expands encoded text [B, T_text, d_model] to [B, T_mel, d_model]."""

    def forward(
        self,
        x: torch.Tensor,
        durations: torch.Tensor,
        max_len: Optional[int] = None,
    ) -> torch.Tensor:
        batch_size = x.size(0)
        expanded = []
        for b in range(batch_size):
            reps = torch.clamp(durations[b].round().long(), min=1)
            seq = torch.repeat_interleave(x[b], reps, dim=0)
            expanded.append(seq)

        target_len = max_len if max_len is not None else max(s.size(0) for s in expanded)
        out = x.new_zeros(batch_size, target_len, x.size(-1))
        for b, seq in enumerate(expanded):
            length = min(seq.size(0), target_len)
            out[b, :length] = seq[:length]
        return out


class AcousticModel(nn.Module):
    """Non-autoregressive acoustic model mapping encoded text to Mel spectrograms."""

    def __init__(
        self,
        d_model: int = 256,
        n_mels: int = 80,
        n_layers: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.duration_predictor = DurationPredictor(d_model=d_model, dropout=dropout)
        self.length_regulator = LengthRegulator()

        decoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.mel_decoder = nn.TransformerEncoder(decoder_layer, num_layers=n_layers)
        self.mel_proj = nn.Linear(d_model, n_mels)

    def forward(
        self,
        encoder_out: torch.Tensor,
        target_durations: Optional[torch.Tensor] = None,
        max_mel_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            encoder_out: [B, T_text, d_model]
            target_durations: optional [B, T_text] integer/float durations
            max_mel_len: optional target mel length for alignment
        Returns:
            mel: [B, n_mels, T_mel]
            log_durations: [B, T_text]
        """
        log_durations = self.duration_predictor(encoder_out)
        if target_durations is not None:
            durations = target_durations
        else:
            durations = torch.clamp(torch.exp(log_durations) - 1.0, min=1.0, max=20.0)

        regulated = self.length_regulator(encoder_out, durations, max_len=max_mel_len)
        decoded = self.mel_decoder(regulated)
        mel = self.mel_proj(decoded).transpose(1, 2)  # [B, n_mels, T_mel]
        return mel, log_durations

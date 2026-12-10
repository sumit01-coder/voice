"""SVA-ASR end-to-end model, CTC training step, and checkpointing."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn

from audio.spectrogram import MelSpectrogramExtractor
from models.asr.decoder import CTCDecoder
from models.asr.encoder import AcousticEncoder


class SVAASRModel(nn.Module):
    """End-to-end SVA-ASR model: MelSpectrogramExtractor -> AcousticEncoder -> CTCDecoder."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 400,
        hop_length: int = 160,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1,
        vocab_size: int = 29,
        blank_id: int = 0,
    ) -> None:
        super().__init__()
        self.blank_id = blank_id
        self.feature_extractor = MelSpectrogramExtractor(
            sample_rate=sample_rate,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
        )
        self.encoder = AcousticEncoder(
            n_mels=n_mels,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
        )
        self.decoder = CTCDecoder(
            d_model=d_model,
            vocab_size=vocab_size,
            blank_id=blank_id,
        )

    def forward(
        self,
        waveforms: torch.Tensor,
        waveform_lengths: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            waveforms: (B, T_samples)
            waveform_lengths: optional (B,) sample lengths

        Returns:
            log_probs: (B, T_frames', vocab_size)
            out_lengths: optional (B,) frame lengths after subsampling
        """
        mel = self.feature_extractor(waveforms)  # (B, n_mels, T_frames)
        frame_lengths = None
        if waveform_lengths is not None:
            frame_lengths = waveform_lengths // self.feature_extractor.hop_length + 1

        encoded, out_lengths = self.encoder(mel, frame_lengths)
        log_probs = self.decoder(encoded)
        return log_probs, out_lengths


def train_step(
    model: SVAASRModel,
    optimizer: torch.optim.Optimizer,
    waveforms: torch.Tensor,
    targets: torch.Tensor,
    target_lengths: torch.Tensor,
    waveform_lengths: Optional[torch.Tensor] = None,
    grad_clip: float = 5.0,
) -> float:
    """Perform one CTC training step and return the scalar loss."""
    model.train()
    optimizer.zero_grad()

    log_probs, out_lengths = model(waveforms, waveform_lengths)
    # nn.CTCLoss expects (T, B, C)
    log_probs_tbc = log_probs.transpose(0, 1)

    if out_lengths is None:
        batch_size, time_steps, _ = log_probs.shape
        out_lengths = torch.full(
            (batch_size,), time_steps, dtype=torch.long, device=log_probs.device
        )

    ctc_loss_fn = nn.CTCLoss(blank=model.blank_id, zero_infinity=True)
    loss = ctc_loss_fn(log_probs_tbc, targets, out_lengths, target_lengths)
    loss.backward()

    if grad_clip > 0:
        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    return float(loss.item())


def save_checkpoint(
    path: Union[str, Path],
    model: SVAASRModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save model and optional optimizer state to disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, path)


def load_checkpoint(
    path: Union[str, Path],
    model: SVAASRModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Optional[Union[str, torch.device]] = "cpu",
) -> Dict[str, Any]:
    """Load model and optional optimizer state from disk."""
    checkpoint = torch.load(path, map_location=map_location, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint

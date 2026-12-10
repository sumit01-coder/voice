from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from models.tts.acoustic_model import AcousticModel
from models.tts.text_encoder import DEFAULT_VOCAB, TextEncoder, build_vocab_map, encode_text
from models.tts.vocoder import NeuralVocoder, mel_to_waveform_griffin_lim


def load_tts_config(config_path: Union[str, Path] = "configs/tts_config.yaml") -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class SVATTSModel(nn.Module):
    """End-to-end SVA-TTS English speech generation model."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        cfg = config or {}
        self.sample_rate = cfg.get("sample_rate", 22050)
        self.n_mels = cfg.get("n_mels", 80)
        self.d_model = cfg.get("d_model", 256)
        self.n_layers = cfg.get("n_layers", 4)
        self.n_heads = cfg.get("n_heads", 4)
        self.hop_length = cfg.get("hop_length", 256)
        self.max_len = cfg.get("max_len", 512)
        self.dropout = cfg.get("dropout", 0.1)

        vocab = cfg.get("vocab", DEFAULT_VOCAB)
        self.vocab_map = build_vocab_map(vocab)

        self.text_encoder = TextEncoder(
            vocab_size=len(self.vocab_map),
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            max_len=self.max_len,
            dropout=self.dropout,
        )
        self.acoustic_model = AcousticModel(
            d_model=self.d_model,
            n_mels=self.n_mels,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            dropout=self.dropout,
        )
        self.vocoder = NeuralVocoder(
            n_mels=self.n_mels,
            upsample_rates=tuple(cfg.get("upsample_rates", (8, 8, 2, 2))),
            upsample_initial_channel=cfg.get("upsample_initial_channel", 256),
        )
        self.vocoder_trained = False

    def forward(
        self,
        token_ids: torch.Tensor,
        target_durations: Optional[torch.Tensor] = None,
        max_mel_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.text_encoder(token_ids)
        mel, log_durations = self.acoustic_model(
            enc, target_durations=target_durations, max_mel_len=max_mel_len
        )
        return mel, log_durations

    @torch.no_grad()
    def synthesize(self, text: str) -> torch.Tensor:
        """Synthesize English text into a 1D/2D waveform tensor [1, T_audio]."""
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        token_ids = encode_text(text, self.vocab_map).unsqueeze(0).to(device)
        mel, log_dur = self.forward(token_ids)
        pred_dur = torch.clamp(torch.exp(log_dur) - 1.0, min=1.0, max=20.0)
        if float(pred_dur.mean().item()) < 2.0:
            default_dur = torch.full_like(token_ids, 6.0, dtype=torch.float32)
            mel, _ = self.forward(token_ids, target_durations=default_dur)
        if self.vocoder_trained:
            waveform = self.vocoder(mel)
        else:
            waveform = mel_to_waveform_griffin_lim(
                mel, sample_rate=self.sample_rate, hop_length=self.hop_length
            )
        peak = waveform.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        waveform = (waveform / peak) * 0.85
        if was_training:
            self.train()
        return waveform


def train_step(
    model: SVATTSModel,
    optimizer: torch.optim.Optimizer,
    token_ids: torch.Tensor,
    target_mel: torch.Tensor,
    target_durations: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Perform one training step with L1 + MSE mel loss (and optional duration loss)."""
    model.train()
    optimizer.zero_grad()

    pred_mel, pred_log_dur = model(
        token_ids, target_durations=target_durations, max_mel_len=target_mel.size(-1)
    )
    l1_loss = F.l1_loss(pred_mel, target_mel)
    mse_loss = F.mse_loss(pred_mel, target_mel)
    loss = l1_loss + mse_loss

    dur_loss_val = 0.0
    if target_durations is not None:
        target_log_dur = torch.log(target_durations.float() + 1.0)
        dur_loss = F.mse_loss(pred_log_dur, target_log_dur)
        loss = loss + 0.1 * dur_loss
        dur_loss_val = float(dur_loss.item())

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()

    return {
        "total_loss": float(loss.item()),
        "mel_l1": float(l1_loss.item()),
        "mel_mse": float(mse_loss.item()),
        "dur_loss": dur_loss_val,
    }


def save_checkpoint(
    model: SVATTSModel,
    optimizer: torch.optim.Optimizer,
    path: Union[str, Path],
    step: int = 0,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint(
    path: Union[str, Path],
    model: SVATTSModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    return int(ckpt.get("step", 0))

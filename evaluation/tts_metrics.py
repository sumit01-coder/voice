import torch
import torch.nn.functional as F


def compute_rtf(generation_time_sec: float, audio_duration_sec: float) -> float:
    """Compute Real-Time Factor (RTF = generation_time / audio_duration)."""
    if audio_duration_sec <= 0.0:
        raise ValueError("audio_duration_sec must be positive")
    return float(generation_time_sec) / float(audio_duration_sec)


def compute_mel_l1(pred_mel: torch.Tensor, target_mel: torch.Tensor) -> float:
    """Compute L1 distance between predicted and target Mel spectrograms."""
    if pred_mel.shape != target_mel.shape:
        raise ValueError(f"Shape mismatch: {pred_mel.shape} vs {target_mel.shape}")
    return float(F.l1_loss(pred_mel, target_mel).item())

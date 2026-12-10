"""Audio preprocessing functions: normalization, silence trimming, and framing."""

from typing import Tuple, Union

import numpy as np
import torch


def normalize_audio(
    waveform: Union[np.ndarray, torch.Tensor],
    target_peak: float = 0.95,
    eps: float = 1e-8,
) -> Union[np.ndarray, torch.Tensor]:
    """Peak-normalize an audio waveform to [-target_peak, target_peak]."""
    if isinstance(waveform, torch.Tensor):
        peak = waveform.abs().max()
        if peak > eps:
            return waveform * (target_peak / peak)
        return waveform.clone()

    arr = np.asarray(waveform, dtype=np.float32)
    peak = np.max(np.abs(arr))
    if peak > eps:
        return arr * (target_peak / peak)
    return arr.copy()


def trim_silence(
    waveform: Union[np.ndarray, torch.Tensor],
    top_db: float = 30.0,
    frame_length: int = 400,
    hop_length: int = 160,
    eps: float = 1e-10,
) -> Union[np.ndarray, torch.Tensor]:
    """Trim leading and trailing silence below `top_db` relative to peak RMS energy."""
    is_tensor = isinstance(waveform, torch.Tensor)
    arr = waveform.detach().cpu().numpy() if is_tensor else np.asarray(waveform, dtype=np.float32)

    if arr.ndim != 1:
        raise ValueError(f"Expected 1D waveform, got shape {arr.shape}")
    if len(arr) < frame_length:
        return waveform.clone() if is_tensor else arr.copy()

    frames = frame_audio(arr, frame_length=frame_length, hop_length=hop_length)
    rms = np.sqrt(np.mean(frames ** 2, axis=-1) + eps)
    ref = np.max(rms)
    if ref <= eps:
        return waveform.clone() if is_tensor else arr.copy()

    db = 20.0 * np.log10(rms / ref + eps)
    non_silent = np.where(db >= -top_db)[0]
    if len(non_silent) == 0:
        return waveform[:0].clone() if is_tensor else arr[:0].copy()

    start_sample = int(non_silent[0] * hop_length)
    end_sample = int(min(len(arr), non_silent[-1] * hop_length + frame_length))

    trimmed = arr[start_sample:end_sample]
    if is_tensor:
        return torch.from_numpy(trimmed).to(device=waveform.device, dtype=waveform.dtype)
    return trimmed


def frame_audio(
    waveform: Union[np.ndarray, torch.Tensor],
    frame_length: int = 400,
    hop_length: int = 160,
) -> Union[np.ndarray, torch.Tensor]:
    """Slice a 1D waveform into overlapping frames of shape (num_frames, frame_length)."""
    if frame_length <= 0 or hop_length <= 0:
        raise ValueError("frame_length and hop_length must be positive integers.")

    is_tensor = isinstance(waveform, torch.Tensor)
    if waveform.ndim != 1:
        raise ValueError(f"Expected 1D waveform, got shape {tuple(waveform.shape)}")

    n_samples = waveform.shape[0]
    if n_samples < frame_length:
        pad_len = frame_length - n_samples
        if is_tensor:
            waveform = torch.nn.functional.pad(waveform, (0, pad_len))
        else:
            waveform = np.pad(waveform, (0, pad_len), mode="constant")
        n_samples = frame_length

    num_frames = 1 + (n_samples - frame_length) // hop_length
    if is_tensor:
        return waveform.unfold(0, frame_length, hop_length)

    arr = np.asarray(waveform, dtype=np.float32)
    indices = np.arange(frame_length)[None, :] + np.arange(num_frames)[:, None] * hop_length
    return arr[indices]

"""Log-Mel spectrogram extractor implemented from scratch in PyTorch."""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 400,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: Optional[float] = None,
) -> torch.Tensor:
    """Create a triangular Mel filterbank matrix of shape (n_fft // 2 + 1, n_mels)."""
    if f_max is None:
        f_max = sample_rate / 2.0

    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sample_rate / 2.0, n_freqs)

    mel_min = _hz_to_mel(np.array([f_min]))[0]
    mel_max = _hz_to_mel(np.array([f_max]))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    filterbank = np.zeros((n_freqs, n_mels), dtype=np.float32)
    for i in range(n_mels):
        left, center, right = hz_points[i], hz_points[i + 1], hz_points[i + 2]
        if center > left:
            up_slope = (fft_freqs - left) / (center - left)
        else:
            up_slope = np.zeros_like(fft_freqs)
        if right > center:
            down_slope = (right - fft_freqs) / (right - center)
        else:
            down_slope = np.zeros_like(fft_freqs)
        filterbank[:, i] = np.maximum(0.0, np.minimum(up_slope, down_slope))

    return torch.from_numpy(filterbank)


class MelSpectrogramExtractor(nn.Module):
    """Extracts log-Mel spectrograms from 1D or batched 2D waveforms."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        n_fft: int = 400,
        hop_length: int = 160,
        win_length: Optional[int] = None,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        log_offset: float = 1e-6,
    ) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.log_offset = log_offset

        self.register_buffer("window", torch.hann_window(self.win_length))
        self.register_buffer(
            "mel_fb",
            build_mel_filterbank(
                sample_rate=sample_rate,
                n_fft=n_fft,
                n_mels=n_mels,
                f_min=f_min,
                f_max=f_max,
            ),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Compute log-Mel spectrogram.

        Args:
            waveform: Tensor of shape (T,) or (B, T).

        Returns:
            log_mel: Tensor of shape (n_mels, Frames) or (B, n_mels, Frames).
        """
        squeeze_batch = False
        if waveform.ndim == 1:
            waveform = waveform.unsqueeze(0)
            squeeze_batch = True
        elif waveform.ndim != 2:
            raise ValueError(f"Expected 1D or 2D waveform, got shape {tuple(waveform.shape)}")

        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        power_spec = stft.abs().pow(2.0)  # (B, n_freqs, Frames)
        mel_spec = torch.matmul(power_spec.transpose(1, 2), self.mel_fb).transpose(1, 2)
        log_mel = torch.log(mel_spec + self.log_offset)

        if squeeze_batch:
            return log_mel.squeeze(0)
        return log_mel
